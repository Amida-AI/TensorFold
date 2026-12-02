//! Inkling 2 Mini behind lanes.Backend: a cache slot a stream (48 visit slots), a prompt chunk a step, one forward
//! a round over every stream's window. A window wider than one row (drafts) backs its conv states up first and
//! records each row's conv inputs, so `keep` rolls a cut window back; a drafter reads the tapped rows (features).
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const mm = @import("mini_model.zig");
const ops = @import("ops.zig");
const snap = @import("mini_snap.zig");
const mini_vision = @import("mini_vision.zig");
const dflash = @import("mini_dflash.zig");
const bv = @import("mini_bv.zig");

const be = lanes.backend;
const Stream = lanes.Stream;

/// Prompt rows a step takes.
pub const prompt_rows = mm.prompt_rows;
/// Window rows a round takes over every stream.
pub const round_rows = mm.round_rows;
/// Drawn tokens a handle names (a ring; read before the round loop could wrap it).
const ring = 1024;
/// The widest window a stream verifies: the pending row and seven drafts (DSpark's block).
pub const verify_rows = 8;
/// The taps a drafter may name: DSpark's, in its order.
pub const taps_wanted = [_]u32{ 5, 23, 41, 48 };

/// The serving launches beside the forward: argmax, bf16 logits and sample.cu's keyed draws.
pub const Draws = struct {
    mods: [3]cuda.Module,
    argmax_fn: cuda.Function,
    to_bf16_fn: cuda.Function,
    grammar_mask_fn: cuda.Function, // sample.cu's tf_grammar_mask: a sampled row's disallowed bf16 logits to -inf
    draws: cuda.sample.Draws,

    pub fn load(d: *const cuda.Driver) !Draws {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        const kk = cuda.kernels;
        var x: Draws = undefined;
        var loaded: usize = 0;
        errdefer for (x.mods[0..loaded]) |*m| m.unload();
        for ([_][]const u8{ kk.sample, kk.torch_argmax, kk.torch_pointwise }, 0..) |img, i| {
            x.mods[i] = try cuda.Module.load(d, img);
            loaded += 1;
        }
        x.draws = try cuda.sample.Draws.resolve(x.mods[0]);
        x.argmax_fn = try x.mods[1].function("tf_argmax_rows_i32_kernel");
        x.to_bf16_fn = try x.mods[2].function("tf_f32_to_bf16_kernel");
        x.grammar_mask_fn = try x.mods[0].function("tf_grammar_mask");
        return x;
    }

    pub fn deinit(x: *Draws) void {
        for (&x.mods) |*m| m.unload();
    }

    /// Each row's argmax over `v` fp32 logits, the first maximum on ties, into `out` (int32 a row).
    fn argmax(x: *const Draws, s: cuda.Stream, logits: u64, rows: usize, v: usize, out: u64) !void {
        var a: cuda.Args = .{};
        a.add(logits);
        a.add(out);
        for ([_]usize{ rows, v, v }) |n| a.add(@as(i64, @intCast(n)));
        a.add(@as(i32, 1)); // dtype 1: fp32
        try cuda.launch.launch(x.argmax_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, s, &a);
    }

    /// Rows of bf16 logits (`v` apart) with their disallowed tokens at -inf (`words` u32 of bits a row).
    fn grammarMask(x: *const Draws, s: cuda.Stream, logits: u64, rows: usize, v: usize, bits: u64, words: usize) !void {
        var a: cuda.Args = .{};
        a.add(logits);
        a.add(@as(u32, @intCast(v)));
        a.add(bits);
        a.add(@as(u32, @intCast(words)));
        try cuda.launch.launch(x.grammar_mask_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    fn toBf16(x: *const Draws, s: cuda.Stream, src: u64, dst: u64, n: usize) !void {
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(@as(u64, n));
        const grid: u32 = @intCast(@max(1, @min((n + 255) / 256, 65535)));
        try cuda.launch.launch(x.to_bf16_fn, .{ .grid = .{ .x = grid }, .block = .{ .x = 256 } }, s, &a);
    }
};

/// TF_INKLING2_SAMPLED_TAIL_V2's descriptors a round: every row's rule and position minus one, then the rows whose
/// target laws block verification reads, uploaded at once.
const Tail = extern struct {
    rules: [round_rows]cuda.sample.Rule,
    meta: [round_rows]i32,
    law_rows: [round_rows]u32,
    // full-vocabulary block verification (TF_INKLING2_DFLASH2_BV_FULL): the rows, each row's drafter candidates (none
    // past the last draft row) and its outside draw's seed; uploaded only in a round that has such rows
    full_rows: [round_rows]u32,
    full_cand: [round_rows][bv.top]u32,
    full_seed: [round_rows]u64,
};

/// TF_INKLING2_SAMPLED_TAIL_V2=0: each window's bf16 logits, draw and target laws a launch of their own, as before.
/// On (default): an all-sampled round's head writes its capped rows as bf16 directly, then one draw launch a run of
/// sampled windows and one tf_law_rows_at over every block-verified row, from one upload of per-row rules.
fn tailV2On() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_INKLING2_SAMPLED_TAIL_V2")) |e| e[0] != '0' else true;
    return S.v.?;
}

const Lane = struct {
    slot: usize,
    len: u64 = 0, // positions [0, len) hold this stream's keys and its conv states are at len
    base: u64 = 0, // the length the last verify started from
    rows: std.ArrayList(u32) = .empty, // the last verify's row tokens
    last: u64, // the prompt's last row's fp32 logits (the first draw reads them)
    rule: u64, // sample.cu's Rule, when the stream samples
    sampled: bool = false,
    rule_host: cuda.sample.Rule = undefined, // the same, on the host (the lazy head's race rows)
    fill: ?usize = null, // a prompt pass going a chunk at a time: where its next chunk starts
    row0: usize = 0, // the last verify's first row in its forward
    cut_gen: ?u64 = null, // the wide verify whose hist and backup a cut window rolls back with (its forward's gen)
    held_at: u64 = 0, // the slot's own tapped rows: positions [held_at, held_at + held_rows)
    held_rows: usize = 0,
    chunk_at: u64 = 0, // the last prompt chunk's rows in m.taps, valid while m.gen == chunk_gen
    chunk_rows: usize = 0,
    chunk_gen: u64 = 0,
    bv_rounds: u64 = 0, // block-verified rounds so far: the verify's nonce
};

/// The positions a slot holds for a served window, in whole 1,024s, with room for a full window's last verify.
pub fn capacity(window: usize) !usize {
    if (window == 0) return error.BadContext;
    return (try std.math.add(usize, window, 1023 + verify_rows)) / 1024 * 1024;
}

/// A prompt and its reply fit `physical` positions.
pub fn fits(physical: usize, prompt: usize, reply: usize) bool {
    return prompt <= physical and reply <= physical - prompt;
}

/// TF_INKLING2_DFLASH2_BV_STATS: windows with both laws, and per window the drafts verified, the drafts kept (the
/// keyed race's in a keyed window, block verification's in a BV one), block verification's and token rejection's
/// expected kept drafts on the same drafts, a BV walk run on them (kept with continuation), and per verified draft
/// row the keyed race's and the best coupling's match probability.
const BvStats = struct {
    windows: u64 = 0,
    drafts: u64 = 0,
    kept: u64 = 0,
    sim_kept: u64 = 0,
    e_block: f64 = 0,
    e_chain: f64 = 0,
    rows: u64 = 0,
    m_keyed: f64 = 0,
    m_best: f64 = 0,
};

pub const Mini = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    m: *mm.Model,
    k: *const mm.Kernels,
    x: *const Draws,
    s: cuda.Stream,
    image_token: u32,
    lanes: std.AutoHashMapUnmanaged(*const Stream, Lane) = .empty,
    free: []bool, // slot i is free
    logits16: cuda.DeviceBuffer, // a round's logits as bf16 for keyed draws
    tok: cuda.DeviceBuffer, // drawn tokens: the handle ring, then a round's rows
    meta: cuda.DeviceBuffer, // a draw's first position minus one, a window each
    tail: cuda.DeviceBuffer, // a round's Tail (TF_INKLING2_SAMPLED_TAIL_V2)
    slot_bufs: []cuda.DeviceBuffer, // a slot's last-row logits, then its rule: two a slot
    bits: cuda.DeviceBuffer, // structured output: a round's rows of allowed-token bits, bits_words apart
    bits_words: usize, // u32 a row's bits hold: the grammar's padded vocabulary (vocab_size), exactly
    guard: cuda.DeviceBuffer, // a sampled grammar round's masked argmax a row (0xFFFFFFFF: nothing usable)
    next: u64 = 0,
    held: ?cuda.DeviceBuffer = null, // every slot's own tapped rows, verify_rows a slot (once prepare_features)
    vision: ?*mini_vision.Images = null,
    dflash: ?*dflash.Drafter = null, // the DFlash2 drafter whose sampled drafts block verification reads
    law: ?cuda.DeviceBuffer = null, // tf_law_rows' kept target laws, a round's rows (once a DFlash2 drafter attaches)
    bv_stat: BvStats = .{}, // TF_INKLING2_DFLASH2_BV_STATS

    fn vocab(x: *const Mini) usize {
        return x.m.c.unpadded_vocab;
    }

    /// The device bytes `init` allocates: bf16 logits, the token ring, metas, grammar bits, each slot's last row and
    /// rule (`padded`: the config's vocab_size, which the grammar's bits cover).
    pub fn openBytes(vocab_: usize, padded: usize, slots: usize) usize {
        return round_rows * vocab_ * 2 + (ring + round_rows) * 4 + round_rows * 16 + round_rows * bitsWords(padded) * 4 + round_rows * 4 + @sizeOf(Tail) + slots * (vocab_ * 4 + @sizeOf(cuda.sample.Rule));
    }

    fn bitsWords(padded: usize) usize {
        return (padded + 31) / 32;
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, m: *mm.Model, k: *const mm.Kernels, x: *const Draws, s: cuda.Stream, image_token: u32) !Mini {
        const v = m.c.unpadded_vocab;
        const free = try gpa.alloc(bool, m.slots);
        errdefer gpa.free(free);
        @memset(free, true);
        var logits16 = try cuda.DeviceBuffer.alloc(d, round_rows * v * 2);
        errdefer logits16.free();
        var tok = try cuda.DeviceBuffer.alloc(d, (ring + round_rows) * 4);
        errdefer tok.free();
        var meta = try cuda.DeviceBuffer.alloc(d, round_rows * 16);
        errdefer meta.free();
        var tail = try cuda.DeviceBuffer.alloc(d, @sizeOf(Tail));
        errdefer tail.free();
        const bw = bitsWords(m.c.vocab);
        if (bw * 32 < v) return error.InvalidGrammarMasks;
        var bits = try cuda.DeviceBuffer.alloc(d, round_rows * bw * 4);
        errdefer bits.free();
        var guard = try cuda.DeviceBuffer.alloc(d, round_rows * 4);
        errdefer guard.free();
        const bufs = try gpa.alloc(cuda.DeviceBuffer, 2 * m.slots);
        errdefer gpa.free(bufs);
        var made: usize = 0;
        errdefer for (bufs[0..made]) |*b| b.free();
        for (bufs, 0..) |*b, i| {
            b.* = try cuda.DeviceBuffer.alloc(d, if (i % 2 == 0) v * 4 else @sizeOf(cuda.sample.Rule));
            made += 1;
        }
        return .{ .gpa = gpa, .d = d, .m = m, .k = k, .x = x, .s = s, .image_token = image_token, .free = free, .logits16 = logits16, .tok = tok, .meta = meta, .tail = tail, .bits = bits, .bits_words = bw, .guard = guard, .slot_bufs = bufs };
    }

    pub fn deinit(x: *Mini) void {
        if (x.held) |*h| h.free();
        if (x.law) |*b| b.free();
        var it = x.lanes.valueIterator();
        while (it.next()) |l| l.rows.deinit(x.gpa);
        x.lanes.deinit(x.gpa);
        for (x.slot_bufs) |*b| b.free();
        x.gpa.free(x.slot_bufs);
        x.gpa.free(x.free);
        x.logits16.free();
        x.tok.free();
        x.meta.free();
        x.tail.free();
        x.bits.free();
        x.guard.free();
    }

    pub fn backend(x: *Mini) be.Backend {
        return .{ .ptr = x, .vtable = &vtable };
    }

    const vtable: be.Backend.VTable = .{ .prefill = prefill, .prefill_step = prefillStep, .first = first, .first_masked = firstMasked, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .release = release, .reports_fill = true, .prepare_features = prepareFeatures, .features = features, .prefill_features = prefillFeatures };

    /// The round loop's facts: no draft head of its own; windows of up to verify_rows rows (a drafter's, or copies
    /// with TF_INKLING2_COPY_DRAFTS=1), streams sharing a forward.
    pub fn facts(x: *const Mini) lanes.Model {
        const copies = copyDrafts();
        const sc: []const lanes.config.Cost = if (!sharedCostsOn()) &.{} else if (pricingV2On()) &shared_costs_v2 else if (repriceOn()) &shared_costs else &shared_costs_old;
        const wc: []const lanes.config.Cost = if (loneCostsOn()) &lone_costs else &.{};
        return .{ .copy_drafts = copies, .exact_width = verify_rows, .gpu_tokens = false, .mtp = false, .speculate = false, .hidden_rows = true, .plain_share = true, .batch_rows = round_rows, .max_streams = @intCast(@min(x.m.slots, round_rows)), .shared_costs = sc, .window_costs = wc, .window_costs_lone = true };
    }

    /// A shared verify round's ms by total rows on one GB10 (TF_INKLING2_VERIFY_TRACE=1, 2026-11-26, FP8 attention,
    /// wide graphs, DFlash2, extended through 64 rows). TF_INKLING2_REPRICE=0 restores the 2026-11-23 table.
    const shared_costs = [_]lanes.config.Cost{
        .{ .width = 1, .ms = 30.1 },  .{ .width = 2, .ms = 38.3 },  .{ .width = 3, .ms = 45.8 },  .{ .width = 4, .ms = 50.6 },
        .{ .width = 8, .ms = 60.5 },  .{ .width = 12, .ms = 72.0 }, .{ .width = 16, .ms = 76.0 }, .{ .width = 20, .ms = 81.0 },
        .{ .width = 24, .ms = 88.7 }, .{ .width = 32, .ms = 95.0 }, .{ .width = 40, .ms = 99.0 }, .{ .width = 48, .ms = 103.4 },
        .{ .width = 56, .ms = 108.8 }, .{ .width = 64, .ms = 112.0 },
    };

    /// A shared verify round's ms by total rows on one GB10 (TF_INKLING2_VERIFY_TRACE=1, 2026-11-29, after the E2
    /// prompt kernels and native e4m3x2 tiles): the fewest-stream median at each row count, so the per-stream-count
    /// residual the rule adds stays non-negative. 56 and 64 rows extend the 40-50 row slope.
    const shared_costs_v2 = [_]lanes.config.Cost{
        .{ .width = 1, .ms = 24.0 },  .{ .width = 2, .ms = 32.0 },  .{ .width = 3, .ms = 34.2 },  .{ .width = 4, .ms = 38.3 },
        .{ .width = 5, .ms = 42.3 },  .{ .width = 6, .ms = 45.3 },  .{ .width = 7, .ms = 48.1 },  .{ .width = 8, .ms = 50.8 },
        .{ .width = 9, .ms = 52.4 },  .{ .width = 10, .ms = 55.6 }, .{ .width = 12, .ms = 59.5 }, .{ .width = 16, .ms = 70.7 },
        .{ .width = 20, .ms = 79.4 }, .{ .width = 24, .ms = 87.0 }, .{ .width = 28, .ms = 94.5 }, .{ .width = 32, .ms = 100.5 },
        .{ .width = 36, .ms = 106.0 }, .{ .width = 40, .ms = 107.0 }, .{ .width = 44, .ms = 110.5 }, .{ .width = 48, .ms = 114.0 },
        .{ .width = 56, .ms = 121.0 }, .{ .width = 64, .ms = 128.0 },
    };

    /// TF_INKLING2_DFLASH2_PRICING_V2=0: shared rounds and holds priced by the 2026-11-26 tables (or older, by
    /// TF_INKLING2_REPRICE).
    pub fn pricingV2On() bool {
        const v = std.c.getenv("TF_INKLING2_DFLASH2_PRICING_V2") orelse return true;
        return v[0] != '0';
    }

    const shared_costs_old = [_]lanes.config.Cost{
        .{ .width = 1, .ms = 30.1 },  .{ .width = 2, .ms = 38.3 },  .{ .width = 3, .ms = 45.8 },  .{ .width = 4, .ms = 50.6 },
        .{ .width = 8, .ms = 60.5 },  .{ .width = 12, .ms = 72.0 }, .{ .width = 16, .ms = 76.0 }, .{ .width = 20, .ms = 81.0 },
        .{ .width = 24, .ms = 88.7 }, .{ .width = 32, .ms = 102.8 },
    };

    /// TF_INKLING2_REPRICE=0: restore the 2026-11-23 shared_costs and hold_costs tables.
    fn repriceOn() bool {
        const v = std.c.getenv("TF_INKLING2_REPRICE") orelse return true;
        return v[0] != '0';
    }

    /// A lone stream's verify round ms by rows on one GB10 (2026-11-26, wide graphs, FP8 attention).
    const lone_costs = [_]lanes.config.Cost{
        .{ .width = 1, .ms = 23.3 }, .{ .width = 2, .ms = 29.9 }, .{ .width = 3, .ms = 35.6 }, .{ .width = 4, .ms = 38.4 },
        .{ .width = 5, .ms = 42.6 }, .{ .width = 6, .ms = 46.1 }, .{ .width = 7, .ms = 48.5 }, .{ .width = 8, .ms = 51.2 },
    };

    const lone_costs_old = [_]lanes.config.Cost{
        .{ .width = 1, .ms = 30.1 }, .{ .width = 2, .ms = 36.1 }, .{ .width = 3, .ms = 39.9 }, .{ .width = 4, .ms = 44.9 },
        .{ .width = 5, .ms = 47.8 }, .{ .width = 6, .ms = 50.6 }, .{ .width = 8, .ms = 58.7 }, .{ .width = 9, .ms = 61.0 },
    };

    /// TF_INKLING2_LONE_COSTS=1: lone streams priced by lone_costs (default off: their prior rule drafts every round).
    fn loneCostsOn() bool {
        const v = std.c.getenv("TF_INKLING2_LONE_COSTS") orelse return false;
        return v[0] == '1';
    }

    /// TF_INKLING2_SHARED_COSTS=0: shared rounds priced without forward costs, as before.
    fn sharedCostsOn() bool {
        const v = std.c.getenv("TF_INKLING2_SHARED_COSTS") orelse return true;
        return v[0] != '0';
    }

    /// TF_INKLING2_VERIFY_TRACE=1: each verify round's rows, streams and wall ms (forward through the draws).
    fn verifyTrace() bool {
        const S = struct {
            var v: ?bool = null;
        };
        if (S.v == null) S.v = if (std.c.getenv("TF_INKLING2_VERIFY_TRACE")) |e| e[0] == '1' else false;
        return S.v.?;
    }

    fn clockNs() u64 {
        var t: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &t);
        return @as(u64, @intCast(t.sec)) * 1_000_000_000 + @as(u64, @intCast(t.nsec));
    }

    fn copyDrafts() bool {
        const v = std.mem.span(std.c.getenv("TF_INKLING2_COPY_DRAFTS") orelse return false);
        return std.mem.eql(u8, v, "1");
    }

    fn self(ptr: *anyopaque) *Mini {
        return @ptrCast(@alignCast(ptr));
    }

    fn upload(x: *Mini, dst: u64, bytes: []const u8) !void {
        try cuda.copy_source.enqueue(x.d, dst, bytes, x.s);
    }

    /// A grammar's bits a row for `rows` rows: their stride, refused unless it covers the logits and fits the buffer.
    fn maskWords(x: *const Mini, masks: []const u32, rows: usize) !usize {
        if (rows == 0 or masks.len != rows * x.bits_words) return error.InvalidGrammarMasks;
        return x.bits_words;
    }

    /// Rows [row0, row0 + rows) of fp32 `logits` drawn into tok[at..], row r at `position0 + r` (argmax when greedy).
    /// `masks` (empty: none) holds each row's allowed tokens; they go to the bits from row `bits_row`. A greedy row takes the
    /// first maximum among its allowed tokens (0xFFFFFFFF when none has a usable score; read and verify refuse it), a
    /// sampled row draws with the rest at -inf. The logits are never written, so a prompt's last row stays as it was.
    fn drawRows(x: *Mini, l: *const Lane, logits: u64, row0: usize, rows: usize, position0: u64, at: usize, meta_at: usize, masks: []const u32, bits_row: usize) !void {
        const v = x.vocab();
        const src = logits + row0 * v * 4;
        var bits: u64 = 0;
        var words: usize = 0;
        if (masks.len != 0) {
            words = try x.maskWords(masks, rows);
            if (bits_row + rows > round_rows) return error.InvalidGrammarMasks;
            bits = x.bits.ptr + bits_row * x.bits_words * 4;
            try x.upload(bits, std.mem.sliceAsBytes(masks));
        }
        if (!l.sampled) {
            if (masks.len != 0) return ops.maskedArgmax(&x.k.ops, x.s, src, v, bits, words, rows, x.tok.ptr + at * 4);
            return x.x.argmax(x.s, src, rows, v, x.tok.ptr + at * 4);
        }
        try x.x.toBf16(x.s, src, x.logits16.ptr, rows * v);
        if (masks.len != 0) {
            // a row with no usable allowed score draws from one finite logit, then its token becomes the sentinel
            try x.x.grammarMask(x.s, x.logits16.ptr, rows, v, bits, words);
            try ops.grammarScrub(&x.k.ops, x.s, x.logits16.ptr, v, rows);
            try ops.maskedArgmax16(&x.k.ops, x.s, x.logits16.ptr, v, bits, words, rows, x.guard.ptr);
            try ops.grammarGuard(&x.k.ops, x.s, x.logits16.ptr, v, x.guard.ptr, 0, rows, false, bits, words);
        }
        const meta = [4]i32{ @intCast(position0 - 1), 0, 0, 0 };
        const mp = x.meta.ptr + meta_at * 16;
        try x.upload(mp, std.mem.asBytes(&meta));
        try x.x.draws.draw(x.s, x.logits16.ptr, v, l.rule, mp, 0, x.tok.ptr + at * 4, rows, null, null);
        if (masks.len != 0) try ops.grammarGuard(&x.k.ops, x.s, x.logits16.ptr, v, x.guard.ptr, x.tok.ptr + at * 4, rows, true, bits, words);
    }

    /// A verify round's draws without grammar masks (TF_INKLING2_SAMPLED_TAIL_V2), the same tokens and laws as drawRows
    /// and lawRows a window: greedy windows' argmax each; sampled rows' bf16 logits at their own rows of logits16 (from
    /// the head when it wrote them), every row's rule and position in one upload, one tf_draw_rows a run of sampled
    /// windows, and one tf_law_rows_at over the block-verified windows' rows.
    fn drawRound(x: *Mini, windows: []const be.Window, total: usize, blocks: *[round_rows]?dflash.Drafter.Laws) !void {
        const v = x.vocab();
        const wrote = x.m.wroteHead16(total);
        var t: Tail = std.mem.zeroes(Tail);
        var runs: [round_rows][2]usize = undefined; // [first row, rows] of consecutive sampled windows
        var n_runs: usize = 0;
        var n_law: usize = 0;
        var n_full: usize = 0;
        for (windows, 0..) |w, i| {
            const l = x.lanes.getPtr(w.stream).?;
            const n = l.rows.items.len;
            const at = l.row0;
            if (!l.sampled) {
                try x.x.argmax(x.s, x.m.s.logits + at * v * 4, n, v, x.tok.ptr + (ring + at) * 4);
                continue;
            }
            for (0..n) |r| {
                t.rules[at + r] = l.rule_host;
                t.meta[at + r] = @intCast(w.positions[0] - 1 + r);
            }
            if (n_runs > 0 and runs[n_runs - 1][0] + runs[n_runs - 1][1] == at) {
                runs[n_runs - 1][1] += n;
            } else {
                runs[n_runs] = .{ at, n };
                n_runs += 1;
            }
            if (x.bvLaws(w, l, true)) |laws| {
                blocks[i] = laws;
                if (bv.eligible(l.rule_host)) {
                    for (0..n) |r| t.law_rows[n_law + r] = @intCast(at + r);
                    n_law += n;
                } else {
                    const nonce = bvNonce(w, l);
                    for (0..n) |r| {
                        const k = n_full + r;
                        t.full_rows[k] = @intCast(at + r);
                        t.full_seed[k] = bv.fallbackSeed(l.rule_host.seed, nonce, r);
                        if (r + 1 < n) {
                            @memcpy(&t.full_cand[k], laws.rows[r * 2 * bv.top ..][0..bv.top]);
                        } else {
                            t.full_cand[k] = @splat(bv.none); // the bonus row: its law is the outside draw alone
                        }
                    }
                    n_full += n;
                }
            }
        }
        if (n_runs == 0) return;
        if (total > round_rows) return error.RoundTooWide;
        try x.upload(x.tail.ptr, std.mem.asBytes(&t)[0..if (n_full != 0) @sizeOf(Tail) else @offsetOf(Tail, "full_rows")]);
        const rules = x.tail.ptr + @offsetOf(Tail, "rules");
        const meta = x.tail.ptr + @offsetOf(Tail, "meta");
        const rs = @sizeOf(cuda.sample.Rule);
        for (runs[0..n_runs]) |run| {
            const at = run[0];
            const n = run[1];
            if (!wrote) try x.x.toBf16(x.s, x.m.s.logits + at * v * 4, x.logits16.ptr + at * v * 2, n * v);
            try x.x.draws.drawRows(x.s, x.logits16.ptr + at * v * 2, v, rules + at * rs, meta + at * 4, x.tok.ptr + (ring + at) * 4, n, null);
        }
        if (n_law != 0) try x.x.draws.lawRowsAt(x.s, x.logits16.ptr, v, rules, x.tail.ptr + @offsetOf(Tail, "law_rows"), x.law.?.ptr, n_law);
        if (n_full != 0) try x.x.draws.lawFullAt(x.s, x.logits16.ptr, v, rules, x.tail.ptr + @offsetOf(Tail, "full_rows"), x.tail.ptr + @offsetOf(Tail, "full_cand"), x.tail.ptr + @offsetOf(Tail, "full_seed"), x.law.?.ptr, n_full);
    }

    /// A block-verified round's nonce (the walk's coins and picks, and the GPU's outside draws).
    fn bvNonce(w: be.Window, l: *const Lane) u64 {
        return (w.positions[0] << 16) ^ l.bv_rounds;
    }

    /// A sampled DFlash2 window block verification takes (mini_bv.zig): a chain of the drafter's own drafts, held for
    /// BV under its own noise, at a rule whose kept tokens tf_law_rows exports, or (`full_ok`: the one-launch tail,
    /// TF_INKLING2_DFLASH2_BV_FULL) one tf_law_full_rows_at races over whole; null keeps the keyed race's tokens.
    fn bvLaws(x: *Mini, w: be.Window, l: *const Lane, full_ok: bool) ?dflash.Drafter.Laws {
        if (!(bv.on() or bv.stats()) or x.law == null or x.x.draws.law_rows_fn == null) return null;
        const d = x.dflash orelse return null;
        // copies (TF_INKLING2_COPY_DRAFTS=1) are proposals of their own (q a point mass): a copy that matched the
        // drafter's tokens would take the selector's law, and whether BV ran would hang on the drafts. Keyed race only.
        if (copyDrafts()) return null;
        if (!l.sampled) return null;
        const full = !bv.eligible(l.rule_host);
        if (full and !(full_ok and bv.on() and bv.fullOn() and bv.fullEligible(l.rule_host) and x.x.draws.law_full_at_fn != null)) return null;
        if (w.masks.len != 0 or w.parents != null or w.held != 0 or w.tokens.len == 0 or w.tokens.len > bv.max_drafts) return null;
        const laws = d.laws(w.stream, w.positions[0]) orelse return null;
        if (w.tokens.len > laws.drafts.len or !std.mem.eql(u32, w.tokens, laws.drafts[0..w.tokens.len])) return null;
        if (full and laws.keyed) return null;
        return laws;
    }

    /// The window's row tokens by block verification: `picks` holds the keyed race's on entry (kept if a row's law
    /// did not export), the walk's tokens on return.
    fn blockVerify(x: *Mini, w: be.Window, l: *Lane, laws: dflash.Drafter.Laws, at: usize, picks: []u32) !void {
        const n = picks.len;
        const g = n - 1;
        var words: [verify_rows * bv.law_words]u32 = undefined;
        try x.law.?.download(at * bv.law_words * 4, std.mem.sliceAsBytes(words[0 .. n * bv.law_words]));
        var pp: [verify_rows][bv.law_k]f64 = undefined;
        var qp: [verify_rows][bv.top]f64 = undefined;
        var fid: [verify_rows][bv.top + 1]u32 = undefined;
        var p: [verify_rows]bv.Law = undefined;
        var q: [verify_rows]bv.Law = undefined;
        for (0..n) |i| {
            const row = words[i * bv.law_words ..][0..bv.law_words];
            if (row[0] & bv.full_flag != 0) {
                // full-vocabulary: the candidates at their exact probabilities and the GPU's outside draw
                p[i] = bv.fullLaw(row, &fid[i], pp[i][0 .. bv.top + 1]) orelse return;
                continue;
            }
            const kept = row[0];
            if (kept == 0 or kept > bv.law_k) return;
            bv.softmax(@ptrCast(row[2 + bv.law_k ..][0..kept]), pp[i][0..kept]);
            p[i] = .{ .ids = row[2..][0..kept], .probs = pp[i][0..kept] };
        }
        for (0..g) |i| {
            const row = laws.rows[i * 2 * bv.top ..][0 .. 2 * bv.top];
            bv.normalize(@ptrCast(row[bv.top..]), &qp[i]);
            q[i] = .{ .ids = row[0..bv.top], .probs = &qp[i] };
        }
        // the ids rows live in `words`; Law slices above point into it, so the walk runs before it goes out of scope
        var scratch: [bv.law_k]f64 = undefined;
        var emitted: [verify_rows]u32 = undefined;
        const st = &x.bv_stat;
        if (bv.stats()) {
            const e = bv.expected(p[0..n], q[0..g], w.tokens);
            st.e_block += e.block;
            st.e_chain += e.chain;
            for (0..g) |i| {
                const mt = bv.rowMatch(p[i], q[i]);
                st.m_keyed += mt.keyed;
                st.m_best += mt.best;
            }
            st.rows += g;
            st.windows += 1;
            st.drafts += g;
        }
        if (laws.keyed) {
            // statistics only: the keyed race's tokens stay; a BV walk on the same rows under a stats-only nonce
            st.kept += bv.committed(w.tokens, picks, &emitted) - 1;
            var sim: [verify_rows]u32 = undefined;
            @memcpy(sim[0..n], picks);
            var r: bv.Keyed = .{ .seed = l.rule_host.seed ^ 0x5157_4154_5354_4154, .nonce = (w.positions[0] << 16) ^ l.bv_rounds };
            l.bv_rounds += 1;
            _ = bv.verify(bv.Keyed, &r, p[0..n], q[0..g], w.tokens, sim[0..n], &scratch);
            st.sim_kept += bv.committed(w.tokens, sim[0..n], &emitted) - 1;
        } else {
            var r: bv.Keyed = .{ .seed = l.rule_host.seed, .nonce = bvNonce(w, l) };
            l.bv_rounds += 1;
            _ = bv.verify(bv.Keyed, &r, p[0..n], q[0..g], w.tokens, picks, &scratch);
            if (bv.stats()) {
                const k = bv.committed(w.tokens, picks, &emitted) - 1;
                st.kept += k;
                st.sim_kept += k;
            }
        }
        if (bv.stats() and st.windows % 500 == 0) {
            const nw: f64 = @floatFromInt(st.windows);
            const nr: f64 = @floatFromInt(@max(st.rows, 1));
            std.log.info("dflash2 bv stats ({s}): windows={d} drafts/w={d:.3} kept/w={d:.3} bv_sim_kept/w={d:.3} E_bv/w={d:.3} E_chain/w={d:.3} row_match keyed={d:.4} best={d:.4}", .{ if (laws.keyed) "keyed" else "bv", st.windows, @as(f64, @floatFromInt(st.drafts)) / nw, @as(f64, @floatFromInt(st.kept)) / nw, @as(f64, @floatFromInt(st.sim_kept)) / nw, st.e_block / nw, st.e_chain / nw, st.m_keyed / nr, st.m_best / nr });
        }
    }

    /// Attach the DFlash2 drafter whose sampled drafts block verification reads (and its laws' buffer).
    pub fn attachDFlash(x: *Mini, d: *dflash.Drafter) !void {
        if (x.law == null) x.law = try cuda.DeviceBuffer.alloc(x.d, round_rows * bv.law_words * 4);
        x.dflash = d;
    }

    fn freeSlot(x: *const Mini) ?usize {
        return std.mem.indexOfScalar(bool, x.free, true);
    }

    /// Whether a request could start now: a free slot; one that never fits passes (its open refuses it).
    pub fn admits(x: *const Mini, prompt: usize, max_new: usize) bool {
        if (!fits(x.m.context, prompt, max_new)) return true;
        return x.freeSlot() != null;
    }

    /// A prompt pass begins: a slot and the stream's rule; images encode through the vision tower when --vision is on.
    fn opening(x: *Mini, s: *Stream) !*Lane {
        const p = s.prompt();
        if (p.len == 0) return error.EmptyPrompt;
        if (s.images.len > 0 and x.vision == null) return error.Inkling2MiniImages;
        if (s.images.len == 0 and std.mem.indexOfScalar(u32, p, x.image_token) != null) return error.Inkling2MiniImages;
        if (!fits(x.m.context, p.len, @as(usize, s.max_new))) return error.PastContext;
        const got = try x.lanes.getOrPut(x.gpa, s);
        if (!got.found_existing) {
            const slot = x.freeSlot() orelse {
                x.lanes.removeByPtr(got.key_ptr);
                return error.NoFreeSlot;
            };
            got.value_ptr.* = .{ .slot = slot, .last = x.slot_bufs[2 * slot].ptr, .rule = x.slot_bufs[2 * slot + 1].ptr };
            x.free[slot] = false;
        }
        const l = got.value_ptr;
        l.sampled = false;
        if (cuda.sample.ruleFor(s.sampling)) |r| {
            try x.upload(l.rule, std.mem.asBytes(&r));
            l.sampled = true;
            l.rule_host = r;
        }
        s.cached = 0;
        l.fill = x.resumeAt(s, l, p.len);
        if (x.vision) |v| {
            if (s.images.len > 0) {
                try v.begin(&x.k.ops, x.s, l.slot, s.images, l.fill.?);
            } else {
                v.clear(l.slot);
            }
        }
        s.fill_at.store(@intCast(l.fill.?), .monotonic);
        return l;
    }

    /// The kept state's position, restored into the slot (0: none, not this prompt's, or another plan's).
    fn resumeAt(x: *Mini, s: *Stream, l: *const Lane, len: usize) usize {
        const saved = s.reuse.saved orelse return 0;
        const k: *const snap.Saved = @ptrCast(@alignCast(saved));
        if (k.at != s.reuse.at or k.at == 0 or k.at >= len) {
            s.reuse_failed = true;
            return 0;
        }
        snap.restore(x.m, x.s, l.slot, k) catch {
            s.reuse_failed = true;
            return 0;
        };
        s.cached = k.at;
        return k.at;
    }

    /// The prompt pass stands at `at` (a chunk start or a mark): copy the stream's state there.
    pub fn saveState(x: *Mini, owner: ?*anyopaque, at: u32) !*snap.Saved {
        const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        if ((l.fill orelse l.len) != at) return error.NotAtMark; // a state is copied only where the pass stands
        return snap.save(x.gpa, x.m, x.s, l.slot, at);
    }

    pub fn restoreState(x: *Mini, owner: ?*anyopaque, k: *const snap.Saved) !void {
        const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        try snap.restore(x.m, x.s, l.slot, k);
        l.len = k.at;
    }

    pub fn dropState(x: *Mini, k: *snap.Saved) void {
        snap.drop(x.gpa, x.s, k);
    }

    /// TF_INKLING2_PROMPT_TRIM=0: disable skipping unread last-visit prompt rows and expired drafter context.
    fn promptTrimOn() bool {
        const v = std.c.getenv("TF_INKLING2_PROMPT_TRIM") orelse return true;
        return v[0] != '0';
    }

    /// One chunk from `l.fill`; true once the prompt's last row is in.
    fn chunk(x: *Mini, s: *Stream, l: *Lane) !bool {
        const p = s.prompt();
        const at = l.fill.?;
        if (s.isCancelled()) return error.Cancelled;
        var end = @min(p.len, (at / prompt_rows + 1) * prompt_rows);
        for (s.reuse.marks) |mk| if (mk > at and mk < end) {
            end = mk;
        };
        const done = end == p.len;
        x.m.vision_slot = if (s.images.len > 0) l.slot else null;
        x.m.vision_p0 = at;
        defer x.m.vision_slot = null;
        if (promptTrimOn() and (!x.m.taps_on or x.m.drafter_window != null)) {
            var keep_from: usize = end -| 8;
            if (x.m.taps_on) if (x.m.drafter_window) |w| {
                keep_from = @min(keep_from, p.len -| (w + 8));
            };
            keep_from = @max(keep_from, at);
            x.m.last_visit_tail0 = keep_from - at;
            x.m.skip_final_taps = !done and x.m.taps_on and x.m.drafter_window != null and end <= p.len -| x.m.drafter_window.?;
        }
        defer {
            x.m.last_visit_tail0 = 0;
            x.m.skip_final_taps = false;
        }
        try x.m.forward(x.k, x.s, &.{.{ .slot = l.slot, .p0 = at, .tokens = p[at..end] }}, true, end - at - 1, @intFromBool(done));
        if (done) try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(l.last, x.m.s.logits, x.vocab() * 4, x.s.handle), "cuMemcpyDtoDAsync");
        if (x.m.taps_on) {
            l.chunk_at = at;
            l.chunk_rows = end - at;
            l.chunk_gen = x.m.gen;
            if (done) try x.holdRows(l, end - at - 1, end - 1, 1); // the prompt's last row, for the first draft
        }
        s.fill_at.store(@intCast(end), .monotonic);
        l.fill = if (done) null else end;
        if (done) l.len = p.len;
        if (s.reuse.hook) |hk| if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null) hk.at(hk.ptr, s, @intCast(end));
        return done;
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        const l = try x.opening(s);
        errdefer x.dropLane(s);
        while (!try x.chunk(s, l)) {}
    }

    fn prefillStep(ptr: *anyopaque, s: *Stream, _: u32) anyerror!bool {
        const x = self(ptr);
        const going = if (x.lanes.getPtr(s)) |l| l.fill != null else false;
        const l = if (going) x.lanes.getPtr(s).? else try x.opening(s);
        errdefer x.dropLane(s);
        return x.chunk(s, l);
    }

    fn handle(x: *Mini) usize {
        const h = x.next;
        x.next += 1;
        return @intCast(h % ring);
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        if (position != l.len or l.fill != null) return error.PositionMismatch;
        const h = x.next;
        try x.drawRows(l, l.last, 0, 1, position, x.handle(), 0, &.{}, 0);
        return h;
    }

    /// The first token among the grammar's allowed ones (`mask`: one row of bits).
    fn firstMasked(ptr: *anyopaque, s: *Stream, position: u64, mask: []const u32) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        if (position != l.len or l.fill != null) return error.PositionMismatch;
        _ = try x.maskWords(mask, 1);
        const h = x.next;
        try x.drawRows(l, l.last, 0, 1, position, x.handle(), 0, mask, 0);
        return h;
    }

    fn value(x: *Mini, feed: be.Feed) !u32 {
        return switch (feed) {
            .value => |v| v,
            .handle => |h| read(x, h),
        };
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        const t = try x.value(feed);
        if (position != l.len + 1) return error.PositionMismatch;
        x.m.lazy_ok = lazyRow(x, l, position, 0);
        defer x.m.lazy_ok = false;
        try x.m.forward(x.k, x.s, &.{.{ .slot = l.slot, .p0 = l.len, .tokens = &.{t} }}, false, 0, 1);
        if (x.m.taps_on) try x.holdRows(l, 0, l.len, 1);
        l.cut_gen = null;
        l.len += 1;
        const h = x.next;
        try x.drawRows(l, x.m.s.logits, 0, 1, position, x.handle(), 0, &.{}, 0);
        return h;
    }

    /// Head row `at`'s draw for the lazy head (the draw's position): false when its rule needs every logit.
    fn lazyRow(x: *Mini, l: *const Lane, position: u64, at: usize) bool {
        if (at >= ops.Lazy.max_rows) return false;
        if (!l.sampled) {
            x.m.lazy_rows[at] = .{ .mode = 0 };
            return true;
        }
        const r = l.rule_host;
        const whole = r.top_k == 0 or r.top_k >= x.vocab();
        const cut = r.top_p > 0 and r.top_p < 1;
        if (!whole or cut or !(r.inv_t > 0) or !std.math.isFinite(r.inv_t) or r.min_log > -24.0) return false;
        x.m.lazy_rows[at] = .{ .seed = r.seed, .inv_t = r.inv_t, .min_log = r.min_log, .pos = @intCast(position), .mode = 1 };
        return true;
    }

    fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
        const x = self(ptr);
        if (h >= x.next or x.next - h > ring) return error.NoSuchToken;
        var out: [1]u32 = undefined;
        try x.s.synchronize();
        try x.tok.download(@intCast((h % ring) * 4), std.mem.sliceAsBytes(&out));
        if (out[0] >= x.vocab()) return error.NoAllowedToken; // a grammar row with no usable score
        return out[0];
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        const t0: u64 = if (verifyTrace()) clockNs() else 0;
        const chains = try x.gpa.alloc(mm.Chain, windows.len);
        defer x.gpa.free(chains);
        var total: usize = 0;
        var wide = false;
        var masked = false;
        for (windows, chains) |w, *c| {
            if (w.held != 0) return error.NoHeldDrafts; // drafts reach this target as host tokens (Drafted)
            if (w.parents != null) return error.ChainsOnly;
            if (w.masks.len != 0) _ = try x.maskWords(w.masks, w.rows());
            masked = masked or w.masks.len != 0;
            const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
            if (w.rows() > verify_rows) return error.WindowTooWide;
            l.base = l.len;
            l.rows.clearRetainingCapacity();
            try l.rows.append(x.gpa, w.pending);
            try l.rows.appendSlice(x.gpa, w.tokens);
            for (w.positions, 0..) |pos, r| if (pos != l.base + r + 1) return error.PositionMismatch;
            c.* = .{ .slot = l.slot, .p0 = l.base, .tokens = l.rows.items };
            l.row0 = total;
            total += l.rows.items.len;
            wide = wide or l.rows.items.len > 1;
        }
        if (total > round_rows) return error.RoundTooWide;
        // a window that may be cut: its slot's conv states before it, and every row's conv inputs (no graph)
        if (wide) for (chains) |c| if (c.tokens.len > 1) try x.m.backupSlot(x.k, x.s, c.slot);
        x.m.hist_on = wide;
        defer x.m.hist_on = false;
        const v2 = tailV2On() and !masked and x.x.draws.draw_rows_fn != null and x.x.draws.law_rows_at_fn != null;
        // a grammar's rows need every logit: its mask may refuse every candidate the lazy head keeps; so does a
        // full-vocabulary block-verified window (its rows' whole log-normalizer)
        x.m.lazy_ok = !masked and total <= ops.Lazy.max_rows and for (windows) |w| {
            const l = x.lanes.getPtr(w.stream).?;
            if (v2 and l.sampled and !bv.eligible(l.rule_host) and x.bvLaws(w, l, true) != null) break false;
            var ok = true;
            for (0..l.rows.items.len) |r| ok = ok and lazyRow(x, l, w.positions[0] + r, l.row0 + r);
            if (!ok) break false;
        } else true;
        defer x.m.lazy_ok = false;
        // one launch each for the round's draws and laws; an all-sampled round's head writes the bf16 rows itself
        const all_sampled = for (windows) |w| {
            if (!x.lanes.getPtr(w.stream).?.sampled) break false;
        } else true;
        x.m.head16 = if (v2 and all_sampled) x.logits16.ptr else 0;
        defer x.m.head16 = 0;
        try x.m.forward(x.k, x.s, chains, false, 0, total);
        for (windows) |w| {
            const l = x.lanes.getPtr(w.stream).?;
            l.cut_gen = if (l.rows.items.len > 1) x.m.gen else null;
            if (x.m.taps_on) try x.holdRows(l, l.row0, l.base, l.rows.items.len);
        }
        var at: usize = 0;
        var blocks: [round_rows]?dflash.Drafter.Laws = @splat(null);
        if (v2) try x.drawRound(windows, total, &blocks);
        if (!v2) for (windows, 0..) |w, i| {
            const l = x.lanes.getPtr(w.stream).?;
            try x.drawRows(l, x.m.s.logits, at, l.rows.items.len, w.positions[0], ring + at, i, w.masks, at);
            if (x.bvLaws(w, l, false)) |laws| {
                // the rows' kept target laws, from the bf16 logits drawRows just wrote
                try x.x.draws.lawRows(x.s, x.logits16.ptr, x.vocab(), l.rule, x.law.?.ptr + at * bv.law_words * 4, l.rows.items.len);
                blocks[i] = laws;
            }
            at += l.rows.items.len;
        };
        var got: [round_rows]u32 = undefined;
        try x.s.synchronize();
        if (verifyTrace()) std.log.info("verify rows={d} streams={d} wide={} ms={d:.3}", .{ total, windows.len, wide, @as(f64, @floatFromInt(clockNs() - t0)) / 1e6 });
        try x.tok.download(ring * 4, std.mem.sliceAsBytes(got[0..total]));
        if (masked) for (got[0..total]) |t| if (t >= x.vocab()) return error.NoAllowedToken; // a grammar row with no usable score
        at = 0;
        for (windows, out, 0..) |w, o, i| {
            const l = x.lanes.getPtr(w.stream).?;
            const n = l.rows.items.len;
            if (blocks[i]) |laws| try x.blockVerify(w, l, laws, at, got[at..][0..n]);
            @memcpy(o.sampled[0..n], got[at..][0..n]);
            @memcpy(o.drafts[0 .. n - 1], l.rows.items[1..]);
            l.len = l.base + n;
            at += n;
        }
    }

    /// Each window keeps a prefix of its rows: a cut one's length and conv states roll back to that prefix (the
    /// backup and the row inputs its verify recorded); the caches' rows past it are written over by later rows.
    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(ptr);
        for (windows, paths) |w, path| {
            const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
            const n = l.rows.items.len;
            if (path.len == 0 or path.len > n) return error.Inkling2KeepPath;
            for (path, 0..) |r, i| if (r != i) return error.ChainsOnly;
            if (path.len == n) continue;
            if (l.cut_gen != x.m.gen) return error.Inkling2MiniNoRollback; // another forward ran since its verify
            try x.m.rewindSlot(x.k, x.s, l.slot, l.row0, path.len);
            l.len = l.base + path.len;
            if (l.held_at == l.base) l.held_rows = @min(l.held_rows, path.len);
        }
    }

    /// Rows [row, row + n) of the last forward's taps as the slot's own rows at positions [at, at + n).
    fn holdRows(x: *Mini, l: *Lane, row: usize, at: u64, n: usize) !void {
        if (n > verify_rows) return error.WindowTooWide;
        const rb = x.m.tapRowBytes();
        const h = x.held orelse return error.UnpreparedInkling2Taps;
        try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(h.ptr + l.slot * verify_rows * rb, x.m.taps + row * rb, n * rb, x.s.handle), "cuMemcpyDtoDAsync");
        l.held_at = at;
        l.held_rows = n;
    }

    /// DSpark's taps only: the three visit inputs and the final normed row.
    fn validTaps(taps: []const u32) !void {
        if (!std.mem.eql(u32, taps, &taps_wanted)) return error.UnsupportedInkling2Taps;
    }

    /// From now on every forward taps its rows (before any stream opens: captured graphs are dropped).
    fn prepareFeatures(ptr: *anyopaque, taps: []const u32) anyerror!void {
        const x = self(ptr);
        try validTaps(taps);
        if (x.lanes.count() != 0) return error.TapsAfterStreams;
        if (x.held == null) x.held = try cuda.DeviceBuffer.alloc(x.d, x.m.slots * verify_rows * x.m.tapRowBytes());
        x.m.dropGraphs();
        x.m.taps_on = true;
    }

    /// Cache rows [start, start + count) of the stream's taps: its own held rows, or its last prompt chunk's while
    /// no other forward has run since; anything else is refused by name.
    fn features(ptr: *anyopaque, s: *Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
        const x = self(ptr);
        try validTaps(taps);
        if (!x.m.taps_on) return error.UnpreparedInkling2Taps;
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        const rb = x.m.tapRowBytes();
        const f: be.Features = .{ .buffer = 0, .rows = count, .row_bytes = @intCast(rb), .space = .device, .dtype = .bf16 };
        if (count == 0) return f;
        if (start >= l.held_at and start + count <= l.held_at + l.held_rows) {
            var out = f;
            out.buffer = x.held.?.ptr + l.slot * verify_rows * rb;
            out.offset = (start - l.held_at) * rb;
            return out;
        }
        if (l.chunk_gen == x.m.gen and start >= l.chunk_at and start + count <= l.chunk_at + l.chunk_rows) {
            var out = f;
            out.buffer = x.m.taps;
            out.offset = (start - l.chunk_at) * rb;
            return out;
        }
        return error.Inkling2TapsNotHeld;
    }

    /// The prompt pass whole, `sink` taking each chunk's tapped rows as the chunk is made.
    fn prefillFeatures(ptr: *anyopaque, s: *Stream, taps: []const u32, sink: be.FeatureSink) anyerror!void {
        const x = self(ptr);
        try validTaps(taps);
        const l = try x.opening(s);
        errdefer x.dropLane(s);
        while (true) {
            const at = l.fill.?;
            const done = try x.chunk(s, l);
            const end: u64 = if (done) s.prompt().len else l.fill.?;
            try sink.take(sink.ptr, s, try features(ptr, s, taps, at, @intCast(end - at)), at);
            if (done) break;
        }
    }

    /// No draft head: absorbing is a no-op, and a request for drafts is refused by name.
    fn draft(_: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        for (requests) |r| if (r.depth != 0 or r.lanes != null) return error.NoDraftHead;
    }

    fn dropLane(x: *Mini, s: *const Stream) void {
        if (x.lanes.fetchRemove(s)) |entry| {
            var l = entry.value;
            if (x.vision) |v| v.clear(l.slot);
            x.free[l.slot] = true;
            l.rows.deinit(x.gpa);
        }
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        self(ptr).dropLane(s);
    }
};

test "a slot holds the window in whole 1,024s; a reply past it does not fit" {
    try std.testing.expectEqual(@as(usize, 33792), try capacity(32768));
    try std.testing.expectEqual(@as(usize, 1024), try capacity(1000));
    try std.testing.expectError(error.BadContext, capacity(0));
    try std.testing.expect(fits(32768, 30000, 2768));
    try std.testing.expect(!fits(32768, 30000, 2769));
    try std.testing.expect(!fits(32768, 32769, 0));
}
