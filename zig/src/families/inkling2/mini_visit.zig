//! One Mini forward's launches: the embedding, each visit (its input mix or gates, attention, convs, router, experts),
//! and the head. Visits, slots and passes come from the plan (core/visit_plan.zig); the loop math is loop.cu's.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const attn = @import("kernels.zig");
const ops = @import("ops.zig");
const bf16x = @import("mini_bf16x.zig");
const loop = @import("loop.zig");
const mm = @import("mini_model.zig");
const wts = @import("mini_weights.zig");
const tq = @import("tq.zig");

const Model = mm.Model;
const Kernels = mm.Kernels;
const Site = mm.Site;

/// A forward's rows as staged on the device: counts, the call's attention rows and its streams.
pub const Rows = struct {
    n: usize,
    streams: usize,
    prompt: bool,
    last_pos: u32,
    n_tiles: u32,
    prompt_slot: usize = 0,
    prompt_p0: usize = 0,

    /// Ids, positions, segments and tiles of `chains` uploaded on `s`.
    pub fn stage(m: *Model, s: cuda.Stream, chains: []const mm.Chain, rows: usize, prompt: bool) !Rows {
        const gpa = m.gpa;
        const ints = try gpa.alloc(i32, 3 * rows);
        defer gpa.free(ints);
        var segs: [2][mm.round_rows]attn.Seg = undefined;
        var cs: [mm.round_rows][4]i32 = undefined;
        const kvw: i64 = @as(i64, m.c.local.kv) * m.c.local.dim;
        var at: usize = 0;
        var last: u32 = 0;
        for (chains, 0..) |ch, i| {
            for (ch.tokens, 0..) |tok, j| {
                ints[at + j] = @intCast(tok);
                ints[rows + at + j] = @intCast(ch.p0 + j);
                ints[2 * rows + at + j] = @intCast(i);
            }
            const slot: i64 = @intCast(ch.slot);
            for ([_]attn.Layer{ m.sliding, m.full }, 0..) |l, side| {
                segs[side][i] = .{ .row0 = @intCast(at), .n = @intCast(ch.tokens.len), .p0 = @intCast(ch.p0), .off = slot * kvw * l.ring };
            }
            cs[i] = .{ @intCast(at), @intCast(ch.tokens.len), @intCast(ch.slot), 0 };
            last = @max(last, @as(u32, @intCast(ch.p0 + ch.tokens.len - 1)));
            at += ch.tokens.len;
        }
        const group = m.c.local.q / m.c.local.kv;
        var tiles: [attn.tileCount(mm.prompt_rows, 3) + mm.round_rows]attn.Tile = undefined;
        const n_tiles = try attn.tiles(segs[0][0..chains.len], group, &tiles);
        try m.upload(s, m.s.ids, std.mem.sliceAsBytes(ints[0..rows]));
        try m.upload(s, m.s.pos, std.mem.sliceAsBytes(ints[rows .. 2 * rows]));
        try m.upload(s, m.s.seg_of, std.mem.sliceAsBytes(ints[2 * rows ..]));
        for (0..2) |side| try m.upload(s, m.s.segs[side], std.mem.sliceAsBytes(segs[side][0..chains.len]));
        try m.upload(s, m.s.conv_segs, std.mem.sliceAsBytes(cs[0..chains.len]));
        try m.upload(s, m.s.tiles, std.mem.sliceAsBytes(tiles[0..n_tiles]));
        return .{ .n = rows, .streams = chains.len, .prompt = prompt, .last_pos = last, .n_tiles = @intCast(n_tiles), .prompt_slot = chains[0].slot, .prompt_p0 = chains[0].p0 };
    }

    /// One prompt stream's global cache element offset (its segment's Seg.off), for kernels that read the caches
    /// through another view (TF_INKLING2_FA2_KV8_EXPAND); null for several streams.
    fn globalOff(r: *const Rows, m: *const Model) ?u64 {
        if (!r.prompt or r.streams != 1) return null;
        return @as(u64, r.prompt_slot) * m.c.local.kv * m.c.local.dim * m.full.ring;
    }

    /// Stage a tail sub-range [p0, p0 + rows) of one prompt stream (used by P1 last-visit trim).
    fn stageTail(m: *Model, s: cuda.Stream, slot: usize, p0: usize, rows: usize) !Rows {
        const gpa = m.gpa;
        const ints = try gpa.alloc(i32, 2 * rows);
        defer gpa.free(ints);
        for (0..rows) |j| {
            ints[j] = @intCast(p0 + j);
            ints[rows + j] = 0;
        }
        const kvw: i64 = @as(i64, m.c.local.kv) * m.c.local.dim;
        const slot_i: i64 = @intCast(slot);
        var segs: [2][1]attn.Seg = undefined;
        for ([_]attn.Layer{ m.sliding, m.full }, 0..) |l, side| {
            segs[side][0] = .{ .row0 = 0, .n = @intCast(rows), .p0 = @intCast(p0), .off = slot_i * kvw * l.ring };
        }
        const cs = [1][4]i32{.{ 0, @intCast(rows), @intCast(slot), 0 }};
        const group = m.c.local.q / m.c.local.kv;
        var tiles: [attn.tileCount(mm.prompt_rows, 3) + 1]attn.Tile = undefined;
        const n_tiles = try attn.tiles(segs[0][0..1], group, &tiles);
        try m.upload(s, m.s.pos, std.mem.sliceAsBytes(ints[0..rows]));
        try m.upload(s, m.s.seg_of, std.mem.sliceAsBytes(ints[rows .. 2 * rows]));
        for (0..2) |side| try m.upload(s, m.s.segs[side], std.mem.sliceAsBytes(segs[side][0..1]));
        try m.upload(s, m.s.conv_segs, std.mem.sliceAsBytes(cs[0..1]));
        try m.upload(s, m.s.tiles, std.mem.sliceAsBytes(tiles[0..n_tiles]));
        return .{ .n = rows, .streams = 1, .prompt = true, .last_pos = @intCast(p0 + rows - 1), .n_tiles = @intCast(n_tiles), .prompt_slot = slot, .prompt_p0 = p0 };
    }
};

fn kvWidth(m: *const Model) usize {
    return @as(usize, m.c.local.kv) * m.c.local.dim;
}

/// The whole forward: embedding, every visit, then the head's rows [head0, head0 + heads).
pub fn run(m: *Model, k: *const Kernels, s: cuda.Stream, r: *const Rows, head0: usize, heads: usize) !void {
    const t = m.c;
    const h: usize = t.hidden;
    try ops.embed(&k.ops, s, m.s.ids, r.n, m.w.embed, m.w.embed_norm, m.s.h[0], h, t.eps);
    if (r.prompt) if (m.vision) |vis| if (m.vision_slot) |slot| {
        try vis.splice(&k.ops, s, slot, m.vision_p0, r.n, m.s.h[0]);
    };
    var cur: usize = 0;
    for (0..m.w.plan.visits.len) |v| {
        if (m.taps_on and !m.skip_final_taps) if (std.mem.indexOfScalar(u32, &mm.tap_visits, @intCast(v))) |tp| try m.tap(k, s, m.s.h[cur], r.n, tp);
        try visitOne(m, k, s, r, @intCast(v), m.s.h[cur], m.s.h[1 - cur]);
        cur = 1 - cur;
    }
    if (heads == 0 and (!m.taps_on or m.skip_final_taps)) return;
    const plane = r.n * h * 2;
    const nb = m.w.plan.final_sources - 1;
    const tail0: usize = if (r.prompt) m.last_visit_tail0 else 0;
    const tn = r.n - tail0;
    var mix: ops.MixArgs = .{ .partial = m.s.h[cur] + tail0 * h * 2, .query = m.w.output_query, .out = m.s.xf + tail0 * h * 2, .n_blocks = @intCast(nb), .partial_bf16 = 1, .nq = 1, .rows = @intCast(tn), .c = @intCast(h), .eps = t.eps };
    for (0..nb) |j| mix.blocks[j] = m.s.blocks + j * plane + tail0 * h * 2;
    mix.norm[0] = m.w.norm;
    try ops.mix(&k.ops, s, mix);
    if (m.taps_on) try m.tap(k, s, m.s.xf, r.n, mm.tap_visits.len);
    if (heads == 0) return;
    const v: usize = t.unpadded_vocab;
    if (m.lazyFor(heads)) return ops.lazyHead(&k.ops, k.lane, s, m.lazy.?, m.w.unembed, m.w.unembed_x, m.s.xf + head0 * h * 2, h, heads, m.s.logits, m.s.lane_part, t.logit_cap);
    // TF_INKLING2_HEAD_BF16X: the coded head, the softcap in its epilogue (the BF16 head's sums and caps, bit for bit)
    if (m.w.unembed_x) |ux| {
        const x0 = m.s.xf + head0 * h * 2;
        var r0: usize = 0;
        while (r0 < heads) : (r0 += 64) {
            const n = @min(64, heads - r0);
            if (m.head16 != 0) {
                try bf16x.head(&k.ops.headx, s, ux, x0 + r0 * h * 2, h, n, m.s.logits + r0 * v * 4, t.logit_cap, .f32_and_bf16, m.head16 + r0 * v * 2);
            } else try bf16x.head(&k.ops.headx, s, ux, x0 + r0 * h * 2, h, n, m.s.logits + r0 * v * 4, t.logit_cap, .capped, 0);
        }
        return;
    }
    try k.lane.matmulOut(s, m.s.xf + head0 * h * 2, h, heads, m.w.unembed, m.s.logits, .f32, m.s.lane_part);
    // every head row sampled (TF_INKLING2_SAMPLED_TAIL_V2): the capped rows as bf16 alone; s.logits stays uncapped
    if (m.head16 != 0) return ops.softcapBf16(&k.ops, s, m.s.logits, heads * v, t.logit_cap, m.head16);
    try ops.softcap(&k.ops, s, m.s.logits, heads * v, t.logit_cap);
}

/// The input projections' outputs: the scratch buffers, or a one-row forward's parts of the fused output.
const Out = struct { q: u64, k: u64, v: u64, rel: u64, gate: u64, sink: u64 };

fn proj(m: *const Model, k: *const Kernels, s: cuda.Stream, w: cuda.qmmf.Weight, x: u64, out: u64, n: usize) !void {
    try k.lane.matmulOut(s, x, w.k, n, w, out, .bf16, m.s.lane_part);
}

/// TF_INKLING2_DECODE_KV_CONV_PREP=0: disable fused decode K/V conv + prep kernel.
fn decodeKvConvPrepOn() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_INKLING2_DECODE_KV_CONV_PREP")) |e| e[0] != '0' else true;
    return S.v.?;
}

/// TF_INKLING2_ATTN_FP8_TC=1 (P3, lossy, default off): FP8 tensor-core attention projections for prompt rows.
fn attnFp8TcOn() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_INKLING2_ATTN_FP8_TC")) |e| e[0] == '1' else false;
    return S.v.?;
}

fn quant8Row(k: *const Kernels, s: cuda.Stream, x: u64, n: usize, kcols: usize, out: u64, scales: u64) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i32, @intCast(kcols)));
    a.add(@as(i32, @intCast(n)));
    a.add(@as(i32, @intCast(kcols)));
    a.add(out);
    a.add(scales);
    try cuda.launch.launch(k.ck_quant8_row, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 256 } }, s, &a);
}

fn projTc(k: *const Kernels, s: cuda.Stream, w: cuda.qmmf.Weight, x8: u64, xsc: u64, out: u64, n: usize) !void {
    const bm: usize = 128;
    const bn: usize = 128;
    const rows_t = (n + bm - 1) / bm;
    const cols_t = (w.n + bn - 1) / bn;
    const group = @max(1, @min(rows_t, (12 << 20) / (bm * w.k)));
    var a: cuda.Args = .{};
    a.add(x8);
    a.add(w.codes);
    a.add(w.scale);
    a.add(xsc);
    a.add(out);
    for ([_]usize{ n, w.n, w.k, group }) |v| a.add(@as(i32, @intCast(v)));
    try cuda.launch.launch(k.ck8_128_row, .{ .grid = .{ .x = @intCast(rows_t * cols_t) }, .block = .{ .x = 256 }, .shared = k.ck8_smem }, s, &a);
}

fn projTcSplit(k: *const Kernels, s: cuda.Stream, w: cuda.qmmf.Weight, x8: u64, xsc: u64, n: usize, sc: ops.SplitCols) !void {
    const bm: usize = 128;
    const bn: usize = 128;
    const rows_t = (n + bm - 1) / bm;
    const cols_t = (w.n + bn - 1) / bn;
    const group = @max(1, @min(rows_t, (12 << 20) / (bm * w.k)));
    var a: cuda.Args = .{};
    a.add(x8);
    a.add(w.codes);
    a.add(w.scale);
    a.add(xsc);
    for ([_]usize{ n, w.n, w.k, group }) |v| a.add(@as(i32, @intCast(v)));
    a.add(sc);
    try cuda.launch.launch(k.ck8_128_row_split, .{ .grid = .{ .x = @intCast(rows_t * cols_t) }, .block = .{ .x = 256 }, .shared = k.ck8_smem }, s, &a);
}

fn projPrompt(m: *const Model, k: *const Kernels, s: cuda.Stream, prompt: bool, w: cuda.qmmf.Weight, x: u64, out: u64, n: usize) !void {
    if (prompt and w.mode == .fp8 and attnFp8TcOn() and n >= 64 and w.k % 64 == 0) {
        try quant8Row(k, s, x, n, w.k, m.s.x_tc_codes, m.s.x_tc_scales);
        return projTc(k, s, w, m.s.x_tc_codes, m.s.x_tc_scales, out, n);
    }
    return proj(m, k, s, w, x, out, n);
}

/// TF_INKLING2_QKV3=0: decode visits with separate q, k and v inputs run three projections, as before b5ca0c5c1.
fn qkv3On() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_INKLING2_QKV3")) |e| e[0] != '0' else true;
    return S.v.?;
}

/// TF_INKLING2_FUSED_ROWS=0: forwards of more than one row run the six input projections one GEMM each, as before.
fn fusedRows() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_INKLING2_FUSED_ROWS")) |e| e[0] != '0' else true;
    return S.v.?;
}

/// Bank the previous pass before a restart: its blocks past the entry, its output; the state restarts from the entry.
fn restart(m: *Model, s: cuda.Stream, r: *const Rows, hin: u64) !void {
    const p = &m.w.plan;
    const plane = r.n * m.c.hidden * 2;
    for (0..p.bank_blocks) |j| try m.copy(s, m.s.bank + j * plane, m.s.blocks + (p.pre_blocks + 1 + j) * plane, plane);
    try m.copy(s, m.s.bank_h, hin, plane);
    try m.copy(s, hin, m.s.blocks + p.pre_blocks * plane, plane);
}

/// The previous pass's messages for core layer `j`: four fp32 mixes over its banked blocks and output (q, k, v, mlp).
fn messages(m: *Model, k: *const Kernels, s: cuda.Stream, r: *const Rows, j: u32) !void {
    const h: usize = m.c.hidden;
    const plane = r.n * h;
    var a: loop.MixArgs = .{ .partial = m.s.bank_h, .out = m.s.msg, .out_stride = @intCast(plane), .n_blocks = @intCast(m.w.plan.bank_blocks), .partial_f32 = 0, .nq = 4, .rows = @intCast(r.n), .h = @intCast(h), .eps = m.c.eps, .scale = scale(h) };
    for (0..m.w.plan.bank_blocks) |b| a.blocks[b] = m.s.bank + b * plane * 2;
    const row = @as(usize, j) * 2 * h * 4;
    a.query = .{ m.w.cross_main + row, m.w.cross_kv + row, m.w.cross_kv + row + h * 4, m.w.cross_main + row + h * 4 };
    if (glueV2(m, r)) {
        // the planes only for the check's old path: glue v2's gates rebuild the messages from the bank
        if (glue_check.on()) try loop.mix(&k.loop, s, a);
        return loop.mixCoef(&k.loop, s, a, m.s.ginv, m.c.eps, m.s.gcoef);
    }
    try loop.mix(&k.loop, s, a);
}

/// TF_INKLING2_PASS_MESSAGES=0: each core visit forms its own messages (the batched ones are bitwise the same).
fn passMessages() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_INKLING2_PASS_MESSAGES")) |e| e[0] != '0' else true;
    return S.v.?;
}

/// A decode pass's messages for every core layer in one launch (the bank is fixed for the whole pass).
fn messagesAll(m: *Model, k: *const Kernels, s: cuda.Stream, r: *const Rows) !void {
    const h: usize = m.c.hidden;
    const plane = r.n * h;
    var a: loop.MixArgs = .{ .partial = m.s.bank_h, .out = m.s.msg_all, .out_stride = @intCast(plane), .n_blocks = @intCast(m.w.plan.bank_blocks), .partial_f32 = 0, .nq = 4, .rows = @intCast(r.n), .h = @intCast(h), .eps = m.c.eps, .scale = scale(h) };
    for (0..m.w.plan.bank_blocks) |b| a.blocks[b] = m.s.bank + b * plane * 2;
    a.query = .{ m.w.cross_main, m.w.cross_kv, m.w.cross_kv + h * 4, m.w.cross_main + h * 4 };
    const layers = m.w.plan.visits.loop.end - m.w.plan.visits.loop.start;
    try loop.mixLayers(&k.loop, s, a, layers, @intCast(2 * h * 4), @intCast(4 * plane));
}

fn batchedMessages(r: *const Rows) bool {
    return !r.prompt and r.n <= mm.round_rows and passMessages();
}

fn scale(h: usize) f32 {
    return @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(h))));
}

/// Prompt glue v2 (loop.glueV2On): the messages and state mixes also write their unit-norm inverses (m.s.ginv) and
/// the gates' down reads its inputs once. Both gated inputs of a visit or neither: their messages are formed once.
fn glueV2(m: *const Model, r: *const Rows) bool {
    return r.prompt and loop.glueV2On() and loop.glueFits(r.n, m.c.hidden, m.c.loop.?.rank);
}

/// TF_INKLING2_GLUE_CHECK=1 (ungraphed prompts only): every glue v2 call also runs the old path and compares the gated
/// outputs bytewise; totals print every 48 calls and, without TF_INKLING2_LOOP_TC, at each mismatch. The differing bf16
/// values are counted with their largest error (TF_INKLING2_LOOP_TC's gates reorder fp32 sums: not bitwise).
const glue_check = struct {
    var state: enum(u8) { unknown, off, enabled } = .unknown;
    var calls: u64 = 0;
    var bad: u64 = 0;
    fn on() bool {
        if (state == .unknown) {
            state = .off;
            if (std.c.getenv("TF_INKLING2_GLUE_CHECK")) |e| if (e[0] == '1') {
                state = .enabled;
            };
        }
        return state == .enabled;
    }
    var ndiff: u64 = 0;
    var nval: u64 = 0;
    var max_abs: f32 = 0;
    var max_rel: f32 = 0;
    var max_ulp: u32 = 0;
    var over1: u64 = 0;
    fn val(u: u16) f32 {
        return @bitCast(@as(u32, u) << 16);
    }
    /// TF_INKLING2_LOOP_TC's gates are not bitwise the old ones: the bf16 values that differ and by how much.
    fn diff(w: []const u8, got: []const u8) void {
        const a = std.mem.bytesAsSlice(u16, w);
        const b = std.mem.bytesAsSlice(u16, got);
        var ref: f32 = 0;
        var mx: f32 = 0;
        for (a, b) |x, y| {
            ref = @max(ref, @abs(val(x)));
            nval += 1;
            if (x == y) continue;
            ndiff += 1;
            mx = @max(mx, @abs(val(x) - val(y)));
            // ulps between same-sign values of at least 2^-20 (below that a step is noise around zero)
            if ((x ^ y) & 0x8000 == 0 and @min(x & 0x7fff, y & 0x7fff) >= 0x3580) {
                const u: u32 = @intCast(@abs(@as(i32, x & 0x7fff) - @as(i32, y & 0x7fff)));
                max_ulp = @max(max_ulp, u);
                if (u > 1) over1 += 1;
            }
        }
        max_abs = @max(max_abs, mx);
        if (ref > 0) max_rel = @max(max_rel, mx / ref);
    }
    fn grab(s: cuda.Stream, out: u64, bytes: usize) ![]u8 {
        const buf = try std.heap.page_allocator.alloc(u8, bytes);
        try s.synchronize();
        try s.d.check(s.d.api.cuMemcpyDtoH_v2(buf.ptr, out, bytes), "dtoh");
        return buf;
    }
};

/// A core input through its gates: the residual mix of `nq` queries over `nb` blocks and the partial, then each gate
/// (controllers[g], message plane slots[g]) and its norm into `out` planes.
fn gated(m: *Model, k: *const Kernels, s: cuda.Stream, r: *const Rows, nb: usize, partial: u64, f32_partial: bool, query: u64, nq: usize, ctl: []const wts.Controller, slots: [3]i32, norms: [3]u64, out: u64, msg: u64) !void {
    const h: usize = m.c.hidden;
    const plane = r.n * h;
    if (glueV2(m, r)) {
        var want: ?[]u8 = null;
        defer if (want) |w| std.heap.page_allocator.free(w);
        if (glue_check.on()) {
            try gatedOld(m, k, s, r, nb, partial, f32_partial, query, nq, ctl, slots, norms, out, msg);
            want = try glue_check.grab(s, out, ctl.len * plane * 2);
        }
        const inv_h = m.s.ginv + 4 * r.n * 4;
        var a: loop.MixArgs = .{ .partial = partial, .out = m.s.mixf, .out_stride = @intCast(plane), .n_blocks = @intCast(nb), .partial_f32 = @intFromBool(f32_partial), .nq = @intCast(nq), .rows = @intCast(r.n), .h = @intCast(h), .eps = m.c.eps, .scale = scale(h) };
        for (0..nb) |b| a.blocks[b] = m.s.blocks + b * plane * 2;
        for (0..nq) |q| a.query[q] = query + q * h * 4;
        try loop.mixInv(&k.loop, s, a, inv_h, m.c.eps);
        var g: loop.GateArgs = .{ .msg = msg, .msg_stride = @intCast(plane), .down = m.s.gdown, .ys = m.s.gys, .out = out, .out_stride = @intCast(plane), .rows = @intCast(r.n), .h_dim = @intCast(h), .rank = @intCast(m.c.loop.?.rank), .eps_unit = m.c.eps, .eps = m.c.eps };
        var gi: loop.GateInv = .{};
        for (0..ctl.len) |i| {
            const hq = if (nq == 3) i else 0;
            g.h[i] = m.s.mixf + hq * plane * 4;
            g.slot[i] = slots[i];
            g.down_w[i] = ctl[i].down;
            g.forget[i] = ctl[i].forget;
            g.gain[i] = ctl[i].gain;
            g.norm[i] = norms[i];
            gi.h[i] = inv_h + hq * r.n * 4;
            gi.m[i] = m.s.ginv + @as(usize, @intCast(slots[i])) * r.n * 4;
        }
        var ms: loop.MsgSrc = .{ .coef = m.s.gcoef, .n = @intCast(m.w.plan.bank_blocks + 1) };
        for (0..m.w.plan.bank_blocks) |b| ms.src[b] = m.s.bank + b * plane * 2;
        ms.src[m.w.plan.bank_blocks] = m.s.bank_h;
        try loop.gatesPrefillInv(&k.loop, s, g, gi, ms, ctl.len);
        if (want) |w| {
            const got = try glue_check.grab(s, out, w.len);
            defer std.heap.page_allocator.free(got);
            glue_check.calls += 1;
            if (!std.mem.eql(u8, w, got)) {
                glue_check.bad += 1;
                glue_check.diff(w, got);
            }
            if (glue_check.calls % 48 == 0 or (!std.mem.eql(u8, w, got) and !loop.loopTcOn()))
                std.debug.print("[gluecheck] {d} calls: {d} mismatches; bf16 values differing {d} of {d}, max |d| {e:.3}, max |d| / max |ref| {e:.3}, max ulp {d} ({d} over 1)\n", .{ glue_check.calls, glue_check.bad, glue_check.ndiff, glue_check.nval, glue_check.max_abs, glue_check.max_rel, glue_check.max_ulp, glue_check.over1 });
        }
        return;
    }
    return gatedOld(m, k, s, r, nb, partial, f32_partial, query, nq, ctl, slots, norms, out, msg);
}

fn gatedOld(m: *Model, k: *const Kernels, s: cuda.Stream, r: *const Rows, nb: usize, partial: u64, f32_partial: bool, query: u64, nq: usize, ctl: []const wts.Controller, slots: [3]i32, norms: [3]u64, out: u64, msg: u64) !void {
    const h: usize = m.c.hidden;
    const plane = r.n * h;
    var a: loop.MixArgs = .{ .partial = partial, .out = m.s.mixf, .out_stride = @intCast(plane), .n_blocks = @intCast(nb), .partial_f32 = @intFromBool(f32_partial), .nq = @intCast(nq), .rows = @intCast(r.n), .h = @intCast(h), .eps = m.c.eps, .scale = scale(h) };
    for (0..nb) |b| a.blocks[b] = m.s.blocks + b * plane * 2;
    for (0..nq) |q| a.query[q] = query + q * h * 4;
    try loop.mix(&k.loop, s, a);
    var g: loop.GateArgs = .{ .msg = msg, .msg_stride = @intCast(plane), .down = m.s.gdown, .ys = m.s.gys, .out = out, .out_stride = @intCast(plane), .rows = @intCast(r.n), .h_dim = @intCast(h), .rank = @intCast(m.c.loop.?.rank), .eps_unit = m.c.eps, .eps = m.c.eps };
    for (0..ctl.len) |i| {
        g.h[i] = m.s.mixf + (if (nq == 3) i else 0) * plane * 4;
        g.slot[i] = slots[i];
        g.down_w[i] = ctl[i].down;
        g.forget[i] = ctl[i].forget;
        g.gain[i] = ctl[i].gain;
        g.norm[i] = norms[i];
    }
    if (r.prompt) try loop.gatesPrefill(&k.loop, s, g, ctl.len) else try loop.gates(&k.loop, s, g, ctl.len);
}

/// A short conv at `site` of visit `v` over the call's streams (their states by slot).
fn conv(m: *Model, k: *const Kernels, s: cuda.Stream, r: *const Rows, v: u32, site: Site, a: ops.ConvArgs) !void {
    var c = a;
    c.state = m.conv[v][@intFromEnum(site)];
    if (m.hist_on) c.hist = m.hist[v][@intFromEnum(site)];
    c.segs = m.s.conv_segs;
    c.state_stride = 3 * @as(i64, c.c);
    c.rows = @intCast(r.n);
    try ops.conv(&k.ops, s, c, r.streams);
}

fn visitOne(m: *Model, k: *const Kernels, s: cuda.Stream, r: *const Rows, v: u32, hin: u64, hout: u64) !void {
    const t = m.c;
    const p = &m.w.plan;
    const step = p.visits.steps[v];
    const i: u32 = step.layer;
    const spec = p.at(i);
    const L = &m.w.layers[i];
    const a = if (m.attn8) |x| &x[i] else &L.attn;
    const h: usize = t.hidden;
    const n = r.n;
    const plane = n * h;
    const global = spec.kind == .global;
    const msgs = p.messages(v);
    if (p.restarts(v)) {
        try restart(m, s, r, hin);
        if (batchedMessages(r)) try messagesAll(m, k, s, r);
    }
    // the attention's inputs: layer 0 norms the embedding; later layers mix blocks; core passes after the first gate
    const msg_at = if (batchedMessages(r)) m.s.msg_all + @as(u64, p.coreIndex(v)) * 4 * n * t.hidden * 4 else m.s.msg;
    if (msgs) {
        if (!batchedMessages(r)) try messages(m, k, s, r, p.coreIndex(v));
        try gated(m, k, s, r, spec.blocks_in, hin, false, L.attn_query, spec.attn_queries, L.controllers.?[0..3], .{ 0, 1, 2 }, a.norms, m.s.xin, msg_at);
    } else {
        var mix: ops.MixArgs = .{ .partial = hin, .query = if (i == 0) 0 else L.attn_query, .out = m.s.xin, .n_blocks = @intCast(if (i == 0) 0 else spec.blocks_in), .partial_bf16 = 1, .nq = if (i == 0) 1 else spec.attn_queries, .rows = @intCast(n), .c = @intCast(h), .eps = t.eps };
        for (0..spec.blocks_in) |j| mix.blocks[j] = m.s.blocks + j * plane * 2;
        mix.norm = a.norms;
        try ops.mix(&k.ops, s, mix);
    }
    const separate = global or msgs;
    const xq = m.s.xin;
    const xk = if (separate) m.s.xin + plane * 2 else xq;
    const xv = if (separate) m.s.xin + 2 * plane * 2 else xq;
    var o: Out = .{ .q = m.s.q, .k = m.s.kraw, .v = m.s.vraw, .rel = m.s.rel, .gate = m.s.gate, .sink = m.s.sink };
    // P1(b): on the last prompt visit, rows before last_visit_tail0 only write K/V; only the tail runs the full visit.
    if (r.prompt and v == p.visits.len - 1 and m.last_visit_tail0 > 0 and global and !msgs and !spec.boundary) {
        const tail0 = m.last_visit_tail0;
        const tn = n - tail0;
        const kvw = kvWidth(m);
        const kvh: usize = t.local.kv;
        const taps = kvh * config.conv_taps;
        try projPrompt(m, k, s, true, a.wk, xk, o.k, n);
        try projPrompt(m, k, s, true, a.wv, xv, o.v, n);
        for ([_]u64{ xk, xv }, [_]u64{ a.k_taps, a.v_taps }, 0..) |x, w, side| {
            if (ops.rowdotTcFits(n, h)) {
                try ops.rowdotTc(&k.ops, s, x, w, m.s.dyn[side], m.w.ones, n, taps, h, taps, .scaled);
            } else try k.dense.rowsScaled(s, x, h, w, m.w.ones, m.s.dyn[side], taps, n, taps, h);
        }
        for ([_]Site{ .k, .v }, [_]u64{ o.k, o.v }, [_]u64{ m.s.kc, m.s.vc }, [_]u64{ a.k_conv, a.v_conv }, 0..) |site, x, out, w, side| {
            try conv(m, k, s, r, v, site, .{ .x = x, .state = 0, .w = w, .dyn = m.s.dyn[side], .out = out, .x_bf16 = 1, .heads = @intCast(kvh), .c = @intCast(kvw), .rows = 0, .mode = 0 });
        }
        const l = m.full;
        const all_rows: attn.Rows = .{ .rows = @intCast(n), .heads = t.local.q, .kv_heads = t.local.kv, .pos = m.s.pos, .seg_of = m.s.seg_of, .segs = m.s.segs[1], .tiles = m.s.tiles, .n_tiles = r.n_tiles, .last_pos = r.last_pos, .streams = @intCast(r.streams) };
        const cache: attn.Cache = .{ .k = m.kv[0][v], .v = m.kv[1][v], .ks = m.kvs[0][v], .vs = m.kvs[1][v] };
        const prep_cfg: attn.Prep = .{ .qk_clip = t.qk_clip, .rel_clip = t.rel_clip, .floor = @floatFromInt(t.log_floor), .alpha = t.log_alpha, .eps = t.eps };
        try attn.prepKvOnly(&k.attn, s, all_rows, l, prep_cfg, m.s.kc, m.s.vc, cache);
        // Tail slice [tail0, n): Q/rel/gate/sink, global attention, wo, attn_conv, mlp_mix, MoE, mlp_conv.
        const xq_tail = xq + tail0 * h * 2;
        if (tn > 1 and fusedRows()) {
            const f = wts.Fused.of(t);
            try proj(m, k, s, a.qx, xq_tail, m.s.fused, tn);
            const qw: usize = @as(usize, t.local.q) * t.local.dim;
            var sc: ops.SplitCols = .{ .n = 4 };
            const parts = [4]struct { u64, usize, usize }{ .{ o.q, f.q, qw }, .{ o.gate, f.gate, qw }, .{ o.rel, f.rel, @as(usize, t.local.q) * t.d_rel }, .{ o.sink, f.sink, t.local.q } };
            for (parts, 0..) |pt, pi| {
                sc.dst[pi] = pt[0];
                sc.off[pi] = @intCast(pt[1]);
                sc.w[pi] = @intCast(pt[2]);
            }
            try ops.splitCols(&k.ops, s, m.s.fused, f.qx, tn, sc);
        } else {
            try proj(m, k, s, a.wq, xq_tail, o.q, tn);
            try proj(m, k, s, a.wr, xq_tail, o.rel, tn);
            try proj(m, k, s, a.gate, xq_tail, o.gate, tn);
            try proj(m, k, s, a.sink, xq_tail, o.sink, tn);
        }
        const tr = try Rows.stageTail(m, s, r.prompt_slot, r.prompt_p0 + tail0, tn);
        const tail_rows: attn.Rows = .{ .rows = @intCast(tn), .heads = t.local.q, .kv_heads = t.local.kv, .pos = m.s.pos, .seg_of = m.s.seg_of, .segs = m.s.segs[1], .tiles = m.s.tiles, .n_tiles = tr.n_tiles, .last_pos = tr.last_pos, .streams = 1, .off = tr.globalOff(m), .prompt = true };
        try attn.prepQOnly(&k.attn, s, tail_rows, l, prep_cfg, o.q, o.rel, .{ a.q_scale, a.rel_scale }, m.s.qp, m.s.relp, cache);
        const stride = attn.slotsFor(l, m.context);
        try attn.attendRel(&k.attn, s, tail_rows, l, stride, m.s.entries, m.s.qp, cache, m.s.relp, a.rel_proj, m.s.tab, m.s.part_o, m.s.part_ml, o.sink, o.gate, m.s.att);
        try proj(m, k, s, a.wo, m.s.att, m.s.o, tn);
        try conv(m, k, s, &tr, v, .attn, .{ .x = m.s.o, .state = 0, .w = L.attn_conv, .base = hin + tail0 * h * 2, .resid = m.s.h32, .x_bf16 = 1, .c = @intCast(h), .rows = 0, .mode = 1 });
        var mix_m: ops.MixArgs = .{ .partial = m.s.h32, .query = L.mlp_query, .out = m.s.xm, .n_blocks = @intCast(spec.blocks_in), .partial_bf16 = 0, .nq = 1, .rows = @intCast(tn), .c = @intCast(h), .eps = t.eps };
        for (0..spec.blocks_in) |j| mix_m.blocks[j] = m.s.blocks + j * plane * 2 + tail0 * h * 2;
        mix_m.norm[0] = L.mlp_norm;
        try ops.mix(&k.ops, s, mix_m);
        try moe(m, k, s, &tr, L);
        try conv(m, k, s, &tr, v, .mlp, .{ .x = m.s.moe, .state = 0, .w = L.mlp_conv, .resid = m.s.h32, .out = hout + tail0 * h * 2, .x_bf16 = 1, .c = @intCast(h), .rows = 0, .mode = 2 });
        return;
    }
    // one row: the fused product (q, gate, rel, sink and k, v when they share the input), its parts read in place
    if (n == 1) {
        const f = wts.Fused.of(t);
        const at = struct {
            fn col(base: u64, c: usize) u64 {
                return base + c * 2;
            }
        }.col;
        const fz = m.s.fused;
        o = .{ .q = at(fz, f.q), .k = at(fz, f.k), .v = at(fz, f.v), .rel = at(fz, f.rel), .gate = at(fz, f.gate), .sink = at(fz, f.sink) };
        if (!(separate and qkv3On() and try k.lane.matmul3(s, xq, plane * 2, h, 1, a.all, fz, f.k, f.v))) {
            try proj(m, k, s, if (separate) a.qx else a.all, xq, fz, 1);
            if (separate) {
                try proj(m, k, s, a.wk, xk, o.k, 1);
                try proj(m, k, s, a.wv, xv, o.v, 1);
            }
        }
    } else if (fusedRows()) {
        // the fused rows' one GEMM (each column the same chain as its part's own: one weight, the same pinned slices),
        // then each part copied to the plane its consumers read
        const f = wts.Fused.of(t);
        // separate q, k, v inputs in one launch of the whole weight (TF_INKLING2_QKV3), then all six parts split
        const three = separate and !r.prompt and qkv3On() and try k.lane.matmul3(s, xq, plane * 2, h, n, a.all, m.s.fused, f.k, f.v);
        const split = separate and !three;
        const ld: usize = if (split) f.qx else f.all;
        const qw: usize = @as(usize, t.local.q) * t.local.dim;
        var sc: ops.SplitCols = .{ .n = if (split) 4 else 6 };
        const parts = [6]struct { u64, usize, usize }{ .{ o.q, f.q, qw }, .{ o.gate, f.gate, qw }, .{ o.rel, f.rel, @as(usize, t.local.q) * t.d_rel }, .{ o.sink, f.sink, t.local.q }, .{ o.k, f.k, kvWidth(m) }, .{ o.v, f.v, kvWidth(m) } };
        for (parts[0..@intCast(sc.n)], 0..) |pt, pi| {
            sc.dst[pi] = pt[0];
            sc.off[pi] = @intCast(pt[1]);
            sc.w[pi] = @intCast(pt[2]);
        }
        const weight = if (split) a.qx else a.all;
        if (three) {
            try ops.splitCols(&k.ops, s, m.s.fused, ld, n, sc);
        } else if (r.prompt and weight.mode == .fp8 and attnFp8TcOn() and n >= 64 and weight.k % 64 == 0) {
            try quant8Row(k, s, xq, n, weight.k, m.s.x_tc_codes, m.s.x_tc_scales);
            try projTcSplit(k, s, weight, m.s.x_tc_codes, m.s.x_tc_scales, n, sc);
        } else {
            try projPrompt(m, k, s, r.prompt, weight, xq, m.s.fused, n);
            try ops.splitCols(&k.ops, s, m.s.fused, ld, n, sc);
        }
        if (split) {
            try projPrompt(m, k, s, r.prompt, a.wk, xk, o.k, n);
            try projPrompt(m, k, s, r.prompt, a.wv, xv, o.v, n);
        }
    } else {
        try proj(m, k, s, a.wq, xq, o.q, n);
        try projPrompt(m, k, s, true, a.wk, xk, o.k, n);
        try projPrompt(m, k, s, true, a.wv, xv, o.v, n);
        try proj(m, k, s, a.wr, xq, o.rel, n);
        try proj(m, k, s, a.gate, xq, o.gate, n);
        try proj(m, k, s, a.sink, xq, o.sink, n);
    }
    const kvw = kvWidth(m);
    const kvh: usize = t.local.kv;
    const taps = kvh * config.conv_taps;
    if (global) for ([_]u64{ xk, xv }, [_]u64{ a.k_taps, a.v_taps }, 0..) |x, w, side| {
        // the taps as torch's bf16 linear leaves them: float(bf16(sum)) times 1
        if (r.prompt and ops.rowdotTcFits(n, h)) {
            try ops.rowdotTc(&k.ops, s, x, w, m.s.dyn[side], m.w.ones, n, taps, h, taps, .scaled);
        } else try k.dense.rowsScaled(s, x, h, w, m.w.ones, m.s.dyn[side], taps, n, taps, h);
    };
    // q, rel and the caches' new K and V rows, the bias table, then attention through the sink and the output gate
    const l = if (global) m.full else m.sliding;
    const rows: attn.Rows = .{ .rows = @intCast(n), .heads = t.local.q, .kv_heads = t.local.kv, .pos = m.s.pos, .seg_of = m.s.seg_of, .segs = m.s.segs[@intFromBool(global)], .tiles = m.s.tiles, .n_tiles = r.n_tiles, .last_pos = r.last_pos, .streams = @intCast(r.streams), .off = if (global) r.globalOff(m) else null, .prompt = r.prompt };
    const cache: attn.Cache = .{ .k = m.kv[0][v], .v = m.kv[1][v], .ks = m.kvs[0][v], .vs = m.kvs[1][v] };
    const prep: attn.Prep = .{ .qk_clip = t.qk_clip, .rel_clip = t.rel_clip, .floor = @floatFromInt(t.log_floor), .alpha = t.log_alpha, .eps = t.eps };
    if (!r.prompt and decodeKvConvPrepOn()) {
        try attn.prepConv(&k.attn, s, rows, l, prep, .{ o.q, o.k, o.v, o.rel }, .{ a.q_scale, a.rel_scale }, m.s.qp, m.s.relp, cache, .{
            .conv_segs = m.s.conv_segs,
            .n_streams = @intCast(r.streams),
            .k_state = m.conv[v][@intFromEnum(Site.k)],
            .v_state = m.conv[v][@intFromEnum(Site.v)],
            .k_w = a.k_conv,
            .v_w = a.v_conv,
            .k_dyn = if (global) m.s.dyn[0] else 0,
            .v_dyn = if (global) m.s.dyn[1] else 0,
            .k_hist = if (m.hist_on) m.hist[v][@intFromEnum(Site.k)] else 0,
            .v_hist = if (m.hist_on) m.hist[v][@intFromEnum(Site.v)] else 0,
        });
    } else {
        for ([_]Site{ .k, .v }, [_]u64{ o.k, o.v }, [_]u64{ m.s.kc, m.s.vc }, [_]u64{ a.k_conv, a.v_conv }, 0..) |site, x, out, w, side| {
            try conv(m, k, s, r, v, site, .{ .x = x, .state = 0, .w = w, .dyn = if (global) m.s.dyn[side] else 0, .out = out, .x_bf16 = 1, .heads = @intCast(kvh), .c = @intCast(kvw), .rows = 0, .mode = 0 });
        }
        try attn.prep(&k.attn, s, rows, l, prep, .{ o.q, m.s.kc, m.s.vc, o.rel }, .{ a.q_scale, a.rel_scale }, m.s.qp, m.s.relp, cache);
    }
    const stride = attn.slotsFor(l, m.context);
    try attn.attendRel(&k.attn, s, rows, l, stride, m.s.entries, m.s.qp, cache, m.s.relp, a.rel_proj, m.s.tab, m.s.part_o, m.s.part_ml, o.sink, o.gate, m.s.att);
    try projPrompt(m, k, s, r.prompt, a.wo, m.s.att, m.s.o, n);
    // the attention conv into the fp32 residual: a block boundary keeps only the attention output as the partial
    try conv(m, k, s, r, v, .attn, .{ .x = m.s.o, .state = 0, .w = L.attn_conv, .base = if (spec.boundary) 0 else hin, .resid = m.s.h32, .x_bf16 = 1, .c = @intCast(h), .rows = 0, .mode = 1 });
    if (spec.boundary and !p.restarts(v)) try m.copy(s, m.s.blocks + @as(usize, i / t.block) * plane * 2, hin, plane * 2);
    const nb = spec.blocks_in + @intFromBool(spec.boundary);
    if (msgs) {
        const mn = [3]u64{ L.mlp_norm, L.mlp_norm, L.mlp_norm };
        try gated(m, k, s, r, nb, m.s.h32, true, L.mlp_query, 1, L.controllers.?[3..4], .{ 3, 3, 3 }, mn, m.s.xm, msg_at);
    } else {
        var mix: ops.MixArgs = .{ .partial = m.s.h32, .query = L.mlp_query, .out = m.s.xm, .n_blocks = @intCast(nb), .partial_bf16 = 0, .nq = 1, .rows = @intCast(n), .c = @intCast(h), .eps = t.eps };
        for (0..nb) |j| mix.blocks[j] = m.s.blocks + j * plane * 2;
        mix.norm[0] = L.mlp_norm;
        try ops.mix(&k.ops, s, mix);
    }
    try moe(m, k, s, r, L);
    // the MLP conv: the next visit's state is bf16(h32 + bf16(conv(moe)))
    try conv(m, k, s, r, v, .mlp, .{ .x = m.s.moe, .state = 0, .w = L.mlp_conv, .resid = m.s.h32, .out = hout, .x_bf16 = 1, .c = @intCast(h), .rows = 0, .mode = 2 });
}

/// The router's picks over sigmoid scores, the routed experts as stored (core experts), their weighted sum in bf16.
fn moe(m: *Model, k: *const Kernels, s: cuda.Stream, r: *const Rows, L: *const wts.Layer) !void {
    const t = m.c;
    const h: usize = t.hidden;
    const n = r.n;
    const pairs = n * t.topk;
    const n_exp: usize = if (L.tq != null) L.n_kept else t.experts;
    if (r.prompt and ops.rowdotTcFits(n, h)) {
        try ops.rowdotTc(&k.ops, s, m.s.xm, L.router, m.s.scores, 0, n, n_exp, h, n_exp, .sigmoid);
    } else try ops.rowdot(&k.ops, s, m.s.xm, L.router, m.s.scores, n, n_exp, h, false, true);
    try ops.topk(&k.ops, s, m.s.scores, L.router_bias, m.s.pick, m.s.rw, n, n_exp, t.topk, t.route_scale);
    if (L.tq) |tq_l| {
        if (r.prompt) {
            const items = cuda.grouped.maxItems(pairs, n_exp, tq.prompt_tile);
            try k.router.route(s, m.s.pick, pairs, n_exp, tq.prompt_tile, m.s.plan);
            try k.tq.runPrompt(s, tq_l, m.s.xm, m.s.pick, m.s.plan, items, m.s.act, m.s.y, m.s.tq, n, t.topk);
        } else {
            try k.tq.runDecode(s, tq_l, m.s.xm, m.s.pick, m.s.act, m.s.y, m.s.tq, n, t.topk);
        }
        try k.glue.combine(s, m.s.y, .f32, m.s.rw, m.s.moe, .bf16, n, t.topk, h);
        return;
    }
    const tc_nv = r.prompt and cuda.experts_mx.prefillTcMode() != 0 and L.experts.format == .nvfp4 and h % 64 == 0 and t.expert_inter % 64 == 0;
    const v2 = if (tc_nv and cuda.experts_mx.prefillTcFusedQ() and L.experts.caps[0] != 0) cuda.experts.Nvfp4Experts.promptMoeV2() else null;
    const tile: usize = if (v2) |md| md.tile else if (r.prompt) cuda.experts.promptTile(L.experts.format) else 16;
    const items = cuda.grouped.maxItems(pairs, t.experts, tile);
    try k.router.route(s, m.s.pick, pairs, t.experts, tile, m.s.plan);
    const gx = k.experts();
    const up_in: cuda.experts.Rows = .{ .x = m.s.xm, .stride = h, .slots = t.topk };
    const down_in: cuda.experts.Rows = .{ .x = m.s.act, .stride = t.expert_inter };
    if (r.prompt) {
        if (tc_nv) {
            try k.nv.quantX(s, m.s.xm, h, n, h, m.s.x_tc_codes, m.s.x_tc_scales);
            if (v2) |md| {
                const act_codes = m.s.act;
                const act_scales = m.s.act + std.mem.alignForward(usize, pairs * (t.expert_inter / 2), 256);
                try k.nv.runPromptV2(s, md, m.s.x_tc_codes, m.s.x_tc_scales, h, t.topk, t.expert_inter, L.experts, m.s.plan, act_codes, act_scales, m.s.y, items);
            } else if (cuda.experts_mx.prefillTcFusedQ()) {
                const act_codes = m.s.act;
                const act_scales = m.s.act + std.mem.alignForward(usize, pairs * (t.expert_inter / 2), 256);
                try k.nv.softcap.runTcQQ(s, m.s.x_tc_codes, m.s.x_tc_scales, h, t.topk, L.experts, m.s.plan, act_codes, act_scales, items, -1);
                try k.nv.runPromptTc(s, .down_bf16, act_codes, act_scales, t.expert_inter, 0, L.experts, m.s.plan, m.s.y, items, -1);
            } else {
                try k.nv.runPromptTc(s, .up, m.s.x_tc_codes, m.s.x_tc_scales, h, t.topk, L.experts, m.s.plan, m.s.act, items, -1);
                try k.nv.quantX(s, m.s.act, t.expert_inter, pairs, t.expert_inter, m.s.x_tc_codes, m.s.x_tc_scales);
                try k.nv.runPromptTc(s, .down_bf16, m.s.x_tc_codes, m.s.x_tc_scales, t.expert_inter, 0, L.experts, m.s.plan, m.s.y, items, -1);
            }
        } else if (cuda.experts_mx.prefillTcMode() != 0 and L.experts.format == .mxfp8 and h % 32 == 0 and t.expert_inter % 32 == 0) {
            try k.mx.quantX(s, m.s.xm, h, n, h, m.s.x_tc_codes, m.s.x_tc_scales);
            if (cuda.experts_mx.prefillTcFusedQ()) {
                const act_codes = m.s.act;
                const act_scales = m.s.act + std.mem.alignForward(usize, pairs * t.expert_inter, 256);
                try k.mx.runPromptTcQQ(s, m.s.x_tc_codes, m.s.x_tc_scales, h, t.topk, L.experts, m.s.plan, act_codes, act_scales, items, -1);
                try k.mx.runPromptTc(s, .down_bf16, act_codes, act_scales, t.expert_inter, 0, L.experts, m.s.plan, m.s.y, items, -1);
            } else {
                try k.mx.runPromptTc(s, .up, m.s.x_tc_codes, m.s.x_tc_scales, h, t.topk, L.experts, m.s.plan, m.s.act, items, -1);
                try k.mx.quantX(s, m.s.act, t.expert_inter, pairs, t.expert_inter, m.s.x_tc_codes, m.s.x_tc_scales);
                try k.mx.runPromptTc(s, .down_bf16, m.s.x_tc_codes, m.s.x_tc_scales, t.expert_inter, 0, L.experts, m.s.plan, m.s.y, items, -1);
            }
        } else {
            try gx.prompt(s, .up, up_in, L.experts, m.s.plan, m.s.act, items, pairs, tile, -1);
            try gx.prompt(s, .down_bf16, down_in, L.experts, m.s.plan, m.s.y, items, pairs, tile, -1);
        }
        try k.glue.combine(s, m.s.y, .bf16, m.s.rw, m.s.moe, .bf16, n, t.topk, h);
    } else {
        try gx.decode(s, .up, up_in, L.experts, m.s.plan, m.s.act, items, pairs, tile, -1);
        try gx.decode(s, .down_f32, down_in, L.experts, m.s.plan, m.s.y, items, pairs, tile, -1);
        try k.glue.combine(s, m.s.y, .f32, m.s.rw, m.s.moe, .bf16, n, t.topk, h);
    }
}
