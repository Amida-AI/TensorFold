//! Inkling 2's attention kernels (inkling2/attention.cu): the launch plan's geometry and the four launches.
const std = @import("std");
const cuda = @import("cuda");

pub const head_dim = 128;
pub const d_rel = 16;
pub const extent = 1024;
/// Keys a tile of tf_ink2_attn reads at once, and (row, head) pairs a block holds.
pub const tile_keys = 64;
pub const tile_pairs = 64;
/// Key chunks: a chunk is one block's keys; rows fold their chunks in order, so a row's bits never depend on its call.
pub const sliding_chunk = 256;
pub const global_chunk = 16384;
/// A global chunk's keys fold in sub-chunks of this many: small calls run each in its own block (attention.cu kSub).
pub const global_sub = 1024;
pub const subs = global_chunk / global_sub;
/// Most rows a call splits its global chunks for (beyond, the tiles fill the GPU without it).
pub const split_rows = 64;
/// A prompt block's (row, head) pairs (8 warps) and its three K/V tile stages.
pub const prompt_pairs = 128;
pub const prompt_threads = 256;
pub const prompt_shared = 3 * 2 * tile_keys * head_dim * 2;
/// The V2 (in-kernel bias) launches: over fp8 caches two raw stages and the block's Q rows (prompt_attention.cu
/// kQSharedBytes); the bf16 forms use prompt_shared of it.
pub const prompt_rel_shared = 2 * tile_keys * head_dim * 2 + 2 * 2 * tile_keys * head_dim + 2 * 2 * tile_keys * 4 + prompt_pairs * head_dim * 2;
/// TF_INKLING2_PROMPT_ATTN_FA2's blocks: 8 warps, two K/V stages (bf16, or a bf16 tile and two raw fp8 stages), the
/// stages' scales and each warp's [16][88] bias tile (prompt_attention.cu kFa2Shared).
pub const fa2_warps = 8;
pub const fa2_shared = 2 * 2 * tile_keys * head_dim * 2 + 2 * 2 * tile_keys * 4 + fa2_warps * 16 * 88 * 2;

/// One stream's rows in a call (attention.cu's Seg): rows row0.. at positions p0.., its caches `off` elements in.
pub const Seg = extern struct { row0: i32, n: i32, p0: i32, pad: i32 = 0, off: i64 };
/// A block's (row, head) pairs: segment `seg`, pairs m0..m0+63 of it (attention.cu's int2).
pub const Tile = extern struct { seg: i32, m0: i32 };

/// A layer's cache shape for the kernels: `window` 0 is a global layer; `ring` slots a key head (a multiple of 64).
pub const Layer = struct {
    window: u32,
    ring: u32,
    chunk: u32,
    tau: bool,

    pub fn sliding(window: u32, rows: u32) Layer {
        return .{ .window = window, .ring = ringFor(window, rows), .chunk = sliding_chunk, .tau = false };
    }

    pub fn global(capacity: u32) Layer {
        return .{ .window = 0, .ring = @intCast(std.mem.alignForward(usize, capacity, tile_keys)), .chunk = global_chunk, .tau = true };
    }

    /// Bytes of one stream's K (or V) cache on a rank with `kv` key heads (bf16 rows).
    pub fn cacheBytes(l: Layer, kv: usize) usize {
        return @as(usize, l.ring) * kv * head_dim * 2;
    }

    /// The same as fp8 codes plus their fp32 scale a (key head, slot) (--kv-cache fp8).
    pub fn cacheBytes8(l: Layer, kv: usize) usize {
        return @as(usize, l.ring) * kv * (head_dim + 4);
    }
};

/// A layer's caches (addresses): K and V rows; with `ks`/`vs`, fp8 codes and their fp32 scale a (key head, slot),
/// the scale of the row at element offset e at ks[e / 128] (bf16 rows when 0).
pub const Cache = struct {
    k: u64,
    v: u64,
    ks: u64 = 0,
    vs: u64 = 0,

    pub fn fp8(c: Cache) bool {
        return c.ks != 0;
    }
};

/// Sliding ring slots: the window plus a call's rows less one, so a chunk never overwrites keys it still reads.
pub fn ringFor(window: u32, rows: u32) u32 {
    return @intCast(std.mem.alignForward(usize, @as(usize, window) + rows - 1, tile_keys));
}

/// The tiles of a call's segments, `group` query heads a key head; returns how many were written.
pub fn tiles(segs: []const Seg, group: u32, out: []Tile) error{TooManyTiles}!usize {
    var n: usize = 0;
    for (segs, 0..) |s, i| {
        var m: usize = 0;
        while (m < @as(usize, @intCast(s.n)) * group) : (m += tile_pairs) {
            if (n == out.len) return error.TooManyTiles;
            out[n] = .{ .seg = @intCast(i), .m0 = @intCast(m) };
            n += 1;
        }
    }
    return n;
}

pub fn tileCount(rows: usize, group: u32) usize {
    return std.math.divCeil(usize, rows * group, tile_pairs) catch unreachable;
}

/// Chunks a call addresses: up to its last position's.
pub fn chunks(last_pos: usize, chunk: u32) u32 {
    return @intCast(last_pos / chunk + 1);
}

/// Scratch bytes of a call: the bias table (bf16) and the partials (fp32 sums plus each chunk's max and total).
pub fn tableBytes(rows: usize, heads: u32) usize {
    return rows * heads * extent * 2;
}

pub fn partialBytes(rows: usize, heads: u32, n_chunks: u32) usize {
    return rows * heads * n_chunks * (head_dim * 4 + 8);
}

pub const Kernels = struct {
    mod: cuda.Module,
    prep: cuda.Function,
    rel_table: cuda.Function,
    attn: cuda.Function,
    attn_fold: cuda.Function,
    merge: cuda.Function,
    pmod: cuda.Module,
    attn_prompt: cuda.Function,
    // fp8 caches: the same launches with the scales after their arguments
    prep8: cuda.Function,
    prep_conv: cuda.Function,
    prep_conv8: cuda.Function,
    attn8: cuda.Function,
    attn_fold8: cuda.Function,
    attn_prompt8: cuda.Function,
    attn_prompt8_fast: cuda.Function,
    // sliding prompt rows: attention, sink and gate in one launch (TF_INKLING2_SLIDE_PROMPT)
    attn_slide: cuda.Function,
    attn_slide8: cuda.Function,
    attn_slide8_fast: cuda.Function,
    attn_db: cuda.Function, // tf_ink2_attn with the next K/V tile prefetched (bf16 caches, TF_INKLING2_ATTN_DB)
    // TF_INKLING2_PROMPT_ATTN_V2: the prompt launches with the bias in-kernel (no tf_ink2_rel_table), and its proj copy
    attn_prompt_rel: cuda.Function,
    attn_prompt8_rel: cuda.Function,
    attn_slide_rel: cuda.Function,
    attn_slide8_rel: cuda.Function,
    proj_t: cuda.Function,
    // TF_INKLING2_PROMPT_ATTN_FA2: single-accumulator prompt attention (slide, slide8, prompt, prompt8, promptp, prompt8p)
    fa2: [6]cuda.Function,
    proj_p: cuda.Function,
    kv8_expand: cuda.Function, // TF_INKLING2_FA2_KV8_EXPAND: a global fp8 prefix into bf16 rows for the bf16 FA2 launch

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_attn);
        errdefer mod.unload();
        var pmod = try cuda.Module.load(d, cuda.kernels.inkling2_pattn);
        errdefer pmod.unload();
        const attn_prompt = try pmod.function("tf_ink2_attn_prompt");
        try attn_prompt.allowDynamicShared(prompt_shared);
        const attn_prompt8 = try pmod.function("tf_ink2_attn_prompt8");
        try attn_prompt8.allowDynamicShared(prompt_shared);
        const attn_prompt8_fast = try pmod.function("tf_ink2_attn_prompt8_fast");
        try attn_prompt8_fast.allowDynamicShared(prompt_shared);
        const attn_slide = try pmod.function("tf_ink2_attn_slide");
        try attn_slide.allowDynamicShared(prompt_shared);
        const attn_slide8 = try pmod.function("tf_ink2_attn_slide8");
        try attn_slide8.allowDynamicShared(prompt_shared);
        const attn_slide8_fast = try pmod.function("tf_ink2_attn_slide8_fast");
        try attn_slide8_fast.allowDynamicShared(prompt_shared);
        const attn_db = try mod.function("tf_ink2_attn_db");
        try attn_db.allowDynamicShared(db_shared);
        var rel: [4]cuda.Function = undefined;
        for (&rel, [_][:0]const u8{ "tf_ink2_attn_prompt_rel", "tf_ink2_attn_prompt8_rel", "tf_ink2_attn_slide_rel", "tf_ink2_attn_slide8_rel" }) |*f, name| {
            f.* = try pmod.function(name);
            try f.allowDynamicShared(prompt_rel_shared);
        }
        var fa2: [6]cuda.Function = undefined;
        for (&fa2, [_][:0]const u8{ "tf_ink2_fa2_slide", "tf_ink2_fa2_slide8", "tf_ink2_fa2_prompt", "tf_ink2_fa2_prompt8", "tf_ink2_fa2_promptp", "tf_ink2_fa2_prompt8p" }) |*f, name| {
            f.* = try pmod.function(name);
            try f.allowDynamicShared(fa2_shared);
        }
        return .{
            .fa2 = fa2,
            .proj_p = try pmod.function("tf_ink2_proj_p"),
            .kv8_expand = try pmod.function("tf_ink2_kv8_expand"),
            .attn_prompt_rel = rel[0],
            .attn_prompt8_rel = rel[1],
            .attn_slide_rel = rel[2],
            .attn_slide8_rel = rel[3],
            .proj_t = try pmod.function("tf_ink2_proj_t"),
            .attn_db = attn_db,
            .attn_slide = attn_slide,
            .attn_slide8 = attn_slide8,
            .attn_slide8_fast = attn_slide8_fast,
            .mod = mod,
            .pmod = pmod,
            .attn_prompt = attn_prompt,
            .attn_prompt8 = attn_prompt8,
            .attn_prompt8_fast = attn_prompt8_fast,
            .prep8 = try mod.function("tf_ink2_prep8"),
            .prep_conv = try mod.function("tf_ink2_prep_conv"),
            .prep_conv8 = try mod.function("tf_ink2_prep_conv8"),
            .attn8 = try mod.function("tf_ink2_attn8"),
            .attn_fold8 = try mod.function("tf_ink2_attn_fold8"),
            .prep = try mod.function("tf_ink2_prep"),
            .rel_table = try mod.function("tf_ink2_rel_table"),
            .attn = try mod.function("tf_ink2_attn"),
            .attn_fold = try mod.function("tf_ink2_attn_fold"),
            .merge = try mod.function("tf_ink2_merge"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.pmod.unload();
        k.mod.unload();
        k.* = undefined;
    }
};

/// The constants tf_ink2_prep takes from config.json.
pub const Prep = struct { qk_clip: f32, rel_clip: f32, floor: f32, alpha: f32, eps: f32 };

/// The rows' device inputs and outputs (addresses); row arrays are `rows` long, the caches the layer's.
pub const Rows = struct {
    rows: u32,
    heads: u32,
    kv_heads: u32,
    pos: u64,
    seg_of: u64,
    segs: u64,
    tiles: u64,
    n_tiles: u32,
    last_pos: u32, // the call's latest row position (a global layer's chunks run to it)
    streams: u32 = 1, // segments in `segs`: one stream's prompt rows take the prompt kernel
    off: ?u64 = null, // with one stream, its segment's cache element offset (Seg.off) when the caller knows it
    prompt: bool = false, // a prompt pass's rows (one stream): TF_INKLING2_PROMPT_ATTN_FA2 takes them at any row count
};

fn int(x: anytype) c_int {
    return @intCast(x);
}

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
    try goShared(f, s, grid, threads, 0, a);
}

fn goShared(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, shared: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads }, .shared = shared }, s, a);
}

/// Whether heads split into whole groups (query head h reads key head h / (heads / kv_heads)): Small 24/4, Mini 24/8.
pub fn headsFit(r: Rows) error{Inkling2Heads}!void {
    if (r.heads == 0 or r.kv_heads == 0 or r.heads % r.kv_heads != 0) return error.Inkling2Heads;
}

/// q, rel (per head) and k, v (per key head, written to the caches at pos % ring) from the projections' rows.
pub fn prep(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, c: Prep, raw: [4]u64, scales: [2]u64, q: u64, rel: u64, kv: Cache) !void {
    try headsFit(r);
    var a: cuda.Args = .{};
    for (raw) |v| a.add(v);
    for (scales) |v| a.add(v);
    for ([_]u64{ r.pos, r.seg_of, r.segs, q, rel, kv.k, kv.v }) |v| a.add(v);
    a.add(int(r.heads));
    a.add(int(r.kv_heads));
    a.add(int(l.ring));
    a.add(int(@intFromBool(l.tau)));
    for ([_]f32{ c.qk_clip, c.rel_clip, c.floor, c.alpha, c.eps }) |v| a.add(v);
    if (kv.fp8()) {
        a.add(kv.ks);
        a.add(kv.vs);
    }
    try go(if (kv.fp8()) k.prep8 else k.prep, s, .{ .x = r.rows, .y = r.heads + 2 * r.kv_heads }, 32, &a);
}

/// Fused decode K/V conv + Q/rel/K/V prep in one launch (TF_INKLING2_DECODE_KV_CONV_PREP).
pub const ConvPrep = struct {
    conv_segs: u64,
    n_streams: u32,
    k_state: u64,
    v_state: u64,
    k_w: u64,
    v_w: u64,
    k_dyn: u64,
    v_dyn: u64,
    k_hist: u64,
    v_hist: u64,
};

pub fn prepConv(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, c: Prep, raw: [4]u64, scales: [2]u64, q: u64, rel: u64, kv: Cache, cp: ConvPrep) !void {
    try headsFit(r);
    var a: cuda.Args = .{};
    for (raw ++ scales ++ [_]u64{ r.pos, r.seg_of, r.segs, q, rel, kv.k, kv.v }) |v| a.add(v);
    a.add(int(r.heads));
    a.add(int(r.kv_heads));
    a.add(int(l.ring));
    a.add(int(@intFromBool(l.tau)));
    for ([_]f32{ c.qk_clip, c.rel_clip, c.floor, c.alpha, c.eps }) |v| a.add(v);
    if (kv.fp8()) {
        a.add(kv.ks);
        a.add(kv.vs);
    }
    a.add(cp.conv_segs);
    a.add(int(cp.n_streams));
    for ([_]u64{ cp.k_state, cp.v_state, cp.k_w, cp.v_w, cp.k_dyn, cp.v_dyn, cp.k_hist, cp.v_hist }) |v| a.add(v);
    try go(if (kv.fp8()) k.prep_conv8 else k.prep_conv, s, .{ .x = @max(r.rows, cp.n_streams), .y = r.heads + 2 * r.kv_heads }, 32, &a);
}

/// K and V only (written to caches at pos % ring); skips Q and rel when last-visit outputs are unread.
pub fn prepKvOnly(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, c: Prep, k_raw: u64, v_raw: u64, kv: Cache) !void {
    try headsFit(r);
    var a: cuda.Args = .{};
    for ([_]u64{ 0, k_raw, v_raw, 0, 0, 0, r.pos, r.seg_of, r.segs, 0, 0, kv.k, kv.v }) |v| a.add(v);
    a.add(int(0));
    a.add(int(r.kv_heads));
    a.add(int(l.ring));
    a.add(int(@intFromBool(l.tau)));
    for ([_]f32{ c.qk_clip, c.rel_clip, c.floor, c.alpha, c.eps }) |v| a.add(v);
    if (kv.fp8()) {
        a.add(kv.ks);
        a.add(kv.vs);
    }
    try go(if (kv.fp8()) k.prep8 else k.prep, s, .{ .x = r.rows, .y = 2 * r.kv_heads }, 32, &a);
}

/// Q and rel only (after prepKvOnly has already written the K/V caches).
pub fn prepQOnly(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, c: Prep, q_raw: u64, rel_raw: u64, scales: [2]u64, q: u64, rel: u64, kv: Cache) !void {
    try headsFit(r);
    var a: cuda.Args = .{};
    for ([_]u64{ q_raw, 0, 0, rel_raw, scales[0], scales[1], r.pos, r.seg_of, r.segs, q, rel, 0, 0 }) |v| a.add(v);
    a.add(int(r.heads));
    a.add(int(r.kv_heads));
    a.add(int(l.ring));
    a.add(int(@intFromBool(l.tau)));
    for ([_]f32{ c.qk_clip, c.rel_clip, c.floor, c.alpha, c.eps }) |v| a.add(v);
    if (kv.fp8()) {
        a.add(@as(u64, 0));
        a.add(@as(u64, 0));
    }
    try go(if (kv.fp8()) k.prep8 else k.prep, s, .{ .x = r.rows, .y = r.heads }, 32, &a);
}

/// The bias table of each (row, head): its rel vector against the layer's rel_logits_proj [16][1024].
pub fn relTable(k: *const Kernels, s: cuda.Stream, r: Rows, rel: u64, proj: u64, tab: u64) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ rel, proj, tab }) |v| a.add(v);
    try go(k.rel_table, s, .{ .x = r.rows * r.heads }, 128, &a); // 128 threads x 8 columns: the 1,024 offsets
}

/// Attention into chunk partials (`stride` a row and head; a split call's sub-chunks), then the ordered merge.
pub fn attend(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, stride: u32, slots: usize, q: u64, kv: Cache, tab: u64, part_o: u64, part_ml: u64, sink: u64, gate: u64, out: u64) !void {
    return attendWith(k, s, r, l, stride, slots, q, kv, tab, null, part_o, part_ml, sink, gate, out);
}

/// TF_INKLING2_PROMPT_ATTN_V2=0: prompt attention reads the bias table tf_ink2_rel_table writes, as before (the
/// in-kernel bias is the same bits: each value the table's fma chain, rounded to bf16 alike).
fn promptV2On() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_INKLING2_PROMPT_ATTN_V2")) |e| e[0] != '0' else true;
    return S.v.?;
}

/// A prompt launch's blocks of prompt_pairs slots: a slot a (row, head); V2's global launches (`strips`) pad rows to
/// 8-row strips.
fn promptBlocks(r: Rows, strips: bool) u32 {
    const rows = if (strips) std.mem.alignForward(u32, r.rows, 8) else r.rows;
    return std.math.divCeil(u32, rows * (r.heads / r.kv_heads), prompt_pairs) catch unreachable;
}

/// Whether attend takes a prompt launch for these rows (sliding: tf_ink2_attn_slide*; global: tf_ink2_attn_prompt*).
fn promptLaunch(r: Rows, l: Layer, stride: u32, slots: usize) bool {
    if (fa2Rows(r)) return l.window == 0 or (slideOn() and std.c.getenv("TF_INKLING2_SLIDE_CHECK") == null);
    if (l.window > 0) return r.streams == 1 and r.rows >= slide_rows and slideOn() and std.c.getenv("TF_INKLING2_SLIDE_CHECK") == null;
    return !split(r, stride, slots) and r.streams == 1;
}

/// The bias table then attention, or (TF_INKLING2_PROMPT_ATTN_V2, a prompt launch) attention with the bias computed
/// from the rows' rel taps and the layer's proj in-kernel: `tab` then holds only the proj transposed (32 KiB).
pub fn attendRel(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, stride: u32, slots: usize, q: u64, kv: Cache, rel: u64, proj: u64, tab: u64, part_o: u64, part_ml: u64, sink: u64, gate: u64, out: u64) !void {
    if (promptV2On() and (!kv.fp8() or prompt8FastOn()) and promptLaunch(r, l, stride, slots)) {
        var a: cuda.Args = .{};
        a.add(proj);
        a.add(tab);
        if (fa2On()) try go(k.proj_p, s, .{ .x = std.math.divCeil(u32, (extent + 1) * d_rel, 128) catch unreachable }, 128, &a)
        else try go(k.proj_t, s, .{ .x = extent / 128 }, 128, &a);
        return attendWith(k, s, r, l, stride, slots, q, kv, rel, tab, part_o, part_ml, sink, gate, out);
    }
    try relTable(k, s, r, rel, proj, tab);
    return attend(k, s, r, l, stride, slots, q, kv, tab, part_o, part_ml, sink, gate, out);
}

/// TF_INKLING2_PROMPT_ATTN_FA2=0: the V2 prompt kernels, tf_ink2_merge's bits (default on: one fp32 accumulator a row
/// over all its keys, FlashAttention-2's online softmax; exact math, another fp32 order).
fn fa2On() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_INKLING2_PROMPT_ATTN_FA2")) |e| e[0] != '0' else true;
    return S.v.?;
}

/// Whether rows take FA2: a prompt pass's rows, whatever their count. FA2 sums in another fp32 order than the fold,
/// so the choice must not hang on the chunk's row count or on split(): the prompt cache's marks cut chunks (a 1-row
/// chunk at a kept state), and a row must keep its bits whichever chunk it lands in. Decode and verify rows keep the
/// fold at every stream count.
fn fa2Rows(r: Rows) bool {
    return fa2On() and r.prompt and r.streams == 1;
}

/// Blocks of an FA2 prompt launch: tasks of 16 rows and one query head, fa2_warps a block, every key head.
fn fa2Blocks(r: Rows) u32 {
    const tasks = std.math.divCeil(u32, r.rows, 16) catch unreachable;
    return (std.math.divCeil(u32, tasks * (r.heads / r.kv_heads), fa2_warps) catch unreachable) * r.kv_heads;
}

/// One FA2 prompt launch (`f` one of k.fa2): `projp` the packed proj (tab), `rel` the rows' rel taps; with `z` > 1
/// (global, PART) blockIdx.y is a key chunk and the partials go to tf_ink2_merge, else the sink and gate are fused.
fn fa2Go(f: cuda.Function, s: cuda.Stream, r: Rows, l: Layer, kv: Cache, q: u64, rel: u64, projp: u64, sink: u64, gate: u64, out: u64, part_o: u64, part_ml: u64, chunks_rh: u32, z: u32) !void {
    var p: cuda.Args = .{};
    for ([_]u64{ q, kv.k, kv.v, rel, r.segs, projp, sink, gate, out, part_o, part_ml }) |v| p.add(v);
    for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window, l.chunk, chunks_rh }) |v| p.add(int(v));
    p.add(@as(f32, 1.0 / @sqrt(@as(f32, head_dim))));
    p.add(kv.ks);
    p.add(kv.vs);
    try goShared(f, s, .{ .x = fa2Blocks(r), .y = z }, fa2_warps * 32, fa2_shared, &p);
}

/// attend; with `pt` (the proj transposed), `tab` is the rows' rel taps and a prompt launch computes the bias itself.
fn attendWith(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, stride: u32, slots: usize, q: u64, kv: Cache, tab: u64, pt: ?u64, part_o: u64, part_ml: u64, sink: u64, gate: u64, out: u64) anyerror!void {
    try headsFit(r);
    if (slotsFor(l, r.last_pos + 1) > stride) return error.Inkling2Partials;
    const scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
    var a: cuda.Args = .{};
    for ([_]u64{ q, kv.k, kv.v, tab, r.segs, r.tiles, part_o, part_ml }) |v| a.add(v);
    var slots_rh = stride; // partials a row and head
    var per: u32 = 1; // partials a chunk: its sub-chunks' when split
    if (l.window > 0 and r.streams == 1 and r.rows >= slide_rows and slideOn() and S_check.on and std.c.getenv("TF_INKLING2_SLIDE_CHECK") != null) {
        // debug: the old path into `out`, kept aside, then the fused one, compared word for word
        const D = struct {
            var keep: ?cuda.DeviceBuffer = null;
            var res: ?cuda.DeviceBuffer = null;
            var calls: usize = 0;
        };
        const n: usize = @as(usize, r.rows) * r.heads * head_dim;
        const d = k.mod.d;
        if (D.keep == null) {
            D.keep = try cuda.DeviceBuffer.alloc(d, prompt_rows_max * 32 * head_dim * 2);
            D.res = try cuda.DeviceBuffer.alloc(d, 16);
        }
        S_check.on = false;
        try attendWith(k, s, r, l, stride, slots, q, kv, tab, null, part_o, part_ml, sink, gate, out);
        S_check.on = true;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(D.keep.?.ptr, out, n * 2, s.handle), "copy");
        try d.check(d.api.cuMemsetD8Async(D.res.?.ptr, 0, 16, s.handle), "memset");
        var p: cuda.Args = .{};
        for ([_]u64{ q, kv.k, kv.v, tab, r.segs, sink, gate, out }) |v| p.add(v);
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window, l.chunk }) |v| p.add(int(v));
        p.add(scale);
        addScales(&p, kv);
        const blocks = std.math.divCeil(u32, r.rows * (r.heads / r.kv_heads), prompt_pairs) catch unreachable;
        if (std.c.getenv("TF_INKLING2_SLIDE_CHECK_PART") != null and !kv.fp8()) {
            const f = try k.pmod.function("tf_ink2_attn_slidep");
            try f.allowDynamicShared(prompt_shared);
            p.add(part_o);
            p.add(part_ml);
            p.add(int(stride));
            try goShared(f, s, .{ .x = blocks, .y = r.kv_heads }, prompt_threads, prompt_shared, &p);
            var b: cuda.Args = .{};
            for ([_]u64{ part_o, part_ml, sink, gate, r.pos, out }) |v| b.add(v);
            for ([_]u32{ r.heads, l.window, l.chunk, 0, stride, 1 }) |v| b.add(int(v));
            try go(k.merge, s, .{ .x = r.rows * r.heads }, head_dim, &b);
        } else try goShared(if (kv.fp8()) k.attn_slide8 else k.attn_slide, s, .{ .x = blocks, .y = r.kv_heads }, prompt_threads, prompt_shared, &p);
        var c: cuda.Args = .{};
        c.add(D.keep.?.ptr);
        c.add(out);
        c.add(@as(i64, @intCast(n)));
        c.add(D.res.?.ptr);
        try go(try k.pmod.function("tf_ink2_slide_cmp"), s, .{ .x = 256 }, 256, &c);
        try s.synchronize();
        var res: [4]u32 = undefined;
        try cuda.memory.download(d, D.res.?.ptr, std.mem.sliceAsBytes(&res));
        D.calls += 1;
        if (res[0] != 0 or D.calls % 40 == 0) std.debug.print("[slide-check] call {d} rows {d}: {d} differing of {d}; first at {d} (row {d} head {d} dim {d}) old {x} new {x}\n", .{ D.calls, r.rows, res[0], n, res[1], res[1] / (r.heads * head_dim), (res[1] / head_dim) % r.heads, res[1] % head_dim, res[2], res[3] });
        return;
    }
    if (l.window > 0 and S_check.on and pt != null and fa2Rows(r))
        return fa2Go(if (kv.fp8()) k.fa2[1] else k.fa2[0], s, r, l, kv, q, tab, pt.?, sink, gate, out, 0, 0, 0, 1);
    if (l.window > 0 and r.streams == 1 and r.rows >= slide_rows and slideOn() and S_check.on) {
        var p: cuda.Args = .{};
        for ([_]u64{ q, kv.k, kv.v, tab, r.segs, sink, gate, out }) |v| p.add(v);
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window, l.chunk }) |v| p.add(int(v));
        p.add(scale);
        addScales(&p, kv);
        const blocks = promptBlocks(r, false);
        const sf = if (pt != null) (if (kv.fp8()) k.attn_slide8_rel else k.attn_slide_rel) else if (!kv.fp8()) k.attn_slide else if (prompt8FastOn()) k.attn_slide8_fast else k.attn_slide8;
        if (pt) |v| p.add(v);
        return goShared(sf, s, .{ .x = blocks, .y = r.kv_heads }, prompt_threads, if (pt != null) prompt_rel_shared else prompt_shared, &p);
    }
    if (l.window > 0) {
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window, l.chunk, 0, stride }) |v| a.add(int(v));
        a.add(scale);
        a.add(int(0));
        addScales(&a, kv);
        try attnGo(k, s, kv, .{ .x = r.n_tiles, .y = r.kv_heads, .z = tileChunks(r.heads / r.kv_heads, l) }, &a);
    } else if (pt != null and fa2Rows(r)) {
        // FA2: one pass over every key with the sink and gate fused, at every row count (chunk partials through
        // tf_ink2_merge would be yet another fp32 order: a row's bits would hang on its chunk's block count)
        // TF_INKLING2_FA2_KV8_EXPAND: fp8 caches expanded once into bf16 rows (deq8_fast's bits), read by the bf16 launch
        var ckv = kv;
        var cl = l;
        if (kv.fp8()) if (try kv8Expand(k, s, r, l, kv)) |e| {
            ckv = e.kv;
            cl.ring = e.ring;
        };
        return fa2Go(if (ckv.fp8()) k.fa2[3] else k.fa2[2], s, r, cl, ckv, q, tab, pt.?, sink, gate, out, 0, 0, 0, 1);
    } else if (split(r, stride, slots)) {
        // every sub-chunk of `stride` chunks (past the rows return at once), so graphs replay by stride
        per = subs;
        slots_rh = stride * subs;
        for ([_]u32{ r.heads, r.kv_heads, l.ring, 0, l.chunk, 0, slots_rh }) |v| a.add(int(v));
        a.add(scale);
        a.add(int(1));
        addScales(&a, kv);
        try attnGo(k, s, kv, .{ .x = r.n_tiles, .y = r.kv_heads, .z = zBlocks(slots_rh, r.n_tiles * r.kv_heads) }, &a);
    } else if (r.streams == 1) { // one stream's rows: 128 pairs a block share each K/V tile, the fold's bits
        var p: cuda.Args = .{};
        for ([_]u64{ q, kv.k, kv.v, tab, r.segs, part_o, part_ml }) |v| p.add(v);
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.chunk, 0, stride }) |v| p.add(int(v));
        p.add(scale);
        addScales(&p, kv);
        const blocks = promptBlocks(r, pt != null);
        const fast8 = kv.fp8() and prompt8FastOn();
        const z_grid: u32 = if (prompt8FastOn()) slotsFor(l, r.last_pos + 1) else stride;
        const pf = if (pt != null) (if (kv.fp8()) k.attn_prompt8_rel else k.attn_prompt_rel) else if (!kv.fp8()) k.attn_prompt else if (fast8) k.attn_prompt8_fast else k.attn_prompt8;
        if (pt) |v| p.add(v);
        try goShared(pf, s, .{ .x = blocks, .y = r.kv_heads, .z = z_grid }, prompt_threads, if (pt != null) prompt_rel_shared else prompt_shared, &p);
    } else { // a block a chunk, its sub-chunks folded in order
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.chunk, 0, stride }) |v| a.add(int(v));
        a.add(scale);
        addScales(&a, kv);
        try go(if (kv.fp8()) k.attn_fold8 else k.attn_fold, s, .{ .x = r.n_tiles, .y = r.kv_heads, .z = stride }, 128, &a);
    }
    var b: cuda.Args = .{};
    for ([_]u64{ part_o, part_ml, sink, gate, r.pos, out }) |v| b.add(v);
    for ([_]u32{ r.heads, l.window, l.chunk, 0, slots_rh, per }) |v| b.add(int(v));
    try go(k.merge, s, .{ .x = r.rows * r.heads }, head_dim, &b);
}

/// TF_INKLING2_FA2_KV8_EXPAND=0: global fp8 prompt calls read the fp8 cache in tf_ink2_fa2_prompt8 (every query block
/// dequantizing the same prefix tiles). Default on: from TF_INKLING2_FA2_KV8_EXPAND_ROWS rows (1024) and
/// TF_INKLING2_FA2_KV8_EXPAND_KEYS keys (8192), one launch expands keys [0, last_pos] into a reusable bf16 scratch
/// with deq8_fast's bits and the bf16 FA2 launch reads it: the same tiles, the same MMA and softmax order, the same bits.
/// The cache itself stays fp8 (decode, prompt-cache snapshots).
fn kv8ExpandCfg() struct { on: bool, rows: u32, keys: u32 } {
    const S = struct {
        var v: ?bool = null;
        var rows: u32 = 1024;
        var keys: u32 = 8192;
    };
    if (S.v == null) {
        S.v = if (std.c.getenv("TF_INKLING2_FA2_KV8_EXPAND")) |e| e[0] != '0' else true;
        if (std.c.getenv("TF_INKLING2_FA2_KV8_EXPAND_ROWS")) |e| S.rows = std.fmt.parseInt(u32, std.mem.span(e), 10) catch S.rows;
        if (std.c.getenv("TF_INKLING2_FA2_KV8_EXPAND_KEYS")) |e| S.keys = std.fmt.parseInt(u32, std.mem.span(e), 10) catch S.keys;
    }
    return .{ .on = S.v.?, .rows = S.rows, .keys = S.keys };
}

/// The expand scratch: bf16 K then V, [kv_heads][cap][128] each, grown (never past the layer's ring) as prompts grow.
const Kv8Scratch = struct {
    var buf: ?cuda.DeviceBuffer = null;
    var cap: u32 = 0; // keys a key head
    var kv_heads: u32 = 0;
    var failed: bool = false; // an allocation failed: the direct fp8 launch from then on
};

/// Expands one stream's global fp8 keys [0, last_pos] into the scratch; the bf16 cache view (and its ring) for the FA2
/// launch, or null (the direct fp8 launch) when off, below the thresholds, capturing, or out of memory.
fn kv8Expand(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, kv: Cache) !?struct { kv: Cache, ring: u32 } {
    const cfg = kv8ExpandCfg();
    const off = r.off orelse return null;
    const keys: u32 = r.last_pos + 1;
    if (!cfg.on or Kv8Scratch.failed or l.window != 0 or r.streams != 1 or r.rows < cfg.rows or keys < cfg.keys or keys > l.ring) return null;
    const d = k.pmod.d;
    var cs: cuda.abi.CaptureStatus = .none;
    _ = d.api.cuStreamIsCapturing(s.handle, &cs);
    if (cs != .none) return null;
    const need: u32 = @intCast(std.mem.alignForward(usize, keys, tile_keys));
    if (Kv8Scratch.buf == null or Kv8Scratch.cap < need or Kv8Scratch.kv_heads != r.kv_heads) {
        // grow to the next power of two keys (at least 32768), capped at the ring: a few allocations a process
        var cap: u32 = @max(need, 32768);
        cap = @min(std.math.ceilPowerOfTwo(u32, cap) catch l.ring, l.ring);
        cap = @max(cap, need);
        if (Kv8Scratch.buf) |*b| {
            try s.synchronize(); // the last launches reading it are done
            b.free();
            Kv8Scratch.buf = null;
        }
        const bytes = @as(usize, cap) * r.kv_heads * head_dim * 2 * 2;
        Kv8Scratch.buf = cuda.DeviceBuffer.allocVia(d, bytes, null) catch {
            Kv8Scratch.failed = true;
            Kv8Scratch.cap = 0;
            return null;
        };
        Kv8Scratch.cap = cap;
        Kv8Scratch.kv_heads = r.kv_heads;
    }
    const base = Kv8Scratch.buf.?.ptr;
    const plane = @as(u64, Kv8Scratch.cap) * r.kv_heads * head_dim * 2;
    var a: cuda.Args = .{};
    for ([_]u64{ kv.k, kv.v, kv.ks, kv.vs, base, base + plane }) |v| a.add(v);
    a.add(@as(i64, @intCast(off)));
    for ([_]u32{ l.ring, Kv8Scratch.cap, keys, r.kv_heads }) |v| a.add(int(v));
    const threads: u64 = @as(u64, keys) * (head_dim / 16) * r.kv_heads;
    try go(k.kv8_expand, s, .{ .x = @intCast(std.math.divCeil(u64, threads, 256) catch unreachable), .y = 2 }, 256, &a);
    // the launch adds the segment's offset (Seg.off, in elements) to these: start them that many bf16 rows early
    return .{ .kv = .{ .k = base -% off * 2, .v = base + plane -% off * 2 }, .ring = Kv8Scratch.cap };
}

const S_check = struct {
    var on: bool = true;
};
const prompt_rows_max = 8192;

/// One stream's rows from which a sliding call takes tf_ink2_attn_slide (prompt passes).
pub const slide_rows = 64;

/// TF_INKLING2_SLIDE_PROMPT=0: sliding prompt rows through tf_ink2_attn's chunk partials and tf_ink2_merge, as before
/// (the fused kernel folds the same partial bits in the merge's order).
fn slideOn() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_INKLING2_SLIDE_PROMPT")) |e| e[0] != '0' else true;
    return S.v.?;
}

/// TF_INKLING2_PROMPT8_FAST=0: disable P4a async raw fp8 staging, pairwise native dequant, and trimmed global grid.z.
fn prompt8FastOn() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_INKLING2_PROMPT8_FAST")) |e| e[0] != '0' else true;
    return S.v.?;
}

/// TF_INKLING2_GLOBAL_ZCAP: z blocks of a split global call. The call has a slot for every sub-chunk of the configured
/// window (256 at 262,144 tokens), most of them past every row; each z block takes every gridDim.z-th slot in turn
/// (attention.cu), so the partials are the same bits whatever the grid. Unset: about two waves of resident blocks
/// (two a GB10 SM) over the call's (tile, key head) pairs; 0 launches a block a slot, as before; N caps at N.
fn zBlocks(slots_rh: u32, pairs: u32) u32 {
    const S = struct {
        var v: ?u32 = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_INKLING2_GLOBAL_ZCAP")) |e| std.fmt.parseInt(u32, std.mem.span(e), 10) catch 0 else std.math.maxInt(u32);
    const cap = S.v.?;
    if (cap == 0) return slots_rh;
    const want = if (cap == std.math.maxInt(u32)) @max(4, std.math.divCeil(u32, 192, @max(1, pairs)) catch unreachable) else cap;
    return @min(slots_rh, want);
}

/// Two stages of a 64-key K and V tile (136-half rows): tf_ink2_attn_db's dynamic shared memory.
const db_shared: u32 = 2 * 2 * tile_keys * (head_dim + 8) * 2;

/// TF_INKLING2_ATTN_DB=0: tf_ink2_attn loads each K/V tile before summing it, as before (the prefetching form: same bits).
fn dbOn() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_INKLING2_ATTN_DB")) |e| e[0] != '0' else true;
    return S.v.?;
}

fn attnGo(k: *const Kernels, s: cuda.Stream, kv: Cache, grid: cuda.Dim3, a: *cuda.Args) !void {
    if (kv.fp8()) return go(k.attn8, s, grid, 128, a); // fp8: prefetching codes then dequantizing measured slower
    if (dbOn()) return goShared(k.attn_db, s, grid, 128, db_shared, a);
    return go(k.attn, s, grid, 128, a);
}

/// An fp8 cache's scales after a launch's arguments (none for bf16 caches: their kernels take none).
fn addScales(a: *cuda.Args, kv: Cache) void {
    if (!kv.fp8()) return;
    a.add(kv.ks);
    a.add(kv.vs);
}

/// Whether a global call runs a block a sub-chunk: few rows, and partials for every row, head and sub-chunk.
pub fn split(r: Rows, stride: u32, slots: usize) bool {
    return r.rows <= split_rows and @as(usize, r.rows) * r.heads * stride * subs <= slots;
}

/// Chunks a sliding tile's keys span at most: its rows (64 pairs over `group` heads) plus the window before them.
pub fn tileChunks(group: u32, l: Layer) u32 {
    return (63 / group + l.window) / l.chunk + 2;
}

/// Partials a (row, head) needs on a layer for positions below `context`: a sliding row's window, every global chunk.
pub fn slotsFor(l: Layer, context: usize) u32 {
    if (l.window > 0) return (l.window - 1) / l.chunk + 2;
    return chunks(context - 1, l.chunk);
}

/// The key chunk block `z` of a tile reads (attention.cu): a sliding tile counts from its first row's first key.
pub fn tileChunk(l: Layer, first_pos: usize, z: usize) usize {
    return if (l.window > 0) ((first_pos + 1) -| l.window) / l.chunk + z else z;
}

/// The partial slot tf_ink2_attn stores chunk `c` of a row at `pos` in; null outside the row's keys (stores nothing).
pub fn partialSlot(l: Layer, c: usize, pos: usize) ?usize {
    const lo = if (l.window > 0) (pos + 1) -| l.window else 0;
    if (c < lo / l.chunk or c > pos / l.chunk) return null;
    return c - lo / l.chunk;
}

test {
    _ = @import("kernels_test.zig");
}
