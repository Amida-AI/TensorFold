//! Inkling 2 Small (model_type "inkling2") GGUF TQ (mixed k=1 / k=2 trellis) weight loader for TensorFold v3 CUDA.
//! Reads single or sharded GGUF files via zero-copy mmap, dequantizes Q6_K/F32 attention & head weights into
//! TensorFold's BF16 / BF16x lane layouts, and uploads TQ expert groups directly to device memory.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const wts = @import("mini_weights.zig");
const tq = @import("tq.zig");

const gguf = core.gguf;
const DeviceBuffer = cuda.DeviceBuffer;
const Lane = cuda.qmmf.Weight;

inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fffffff) > 0x7f800000) return @truncate((bits >> 16) | 0x0040);
    const bias: u32 = 0x7fff + ((bits >> 16) & 1);
    return @truncate((bits +% bias) >> 16);
}

inline fn f16ToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

fn dequantQ6KToBf16(src: []const u8, dst: []u16) !void {
    const n_blocks = dst.len / 256;
    if (dst.len % 256 != 0 or src.len != n_blocks * 210) return error.InvalidBlockShape;
    for (0..n_blocks) |bi| {
        const b = src[bi * 210 ..][0..210];
        const ql = b[0..128];
        const qh = b[128..192];
        const sc = b[192..208];
        const d_bits = std.mem.readInt(u16, b[208..210], .little);
        const d = f16ToF32(d_bits);
        const out_blk = dst[bi * 256 ..][0..256];
        for (0..2) |n| {
            const ql_p = ql[n * 64 ..];
            const qh_p = qh[n * 32 ..];
            const sc_p = sc[n * 8 ..];
            const y = out_blk[n * 128 ..];
            for (0..32) |l| {
                const is = l >> 4;
                const q1: i32 = @as(i32, @intCast((ql_p[l + 0] & 0x0f) | (((qh_p[l] >> 0) & 3) << 4))) - 32;
                const q2: i32 = @as(i32, @intCast((ql_p[l + 32] & 0x0f) | (((qh_p[l] >> 2) & 3) << 4))) - 32;
                const q3: i32 = @as(i32, @intCast((ql_p[l + 0] >> 4) | (((qh_p[l] >> 4) & 3) << 4))) - 32;
                const q4: i32 = @as(i32, @intCast((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3) << 4))) - 32;
                const s0: f32 = d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc_p[is + 0]))));
                const s2: f32 = d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc_p[is + 2]))));
                const s4: f32 = d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc_p[is + 4]))));
                const s6: f32 = d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc_p[is + 6]))));
                y[l + 0] = f32ToBf16(s0 * @as(f32, @floatFromInt(q1)));
                y[l + 32] = f32ToBf16(s2 * @as(f32, @floatFromInt(q2)));
                y[l + 64] = f32ToBf16(s4 * @as(f32, @floatFromInt(q3)));
                y[l + 96] = f32ToBf16(s6 * @as(f32, @floatFromInt(q4)));
            }
        }
    }
}

fn dequantQ8_0ToBf16(src: []const u8, dst: []u16) !void {
    const n_blocks = dst.len / 32;
    if (dst.len % 32 != 0 or src.len != n_blocks * 34) return error.InvalidBlockShape;
    for (0..n_blocks) |bi| {
        const b = src[bi * 34 ..][0..34];
        const d = f16ToF32(std.mem.readInt(u16, b[0..2], .little));
        const out_blk = dst[bi * 32 ..][0..32];
        for (0..32) |j| {
            const q: i8 = @bitCast(b[2 + j]);
            out_blk[j] = f32ToBf16(d * @as(f32, @floatFromInt(q)));
        }
    }
}

fn tensorElems(t: gguf.Tensor) usize {
    var n: usize = 1;
    for (t.shape[0..t.rank]) |d| n *= @intCast(d);
    return n;
}

fn decodeToBf16(gpa: std.mem.Allocator, t: gguf.Tensor, max_elems: ?usize) ![]u16 {
    const total = tensorElems(t);
    const n = if (max_elems) |m| @min(m, total) else total;
    const out = try gpa.alloc(u16, n);
    errdefer gpa.free(out);
    switch (t.kind) {
        .bf16 => {
            @memcpy(std.mem.sliceAsBytes(out), t.bytes[0 .. n * 2]);
        },
        .f32 => {
            const src = std.mem.bytesAsSlice(f32, t.bytes[0 .. n * 4]);
            for (src, out) |v, *o| o.* = f32ToBf16(v);
        },
        .f16 => {
            const src = std.mem.bytesAsSlice(u16, t.bytes[0 .. n * 2]);
            for (src, out) |v, *o| o.* = f32ToBf16(f16ToF32(v));
        },
        .q6_k => {
            const n_blocks = n / 256;
            if (n % 256 != 0) return error.InvalidBlockShape;
            try dequantQ6KToBf16(t.bytes[0 .. n_blocks * 210], out);
        },
        .q8_0 => {
            const n_blocks = n / 32;
            if (n % 32 != 0) return error.InvalidBlockShape;
            try dequantQ8_0ToBf16(t.bytes[0 .. n_blocks * 34], out);
        },
        else => return error.UnsupportedTensorType,
    }
    return out;
}

fn decodeToF32(gpa: std.mem.Allocator, t: gguf.Tensor) ![]f32 {
    const n = tensorElems(t);
    const out = try gpa.alloc(f32, n);
    errdefer gpa.free(out);
    switch (t.kind) {
        .f32 => @memcpy(std.mem.sliceAsBytes(out), t.bytes[0 .. n * 4]),
        .f16 => {
            const src = std.mem.bytesAsSlice(u16, t.bytes[0 .. n * 2]);
            for (src, out) |v, *o| o.* = f16ToF32(v);
        },
        .bf16 => {
            const src = std.mem.bytesAsSlice(u16, t.bytes[0 .. n * 2]);
            for (src, out) |v, *o| o.* = @bitCast(@as(u32, v) << 16);
        },
        else => return error.UnsupportedTensorType,
    }
    return out;
}

const GgufSet = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    files: std.ArrayList(gguf.File) = .empty,
    map: std.StringHashMapUnmanaged(gguf.Tensor) = .empty,

    fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !GgufSet {
        var paths: std.ArrayList([]u8) = .empty;
        defer {
            for (paths.items) |p| gpa.free(p);
            paths.deinit(gpa);
        }
        var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
        defer d.close(io);
        var it = d.iterate();
        while (try it.next(io)) |e| {
            if (e.kind != .file and e.kind != .sym_link) continue;
            if (!std.mem.endsWith(u8, e.name, ".gguf")) continue;
            if (std.mem.startsWith(u8, e.name, "mmproj") or std.mem.indexOf(u8, e.name, "DSpark") != null or std.mem.indexOf(u8, e.name, "draft") != null) continue;
            try paths.append(gpa, try std.fs.path.join(gpa, &.{ dir, e.name }));
        }
        if (paths.items.len == 0) return error.NoGgufFiles;
        std.mem.sort([]u8, paths.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);

        var set: GgufSet = .{ .gpa = gpa, .io = io };
        errdefer set.deinit();
        for (paths.items) |p| {
            var f = try gguf.File.open(gpa, io, p, .{});
            errdefer f.close(io);
            for (f.document.tensors) |t| {
                try set.map.put(gpa, t.name, t);
            }
            try set.files.append(gpa, f);
        }
        std.log.info("Inkling 2 Small GGUF: opened {d} shard(s), {d} tensors", .{ set.files.items.len, set.map.count() });
        return set;
    }

    fn get(self: *const GgufSet, comptime fmt: []const u8, args: anytype) !gguf.Tensor {
        var buf: [160]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        return self.map.get(name) orelse {
            std.log.err("inkling2 small gguf: missing tensor {s}", .{name});
            return error.Inkling2WeightMap;
        };
    }

    fn getOpt(self: *const GgufSet, comptime fmt: []const u8, args: anytype) ?gguf.Tensor {
        var buf: [160]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, fmt, args) catch return null;
        return self.map.get(name);
    }

    fn deinit(self: *GgufSet) void {
        self.map.deinit(self.gpa);
        for (self.files.items) |*f| {
            const fd = f.file.handle;
            _ = std.c.madvise(@ptrCast(@alignCast(f.map.memory.ptr)), f.map.memory.len, std.c.MADV.DONTNEED);
            f.document.deinit();
            f.map.destroy(self.io);
            _ = std.os.linux.fadvise(fd, 0, 0, std.os.linux.POSIX_FADV.DONTNEED);
            f.file.close(self.io);
        }
        self.files.deinit(self.gpa);
        self.* = undefined;
    }
};

fn uploadRaw(w: *wts.Weights, d: *const cuda.Driver, bytes: []const u8) !u64 {
    var b = try DeviceBuffer.fromHost(d, bytes);
    errdefer b.free();
    try w.buffers.append(w.gpa, b);
    w.bytes += bytes.len;
    return b.ptr;
}

fn uploadBf16(w: *wts.Weights, d: *const cuda.Driver, t: gguf.Tensor) !u64 {
    const buf = try decodeToBf16(w.gpa, t, null);
    defer w.gpa.free(buf);
    return uploadRaw(w, d, std.mem.sliceAsBytes(buf));
}

fn uploadF32(w: *wts.Weights, d: *const cuda.Driver, t: gguf.Tensor) !u64 {
    const buf = try decodeToF32(w.gpa, t);
    defer w.gpa.free(buf);
    return uploadRaw(w, d, std.mem.sliceAsBytes(buf));
}

fn packLaneBf16(w: *wts.Weights, d: *const cuda.Driver, src: []const u16, n: usize, k: usize) !Lane {
    const npad = cuda.modelopt.padded(n);
    const out = try w.gpa.alloc(u16, npad * k);
    defer w.gpa.free(out);
    cuda.qmmf.packBf16(out, src, n, k);
    return cuda.modelopt.bf16Weight(try uploadRaw(w, d, std.mem.sliceAsBytes(out)), n, k);
}

fn uploadLane(w: *wts.Weights, d: *const cuda.Driver, t: gguf.Tensor, rows: usize, k: usize) !Lane {
    const src = try decodeToBf16(w.gpa, t, rows * k);
    defer w.gpa.free(src);
    return packLaneBf16(w, d, src, rows, k);
}

fn uploadFused(w: *wts.Weights, d: *const cuda.Driver, parts: [6]gguf.Tensor, a: *wts.Attn) !void {
    const f = wts.Fused.of(&w.config.text);
    const k: usize = @intCast(parts[0].shape[0]);
    const offs = [6]usize{ f.q, f.gate, f.rel, f.sink, f.k, f.v };
    const ends = [6]usize{ f.gate, f.rel, f.sink, f.k, f.v, f.all };
    const npad = cuda.modelopt.padded(f.all);
    const src = try w.gpa.alloc(u16, f.all * k);
    defer w.gpa.free(src);
    @memset(src, 0);
    for (parts, offs, ends) |t, o, e| {
        const rows: usize = @intCast(t.shape[1]);
        if (@as(usize, @intCast(t.shape[0])) != k or o + rows > e) return error.Inkling2FusedShape;
        const dec = try decodeToBf16(w.gpa, t, rows * k);
        defer w.gpa.free(dec);
        @memcpy(src[o * k ..][0 .. rows * k], dec);
    }
    const out = try w.gpa.alloc(u16, npad * k);
    defer w.gpa.free(out);
    cuda.qmmf.packBf16(out, src, f.all, k);
    const base = try uploadRaw(w, d, std.mem.sliceAsBytes(out));
    const sk = cuda.qmmf.splitK(f.all, k);
    const view = struct {
        fn at(ptr: u64, row: usize, n: usize, kk: usize, slices: u32) !Lane {
            return cuda.qmmf.pinned(cuda.modelopt.bf16Weight(ptr + row * kk * 2, n, kk), slices);
        }
    };
    a.qx = try view.at(base, 0, f.qx, k, sk);
    a.all = try view.at(base, 0, f.all, k, sk);
    const lanes = [_]*Lane{ &a.wq, &a.gate, &a.wr, &a.sink, &a.wk, &a.wv };
    for (lanes, parts, offs) |l, t, o| l.* = try view.at(base, o, @intCast(t.shape[1]), k, sk);
}

/// GGUF stores attn_rel_bias.weight as shape [d_rel=16, E=1024] (row-major [E, d_rel]);
/// TensorFold expects [d_rel, extent=1024] BF16 (verified diff=0.0 against HF safetensors).
fn uploadRelProj(w: *wts.Weights, d: *const cuda.Driver, t: gguf.Tensor) !u64 {
    const ext = @import("kernels.zig").extent;
    const d_rel: usize = @intCast(t.shape[0]);
    const e: usize = @intCast(t.shape[1]);
    if (e > ext) return error.Inkling2RelExtent;
    const src = try decodeToF32(w.gpa, t);
    defer w.gpa.free(src);
    const out = try w.gpa.alloc(u16, d_rel * ext);
    defer w.gpa.free(out);
    @memset(out, 0);
    for (0..e) |ei| {
        for (0..d_rel) |ri| {
            out[ri * ext + ei] = f32ToBf16(src[ei * d_rel + ri]);
        }
    }
    return uploadRaw(w, d, std.mem.sliceAsBytes(out));
}

/// Global layers: GGUF stores [4, kv] (row-major [kv, 4] oldest-first);
/// TensorFold ops.cu expects [4, kv] BF16 newest-first (verified diff=0.0 against HF safetensors).
fn uploadGlobalConv(w: *wts.Weights, d: *const cuda.Driver, t: gguf.Tensor) !u64 {
    const taps: usize = @intCast(t.shape[0]);
    const kv: usize = @intCast(t.shape[1]);
    if (taps != config.conv_taps) return error.Inkling2WeightMap;
    const src = try decodeToF32(w.gpa, t);
    defer w.gpa.free(src);
    const out = try w.gpa.alloc(u16, taps * kv);
    defer w.gpa.free(out);
    for (0..kv) |c| {
        for (0..taps) |lag| {
            out[lag * kv + c] = f32ToBf16(src[c * taps + (taps - 1 - lag)]);
        }
    }
    return uploadRaw(w, d, std.mem.sliceAsBytes(out));
}

/// True when `dir` contains at least one non-mmproj/non-draft .gguf shard.
pub fn hasGguf(io: std.Io, dir: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return false;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch null) |e| {
        if (e.kind != .file and e.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, e.name, ".gguf")) continue;
        if (std.mem.startsWith(u8, e.name, "mmproj") or std.mem.indexOf(u8, e.name, "DSpark") != null or std.mem.indexOf(u8, e.name, "draft") != null) continue;
        return true;
    }
    return false;
}

/// Load Inkling 2 (Small or Looped Mini, config.json + TQ GGUF shard(s)) into Weights.
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8) !wts.Weights {
    const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(cfg_path);
    const json = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(1 << 22));
    defer gpa.free(json);
    var why: config.Why = .{};
    const c = config.parse(gpa, json, &why) catch |e| {
        std.log.err("inkling2 small: {s}", .{why.text()});
        return e;
    };
    // Supports both non-looped Inkling 2 Small and looped Inkling 2 Mini / 594B-Looped!

    var gs = try GgufSet.open(gpa, io, dir);
    defer gs.deinit();

    var prec: [config.max_layers]plan_.Precision = undefined;
    for (0..c.text.layers) |i| prec[i] = .nvfp4; // placeholder; TQ path reads Layer.tq
    var w: wts.Weights = .{
        .gpa = gpa,
        .config = c,
        .plan = try plan_.build(&c.text, prec[0..c.text.layers]),
        .has_tq = true,
    };
    errdefer w.deinit();

    const t = &c.text;
    const h: usize = t.hidden;
    w.layers = try gpa.alloc(wts.Layer, t.layers);

    // Global weights
    w.embed = try uploadBf16(&w, d, try gs.get("token_embd.weight", .{}));
    w.embed_norm = try uploadBf16(&w, d, try gs.get("token_embd_norm.weight", .{}));
    w.norm = try uploadBf16(&w, d, try gs.get("output_norm.weight", .{}));
    w.output_query = try uploadF32(&w, d, try gs.get("output_res_query.weight", .{}));
    w.ones = try uploadRaw(&w, d, std.mem.sliceAsBytes(&@as([64]f32, @splat(1.0))));

    // Cross-pass message queries for inkling2_loop (packed into cross_main [q, mlp] and cross_kv [k, v])
    if (t.loop) |lp| {
        const n_core: usize = lp.end - lp.start;
        const cm = try gpa.alloc(f32, n_core * 2 * h);
        defer gpa.free(cm);
        const ckv = try gpa.alloc(f32, n_core * 2 * h);
        defer gpa.free(ckv);
        for (0..n_core) |j| {
            const mq_t = try gs.get("blk.{d}.loop_msg_query.weight", .{lp.start + j});
            const mq = try decodeToF32(gpa, mq_t);
            defer gpa.free(mq);
            if (mq.len != 4 * h) return error.Inkling2WeightMap;
            @memcpy(cm[(2 * j + 0) * h ..][0..h], mq[0 * h ..][0..h]);
            @memcpy(ckv[(2 * j + 0) * h ..][0..h], mq[1 * h ..][0..h]);
            @memcpy(ckv[(2 * j + 1) * h ..][0..h], mq[2 * h ..][0..h]);
            @memcpy(cm[(2 * j + 1) * h ..][0..h], mq[3 * h ..][0..h]);
        }
        w.cross_main = try uploadRaw(&w, d, std.mem.sliceAsBytes(cm));
        w.cross_kv = try uploadRaw(&w, d, std.mem.sliceAsBytes(ckv));
    }

    // Output head (unpadded_vocab rows -> bf16x or BF16 lane)
    {
        const ue_t = try gs.get("output.weight", .{});
        const ue_bf16 = try decodeToBf16(gpa, ue_t, @as(usize, t.unpadded_vocab) * h);
        defer gpa.free(ue_bf16);
        w.unembed = try packLaneBf16(&w, d, ue_bf16, t.unpadded_vocab, h);
    }

    // Load all tq.sign.<K> vectors
    var signs: std.AutoHashMapUnmanaged(u32, u64) = .empty;
    defer signs.deinit(gpa);
    var map_it = gs.map.iterator();
    while (map_it.next()) |entry| {
        if (std.mem.startsWith(u8, entry.key_ptr.*, "tq.sign.")) {
            const k_str = entry.key_ptr.*["tq.sign.".len..];
            const k_val = std.fmt.parseInt(u32, k_str, 10) catch continue;
            const ptr = try uploadF32(&w, d, entry.value_ptr.*);
            try signs.put(gpa, k_val, ptr);
        }
    }
    const sign_in = signs.get(@intCast(h)) orelse {
        std.log.err("inkling2 small gguf: missing tq.sign.{d}", .{h});
        return error.Inkling2WeightMap;
    };

    const g_suffixes = [tq.max_groups][]const u8{ "", "_g1", "_g2", "_g3", "_g4", "_g5", "_g6", "_g7" };
    var total_experts: usize = 0;
    var total_k1: usize = 0;
    var total_k15: usize = 0;
    var total_k2: usize = 0;

    for (w.layers, 0..) |*l, li| {
        const i: u32 = @intCast(li);
        const global = config.isGlobal(i);
        var a: wts.Attn = .{
            .qx = undefined,
            .all = undefined,
            .wq = undefined,
            .wk = undefined,
            .wv = undefined,
            .wr = undefined,
            .gate = undefined,
            .sink = undefined,
            .wo = try uploadLane(&w, d, try gs.get("blk.{d}.attn_output.weight", .{i}), h, @as(usize, t.heads(i).q) * t.heads(i).dim),
            .q_scale = try uploadBf16(&w, d, try gs.get("blk.{d}.attn_q_clip.weight", .{i})),
            .rel_scale = try uploadBf16(&w, d, try gs.get("blk.{d}.attn_rel_clip.weight", .{i})),
            .rel_proj = try uploadRelProj(&w, d, try gs.get("blk.{d}.attn_rel_bias.weight", .{i})),
            .k_conv = undefined,
            .v_conv = undefined,
            .norms = undefined,
        };
        try uploadFused(&w, d, .{
            try gs.get("blk.{d}.attn_q.weight", .{i}),
            try gs.get("blk.{d}.attn_gate.weight", .{i}),
            try gs.get("blk.{d}.attn_rel.weight", .{i}),
            try gs.get("blk.{d}.attn_sink_proj.weight", .{i}),
            try gs.get("blk.{d}.attn_k.weight", .{i}),
            try gs.get("blk.{d}.attn_v.weight", .{i}),
        }, &a);

        if (global) {
            a.k_conv = try uploadGlobalConv(&w, d, try gs.get("blk.{d}.attn_k_conv.weight", .{i}));
            a.v_conv = try uploadGlobalConv(&w, d, try gs.get("blk.{d}.attn_v_conv.weight", .{i}));
            a.k_taps = try uploadBf16(&w, d, try gs.get("blk.{d}.attn_k_conv_proj.weight", .{i}));
            a.v_taps = try uploadBf16(&w, d, try gs.get("blk.{d}.attn_v_conv_proj.weight", .{i}));
            a.norms = .{
                try uploadBf16(&w, d, try gs.get("blk.{d}.attn_q_inp_norm.weight", .{i})),
                try uploadBf16(&w, d, try gs.get("blk.{d}.attn_k_inp_norm.weight", .{i})),
                try uploadBf16(&w, d, try gs.get("blk.{d}.attn_v_inp_norm.weight", .{i})),
            };
        } else {
            a.k_conv = try uploadBf16(&w, d, try gs.get("blk.{d}.attn_k_conv.weight", .{i}));
            a.v_conv = try uploadBf16(&w, d, try gs.get("blk.{d}.attn_v_conv.weight", .{i}));
            const n = try uploadBf16(&w, d, try gs.get("blk.{d}.attn_norm.weight", .{i}));
            a.norms = .{ n, n, n };
        }

        const router_t = try gs.get("blk.{d}.ffn_gate_inp.weight", .{i});
        const bias_t = try gs.get("blk.{d}.exp_probs_b.bias", .{i});
        const n_kept: usize = @intCast(router_t.shape[1]);
        if (@as(usize, @intCast(bias_t.shape[0])) != n_kept) return error.Inkling2WeightMap;

        // Discover and upload TQ expert groups
        var tq_args: tq.LayerArgs = .{
            .sign_in = sign_in,
            .n_groups = 0,
            .H = @intCast(h),
            .max_d_ff = 0,
            .gate_cap = t.gate_cap,
            .up_cap = t.up_cap,
        };
        var ida: usize = 0;
        for (g_suffixes) |sfx| {
            const wg_t = gs.getOpt("blk.{d}.ffn_gate_exps{s}.tq", .{ i, sfx }) orelse continue;
            const wu_t = try gs.get("blk.{d}.ffn_up_exps{s}.tq", .{ i, sfx });
            const wd_t = try gs.get("blk.{d}.ffn_down_exps{s}.tq", .{ i, sfx });
            const gg_t = try gs.get("blk.{d}.ffn_gate_exps{s}.tq_gain", .{ i, sfx });
            const gu_t = try gs.get("blk.{d}.ffn_up_exps{s}.tq_gain", .{ i, sfx });
            const gd_t = try gs.get("blk.{d}.ffn_down_exps{s}.tq_gain", .{ i, sfx });

            const tile_b: usize = @as(usize, @intCast(wg_t.shape[0])) / (h / 16);
            const kb: i32 = if (tile_b == 34) 1 else if (tile_b == 50) 15 else if (tile_b == 66) 2 else {
                std.log.err("inkling2 small gguf: layer {d}{s} unknown tile_b={d}", .{ i, sfx, tile_b });
                return error.Inkling2WeightMap;
            };
            const d_ff: usize = @as(usize, @intCast(wg_t.shape[1])) * 16;
            const tile_b_dn: usize = @as(usize, @intCast(wd_t.shape[0])) / (d_ff / 16);
            const kb_dn: i32 = if (tile_b_dn == 34) 1 else if (tile_b_dn == 50) 15 else if (tile_b_dn == 66) 2 else {
                std.log.err("inkling2 small gguf: layer {d}{s} unknown down tile_b={d}", .{ i, sfx, tile_b_dn });
                return error.Inkling2WeightMap;
            };
            const n_exp: usize = @intCast(wg_t.shape[2]);
            if (d_ff % 64 != 0) return error.Inkling2WeightMap;
            const sign_ff = signs.get(@intCast(d_ff)) orelse {
                std.log.err("inkling2 small gguf: missing tq.sign.{d}", .{d_ff});
                return error.Inkling2WeightMap;
            };
            const col_gu_ptr: u64 = if (gs.getOpt("blk.{d}.ffn_gate_up_exps{s}.tq_col", .{ i, sfx })) |ct| try uploadRaw(&w, d, ct.bytes) else 0;
            const col_dn_ptr: u64 = if (gs.getOpt("blk.{d}.ffn_down_exps{s}.tq_col", .{ i, sfx })) |ct| try uploadRaw(&w, d, ct.bytes) else 0;
            if (col_gu_ptr != 0 or col_dn_ptr != 0) {
                tq_args.has_col = 1;
                w.has_tq_col = true;
            }
            const gi: usize = @intCast(tq_args.n_groups);
            tq_args.g[gi] = .{
                .w_gate = try uploadRaw(&w, d, wg_t.bytes),
                .w_up = try uploadRaw(&w, d, wu_t.bytes),
                .w_down = try uploadRaw(&w, d, wd_t.bytes),
                .gain_gate = try uploadRaw(&w, d, gg_t.bytes),
                .gain_up = try uploadRaw(&w, d, gu_t.bytes),
                .gain_down = try uploadRaw(&w, d, gd_t.bytes),
                .sign_ff = sign_ff,
                .col_gu = col_gu_ptr,
                .col_dn = col_dn_ptr,
                .nb_gu = wg_t.bytes.len / n_exp,
                .nb_dn = wd_t.bytes.len / n_exp,
                .ida = @intCast(ida),
                .n_exp = @intCast(n_exp),
                .d_ff = @intCast(d_ff),
                .kb = kb,
                .kb_dn = kb_dn,
            };
            tq_args.n_groups += 1;
            tq_args.max_d_ff = @max(tq_args.max_d_ff, @as(i32, @intCast(d_ff)));
            ida += n_exp;
            total_experts += n_exp;
            if (kb == 1) total_k1 += n_exp else if (kb == 15) total_k15 += n_exp else total_k2 += n_exp;
        }
        if (ida != n_kept) {
            std.log.err("inkling2 small gguf: layer {d} expert count mismatch ida={d} vs router n_kept={d}", .{ i, ida, n_kept });
            return error.Inkling2WeightMap;
        }

        l.* = .{
            .attn = a,
            .attn_conv = try uploadBf16(&w, d, try gs.get("blk.{d}.attn_post_conv.weight", .{i})),
            .mlp_conv = try uploadBf16(&w, d, try gs.get("blk.{d}.ffn_post_conv.weight", .{i})),
            .mlp_norm = try uploadBf16(&w, d, try gs.get("blk.{d}.ffn_norm.weight", .{i})),
            .router = try uploadBf16(&w, d, router_t),
            .router_bias = try uploadF32(&w, d, bias_t),
            .attn_query = if (i > 0) try uploadF32(&w, d, try gs.get("blk.{d}.attn_res_query.weight", .{i})) else 0,
            .mlp_query = try uploadF32(&w, d, try gs.get("blk.{d}.ffn_res_query.weight", .{i})),
            .experts = .{ .format = .nvfp4, .up = 0, .down = 0, .width = t.expert_inter, .dims = h, .experts = n_kept },
            .controllers = if (t.loop) |lp| (if (i >= lp.start and i < lp.end) blk_ctl: {
                const ctl_names = [4][]const u8{ "q", "k", "v", "ffn" };
                var cs: [4]wts.Controller = undefined;
                inline for (ctl_names, 0..) |cn, ck| {
                    cs[ck] = .{
                        .down = try uploadBf16(&w, d, try gs.get("blk.{d}.loop_" ++ cn ++ "_ctrl_down.weight", .{i})),
                        .forget = try uploadBf16(&w, d, try gs.get("blk.{d}.loop_" ++ cn ++ "_ctrl_forget.weight", .{i})),
                        .gain = try uploadBf16(&w, d, try gs.get("blk.{d}.loop_" ++ cn ++ "_ctrl_gain.weight", .{i})),
                    };
                }
                break :blk_ctl cs;
            } else null) else null,
            .tq = tq_args,
            .n_kept = @intCast(n_kept),
        };
    }

    std.log.info("Inkling 2 Small TQ loaded: {d} layers, {d} experts (k=1: {d}, k=1.5: {d}, k=2: {d}), {d:.2} GiB device memory", .{
        t.layers, total_experts, total_k1, total_k15, total_k2, @as(f64, @floatFromInt(w.bytes)) / (1024.0 * 1024.0 * 1024.0),
    });
    return w;
}
