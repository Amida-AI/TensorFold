//! The target head on exactly coded 12-bit BF16 weights (TF_INKLING2_HEAD_BF16X, default on): pico's `bf16x` format
//! (Andy Shu, MIT; LICENSES/pico-MIT.txt), its layout in kernels/cuda/inkling2/bf16x.cuh. Each tile of 8 rows x 32
//! inputs keeps every sign and mantissa byte and its exponents as 4-bit offsets from the tile's least; a tile whose
//! exponents span more than 16 values stays raw. The decode gives the original BF16 bits, and each lane's 8 values
//! sit in qmmf's B fragment order, so the head's fp32 sums are the BF16 qmmf head's bit for bit at about 0.77 of
//! its bytes (Inkling 2 Mini: 711.7 MB for 921.9 MB, 1.42% of tiles raw).
const std = @import("std");
const cuda = @import("cuda");

pub const Bf16x = struct {
    ptr: u64 = 0,
    n: u32, // rows that hold real tokens
    k: u32,
    n8: u32, // row tiles: ceil(n / 8)
    tiles: u64, // n8 * k / 32
    raw: u32, // raw tiles
    bytes: usize,
};

/// TF_INKLING2_HEAD_BF16X=0: the BF16 qmmf head, as before.
pub fn on() bool {
    const v = std.c.getenv("TF_INKLING2_HEAD_BF16X") orelse return true;
    return v[0] != '0';
}

pub fn rawOff(tiles: u64) u64 {
    return (tiles * 388 + 255) & ~@as(u64, 255);
}

/// k of lane l's value j in a tile at input 0 (qmmf's m16n8k16 B fragments: two k16 steps, b0 then b1 each).
fn kOf(l: usize, j: usize) usize {
    return 16 * (j / 4) + 2 * (l % 4) + (j & 1) + 8 * ((j >> 1) & 1);
}

fn expOf(b: u16) u8 {
    return @truncate(b >> 7);
}

/// bf16 [n][k] row-major (k % 32 == 0) coded as bf16x; the caller frees the bytes.
pub fn pack(gpa: std.mem.Allocator, src: []const u16, n: usize, k: usize) !struct { bytes: []u8, info: Bf16x } {
    if (k % 32 != 0 or src.len < n * k) return error.Bf16xShape;
    const n8 = (n + 7) / 8;
    const kt = k / 32;
    const tiles = n8 * kt;
    const lo = try gpa.alloc(u8, tiles); // each tile's least exponent
    defer gpa.free(lo);
    const is_raw = try gpa.alloc(bool, tiles); // exponents spanning more than 16 values
    defer gpa.free(is_raw);
    var raw: usize = 0;
    for (0..n8) |r8| for (0..kt) |p| {
        var mn: u8 = 255;
        var mx: u8 = 0;
        for (0..8) |r| {
            const row = r8 * 8 + r;
            for (0..32) |c| {
                const e: u8 = if (row < n) expOf(src[row * k + p * 32 + c]) else 0;
                mn = @min(mn, e);
                mx = @max(mx, e);
            }
        }
        const i = r8 * kt + p;
        lo[i] = mn;
        is_raw[i] = mx - mn > 15;
        raw += @intFromBool(is_raw[i]);
    };
    const total = rawOff(tiles) + raw * 512;
    const out = try gpa.alloc(u8, total);
    errdefer gpa.free(out);
    @memset(out, 0);
    const sm = out[0 .. tiles * 256];
    const ex = out[tiles * 256 .. tiles * 384];
    const hd = out[tiles * 384 .. tiles * 388];
    const rw = out[rawOff(tiles)..];
    var r_next: u32 = 0;
    for (0..n8) |r8| for (0..kt) |p| {
        const i = r8 * kt + p;
        const b = lo[i];
        const raw_t = is_raw[i];
        const h: u32 = if (raw_t) 0x80000000 | r_next else (@as(u32, b) << 23) | (@as(u32, b) << 7);
        std.mem.writeInt(u32, hd[i * 4 ..][0..4], h, .little);
        for (0..32) |l| {
            const row = r8 * 8 + l / 4;
            var word: u32 = 0;
            for (0..8) |j| {
                const v: u16 = if (row < n) src[row * k + p * 32 + kOf(l, j)] else 0;
                if (raw_t) {
                    std.mem.writeInt(u16, rw[@as(usize, r_next) * 512 + 16 * l + 2 * j ..][0..2], v, .little);
                } else {
                    sm[i * 256 + 8 * l + j] = @truncate(((v >> 8) & 0x80) | (v & 0x7F));
                    const q: u5 = @intCast(if (j & 1 != 0) 4 + j / 2 else j / 2);
                    word |= @as(u32, expOf(v) - b) << (4 * q);
                }
            }
            if (!raw_t) std.mem.writeInt(u32, ex[i * 128 + 4 * l ..][0..4], word, .little);
        }
        if (raw_t) r_next += 1;
    };
    std.debug.assert(r_next == raw);
    return .{ .bytes = out, .info = .{ .n = @intCast(n), .k = @intCast(k), .n8 = @intCast(n8), .tiles = tiles, .raw = @intCast(raw), .bytes = total } };
}

/// Value (row, col) back from the coded bytes (host; the tests' reference of the device reader).
pub fn at(bytes: []const u8, x: Bf16x, row: usize, col: usize) u16 {
    const kt = x.k / 32;
    const i = (row / 8) * kt + col / 32;
    const c = col % 32;
    // the lane and value holding col: k = 16 s + 2 t + (j & 1) + 8 ((j >> 1) & 1)
    const s = c / 16;
    const q = c % 16;
    const t = (q % 8) / 2;
    const j = 4 * s + (q & 1) + 2 * (q / 8);
    const l = (row % 8) * 4 + t;
    const h = std.mem.readInt(u32, bytes[x.tiles * 384 + i * 4 ..][0..4], .little);
    if (h & 0x80000000 != 0) return std.mem.readInt(u16, bytes[rawOff(x.tiles) + (h & 0x7FFFFFFF) * 512 + 16 * l + 2 * j ..][0..2], .little);
    const b: u16 = @truncate(h >> 7);
    const smb: u16 = bytes[i * 256 + 8 * l + j];
    const word = std.mem.readInt(u32, bytes[x.tiles * 256 + i * 128 + 4 * l ..][0..4], .little);
    const qn: u5 = @intCast(if (j & 1 != 0) 4 + j / 2 else j / 2);
    const off: u16 = @truncate((word >> (4 * qn)) & 15);
    return ((smb & 0x80) << 8) | (((b & 0xFF) + off) << 7) | (smb & 0x7F);
}

/// The head kernels' tile shapes (ops.cu tf_ink2_headx_MT_NT_TC): n8 tiles a warp, K tiles a chunk.
pub const shapes = [_][2]u32{ .{ 2, 4 }, .{ 1, 8 }, .{ 4, 2 }, .{ 2, 8 }, .{ 4, 4 } };

pub fn symbol(comptime mt: u32, comptime s: [2]u32) [:0]const u8 {
    return std.fmt.comptimePrint("tf_ink2_headx_{d}_{d}_{d}", .{ mt, s[0], s[1] });
}

/// Dynamic shared bytes of a launch: two stages of 16 MT rows x 32 TC inputs (bf16x.cuh Head::SMEM).
pub fn sharedBytes(mt: u32, tc: u32) u32 {
    return 2 * mt * 16 * tc * 64;
}

/// TF_INKLING2_HEAD_BF16X_SHAPE: an index into `shapes` (default 0) for timing the others.
pub fn shapeIndex() usize {
    const v = std.c.getenv("TF_INKLING2_HEAD_BF16X_SHAPE") orelse return 0;
    const i = std.fmt.parseInt(usize, std.mem.span(v), 10) catch return 0;
    return @min(i, shapes.len - 1);
}

pub const Mode = enum(i32) { f32 = 0, capped = 1, f32_and_bf16 = 2 };

pub const Fns = [shapes.len][4]cuda.Function;

pub fn load(mod: cuda.Module) !Fns {
    var f: Fns = undefined;
    inline for (shapes, 0..) |s, si| inline for (1..5) |mt| {
        const fun = try mod.function(symbol(mt, s));
        try fun.allowDynamicShared(sharedBytes(mt, s[1]));
        f[si][mt - 1] = fun;
    };
    return f;
}

/// rows [0, m) of x (bf16, ldx apart), m <= 64, through the coded head: logits [m][n] fp32 as `mode` says; `out16`
/// gets the capped bf16 rows with .f32_and_bf16.
pub fn head(fns: *const Fns, s: cuda.Stream, w: Bf16x, x: u64, ldx: usize, m: usize, out: u64, cap: f32, mode: Mode, out16: u64) !void {
    if (m == 0 or m > 64) return error.Bf16xRows;
    const si = shapeIndex();
    const sh = shapes[si];
    const mt: u32 = @intCast((m + 15) / 16);
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i32, @intCast(ldx)));
    a.add(@as(i32, @intCast(m)));
    a.add(w.ptr);
    a.add(@as(i64, @intCast(w.tiles)));
    a.add(@as(i32, @intCast(w.k / 32)));
    a.add(@as(i32, @intCast(w.n8)));
    a.add(@as(i32, @intCast(w.n)));
    a.add(out);
    a.add(cap);
    a.add(@intFromEnum(mode));
    a.add(out16);
    const per_block: u32 = 8 * sh[0];
    try cuda.launch.launch(fns[si][mt - 1], .{
        .grid = .{ .x = (w.n8 + per_block - 1) / per_block },
        .block = .{ .x = 256 },
        .shared = sharedBytes(mt, sh[1]),
    }, s, &a);
}

/// The coded head back in qmmf's packed bf16 order, into `out` (npad x k bf16, zeroed here first).
pub fn unpack(d: *const cuda.Driver, f: cuda.Function, s: cuda.Stream, w: Bf16x, out: u64, npad: usize) !void {
    try d.check(d.api.cuMemsetD8Async(out, 0, npad * w.k * 2, s.handle), "cuMemsetD8Async");
    var a: cuda.Args = .{};
    a.add(w.ptr);
    a.add(@as(i64, @intCast(w.tiles)));
    a.add(@as(i32, @intCast(w.k / 32)));
    a.add(out);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast((w.tiles * 32 + 255) / 256) }, .block = .{ .x = 256 } }, s, &a);
}

test "bf16x codes every value back bit for bit, raw tiles and padding rows included" {
    const gpa = std.testing.allocator;
    const n = 21;
    const k = 64;
    const src = try gpa.alloc(u16, n * k);
    defer gpa.free(src);
    var rng = std.Random.DefaultPrng.init(7);
    const r = rng.random();
    for (src, 0..) |*v, i| {
        const e: u16 = 110 + r.uintLessThan(u16, 14);
        v.* = (r.int(u16) & 0x807F) | (e << 7);
        if (i == 5 * k + 40) v.* = 0x8001 | (20 << 7); // a tiny exponent: tile (0, 1) raw
    }
    const p = try pack(gpa, src, n, k);
    defer gpa.free(p.bytes);
    try std.testing.expect(p.info.raw >= 2); // tile (0, 1), and the last row tile's zero rows
    for (0..n) |row| for (0..k) |col| try std.testing.expectEqual(src[row * k + col], at(p.bytes, p.info, row, col));
    try std.testing.expectEqual(@as(u64, 3 * 2), p.info.tiles);
}
