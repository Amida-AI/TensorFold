//! Checks only: layer 0 of a one-call forward copied out for the cross-backend stage comparison (kolibri-stage, Metal stage).
//! The one layout both backends and the reader share: rows, block widths and the byte count.
const std = @import("std");
const Config = @import("config.zig").Config;

/// Where the copies land: fp32 [row][hidden] residual, fp32 [row][experts] router logits, the attention blocks (or 0).
pub const Probe = struct { res: u64, logits: u64, attn: u64 = 0 };
/// Rows of each attention block; a call must have at least this many rows when the attention block is tapped.
pub const rows = 9;

/// Element widths of the bf16 blocks, in order: raw qkv, q after norm and RoPE, k, v, attention output.
pub fn widths(c: Config) [5]usize {
    return .{ c.qkvDim(), c.heads * c.head_dim, c.kv_heads * c.head_dim, c.kv_heads * c.head_dim, c.heads * c.head_dim };
}

/// Bytes of the attention blocks: `rows` rows of each width, back to back.
pub fn bytes(c: Config) usize {
    var sum: usize = 0;
    for (widths(c)) |w| sum += w;
    return rows * sum * 2;
}

/// Refused before any layer queues a write: an attention probe needs `rows` rows.
pub fn refuse(p: Probe, n: usize) !void {
    if (p.attn != 0 and n < rows) return error.ProbeTooShort;
}

/// After layer 0's router (its inputs are still in place): residual, router logits, attention blocks, device to device.
pub fn copy(m: anytype, p: Probe, stream: anytype, kn: u64, vn: u64, n: usize) !void {
    const c = m.c;
    try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(p.res, m.s.res, n * c.hidden * 4, stream), "cuMemcpyDtoDAsync");
    try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(p.logits, m.s.logits_e, n * c.experts * 4, stream), "cuMemcpyDtoDAsync");
    if (p.attn == 0) return;
    var at = p.attn;
    for ([_]u64{ m.s.qkv, m.s.q, kn, vn, m.s.att }, widths(c)) |src, w| {
        try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(at, src, rows * w * 2, stream), "cuMemcpyDtoDAsync");
        at += rows * w * 2;
    }
}

test "Probe layout: nine rows of five blocks, the released widths" {
    const c: Config = .{ .layers = 1, .hidden = 2560, .heads = 48, .kv_heads = 4, .head_dim = 128, .vocab = 128, .experts = 384, .top_k = 6, .moe_width = 512, .shared_width = 512, .window = 513, .rope_theta = 10000, .eps = 1e-6 };
    try std.testing.expectEqual([5]usize{ 7168, 6144, 512, 512, 6144 }, widths(c));
    try std.testing.expectEqual(@as(usize, 368640), bytes(c));
}
