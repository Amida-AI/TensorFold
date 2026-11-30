//! Checks only: layer 0 of a one-call CUDA forward copied out for the cross-backend stage comparison (kolibri-stage).

/// Where the copies land: fp32 [row][hidden] residual, fp32 [row][experts] router logits, the attention blocks (or 0).
pub const Probe = struct { res: u64, logits: u64, attn: u64 = 0 };
/// Rows of each attention block: bf16 qkv, q and k after norm and RoPE, v, attention output, back to back.
pub const rows = 9;

/// After layer 0's router (its inputs are still in place): residual, router logits, attention blocks, device to device.
pub fn copy(m: anytype, p: Probe, stream: anytype, kn: u64, vn: u64, n: usize) !void {
    const c = m.c;
    const dh = c.head_dim;
    try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(p.res, m.s.res, n * c.hidden * 4, stream), "cuMemcpyDtoDAsync");
    try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(p.logits, m.s.logits_e, n * c.experts * 4, stream), "cuMemcpyDtoDAsync");
    if (p.attn == 0) return;
    var at = p.attn;
    for ([_]u64{ m.s.qkv, m.s.q, kn, vn, m.s.att }, [_]usize{ c.qkvDim(), c.heads * dh, c.kv_heads * dh, c.kv_heads * dh, c.heads * dh }) |src, w| {
        try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(at, src, @min(n, rows) * w * 2, stream), "cuMemcpyDtoDAsync");
        at += rows * w * 2;
    }
}
