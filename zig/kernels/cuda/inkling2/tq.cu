// Inkling 2 Small mixed k=1 (34B/tile) / k=2 (66B/tile) Trellis (TQ) routed experts for TensorFold v3 CUDA.
// Supports up to 8 width/bit groups per layer, dp4a.u32.s32 Q8 decode + tiled prompt prefill, 100% CUDA-graph safe.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define TQ_MAX_GROUPS 8
#define TQ1_TILE_B 34
#define TQ15_TILE_B 50
#define TQ2_TILE_B 66
#define TQ_PROMPT_TILE 8

static __host__ __device__ constexpr int tq_tb(const int kb) {
    return kb == 1 ? TQ1_TILE_B : kb == 15 ? TQ15_TILE_B : TQ2_TILE_B;
}

struct TqGroup {
    const uint8_t* w_gate;     // [n_exp][d_ff/16][H/16][tile_b_gu]
    const uint8_t* w_up;       // [n_exp][d_ff/16][H/16][tile_b_gu]
    const uint8_t* w_down;     // [n_exp][H/16][d_ff/16][tile_b_dn]
    const half*    gain_gate;  // [n_exp][d_ff]
    const half*    gain_up;    // [n_exp][d_ff]
    const half*    gain_down;  // [n_exp][H]
    const float*   sign_ff;    // [d_ff]
    const half*    col_gu;     // optional [n_exp][H] F16 rotated column scale
    const half*    col_dn;     // optional [n_exp][d_ff] F16 rotated column scale
    uint64_t       nb_gu;      // bytes per expert in w_gate / w_up
    uint64_t       nb_dn;      // bytes per expert in w_down
    int            ida;        // first expert index in this group
    int            n_exp;      // number of experts in this group
    int            d_ff;       // intermediate width (multiple of 64)
    int            kb;         // gate/up: 1 (34 B), 15 (50 B), or 2 (66 B)
    int            kb_dn;      // down: 1 (34 B), 15 (50 B), or 2 (66 B)
    int            _pad;
};

struct TqLayerArgs {
    TqGroup      g[TQ_MAX_GROUPS];
    const float* sign_in;      // [H]
    int          n_groups;
    int          H;            // hidden size (multiple of 64)
    int          max_d_ff;     // max d_ff across groups (multiple of 64)
    float        gate_cap;
    float        up_cap;
    int          has_col;
};

static __device__ __forceinline__ int tq_dp4a_us(const uint32_t a, const int b, const int c) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

static __device__ __forceinline__ float tq_act(const float g, const float u, const float cg, const float cu) {
    return (cg * tanhf(g / cg)) * (1.0f / (1.0f + expf(-g))) * (cu * tanhf(u / cu));
}

static __device__ __forceinline__ int tq_find_group(const TqLayerArgs& a, const int e) {
#pragma unroll
    for (int i = 0; i < TQ_MAX_GROUPS; ++i) {
        if (i < a.n_groups && e >= a.g[i].ida && e < a.g[i].ida + a.g[i].n_exp) return i;
    }
    return -1;
}

static __device__ __forceinline__ void tq_fwht64(float& a0, float& a1, const int lane) {
    const float u = a0 + a1;
    const float v = a0 - a1;
    a0 = u;
    a1 = v;
#pragma unroll
    for (int h = 16; h >= 1; h >>= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, a0, h);
        const float o1 = __shfl_xor_sync(0xffffffffu, a1, h);
        const bool hi = (lane & h) != 0;
        a0 = hi ? (o0 - a0) : (a0 + o0);
        a1 = hi ? (o1 - a1) : (a1 + o1);
    }
    a0 *= 0.125f;
    a1 *= 0.125f;
}

static __device__ __forceinline__ void tq_quant16_write(
    float val, const int lane, int* __restrict__ xq_out, float* __restrict__ xsc_out, int* __restrict__ xzs_out,
    const size_t q_base, const size_t sc_base, const int half_idx
) {
    float amax = fabsf(val);
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    const float sc = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    xq_out[q_base + lane] = static_cast<int>(qb * 0x01010101u);
    int zs = q;
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) {
        zs += __shfl_xor_sync(0xffffffffu, zs, o);
    }
    if ((lane & 15) == 0) {
        const size_t idx = sc_base + half_idx * 2 + (lane >> 4);
        xsc_out[idx] = sc;
        xzs_out[idx] = zs;
    }
}

// Kernel 1: Rotate BF16 input [rows, H] -> Q8 replicated int32 [rows, H] + per-16 scale/zsum [rows, H/16].
// Grid: (H/64, rows), Block: 32 (one warp per 64-element Hadamard block).
extern "C" __global__ void __launch_bounds__(32) tf_ink2_tq_rot_bf16_q8(
    const uint16_t* __restrict__ x,
    const float* __restrict__ sign,
    int* __restrict__ xq,
    float* __restrict__ xsc,
    int* __restrict__ xzs,
    const int H
) {
    const int b = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (b * 64 >= H) return;
    const size_t row_off = static_cast<size_t>(row) * H;
    const uint16_t* xi = x + row_off + b * 64;
    float a0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(xi + lane)) * sign[b * 64 + lane];
    float a1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(xi + 32 + lane)) * sign[b * 64 + 32 + lane];
    tq_fwht64(a0, a1, lane);
    const size_t sc_base = static_cast<size_t>(row) * (H >> 4) + static_cast<size_t>(b) * 4;
    tq_quant16_write(a0, lane, xq, xsc, xzs, row_off + b * 64, sc_base, 0);
    tq_quant16_write(a1, lane, xq, xsc, xzs, row_off + b * 64 + 32, sc_base, 1);
}

// Kernel 1b: Rotate BF16 input [rows, H] per (token, slot) pair with per-expert col_gu -> Q8 [pairs, H].
// Grid: (H/64, pairs), Block: 32.
extern "C" __global__ void __launch_bounds__(32) tf_ink2_tq_rot_bf16_col_q8(
    const uint16_t* __restrict__ x,
    const int* __restrict__ pick,
    const TqLayerArgs a,
    int* __restrict__ xq,
    float* __restrict__ xsc,
    int* __restrict__ xzs,
    const int topk
) {
    const int b = blockIdx.x;
    const int p = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (b * 64 >= a.H) return;
    const int e = pick[p];
    const int gi = tq_find_group(a, e);
    if (gi < 0) return;
    const TqGroup& g = a.g[gi];
    const int row = p / topk;
    const uint16_t* xi = x + static_cast<size_t>(row) * a.H + b * 64;
    float a0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(xi + lane)) * a.sign_in[b * 64 + lane];
    float a1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(xi + 32 + lane)) * a.sign_in[b * 64 + 32 + lane];
    tq_fwht64(a0, a1, lane);
    if (g.col_gu != nullptr) {
        const int el = e - g.ida;
        const half* ce = g.col_gu + static_cast<size_t>(el) * a.H + b * 64;
        a0 *= __half2float(ce[lane]);
        a1 *= __half2float(ce[32 + lane]);
    }
    const size_t q_base = static_cast<size_t>(p) * a.H + b * 64;
    const size_t sc_base = static_cast<size_t>(p) * (a.H >> 4) + static_cast<size_t>(b) * 4;
    tq_quant16_write(a0, lane, xq, xsc, xzs, q_base, sc_base, 0);
    tq_quant16_write(a1, lane, xq, xsc, xzs, q_base + 32, sc_base, 1);
}

// Kernel 2: Rotate FP32 activation [pairs, max_d_ff] using each pair's group d_ff and sign_ff.
// Grid: (max_d_ff/64, pairs), Block: 32.
extern "C" __global__ void __launch_bounds__(32) tf_ink2_tq_rot_act_q8(
    const float* __restrict__ act,
    const int* __restrict__ pick,
    const TqLayerArgs a,
    int* __restrict__ aq,
    float* __restrict__ asc,
    int* __restrict__ azs
) {
    const int b = blockIdx.x;
    const int p = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int gi = tq_find_group(a, pick[p]);
    if (gi < 0) return;
    const TqGroup& g = a.g[gi];
    if (b * 64 >= g.d_ff) return;
    const size_t row_off = static_cast<size_t>(p) * a.max_d_ff;
    const float* xi = act + row_off + b * 64;
    float a0 = xi[lane] * g.sign_ff[b * 64 + lane];
    float a1 = xi[32 + lane] * g.sign_ff[b * 64 + 32 + lane];
    tq_fwht64(a0, a1, lane);
    if (g.col_dn != nullptr) {
        const int el = pick[p] - g.ida;
        const half* ce = g.col_dn + static_cast<size_t>(el) * g.d_ff + b * 64;
        a0 *= __half2float(ce[lane]);
        a1 *= __half2float(ce[32 + lane]);
    }
    const size_t sc_base = static_cast<size_t>(p) * (a.max_d_ff >> 4) + static_cast<size_t>(b) * 4;
    tq_quant16_write(a0, lane, aq, asc, azs, row_off + b * 64, sc_base, 0);
    tq_quant16_write(a1, lane, aq, asc, azs, row_off + b * 64 + 32, sc_base, 1);
}

static __device__ __forceinline__ void tq1_tile_st(const uint32_t* tw, const bool odd, uint32_t (&ST)[9]) {
    uint32_t s0, SB[8];
    if (odd) {
        s0 = tw[0] >> 16;
#pragma unroll
        for (int k = 0; k < 8; ++k) SB[k] = tw[k + 1];
    } else {
        s0 = tw[0] & 0xffffu;
#pragma unroll
        for (int k = 0; k < 8; ++k) SB[k] = __funnelshift_r(tw[k], tw[k + 1], 16);
    }
    s0 &= 0x3fffu;
    ST[0] = s0 | (SB[0] << 14);
#pragma unroll
    for (int w = 1; w < 8; ++w) ST[w] = (SB[w - 1] >> 18) | (SB[w] << 14);
    ST[8] = SB[7] >> 18;
}

static __device__ __forceinline__ uint32_t tq1_state(const uint32_t (&ST)[9], const int r, const int c) {
    const int b = 16 * r + c;
    const uint64_t ch = static_cast<uint64_t>(ST[b >> 5]) | (static_cast<uint64_t>(ST[(b >> 5) + 1]) << 32);
    return static_cast<uint32_t>(ch >> (b & 31)) & 0x3fffu;
}

static __device__ __forceinline__ void tq15_tile_st(const uint32_t* tw, const bool odd, uint32_t (&ST)[13]) {
    uint32_t s0, SB[12];
    if (odd) {
        s0 = tw[0] >> 16;
#pragma unroll
        for (int k = 0; k < 12; ++k) SB[k] = tw[k + 1];
    } else {
        s0 = tw[0] & 0xffffu;
#pragma unroll
        for (int k = 0; k < 12; ++k) SB[k] = __funnelshift_r(tw[k], tw[k + 1], 16);
    }
    s0 &= 0x3fffu;
    ST[0] = s0 | (SB[0] << 14);
#pragma unroll
    for (int w = 1; w < 12; ++w) ST[w] = (SB[w - 1] >> 18) | (SB[w] << 14);
    ST[12] = SB[11] >> 18;
}

static __device__ __forceinline__ uint64_t tq15_row_ch(const uint32_t (&ST)[13], const int r) {
    const int w = (3 * r) >> 2;
    const uint64_t ch = static_cast<uint64_t>(ST[w]) | (static_cast<uint64_t>(ST[w + 1]) << 32);
    return ch >> ((24 * r) & 31);
}

static __device__ __forceinline__ void tq2_tile_st(const uint32_t* tw, const bool odd, uint32_t& s0, uint32_t (&SB)[16]) {
    if (odd) {
        s0 = tw[0] >> 16;
#pragma unroll
        for (int k = 0; k < 16; ++k) SB[k] = tw[k + 1];
    } else {
        s0 = tw[0] & 0xffffu;
#pragma unroll
        for (int k = 0; k < 16; ++k) SB[k] = __funnelshift_r(tw[k], tw[k + 1], 16);
    }
    s0 &= 0x3fffu;
}

// Compute one strip (16 output rows) over tiles [jb, je) for one vector (xq, xsc, xzs) into acc[16].
static __device__ __forceinline__ void tq_strip_vec_q8(
    const uint8_t* __restrict__ Ws,
    const int* __restrict__ xq_row,
    const float* __restrict__ xsc_row,
    const int* __restrict__ xzs_row,
    uint32_t* __restrict__ sm_warp,
    const int jb, const int je, const int kb, const int lane,
    float (&acc)[16]
) {
    const int TB = tq_tb(kb);
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

    for (int j0 = jb; j0 < je; j0 += 32) {
        const int nt = min(32, je - j0);
        const uint2* src = reinterpret_cast<const uint2*>(Ws + static_cast<size_t>(j0) * TB);
        const int n8 = (nt * TB + 7) >> 3;
        __syncwarp();
        for (int i = lane; i < n8; i += 32) {
            const uint2 q = src[i];
            sm_warp[2 * i] = q.x;
            sm_warp[2 * i + 1] = q.y;
        }
        __syncwarp();
        if (lane < nt) {
            const int j = j0 + lane;
            const int4* xq4 = reinterpret_cast<const int4*>(xq_row + j * 16);
            int xq[16];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int4 q = __ldg(xq4 + c);
                xq[4 * c] = q.x; xq[4 * c + 1] = q.y; xq[4 * c + 2] = q.z; xq[4 * c + 3] = q.w;
            }
            const float sc = xsc_row[j];
            const int z5 = 510 * xzs_row[j];
            const int off = TB * lane;
            const uint32_t* tw = sm_warp + (off >> 2);
            if (kb == 1) {
                uint32_t ST[9];
                tq1_tile_st(tw, (off & 2) != 0, ST);
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    int ia = 0;
#pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        const uint32_t v = tq1_state(ST, r, c) * 34038481u + 76625530u;
                        ia = tq_dp4a_us(v, xq[c], ia);
                    }
                    acc[r] = fmaf(sc, static_cast<float>(ia - z5), acc[r]);
                }
            } else if (kb == 15) {
                uint32_t ST[13];
                tq15_tile_st(tw, (off & 2) != 0, ST);
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const uint64_t ch = tq15_row_ch(ST, r);
                    int ia = 0;
#pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        const uint32_t v = (static_cast<uint32_t>(ch >> ((3 * c) >> 1)) & 0x3fffu) * 34038481u + 76625530u;
                        ia = tq_dp4a_us(v, xq[c], ia);
                    }
                    acc[r] = fmaf(sc, static_cast<float>(ia - z5), acc[r]);
                }
            } else {
                uint32_t s0, SB[16];
                tq2_tile_st(tw, (off & 2) != 0, s0, SB);
                uint32_t lo = s0 | (SB[0] << 14);
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const uint32_t hi = (SB[r] >> 18) | (r < 15 ? (SB[r + 1] << 14) : 0u);
                    const uint64_t ch = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
                    int ia = 0;
#pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        const uint32_t v = (static_cast<uint32_t>(ch >> (2 * c)) & 0x3fffu) * 34038481u + 76625530u;
                        ia = tq_dp4a_us(v, xq[c], ia);
                    }
                    acc[r] = fmaf(sc, static_cast<float>(ia - z5), acc[r]);
                    lo = hi;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        acc[r] = v;
    }
}

// Kernel 3: Decode Fused Gate + Up + Soft-Capped SwiGLU across all groups.
// KS = 1 (4 strips/block) or 2 (2 strips/block, 2 K-splits/strip).
// Grid: (max_d_ff / (16 * (4/KS)), pairs), Block: 128.
template <int KS>
__device__ void tq_gu_decode_impl(
    const TqLayerArgs a,
    const int* __restrict__ pick,
    const int* __restrict__ xq,
    const float* __restrict__ xsc,
    const int* __restrict__ xzs,
    float* __restrict__ act,
    const int topk
) {
    constexpr int SPB = 4 / KS;
    __shared__ uint32_t sm[4][32 * TQ2_TILE_B / 4 + 2];
    __shared__ float red_g[4][16];
    __shared__ float red_u[4][16];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sl = warp / KS;
    const int part = warp % KS;
    const int strip = blockIdx.x * SPB + sl;
    const int p = blockIdx.y;
    const int t = a.has_col ? p : (p / topk);
    const int e = pick[p];
    const int gi = tq_find_group(a, e);
    if (gi < 0) return;
    const TqGroup& g = a.g[gi];
    if (strip * 16 >= g.d_ff) return;

    const int el = e - g.ida;
    const int nc = a.H >> 4;
    const int L = (((nc + KS - 1) / KS) + 3) & ~3;
    const int jb = min(nc, part * L);
    const int je = min(nc, jb + L);
    const int TB = tq_tb(g.kb);
    const int* xq_row = xq + static_cast<size_t>(t) * a.H;
    const float* xsc_row = xsc + static_cast<size_t>(t) * nc;
    const int* xzs_row = xzs + static_cast<size_t>(t) * nc;

    float acc[16];
    const uint8_t* Wg = g.w_gate + static_cast<size_t>(el) * g.nb_gu + static_cast<size_t>(strip) * nc * TB;
    tq_strip_vec_q8(Wg, xq_row, xsc_row, xzs_row, sm[warp], jb, je, g.kb, lane, acc);
    if (lane < 16) {
        float v = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) if (r == lane) v = acc[r];
        red_g[warp][lane] = v;
    }

    const uint8_t* Wu = g.w_up + static_cast<size_t>(el) * g.nb_gu + static_cast<size_t>(strip) * nc * TB;
    tq_strip_vec_q8(Wu, xq_row, xsc_row, xzs_row, sm[warp], jb, je, g.kb, lane, acc);
    if (lane < 16) {
        float v = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) if (r == lane) v = acc[r];
        red_u[warp][lane] = v;
    }

    if constexpr (KS > 1) __syncthreads();
    if (part == 0 && lane < 16) {
        float gv = red_g[warp][lane];
        float uv = red_u[warp][lane];
        if constexpr (KS > 1) {
#pragma unroll
            for (int k = 1; k < KS; ++k) {
                gv += red_g[warp + k][lane];
                uv += red_u[warp + k][lane];
            }
        }
        const int row = strip * 16 + lane;
        const size_t goff = static_cast<size_t>(el) * g.d_ff + row;
        gv *= __half2float(g.gain_gate[goff]) * (1.0f / 147.8f);
        uv *= __half2float(g.gain_up[goff]) * (1.0f / 147.8f);
        act[static_cast<size_t>(p) * a.max_d_ff + row] = tq_act(gv, uv, a.gate_cap, a.up_cap);
    }
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2_tq_gu_decode_ks1(
    const TqLayerArgs a, const int* __restrict__ pick,
    const int* __restrict__ xq, const float* __restrict__ xsc, const int* __restrict__ xzs,
    float* __restrict__ act, const int topk
) { tq_gu_decode_impl<1>(a, pick, xq, xsc, xzs, act, topk); }

extern "C" __global__ void __launch_bounds__(128) tf_ink2_tq_gu_decode_ks2(
    const TqLayerArgs a, const int* __restrict__ pick,
    const int* __restrict__ xq, const float* __restrict__ xsc, const int* __restrict__ xzs,
    float* __restrict__ act, const int topk
) { tq_gu_decode_impl<2>(a, pick, xq, xsc, xzs, act, topk); }

// Kernel 4: Decode Down projection across all groups -> fp32 y [pairs, H].
template <int KS>
__device__ void tq_down_decode_impl(
    const TqLayerArgs a,
    const int* __restrict__ pick,
    const int* __restrict__ aq,
    const float* __restrict__ asc,
    const int* __restrict__ azs,
    float* __restrict__ y
) {
    constexpr int SPB = 4 / KS;
    __shared__ uint32_t sm[4][32 * TQ2_TILE_B / 4 + 2];
    __shared__ float red[4][16];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sl = warp / KS;
    const int part = warp % KS;
    const int strip = blockIdx.x * SPB + sl;
    const int p = blockIdx.y;
    if (strip * 16 >= a.H) return;
    const int e = pick[p];
    const int gi = tq_find_group(a, e);
    if (gi < 0) {
        if (part == 0 && lane < 16) y[static_cast<size_t>(p) * a.H + strip * 16 + lane] = 0.0f;
        return;
    }
    const TqGroup& g = a.g[gi];
    const int el = e - g.ida;
    const int nc = g.d_ff >> 4;
    const int L = (((nc + KS - 1) / KS) + 3) & ~3;
    const int jb = min(nc, part * L);
    const int je = min(nc, jb + L);
    const int kb_dn = g.kb_dn ? g.kb_dn : g.kb;
    const int TB_dn = tq_tb(kb_dn);
    const int* aq_row = aq + static_cast<size_t>(p) * a.max_d_ff;
    const float* asc_row = asc + static_cast<size_t>(p) * (a.max_d_ff >> 4);
    const int* azs_row = azs + static_cast<size_t>(p) * (a.max_d_ff >> 4);

    float acc[16];
    const uint8_t* Wd = g.w_down + static_cast<size_t>(el) * g.nb_dn + static_cast<size_t>(strip) * nc * TB_dn;
    tq_strip_vec_q8(Wd, aq_row, asc_row, azs_row, sm[warp], jb, je, kb_dn, lane, acc);
    if (lane < 16) {
        float v = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) if (r == lane) v = acc[r];
        red[warp][lane] = v;
    }
    if constexpr (KS > 1) __syncthreads();
    if (part == 0 && lane < 16) {
        float v = red[warp][lane];
        if constexpr (KS > 1) {
#pragma unroll
            for (int k = 1; k < KS; ++k) v += red[warp + k][lane];
        }
        const int row = strip * 16 + lane;
        y[static_cast<size_t>(p) * a.H + row] = v * __half2float(g.gain_down[static_cast<size_t>(el) * a.H + row]) * (1.0f / 147.8f);
    }
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2_tq_down_decode_ks1(
    const TqLayerArgs a, const int* __restrict__ pick,
    const int* __restrict__ aq, const float* __restrict__ asc, const int* __restrict__ azs,
    float* __restrict__ y
) { tq_down_decode_impl<1>(a, pick, aq, asc, azs, y); }

extern "C" __global__ void __launch_bounds__(128) tf_ink2_tq_down_decode_ks2(
    const TqLayerArgs a, const int* __restrict__ pick,
    const int* __restrict__ aq, const float* __restrict__ asc, const int* __restrict__ azs,
    float* __restrict__ y
) { tq_down_decode_impl<2>(a, pick, aq, asc, azs, y); }

// Helper for prompt tiled matmul (1-row-per-thread register accumulation, zero inner-loop shuffles!).
// Each warp: r = lane & 15 (output row 0..15), half = lane >> 4 (0=even tiles, 1=odd tiles).
// Each thread unpacks ONLY its own row r (2 uint32 words!) and accumulates all m <= 8 tokens in registers!
static __device__ __forceinline__ void tq_strip_tile_q8(
    const uint8_t* __restrict__ Ws,
    const int* __restrict__ xq_base,
    const float* __restrict__ xsc_base,
    const int* __restrict__ xzs_base,
    const int (&row_ids)[TQ_PROMPT_TILE],
    const int m,
    const int stride_q,
    const int stride_sc,
    uint32_t* __restrict__ sm_warp,
    float (*sm_acc)[TQ_PROMPT_TILE],
    const int nc, const int kb, const int lane
) {
    const int TB = tq_tb(kb);
    const int r = lane & 15;
    const int half = lane >> 4;
    float acc[TQ_PROMPT_TILE];
#pragma unroll
    for (int k = 0; k < TQ_PROMPT_TILE; ++k) acc[k] = 0.0f;

    for (int j0 = 0; j0 < nc; j0 += 32) {
        const int nt = min(32, nc - j0);
        const uint2* src = reinterpret_cast<const uint2*>(Ws + static_cast<size_t>(j0) * TB);
        const int n8 = (nt * TB + 7) >> 3;
        __syncwarp();
        for (int i = lane; i < n8; i += 32) {
            const uint2 q = src[i];
            sm_warp[2 * i] = q.x;
            sm_warp[2 * i + 1] = q.y;
        }
        __syncwarp();

        for (int t = half; t < nt; t += 2) {
            const int j = j0 + t;
            const int off = TB * t;
            const uint32_t* tw = sm_warp + (off >> 2);
            const bool odd = (off & 2) != 0;
            uint32_t vv[16];

            if (kb == 1) {
                // Only extract row r (bits [16*r, 16*r + 29]) directly from the 34-byte tile!
                auto get_sb = [&](int k) -> uint32_t {
                    if (k < 0 || k >= 8) return 0u;
                    return odd ? tw[k + 1] : __funnelshift_r(tw[k], tw[k + 1], 16);
                };
                const uint32_t s0 = (odd ? (tw[0] >> 16) : (tw[0] & 0xffffu)) & 0x3fffu;
                auto get_st = [&](int w) -> uint32_t {
                    if (w == 0) return s0 | (get_sb(0) << 14);
                    if (w < 8) return (get_sb(w - 1) >> 18) | (get_sb(w) << 14);
                    return get_sb(7) >> 18;
                };
                const int w = r >> 1;
                const uint64_t ch = (static_cast<uint64_t>(get_st(w)) | (static_cast<uint64_t>(get_st(w + 1)) << 32)) >> ((r & 1) * 16);
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    vv[c] = (static_cast<uint32_t>(ch >> c) & 0x3fffu) * 34038481u + 76625530u;
                }
            } else if (kb == 15) {
                // Only extract row r (bits [24*r, 24*r + 37)) directly from the 50-byte tile!
                auto get_sb = [&](int k) -> uint32_t {
                    if (k < 0 || k >= 12) return 0u;
                    return odd ? tw[k + 1] : __funnelshift_r(tw[k], tw[k + 1], 16);
                };
                const uint32_t s0 = (odd ? (tw[0] >> 16) : (tw[0] & 0xffffu)) & 0x3fffu;
                auto get_st = [&](int w) -> uint32_t {
                    if (w == 0) return s0 | (get_sb(0) << 14);
                    if (w < 12) return (get_sb(w - 1) >> 18) | (get_sb(w) << 14);
                    return get_sb(11) >> 18;
                };
                const int w = (3 * r) >> 2;
                const uint64_t ch = (static_cast<uint64_t>(get_st(w)) | (static_cast<uint64_t>(get_st(w + 1)) << 32)) >> ((24 * r) & 31);
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    vv[c] = (static_cast<uint32_t>(ch >> ((3 * c) >> 1)) & 0x3fffu) * 34038481u + 76625530u;
                }
            } else {
                // Only extract row r (bits [32*r, 32*r + 45]) directly from the 66-byte tile!
                auto get_sb = [&](int k) -> uint32_t {
                    if (k < 0 || k >= 16) return 0u;
                    return odd ? tw[k + 1] : __funnelshift_r(tw[k], tw[k + 1], 16);
                };
                const uint32_t s0 = (odd ? (tw[0] >> 16) : (tw[0] & 0xffffu)) & 0x3fffu;
                const uint32_t lo = (r == 0) ? (s0 | (get_sb(0) << 14)) : ((get_sb(r - 1) >> 18) | (get_sb(r) << 14));
                const uint32_t hi = (get_sb(r) >> 18) | (r < 15 ? (get_sb(r + 1) << 14) : 0u);
                const uint64_t ch = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    vv[c] = (static_cast<uint32_t>(ch >> (2 * c)) & 0x3fffu) * 34038481u + 76625530u;
                }
            }

            for (int k = 0; k < m; ++k) {
                const int rid = row_ids[k];
                const int4* xq4 = reinterpret_cast<const int4*>(xq_base + static_cast<size_t>(rid) * stride_q + j * 16);
                int ia = 0;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int4 q = __ldg(xq4 + c);
                    ia = tq_dp4a_us(vv[4 * c],     q.x, ia);
                    ia = tq_dp4a_us(vv[4 * c + 1], q.y, ia);
                    ia = tq_dp4a_us(vv[4 * c + 2], q.z, ia);
                    ia = tq_dp4a_us(vv[4 * c + 3], q.w, ia);
                }
                const size_t gi = static_cast<size_t>(rid) * stride_sc + j;
                acc[k] = fmaf(xsc_base[gi], static_cast<float>(ia - 510 * xzs_base[gi]), acc[k]);
            }
        }
    }
    // Single cross-half shuffle per token k at the very end!
    for (int k = 0; k < m; ++k) {
        const float sum = acc[k] + __shfl_xor_sync(0xffffffffu, acc[k], 16);
        if (half == 0) sm_acc[r][k] = sum;
    }
    __syncwarp();
}

// Kernel 5: Prompt Tiled Gate + Up + Soft-Capped SwiGLU using grouped.Plan (tile = 8, zero host sync!).
// Grid: (max_d_ff / 64, max_items), Block: 128 (4 warps = 4 strips of 16 rows).
extern "C" __global__ void __launch_bounds__(128) tf_ink2_tq_gu_prompt(
    const TqLayerArgs a,
    const int* __restrict__ members,
    const int* __restrict__ items,
    const int* __restrict__ counts,
    const int* __restrict__ xq,
    const float* __restrict__ xsc,
    const int* __restrict__ xzs,
    float* __restrict__ act,
    const int topk
) {
    const int item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item + 0];
    const int first = items[3 * item + 1];
    const int m = items[3 * item + 2];
    const int gi = tq_find_group(a, e);
    if (gi < 0) return;
    const TqGroup& g = a.g[gi];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int strip = blockIdx.x * 4 + warp;
    if (strip * 16 >= g.d_ff) return;

    __shared__ uint32_t sm[4][32 * TQ2_TILE_B / 4 + 2];
    __shared__ float sm_g[4][16][TQ_PROMPT_TILE];
    __shared__ float sm_u[4][16][TQ_PROMPT_TILE];

    int pair_ids[TQ_PROMPT_TILE];
    int tok_ids[TQ_PROMPT_TILE];
#pragma unroll
    for (int k = 0; k < TQ_PROMPT_TILE; ++k) {
        const int pid = (k < m) ? members[first + k] : 0;
        pair_ids[k] = pid;
        tok_ids[k] = a.has_col ? pid : (pid / topk);
    }

    const int el = e - g.ida;
    const int nc = a.H >> 4;
    const int TB = tq_tb(g.kb);
    const uint8_t* Wg = g.w_gate + static_cast<size_t>(el) * g.nb_gu + static_cast<size_t>(strip) * nc * TB;
    const uint8_t* Wu = g.w_up   + static_cast<size_t>(el) * g.nb_gu + static_cast<size_t>(strip) * nc * TB;

    tq_strip_tile_q8(Wg, xq, xsc, xzs, tok_ids, m, a.H, nc, sm[warp], sm_g[warp], nc, g.kb, lane);
    tq_strip_tile_q8(Wu, xq, xsc, xzs, tok_ids, m, a.H, nc, sm[warp], sm_u[warp], nc, g.kb, lane);

    if (lane < 16) {
        const int row = strip * 16 + lane;
        const size_t goff = static_cast<size_t>(el) * g.d_ff + row;
        const float gg = __half2float(g.gain_gate[goff]) * (1.0f / 147.8f);
        const float gu = __half2float(g.gain_up[goff]) * (1.0f / 147.8f);
        for (int k = 0; k < m; ++k) {
            const float gv = sm_g[warp][lane][k] * gg;
            const float uv = sm_u[warp][lane][k] * gu;
            act[static_cast<size_t>(pair_ids[k]) * a.max_d_ff + row] = tq_act(gv, uv, a.gate_cap, a.up_cap);
        }
    }
}

// Kernel 6: Prompt Tiled Down projection using grouped.Plan (tile = 8, zero host sync!) -> fp32 y [pairs, H].
// Grid: (H / 64, max_items), Block: 128.
extern "C" __global__ void __launch_bounds__(128) tf_ink2_tq_down_prompt(
    const TqLayerArgs a,
    const int* __restrict__ members,
    const int* __restrict__ items,
    const int* __restrict__ counts,
    const int* __restrict__ aq,
    const float* __restrict__ asc,
    const int* __restrict__ azs,
    float* __restrict__ y
) {
    const int item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item + 0];
    const int first = items[3 * item + 1];
    const int m = items[3 * item + 2];
    const int gi = tq_find_group(a, e);
    if (gi < 0) return;
    const TqGroup& g = a.g[gi];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int strip = blockIdx.x * 4 + warp;
    if (strip * 16 >= a.H) return;

    __shared__ uint32_t sm[4][32 * TQ2_TILE_B / 4 + 2];
    __shared__ float sm_y[4][16][TQ_PROMPT_TILE];

    int pair_ids[TQ_PROMPT_TILE];
#pragma unroll
    for (int k = 0; k < TQ_PROMPT_TILE; ++k) {
        pair_ids[k] = (k < m) ? members[first + k] : 0;
    }

    const int el = e - g.ida;
    const int nc = g.d_ff >> 4;
    const int kb_dn = g.kb_dn ? g.kb_dn : g.kb;
    const int TB_dn = tq_tb(kb_dn);
    const uint8_t* Wd = g.w_down + static_cast<size_t>(el) * g.nb_dn + static_cast<size_t>(strip) * nc * TB_dn;

    tq_strip_tile_q8(Wd, aq, asc, azs, pair_ids, m, a.max_d_ff, a.max_d_ff >> 4, sm[warp], sm_y[warp], nc, kb_dn, lane);

    if (lane < 16) {
        const int row = strip * 16 + lane;
        const float gd = __half2float(g.gain_down[static_cast<size_t>(el) * a.H + row]) * (1.0f / 147.8f);
        for (int k = 0; k < m; ++k) {
            y[static_cast<size_t>(pair_ids[k]) * a.H + row] = sm_y[warp][lane][k] * gd;
        }
    }
}
