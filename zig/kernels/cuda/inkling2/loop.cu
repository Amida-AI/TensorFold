// Inkling 2 Mini's loop (inkling2_loop): the cross-pass message mixes and the rank-r gates on the core's inputs.
// C2 stand-in: the arithmetic #4337's Metal loop.metal runs (H3/C2 are other slices); fp32 sums, fixed orders.
#include <cstdint>
#include <cuda_bf16.h>

namespace ink2l {

constexpr int kMaxBlocks = 8;    // finished blocks a mix reads beside the partial state
constexpr int kMaxQueries = 4;   // queries of one mix: a message's q, k, v and mlp, or an input's 1 or 3
constexpr int kMaxGates = 3;     // gates one launch runs: the attention's q, k and v inputs
constexpr int kMaxRank = 128;    // gate rank (config.max_gate_rank)
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float warpSum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The block's sum of v in one order: warp shuffles, then the warps' partials in warp order; every thread gets it.
__device__ __forceinline__ float blockSum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warpSum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < kWarps; ++i) t += sh[i];
    return t;
}

}  // namespace ink2l

using namespace ink2l;

// An attention-residual mix without the norm: sources are the blocks then the partial; queries attend over them.
struct LoopMixArgs {
    const uint16_t* blocks[kMaxBlocks];  // bf16 [rows, H] each
    const void* partial;                 // [rows, H]: fp32 when partial_f32, else bf16
    const float* query[kMaxQueries];     // fp32 [H] each
    float* out;                          // fp32 [nq][rows, H], planes out_stride elements apart
    long long out_stride;
    int n_blocks, partial_f32, nq, rows, H;
    float eps, scale;  // eps: the sources' rms; scale: H^-0.5 on the scores
};

// Per row: each source's 1/rms, each query's softmax over (q . source) / rms * scale, then the fp32 mixes. With
// `inv`, also each mix's unit-norm 1/rms, inv[q][row], summed as the gates' norm sums it (eps_unit their eps).
// With `coef_out` the planes are not written: each query's coefficients go to coef_out[q][row][kMaxBlocks + 1].
__device__ __forceinline__ void loopMixRow(const LoopMixArgs& a, size_t row, float* inv_out = nullptr, float eps_unit = 0.0f,
                                           float* coef_out = nullptr);

extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_mix(const LoopMixArgs a) { loopMixRow(a, blockIdx.x); }

// tf_ink2_loop_mix plus inv [nq][rows]: 1/rms of each mixed row exactly as gate_prep / gate_down form it from the plane
// (TF_INKLING2_PREFILL_GLUE_V2: the prompt gates then read their states and messages once).
extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_mix_inv(const LoopMixArgs a, float* inv, float eps_unit) {
    loopMixRow(a, blockIdx.x, inv, eps_unit);
}

// tf_ink2_loop_mix_inv without the planes: the coefficients instead, coef [nq][rows][kMaxBlocks + 1], for gates that
// rebuild each mixed element from the sources (the same chain, the same fp32 value).
extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_mix_coef(const LoopMixArgs a, float* inv, float eps_unit, float* coef) {
    loopMixRow(a, blockIdx.x, inv, eps_unit, coef);
}

// tf_ink2_loop_mix for several layers at once (blockIdx.y): layer y's queries sit query_step bytes past layer 0's,
// its output planes out_step floats past. Each (row, layer) block does exactly what tf_ink2_loop_mix's would.
extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_mix_layers(const LoopMixArgs a0, long long query_step, long long out_step) {
    LoopMixArgs a = a0;
    for (int q = 0; q < kMaxQueries; ++q)
        if (a.query[q]) a.query[q] = reinterpret_cast<const float*>(reinterpret_cast<const char*>(a.query[q]) + blockIdx.y * query_step);
    a.out = a.out + blockIdx.y * out_step;
    loopMixRow(a, blockIdx.x);
}

__device__ __forceinline__ void loopMixRow(const LoopMixArgs& a, size_t row, float* inv_out, float eps_unit, float* coef_out) {
    __shared__ float sh[kWarps];
    __shared__ float inv[kMaxBlocks + 1];
    __shared__ float coef[kMaxQueries][kMaxBlocks + 1];
    const int H = a.H, S = a.n_blocks + 1;
    auto src = [&](int s, int i) -> float {
        if (s < a.n_blocks) return bf(a.blocks[s][row * H + i]);
        if (a.partial_f32) return static_cast<const float*>(a.partial)[row * H + i];
        return bf(static_cast<const uint16_t*>(a.partial)[row * H + i]);
    };
    for (int s = 0; s < S; ++s) {
        float acc = 0.0f;
        for (int i = threadIdx.x; i < H; i += kThreads) {
            const float v = src(s, i);
            acc = fmaf(v, v, acc);
        }
        const float t = blockSum(acc, sh);
        if (threadIdx.x == 0) inv[s] = rsqrtf(t / static_cast<float>(H) + a.eps);
    }
    __syncthreads();
    for (int q = 0; q < a.nq; ++q) {
        float score[kMaxBlocks + 1];
        for (int s = 0; s < S; ++s) {
            float acc = 0.0f;
            for (int i = threadIdx.x; i < H; i += kThreads) acc = fmaf(a.query[q][i], src(s, i), acc);
            score[s] = blockSum(acc, sh) * inv[s] * a.scale;
        }
        if (threadIdx.x == 0) {
            float m = -INFINITY, l = 0.0f;
            for (int s = 0; s < S; ++s) m = fmaxf(m, score[s]);
            for (int s = 0; s < S; ++s) {
                score[s] = expf(score[s] - m);
                l += score[s];
            }
            for (int s = 0; s < S; ++s) coef[q][s] = (score[s] / l) * inv[s];
        }
    }
    __syncthreads();
    if (coef_out && threadIdx.x < a.nq * S) {
        const int q = threadIdx.x / S, s = threadIdx.x - q * S;
        coef_out[(static_cast<size_t>(q) * a.rows + row) * (kMaxBlocks + 1) + s] = coef[q][s];
    }
    for (int q = 0; q < a.nq; ++q) {
        float* dst = a.out + q * a.out_stride + row * H;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < H; i += kThreads) {
            float u = 0.0f;
            for (int s = 0; s < S; ++s) u = fmaf(coef[q][s], src(s, i), u);
            if (!coef_out) dst[i] = u;
            ss = fmaf(u, u, ss);
        }
        if (inv_out) {
            const float t = rsqrtf(blockSum(ss, sh) / static_cast<float>(H) + eps_unit);
            if (threadIdx.x == 0) inv_out[static_cast<size_t>(q) * a.rows + row] = t;
        }
    }
}

// The gates of one launch: gate g reads state h[g] (fp32 [rows, H]) and message plane slot[g] of msg.
struct LoopGateArgs {
    const float* h[kMaxGates];
    const float* msg;            // fp32 [planes][rows, H]
    long long msg_stride;        // elements between the message planes
    int slot[kMaxGates];
    const uint16_t* down_w[kMaxGates];   // bf16 [rank][2 H]: [state, message]
    const uint16_t* forget[kMaxGates];   // bf16 [H][rank]
    const uint16_t* gain[kMaxGates];     // bf16 [H][rank]
    const uint16_t* norm[kMaxGates];     // bf16 [H]
    uint16_t* down;              // bf16 [gates][rows][rank]
    uint16_t* out;               // bf16 [gates][rows, H], planes out_stride elements apart
    long long out_stride;
    int rows, H, rank;
    float eps_unit, eps;  // eps_unit: the unweighted norms of state and message; eps: the gated output's norm
    float* ys;            // fp32 [gates][rows, H]: the gated rows before their norm
};

// down[g][row] = bf16(W_down [unit(h) bf16, unit(m) bf16]) for gate blockIdx.y of row blockIdx.x; block z takes
// rank rows [8 z, 8 z + 8), one a warp. Every block forms the same norms in the same order.
extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_gate_down(const LoopGateArgs a) {
    extern __shared__ float xs[];  // [2 H]: the normed state, then the normed message, each rounded to bf16
    __shared__ float sh[kWarps];
    const size_t row = blockIdx.x;
    const int g = blockIdx.y, H = a.H;
    const float* h = a.h[g] + row * H;
    const float* m = a.msg + a.slot[g] * a.msg_stride + row * H;
    float sh_acc = 0.0f, sm_acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += kThreads) {
        sh_acc = fmaf(h[i], h[i], sh_acc);
        sm_acc = fmaf(m[i], m[i], sm_acc);
    }
    const float ih = rsqrtf(blockSum(sh_acc, sh) / static_cast<float>(H) + a.eps_unit);
    const float im = rsqrtf(blockSum(sm_acc, sh) / static_cast<float>(H) + a.eps_unit);
    for (int i = threadIdx.x; i < H; i += kThreads) {
        xs[i] = bf(tobf(h[i] * ih));
        xs[H + i] = bf(tobf(m[i] * im));
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int r = blockIdx.z * kWarps + w;
    if (r >= a.rank) return;
    const uint16_t* wr = a.down_w[g] + static_cast<size_t>(r) * 2 * H;
    float acc = 0.0f;
    for (int i = lane; i < 2 * H; i += 32) acc = fmaf(bf(wr[i]), xs[i], acc);
    acc = warpSum(acc);
    if (lane == 0) a.down[(static_cast<size_t>(g) * a.rows + row) * a.rank + r] = tobf(acc);
}

// ys[g][row][i] = (1 - tanh(Wf d)) h + tanh(Wg d) m, d the gate's bf16 down row: kLin outputs a block (z).
constexpr int kLin = 128;
extern "C" __global__ void __launch_bounds__(kLin) tf_ink2_loop_gate_lin(const LoopGateArgs a) {
    __shared__ float dn[kMaxRank];
    const size_t row = blockIdx.x;
    const int g = blockIdx.y, H = a.H, R = a.rank;
    if (threadIdx.x < R) dn[threadIdx.x] = bf(a.down[(static_cast<size_t>(g) * a.rows + row) * R + threadIdx.x]);
    if (threadIdx.x + kLin < R) dn[threadIdx.x + kLin] = bf(a.down[(static_cast<size_t>(g) * a.rows + row) * R + threadIdx.x + kLin]);
    __syncthreads();
    const int i = blockIdx.z * kLin + threadIdx.x;
    if (i >= H) return;
    const uint16_t* wf = a.forget[g] + static_cast<size_t>(i) * R;
    const uint16_t* wg = a.gain[g] + static_cast<size_t>(i) * R;
    float f = 0.0f, gn = 0.0f;
    for (int r = 0; r < R; ++r) {
        f = fmaf(bf(wf[r]), dn[r], f);
        gn = fmaf(bf(wg[r]), dn[r], gn);
    }
    const float* h = a.h[g] + row * H;
    const float* m = a.msg + a.slot[g] * a.msg_stride + row * H;
    a.ys[(static_cast<size_t>(g) * a.rows + row) * H + i] = (1.0f - tanhf(f)) * h[i] + tanhf(gn) * m[i];
}

// out[g][row] = norm * rms(ys[g][row]): the squares summed in the order a 256-thread block strides them.
extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_gate_mix(const LoopGateArgs a) {
    __shared__ float sh[kWarps];
    const size_t row = blockIdx.x;
    const int g = blockIdx.y, H = a.H;
    const float* ys = a.ys + (static_cast<size_t>(g) * a.rows + row) * H;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += kThreads) ss = fmaf(ys[i], ys[i], ss);
    const float inv = rsqrtf(blockSum(ss, sh) / static_cast<float>(H) + a.eps);
    uint16_t* dst = a.out + g * a.out_stride + row * H;
    for (int i = threadIdx.x; i < H; i += kThreads) dst[i] = tobf(bf(a.norm[g][i]) * (ys[i] * inv));
}

// ---- Row-tiled, coalesced gates (bitwise the same as gate_down / gate_lin above: every output keeps its order). ----

// The normed, bf16-rounded [state, message] inputs of gate_down, once per (row, gate): xs[g][row][2H] bf16 into `xs`
// (the ys scratch, free until gate_lin writes it). Same 256-thread strides and block sums as gate_down.
extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_gate_prep(const LoopGateArgs a, uint16_t* xs) {
    __shared__ float sh[kWarps];
    const size_t row = blockIdx.x;
    const int g = blockIdx.y, H = a.H;
    const float* h = a.h[g] + row * H;
    const float* m = a.msg + a.slot[g] * a.msg_stride + row * H;
    float sh_acc = 0.0f, sm_acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += kThreads) {
        sh_acc = fmaf(h[i], h[i], sh_acc);
        sm_acc = fmaf(m[i], m[i], sm_acc);
    }
    const float ih = rsqrtf(blockSum(sh_acc, sh) / static_cast<float>(H) + a.eps_unit);
    const float im = rsqrtf(blockSum(sm_acc, sh) / static_cast<float>(H) + a.eps_unit);
    uint16_t* dst = xs + (static_cast<size_t>(g) * a.rows + row) * 2 * H;
    for (int i = threadIdx.x; i < H; i += kThreads) {
        dst[i] = tobf(h[i] * ih);
        dst[H + i] = tobf(m[i] * im);
    }
}

// down for a tile of kDR rows: warp w owns rank rows [8 w, 8 w + 8); lane l accumulates i = l + 32 k over 2H in ascending
// order as gate_down's warps do (chunks of kDC staged in shared memory with 16-byte loads), then the same XOR tree.
constexpr int kDR = 8;
constexpr int kDK = 8;
constexpr int kDC = 256;
// Each gate's unit-norm inverses from tf_ink2_loop_mix_inv: state h[g][row], message m[g][row].
struct LoopGateInv {
    const float* h[kMaxGates];
    const float* m[kMaxGates];
};

// The messages as tf_ink2_loop_mix_coef left them: bf16 sources (the bank's blocks, then its partial) and coefficients
// coef [slots][rows][kMaxBlocks + 1]; message element i of slot q, row r is the loop mix's chain over the sources.
struct LoopMsgSrc {
    const uint16_t* src[kMaxBlocks + 1];
    const float* coef;
    int n, pad;
};

// MN > 0: the source count as a constant (the bank's 2 in Mini); MN < 0: ms.n at run time.
template <int MN>
__device__ __forceinline__ float msgVal(const LoopMsgSrc& ms, const float* c, size_t at) {
    float u = 0.0f;
    if constexpr (MN > 0) {
#pragma unroll
        for (int s = 0; s < MN; ++s) u = fmaf(c[s], bf(ms.src[s][at]), u);
    } else {
        for (int s = 0; s < ms.n; ++s) u = fmaf(c[s], bf(ms.src[s][at]), u);
    }
    return u;
}

__device__ __forceinline__ void gateDownRows(const LoopGateArgs& a, const uint16_t* xs, const LoopGateInv* gi, const LoopMsgSrc* ms = nullptr);

extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_gate_down_rows(const LoopGateArgs a, const uint16_t* xs) {
    gateDownRows(a, xs, nullptr);
}

// The fused prompt path (xs null) with the norms read, not formed: one pass over h and m, 16-byte loads.
// ms.n > 0: the messages rebuilt from their bf16 sources instead of read from fp32 planes.
extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_gate_down_inv(const LoopGateArgs a, const __grid_constant__ LoopGateInv gi,
                                                                                const __grid_constant__ LoopMsgSrc ms) {
    gateDownRows(a, nullptr, &gi, ms.n > 0 ? &ms : nullptr);
}

__device__ __forceinline__ void gateDownRows(const LoopGateArgs& a, const uint16_t* xs, const LoopGateInv* gi, const LoopMsgSrc* ms) {
    __shared__ __align__(16) uint16_t sx[kDR][kDC];
    __shared__ __align__(16) uint16_t sw[kWarps * kDK][kDC];
    __shared__ float red[kWarps];
    __shared__ float inv[kDR][2];
    // with gi the gate is the fastest grid axis: a row tile's gates run together and share their reads in L2
    const int g = gi ? blockIdx.x : blockIdx.y, H = a.H, R = a.rank, H2 = 2 * H;
    const size_t row0 = static_cast<size_t>(gi ? blockIdx.y : blockIdx.x) * kDR;
    const int nr = min(kDR, a.rows - static_cast<int>(row0));
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int rb = blockIdx.z * kWarps * kDK;  // the block's first rank
    const int nrk = min(kWarps * kDK, R - rb);
    float acc[kDK][kDR];
#pragma unroll
    for (int k = 0; k < kDK; ++k)
#pragma unroll
        for (int j = 0; j < kDR; ++j) acc[k][j] = 0.0f;
    // Prompt-only fusion: normalize inside the down CTA instead of writing/reading BF16 [rows, 2H] through ys.
    if (!xs && gi) {
        if (threadIdx.x < nr) {
            inv[threadIdx.x][0] = gi->h[g][row0 + threadIdx.x];
            inv[threadIdx.x][1] = gi->m[g][row0 + threadIdx.x];
        }
        __syncthreads();
    } else if (!xs) {
        for (int j = 0; j < nr; ++j) {
            const float* h = a.h[g] + (row0 + j) * H;
            const float* m = a.msg + a.slot[g] * a.msg_stride + (row0 + j) * H;
            float sh_acc = 0.0f, sm_acc = 0.0f;
            for (int i = threadIdx.x; i < H; i += kThreads) {
                sh_acc = fmaf(h[i], h[i], sh_acc);
                sm_acc = fmaf(m[i], m[i], sm_acc);
            }
            const float ih = rsqrtf(blockSum(sh_acc, red) / static_cast<float>(H) + a.eps_unit);
            const float im = rsqrtf(blockSum(sm_acc, red) / static_cast<float>(H) + a.eps_unit);
            if (threadIdx.x == 0) { inv[j][0] = ih; inv[j][1] = im; }
        }
        __syncthreads();
    }
    const uint16_t* x0 = xs ? xs + (static_cast<size_t>(g) * a.rows + row0) * H2 : nullptr;
    const uint16_t* w0 = a.down_w[g] + static_cast<size_t>(rb) * H2;
    constexpr int V = kDC / 8;  // uint4 per staged row
    for (int c0 = 0; c0 < H2; c0 += kDC) {
        __syncthreads();
        for (int e = threadIdx.x; e < kDR * V; e += kThreads) {
            const int j = e / V, v = e - j * V;
            if (j < nr && !xs && gi) {
                const int c = c0 + v * 8;  // kDC divides H (gi only when H % 256 == 0): 8 columns all h or all m
                const float sc = inv[j][c < H ? 0 : 1];
                float xv[8];
                if (c >= H && ms) {
                    const size_t at = (row0 + j) * H + (c - H);
                    const float* cm = ms->coef + (static_cast<size_t>(a.slot[g]) * a.rows + row0 + j) * (kMaxBlocks + 1);
#pragma unroll
                    for (int q = 0; q < 8; ++q) xv[q] = 0.0f;
                    for (int s = 0; s < ms->n; ++s) {
                        const uint4 u = *reinterpret_cast<const uint4*>(ms->src[s] + at);
                        const uint32_t wv[4] = {u.x, u.y, u.z, u.w};
                        const float cs = cm[s];
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            xv[2 * q] = fmaf(cs, __uint_as_float(wv[q] << 16), xv[2 * q]);
                            xv[2 * q + 1] = fmaf(cs, __uint_as_float(wv[q] & 0xFFFF0000u), xv[2 * q + 1]);
                        }
                    }
                } else {
                    const float* p = c < H ? a.h[g] + (row0 + j) * H + c : a.msg + a.slot[g] * a.msg_stride + (row0 + j) * H + (c - H);
                    const float4 p0 = *reinterpret_cast<const float4*>(p), p1 = *reinterpret_cast<const float4*>(p + 4);
                    xv[0] = p0.x; xv[1] = p0.y; xv[2] = p0.z; xv[3] = p0.w; xv[4] = p1.x; xv[5] = p1.y; xv[6] = p1.z; xv[7] = p1.w;
                }
                uint32_t pk[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) pk[q] = static_cast<uint32_t>(tobf(xv[2 * q] * sc)) | (static_cast<uint32_t>(tobf(xv[2 * q + 1] * sc)) << 16);
                *reinterpret_cast<uint4*>(&sx[j][v * 8]) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            } else if (j < nr && !xs) {
                const float* h = a.h[g] + (row0 + j) * H;
                const float* m = a.msg + a.slot[g] * a.msg_stride + (row0 + j) * H;
                for (int b = 0; b < 8; ++b) {
                    const int c = c0 + v * 8 + b;
                    sx[j][v * 8 + b] = c < H ? tobf(h[c] * inv[j][0]) : tobf(m[c - H] * inv[j][1]);
                }
            } else {
                uint4 val = make_uint4(0, 0, 0, 0);
                if (j < nr) val = *reinterpret_cast<const uint4*>(x0 + static_cast<size_t>(j) * H2 + c0 + v * 8);
                *reinterpret_cast<uint4*>(&sx[j][v * 8]) = val;
            }
        }
        for (int e = threadIdx.x; e < kWarps * kDK * V; e += kThreads) {
            const int k = e / V, v = e - k * V;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (k < nrk) val = *reinterpret_cast<const uint4*>(w0 + static_cast<size_t>(k) * H2 + c0 + v * 8);
            *reinterpret_cast<uint4*>(&sw[k][v * 8]) = val;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < kDC / 32; ++c) {
            const int i = lane + 32 * c;
            float xv[kDR];
#pragma unroll
            for (int j = 0; j < kDR; ++j) xv[j] = bf(sx[j][i]);
#pragma unroll
            for (int k = 0; k < kDK; ++k) {
                const float wv = bf(sw[w * kDK + k][i]);
#pragma unroll
                for (int j = 0; j < kDR; ++j) acc[k][j] = fmaf(wv, xv[j], acc[k][j]);
            }
        }
    }
    const int r0 = rb + w * kDK;
#pragma unroll
    for (int k = 0; k < kDK; ++k)
#pragma unroll
        for (int j = 0; j < kDR; ++j) {
            const float v = warpSum(acc[k][j]);
            if (lane == 0 && r0 + k < R && j < nr) a.down[(static_cast<size_t>(g) * a.rows + row0 + j) * R + r0 + k] = tobf(v);
        }
}

// gate_lin for a tile of kLR rows: thread t owns output i0 + t with its forget and gain rows in registers (R = 64 only),
// the tile's down rows in shared memory; each output's ascending-rank chain per row, as gate_lin.
constexpr int kLR = 64;
constexpr int kLRank = 64;
struct LinSmem {
    float dn[kLR][kLRank];
    float cm[kLR][kMaxBlocks + 1];
};

template <int MN = 0>
__device__ __forceinline__ void gateLinRows(const LoopGateArgs& a, int g, int tile, LinSmem& sm, const LoopMsgSrc* ms = nullptr);

extern "C" __global__ void __launch_bounds__(kLin) tf_ink2_loop_gate_lin_rows(const LoopGateArgs a) {
    __shared__ LinSmem sm;
    gateLinRows(a, blockIdx.y, blockIdx.x, sm);
}

// gate_lin_rows with the gate the fastest grid axis (x): a tile's gates share their reads in L2; ms.n > 0: the
// messages rebuilt from their bf16 sources.
extern "C" __global__ void __launch_bounds__(kLin) tf_ink2_loop_gate_lin_rows_g(const LoopGateArgs a, const __grid_constant__ LoopMsgSrc ms) {
    __shared__ LinSmem sm;
    if (ms.n == 2) gateLinRows<2>(a, blockIdx.x, blockIdx.y, sm, &ms);
    else if (ms.n > 0) gateLinRows<-1>(a, blockIdx.x, blockIdx.y, sm, &ms);
    else gateLinRows(a, blockIdx.x, blockIdx.y, sm);
}

template <int MN>
__device__ __forceinline__ void gateLinRows(const LoopGateArgs& a, int g, int tile, LinSmem& sm, const LoopMsgSrc* ms) {
    auto& dn = sm.dn;
    auto& cm = sm.cm;
    const int H = a.H;
    const int i = blockIdx.z * kLin + threadIdx.x;
    const size_t row0 = static_cast<size_t>(tile) * kLR;
    const int nr = min(kLR, a.rows - static_cast<int>(row0));
    const uint16_t* dsrc = a.down + (static_cast<size_t>(g) * a.rows + row0) * kLRank;
    for (int e = threadIdx.x; e < nr * kLRank; e += kLin) dn[e / kLRank][e % kLRank] = bf(dsrc[e]);
    if (MN != 0) {
        const float* csrc = ms->coef + (static_cast<size_t>(a.slot[g]) * a.rows + row0) * (kMaxBlocks + 1);
        for (int e = threadIdx.x; e < nr * (kMaxBlocks + 1); e += kLin) cm[e / (kMaxBlocks + 1)][e % (kMaxBlocks + 1)] = csrc[e];
    }
    uint32_t wf[kLRank / 2], wg[kLRank / 2];
    if (i < H) {
        const uint4* pf = reinterpret_cast<const uint4*>(a.forget[g] + static_cast<size_t>(i) * kLRank);
        const uint4* pg = reinterpret_cast<const uint4*>(a.gain[g] + static_cast<size_t>(i) * kLRank);
#pragma unroll
        for (int v = 0; v < kLRank / 8; ++v) {
            const uint4 f = pf[v], q = pg[v];
            wf[4 * v] = f.x; wf[4 * v + 1] = f.y; wf[4 * v + 2] = f.z; wf[4 * v + 3] = f.w;
            wg[4 * v] = q.x; wg[4 * v + 1] = q.y; wg[4 * v + 2] = q.z; wg[4 * v + 3] = q.w;
        }
    }
    __syncthreads();
    if (i >= H) return;
    for (int j = 0; j < nr; ++j) {
        float f = 0.0f, gn = 0.0f;
#pragma unroll
        for (int r = 0; r < kLRank; ++r) {
            const uint32_t pf = wf[r >> 1], pg = wg[r >> 1];
            const float fw = (r & 1) ? __uint_as_float(pf & 0xFFFF0000u) : __uint_as_float(pf << 16);
            const float gw = (r & 1) ? __uint_as_float(pg & 0xFFFF0000u) : __uint_as_float(pg << 16);
            f = fmaf(fw, dn[j][r], f);
            gn = fmaf(gw, dn[j][r], gn);
        }
        const size_t row = row0 + j;
        const float* h = a.h[g] + row * H;
        const float mv = MN != 0 ? msgVal<MN>(*ms, cm[j], row * H + i) : a.msg[a.slot[g] * a.msg_stride + row * H + i];
        a.ys[(static_cast<size_t>(g) * a.rows + row) * H + i] = (1.0f - tanhf(f)) * h[i] + tanhf(gn) * mv;
    }
}

// ---- TF_INKLING2_LOOP_TC: a prompt gate's down, lin and norm in one CTA on bf16 tensor cores (E2: fp32 sums reordered). ----
// A block takes kTR rows of one gate (grid x the gate, y the row tile): the down rows by m16n8k16 over the 2H normed
// [state, message] columns (K split over the warps, partials summed in warp order, rounded to bf16 as gate_down), then
// f = Wf d and g = Wg d by m16n8k16 (K = 64) twice: once for each row's sum of squares, once for the normed bf16 output.
// The state and message rows are read three times; the second and third reads hit L2. No ys plane, no down plane.
// K order inside an mma is free: lane t's operands of k step s are physical columns 16 t + 4 s + {0, 1} (logical 2 t, 2 t + 1)
// and 16 t + 4 s + {2, 3} (logical 2 t + 8, 2 t + 9), so a lane loads 16 consecutive bf16 of a row for four k steps.
constexpr int kTR = 16;
struct GateTcSmem {
    float part[kWarps][kTR][kLRank];          // per-warp down partials
    __align__(16) uint16_t dn[kTR][kLRank + 8];  // the bf16 down rows (padded)
    float cm[kTR][kMaxBlocks + 1];
    float inv[kTR][2];
    float ssw[kWarps][kTR];
    float yinv[kTR];
};

__device__ __forceinline__ void mmaBf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void ld16(uint32_t (&p)[8], const uint16_t* src) {
    const uint4 u0 = *reinterpret_cast<const uint4*>(src), u1 = *reinterpret_cast<const uint4*>(src + 8);
    p[0] = u0.x; p[1] = u0.y; p[2] = u0.z; p[3] = u0.w; p[4] = u1.x; p[5] = u1.y; p[6] = u1.z; p[7] = u1.w;
}

__device__ __forceinline__ uint32_t pack2(float lo, float hi) { return static_cast<uint32_t>(tobf(lo)) | (static_cast<uint32_t>(tobf(hi)) << 16); }

// 16 consecutive values of row `row` at physical column c (0 <= c < 2H, a 16-column run all state or all message),
// normed (and rounded to bf16 pairs) as gate_down_inv stages them; rows past the tile are zero.
template <int MN>
__device__ __forceinline__ void stageX(uint32_t (&p)[8], const LoopGateArgs& a, const LoopMsgSrc& ms, const GateTcSmem& sm, int g,
                                       size_t row0, int j, int nr, int c) {
    const int H = a.H;
    if (j >= nr) {
#pragma unroll
        for (int q = 0; q < 8; ++q) p[q] = 0u;
        return;
    }
    const size_t row = row0 + j;
    float xv[16];
    float sc;
    if (c < H) {
        sc = sm.inv[j][0];
        const float4* hp = reinterpret_cast<const float4*>(a.h[g] + row * H + c);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 v = hp[q];
            xv[4 * q] = v.x; xv[4 * q + 1] = v.y; xv[4 * q + 2] = v.z; xv[4 * q + 3] = v.w;
        }
    } else {
        sc = sm.inv[j][1];
        const size_t at = row * H + (c - H);
#pragma unroll
        for (int q = 0; q < 16; ++q) xv[q] = 0.0f;
        const int n = MN > 0 ? MN : ms.n;
#pragma unroll
        for (int s = 0; s < (MN > 0 ? MN : kMaxBlocks + 1); ++s) {
            if (MN <= 0 && s >= n) break;
            uint32_t w[8];
            ld16(w, ms.src[s] + at);
            const float cs = sm.cm[j][s];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                xv[2 * q] = fmaf(cs, __uint_as_float(w[q] << 16), xv[2 * q]);
                xv[2 * q + 1] = fmaf(cs, __uint_as_float(w[q] & 0xFFFF0000u), xv[2 * q + 1]);
            }
        }
    }
#pragma unroll
    for (int q = 0; q < 8; ++q) p[q] = pack2(xv[2 * q] * sc, xv[2 * q + 1] * sc);
}

// The gated row values of columns (col, col + 1) of tile row j given f, g pairs; zero past the tile.
template <int MN>
__device__ __forceinline__ void gatedPair(float (&y)[2], const LoopGateArgs& a, const LoopMsgSrc& ms, const GateTcSmem& sm, int g,
                                          size_t row0, int j, int nr, int col, float f0, float f1, float g0, float g1) {
    if (j >= nr) { y[0] = y[1] = 0.0f; return; }
    const size_t row = row0 + j;
    const int H = a.H;
    const float2 hv = *reinterpret_cast<const float2*>(a.h[g] + row * H + col);
    float m0 = 0.0f, m1 = 0.0f;
    const int n = MN > 0 ? MN : ms.n;
#pragma unroll
    for (int s = 0; s < (MN > 0 ? MN : kMaxBlocks + 1); ++s) {
        if (MN <= 0 && s >= n) break;
        const uint32_t w = *reinterpret_cast<const uint32_t*>(ms.src[s] + row * H + col);
        const float cs = sm.cm[j][s];
        m0 = fmaf(cs, __uint_as_float(w << 16), m0);
        m1 = fmaf(cs, __uint_as_float(w & 0xFFFF0000u), m1);
    }
    y[0] = (1.0f - tanhf(f0)) * hv.x + tanhf(g0) * m0;
    y[1] = (1.0f - tanhf(f1)) * hv.y + tanhf(g1) * m1;
}

template <int MN>
__device__ __forceinline__ void gateTc(const LoopGateArgs& a, const LoopGateInv& gi, const LoopMsgSrc& ms, GateTcSmem& sm) {
    const int g = blockIdx.x, H = a.H, H2 = 2 * H;
    const size_t row0 = static_cast<size_t>(blockIdx.y) * kTR;
    const int nr = min(kTR, a.rows - static_cast<int>(row0));
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, gq = lane >> 2, t = lane & 3;
    if (threadIdx.x < kTR) {
        const int j = threadIdx.x;
        sm.inv[j][0] = j < nr ? gi.h[g][row0 + j] : 0.0f;
        sm.inv[j][1] = j < nr ? gi.m[g][row0 + j] : 0.0f;
    }
    {
        const float* csrc = ms.coef + (static_cast<size_t>(a.slot[g]) * a.rows + row0) * (kMaxBlocks + 1);
        for (int e = threadIdx.x; e < kTR * (kMaxBlocks + 1); e += kThreads) {
            const int j = e / (kMaxBlocks + 1);
            sm.cm[j][e % (kMaxBlocks + 1)] = j < nr ? csrc[e] : 0.0f;
        }
    }
    __syncthreads();
    // down: warp w takes 64-column groups w, w + 8, ...
    {
        float acc[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[n][q] = 0.0f;
        const uint16_t* wd = a.down_w[g];
        for (int grp = w; grp < H2 / 64; grp += kWarps) {
            const int c = grp * 64 + 16 * t;
            uint32_t xl[8], xh[8];
            stageX<MN>(xl, a, ms, sm, g, row0, gq, nr, c);
            stageX<MN>(xh, a, ms, sm, g, row0, gq + 8, nr, c);
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                uint32_t b[8];
                ld16(b, wd + static_cast<size_t>(8 * n + gq) * H2 + c);
#pragma unroll
                for (int s = 0; s < 4; ++s) mmaBf16(acc[n], xl[2 * s], xh[2 * s], xl[2 * s + 1], xh[2 * s + 1], b[2 * s], b[2 * s + 1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            sm.part[w][gq][8 * n + 2 * t] = acc[n][0];
            sm.part[w][gq][8 * n + 2 * t + 1] = acc[n][1];
            sm.part[w][gq + 8][8 * n + 2 * t] = acc[n][2];
            sm.part[w][gq + 8][8 * n + 2 * t + 1] = acc[n][3];
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < kTR * kLRank; e += kThreads) {
        const int j = e / kLRank, r = e % kLRank;
        float v = 0.0f;
#pragma unroll
        for (int q = 0; q < kWarps; ++q) v += sm.part[q][j][r];
        sm.dn[j][r] = tobf(v);
    }
    __syncthreads();
    uint32_t dl[8], dh[8];
    ld16(dl, &sm.dn[gq][16 * t]);
    ld16(dh, &sm.dn[gq + 8][16 * t]);
    const uint16_t* wf = a.forget[g];
    const uint16_t* wg = a.gain[g];
    // lin twice: pass 0 sums each row's squares, pass 1 writes norm * ys * inv
    for (int pass = 0; pass < 2; ++pass) {
        float ss_lo = 0.0f, ss_hi = 0.0f;
        const float il = pass ? sm.yinv[gq] : 0.0f, ih = pass ? sm.yinv[gq + 8] : 0.0f;
        for (int cc = w; cc < H / 32; cc += kWarps) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int n0 = cc * 32 + 8 * n;
                uint32_t bf_[8], bg_[8];
                ld16(bf_, wf + static_cast<size_t>(n0 + gq) * kLRank + 16 * t);
                ld16(bg_, wg + static_cast<size_t>(n0 + gq) * kLRank + 16 * t);
                float f[4] = {0.0f, 0.0f, 0.0f, 0.0f}, gn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    mmaBf16(f, dl[2 * s], dh[2 * s], dl[2 * s + 1], dh[2 * s + 1], bf_[2 * s], bf_[2 * s + 1]);
                    mmaBf16(gn, dl[2 * s], dh[2 * s], dl[2 * s + 1], dh[2 * s + 1], bg_[2 * s], bg_[2 * s + 1]);
                }
                const int col = n0 + 2 * t;
                float yl[2], yh[2];
                gatedPair<MN>(yl, a, ms, sm, g, row0, gq, nr, col, f[0], f[1], gn[0], gn[1]);
                gatedPair<MN>(yh, a, ms, sm, g, row0, gq + 8, nr, col, f[2], f[3], gn[2], gn[3]);
                if (!pass) {
                    ss_lo = fmaf(yl[0], yl[0], ss_lo); ss_lo = fmaf(yl[1], yl[1], ss_lo);
                    ss_hi = fmaf(yh[0], yh[0], ss_hi); ss_hi = fmaf(yh[1], yh[1], ss_hi);
                } else {
                    const uint32_t nw = *reinterpret_cast<const uint32_t*>(a.norm[g] + col);
                    const float n0f = __uint_as_float(nw << 16), n1f = __uint_as_float(nw & 0xFFFF0000u);
                    uint16_t* dst = a.out + g * a.out_stride;
                    if (gq < nr) *reinterpret_cast<uint32_t*>(dst + (row0 + gq) * H + col) = pack2(n0f * (yl[0] * il), n1f * (yl[1] * il));
                    if (gq + 8 < nr) *reinterpret_cast<uint32_t*>(dst + (row0 + gq + 8) * H + col) = pack2(n0f * (yh[0] * ih), n1f * (yh[1] * ih));
                }
            }
        }
        if (!pass) {
            ss_lo += __shfl_xor_sync(0xffffffffu, ss_lo, 1);
            ss_lo += __shfl_xor_sync(0xffffffffu, ss_lo, 2);
            ss_hi += __shfl_xor_sync(0xffffffffu, ss_hi, 1);
            ss_hi += __shfl_xor_sync(0xffffffffu, ss_hi, 2);
            if (t == 0) { sm.ssw[w][gq] = ss_lo; sm.ssw[w][gq + 8] = ss_hi; }
            __syncthreads();
            if (threadIdx.x < kTR) {
                float v = 0.0f;
                for (int q = 0; q < kWarps; ++q) v += sm.ssw[q][threadIdx.x];
                sm.yinv[threadIdx.x] = rsqrtf(v / static_cast<float>(H) + a.eps);
            }
            __syncthreads();
        }
    }
}

// Prompt gates with TF_INKLING2_LOOP_TC (rank 64, H % 64 == 0, messages from the bank's sources: ms.n > 0).
extern "C" __global__ void __launch_bounds__(kThreads, 2) tf_ink2_loop_gate_tc(const LoopGateArgs a, const __grid_constant__ LoopGateInv gi,
                                                                             const __grid_constant__ LoopMsgSrc ms) {
    __shared__ GateTcSmem sm;
    if (ms.n == 2) gateTc<2>(a, gi, ms, sm);
    else gateTc<-1>(a, gi, ms, sm);
}

// tf_ink2_loop_gate_tc bounded at one CTA an SM: the same code and sums, registers uncapped (no spill at 128).
extern "C" __global__ void __launch_bounds__(kThreads, 1) tf_ink2_loop_gate_tc_r1(const LoopGateArgs a, const __grid_constant__ LoopGateInv gi,
                                                                                const __grid_constant__ LoopMsgSrc ms) {
    __shared__ GateTcSmem sm;
    if (ms.n == 2) gateTc<2>(a, gi, ms, sm);
    else gateTc<-1>(a, gi, ms, sm);
}
