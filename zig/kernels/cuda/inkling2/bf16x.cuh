// The target head on exactly coded 12-bit BF16 weights (TF_INKLING2_HEAD_BF16X): pico's `bf16x` format.
//
// The format and its reader (raw_off, mad_imm, dec and the predicated tile load ldg below) follow pico by Andy Shu
// (dsgx10 ds41f-4xgx10-switchless/engine/kernels/gemv16.cu), MIT License, Copyright (c) 2026 Andy Shu; licence text
// in LICENSES/pico-MIT.txt. The coder is ours (mini_bf16x.zig), as are the kernels after the reader.
//
// A BF16 weight W [N][K] (N padded to a multiple of 8 with zero rows, K a multiple of 32) in tiles (n8, p): rows
// 8 n8 .. 8 n8 + 7, inputs 32 p .. 32 p + 31. Lane l of a warp owns row 8 n8 + l / 4 and the 8 values j = 0..7 at
// k = 32 p + 16 (j / 4) + 2 (l % 4) + (j & 1) + 8 ((j >> 1) & 1): the B fragments of qmmf's two m16n8k16 steps
// (b0, b1 of the first, then of the second), so one tile's decode is two of qmmf's bf16 lane loads, bit for bit.
// With T = N/8 * K/32 tiles, tile i = n8 * (K/32) + p:
//   [T][256 B]  sign and mantissa bytes (sign << 7 | mantissa): lane l's 8 values at 8 l
//   [T][128 B]  exponent offsets: lane l's u32 at 4 l, nibble j (bits 4 j) value 2 j, nibble 4 + j value 2 j + 1
//   [T] u32     header: (b << 23) | (b << 7), b the tile's least exponent; raw tile r: 0x80000000 | r
//   [R][512 B]  the raw tiles (exponents spanning more than 16 values), from the first multiple of 256 bytes after
//               the headers: lane l's 16 bytes (its 8 values as bf16, j in order) at 16 l
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include "common/qmm_frag.cuh"

namespace ink2x {

__host__ __device__ constexpr size_t raw_off(size_t T) { return (T * 388 + 255) & ~static_cast<size_t>(255); }

// a * M + c as one multiply-add
template <uint32_t M>
__device__ __forceinline__ uint32_t mad_imm(uint32_t a, uint32_t c) {
    uint32_t d;
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "n"(M), "r"(c));
    return d;
}

// A lane's 8 values of a coded tile (s0, s1: their sign-mantissa bytes; e: their exponent offsets; hb: the tile's
// header) -> the lane's 16 raw bytes (4 words of bf16 pairs)
__device__ __forceinline__ uint4 dec(uint32_t s0, uint32_t s1, uint32_t e, uint32_t hb) {
    const uint32_t e2 = e >> 8;
    uint4 o;
    o.x = (__byte_perm(s0, 0, 0x1100) & 0x807F807Fu) | mad_imm<128>(e & 0x000F000Fu, hb);
    o.y = (__byte_perm(s0, 0, 0x3322) & 0x807F807Fu) | mad_imm<8>(e & 0x00F000F0u, hb);
    o.z = (__byte_perm(s1, 0, 0x1100) & 0x807F807Fu) | mad_imm<128>(e2 & 0x000F000Fu, hb);
    o.w = (__byte_perm(s1, 0, 0x3322) & 0x807F807Fu) | mad_imm<8>(e2 & 0x00F000F0u, hb);
    return o;
}

// A lane's load of one tile by the tile's header h: a raw tile's 16 bytes at r, or a coded one's 8 at s and 4 at e
// (x, y; z). Predicated rather than branched (h is warp-uniform). Streamed past L1.
__device__ __forceinline__ uint4 ldg(uint32_t h, const uint8_t* r, const uint8_t* s, const uint8_t* e) {
    uint4 v;
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.lt.s32 p, %4, 0;\n\t"
        "@p ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%5];\n\t"
        "@!p ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%6];\n\t"
        "@!p ld.global.nc.L1::no_allocate.u32 %2, [%7];\n\t}"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(h), "l"(r), "l"(s), "l"(e));
    return v;
}

// The 16 raw bytes of lane `l` of tile i, any lane on its own (headers need not agree across the warp).
__device__ __forceinline__ uint4 lane16(const uint8_t* __restrict__ w, size_t T, size_t i, int l) {
    const uint32_t h = reinterpret_cast<const uint32_t*>(w + T * 384)[i];
    if (static_cast<int>(h) < 0)
        return reinterpret_cast<const uint4*>(w + raw_off(T) + static_cast<size_t>(h & 0x7FFFFFFFu) * 512)[l];
    const uint2 s = reinterpret_cast<const uint2*>(w + i * 256)[l];
    const uint32_t e = reinterpret_cast<const uint32_t*>(w + T * 256 + i * 128)[l];
    return dec(s.x, s.y, e, h);
}

// Every tile back to qmmf's packed bf16 lane order (qmmf.zig packBf16 [npad/64][k/64][8][4][32][4]); a thread a
// lane of a tile. Rows past 8 N8 (npad's padding) are the caller's zeros.
__device__ __forceinline__ void unpack(const uint8_t* __restrict__ w, long long T, int KT, uint2* __restrict__ out) {
    const long long g = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= T * 32) return;
    const long long i = g >> 5;
    const int l = static_cast<int>(g & 31);
    const long long n8 = i / KT;
    const int p = static_cast<int>(i % KT);
    const uint4 v = lane16(w, static_cast<size_t>(T), static_cast<size_t>(i), l);
    const size_t tg = static_cast<size_t>(n8 / 8) * (KT / 2) + p / 2;
    const size_t at = ((tg * 8 + (n8 % 8)) * 4 + 2 * (p % 2)) * 32 + l;
    out[at] = make_uint2(v.x, v.y);
    out[at + 32] = make_uint2(v.z, v.w);
}

// The lazy head's exact8 (ops.cu) on the coded head: row m's 8 columns (lane g holds column g's) through qmmf's bf16
// mma chain from zero, k in order; the same fp32 sums in lanes 0..3 (columns 2t, 2t + 1).
__device__ __forceinline__ void exact8(const uint16_t* __restrict__ xr, const uint8_t* __restrict__ w, size_t T, int KT,
                                       int col, float (&acc)[4]) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
    const size_t row_t = static_cast<size_t>(col / 8) * KT;
    const int l = (col % 8) * 4 + t;
    for (int p = 0; p < KT; ++p) {
        const uint4 b = lane16(w, T, row_t + p, l);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int k0 = 32 * p + 16 * s;
            const uint32_t a0 = g == 0 ? *reinterpret_cast<const uint32_t*>(xr + k0 + 2 * t) : 0u;
            const uint32_t a2 = g == 0 ? *reinterpret_cast<const uint32_t*>(xr + k0 + 2 * t + 8) : 0u;
            qmm_frag::mma(acc, a0, 0u, a2, 0u, s ? b.z : b.x, s ? b.w : b.y);
        }
    }
}

// The head: y [M][N] = x [M][K] (bf16, rows ldx apart) times W^T, M <= 16 MT, every output qmmf's bf16 lane sum
// (one mma chain from zero, k in order), then as `mode` says: 0 fp32 y; 1 fp32 tanh(y / cap) * cap
// (tf_ink2_softcap); 2 fp32 y and bf16 capped rows in out16 (tf_ink2_softcap_bf16).
// 8 warps a block, NT n8 tiles a warp, K in chunks of TC tiles: the chunk's inputs staged in shared memory (double
// buffered, cp.async), the next chunk's tiles loaded to registers while this one's multiply.
template <int MT, int NT, int TC>
struct Head {
    static constexpr int WARPS = 8;
    static constexpr int ROWS = MT * 16;
    static constexpr int ROWB = TC * 64;   // bytes of one staged input row
    static constexpr int CH = ROWB / 16;   // its 16-byte chunks
    static constexpr int STAGE = ROWS * ROWB;
    static constexpr int SMEM = 2 * STAGE;
    static_assert(CH >= 8 && NT * TC <= 32, "chunk shape");
};

template <int MT, int NT, int TC>
__device__ __forceinline__ void head(const uint16_t* __restrict__ x, int ldx, int M, const uint8_t* __restrict__ w,
                                     long long T, int KT, int N8, int N, float* __restrict__ out, float cap, int mode,
                                     __nv_bfloat16* __restrict__ out16) {
    using H = Head<MT, NT, TC>;
    extern __shared__ __align__(128) unsigned char sm[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nb0 = (blockIdx.x * H::WARPS + warp) * NT;
    const int chunks = KT / TC;
    const uint8_t* wexp = w + static_cast<size_t>(T) * 256;
    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(T) * 384);
    const uint8_t* wraw = w + raw_off(static_cast<size_t>(T));
    size_t tile0[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) tile0[j] = static_cast<size_t>(min(nb0 + j, N8 - 1)) * KT;

    auto stage = [&](int c) {
        unsigned char* b = sm + (c & 1) * H::STAGE;
        const uint16_t* src = x + c * TC * 32;
        for (int q = tid; q < H::ROWS * H::CH; q += H::WARPS * 32) {
            const int r = q / H::CH, ch = q % H::CH;
            const bool live = r < M;
            qmm_frag::cp16z(b + r * H::ROWB + ((ch ^ (r & 7)) * 16), live ? src + static_cast<size_t>(r) * ldx + ch * 8 : x, live);
        }
        qmm_frag::commit();
    };
    // lane j * TC + t holds tile (j, t)'s header of a chunk
    auto heads = [&](int c) -> uint32_t {
        if (lane >= NT * TC || c >= chunks) return 0u;
        return hdr[static_cast<size_t>(min(nb0 + lane / TC, N8 - 1)) * KT + c * TC + lane % TC];
    };
    uint4 cur[NT][TC], nxt[NT][TC];
    uint32_t hc = heads(0), hn = heads(1);
    auto load = [&](uint4 (&v)[NT][TC], uint32_t hh, int c) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int t = 0; t < TC; ++t) {
                const uint32_t h = __shfl_sync(0xffffffffu, hh, j * TC + t);
                const size_t i = tile0[j] + c * TC + t;
                v[j][t] = ldg(h, wraw + static_cast<size_t>(h & 0x7FFFFFFFu) * 512 + lane * 16, w + i * 256 + lane * 8,
                              wexp + i * 128 + lane * 4);
            }
    };
    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    stage(0);
    load(cur, hc, 0);
    for (int c = 0; c < chunks; ++c) {
        const bool more = c + 1 < chunks;
        if (more) {
            stage(c + 1);
            load(nxt, hn, c + 1);
        }
        const uint32_t hcur = hc;
        hc = hn;
        hn = heads(c + 2);
        if (more) qmm_frag::wait<1>();
        else qmm_frag::wait<0>();
        __syncthreads();
        const unsigned char* b = sm + (c & 1) * H::STAGE;
#pragma unroll
        for (int t = 0; t < TC; ++t) {
            uint4 bw[NT];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const uint32_t h = __shfl_sync(0xffffffffu, hcur, j * TC + t);
                const uint4 v = cur[j][t];
                bw[j] = static_cast<int>(h) < 0 ? v : dec(v.x, v.y, v.z, h);
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                uint32_t a[MT][4];
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const int r = i * 16 + (lane & 15);
                    const int ch = (2 * t + s) * 2 + (lane >> 4);
                    qmm_frag::ldmatrix4(a[i], b + r * H::ROWB + ((ch ^ (r & 7)) * 16));
                }
#pragma unroll
                for (int j = 0; j < NT; ++j)
#pragma unroll
                    for (int i = 0; i < MT; ++i) qmm_frag::mma(acc[i][j], a[i], s ? bw[j].z : bw[j].x, s ? bw[j].w : bw[j].y);
            }
        }
        __syncthreads();  // every warp done with this stage before the next iteration's copies overwrite it
        if (more) {
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int t = 0; t < TC; ++t) cur[j][t] = nxt[j][t];
        }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        if (nb0 + j >= N8) continue;
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int m = i * 16 + (lane >> 2) + (e >> 1) * 8;
                const int n = (nb0 + j) * 8 + 2 * (lane & 3) + (e & 1);
                if (m >= M || n >= N) continue;
                const float y = acc[i][j][e];
                const size_t at = static_cast<size_t>(m) * N + n;
                if (mode == 1) {
                    out[at] = tanhf(y / cap) * cap;
                } else {
                    out[at] = y;
                    if (mode == 2) out16[at] = __float2bfloat16_rn(tanhf(y / cap) * cap);
                }
            }
    }
}

}  // namespace ink2x
