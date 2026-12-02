// Inkling 2 global-layer prompt attention: 128 (row, head) pairs share each K/V tile, with the split path's bits.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "common/fp_pairs.cuh"
#include "common/qmm_frag.cuh"

namespace ink2p {

constexpr int kDim = 128;
constexpr int kExtent = 1024;
constexpr int kKeys = 64;
constexpr int kSub = 1024;
constexpr int kWarps = 8;
constexpr int kPairs = kWarps * 16;
constexpr int kThreads = kWarps * 32;
constexpr int kStages = 3;
constexpr int kTile = kKeys * kDim;  // halves in a K or V tile: [key][128], 16-byte pieces swizzled by key
constexpr int kStage = 2 * kTile;    // a stage: its K tile, then its V tile
constexpr float kLog2e = 1.4426950408889634f;

struct Seg {
    int row0;
    int n;
    int p0;
    int pad;
    long long off;
};

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

__device__ __forceinline__ uint32_t pack(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void fold(float& mm, float& ll, float m, float l, float& a, float& b) {
    const float mn = fmaxf(mm, m);
    a = exp2f(mm - mn);
    b = exp2f(m - mn);
    ll = __fadd_rn(__fmul_rn(ll, a), __fmul_rn(l, b));
    mm = mn;
}

__device__ __forceinline__ float scaled(float o, float a, float p, float b) {
    return __fadd_rn(__fmul_rn(o, a), __fmul_rn(p, b));
}

__device__ __forceinline__ float fp8f(uint32_t byte) {
    __nv_fp8_e4m3 c;
    c.__x = static_cast<__nv_fp8_storage_t>(byte);
    return static_cast<float>(c);
}

// Eight e4m3 codes times their row's scale, each rounded to bf16 (attention.cu's deq8).
__device__ __forceinline__ uint4 deq8(uint2 c, float sc) {
    uint32_t w[4];
    const uint32_t in[2] = {c.x, c.y};
    for (int i = 0; i < 4; ++i) {
        const uint32_t word = in[i >> 1] >> ((i & 1) * 16);
        w[i] = pack(tobf(fp8f(word & 0xff) * sc), tobf(fp8f((word >> 8) & 0xff) * sc));
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// Pairwise native e4m3 -> bf16x2 -> fp32 * sc -> bf16x2: reproduces deq8 bit for bit on all finite e4m3 codes.
__device__ __forceinline__ uint4 deq8_fast(uint2 c, float sc) {
    uint32_t w[4];
    const uint32_t in[2] = {c.x, c.y};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t word = in[i >> 1] >> ((i & 1) * 16);
#if TF_FP_NATIVE
        const uint32_t pair = tf_common::e4m3x2(word);
#else
        const uint32_t pair = tf_common::fp8pair(word);
#endif
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pair));
        const __nv_bfloat162 r = __floats2bfloat162_rn(f.x * sc, f.y * sc);
        w[i] = *reinterpret_cast<const uint32_t*>(&r);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// The half offset of a tile's 16-byte piece `c` (dims 8c..8c+7) of key `key`: pieces XOR-swizzled by key & 7.
__device__ __forceinline__ int piece(int key, int c) { return key * kDim + ((c ^ (key & 7)) << 3); }

// P4a SMEM layout for async raw fp8 staging inside the 96 KiB dynamic smem:
//   [0, 32 KiB): active bf16 K (16 KiB) + V (16 KiB) tiles
//   [32 KiB, 80 KiB): 3 raw fp8 stages, each 16 KiB (8 KiB K + 8 KiB V)
//   [80 KiB, 81.5 KiB): 3 scale stages, each 512 B (64 float K + 64 float V)
constexpr int kRawTileBytes = kKeys * kDim;       // 8192 bytes
constexpr int kRawStageBytes = 2 * kRawTileBytes; // 16384 bytes

__device__ __forceinline__ void loadRaw8(uint16_t* smem, int st, const uint16_t* __restrict__ kc,
                                         const uint16_t* __restrict__ vc, size_t head_base, int ring, int kt,
                                         int k_lo, int k_hi, const float* __restrict__ ksc,
                                         const float* __restrict__ vsc, int nst = kStages) {
    uint8_t* raw = reinterpret_cast<uint8_t*>(smem + kStage) + st * kRawStageBytes;
    uint8_t* rk = raw;
    uint8_t* rv = raw + kRawTileBytes;
    float* sc_buf = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(smem + kStage) + nst * kRawStageBytes) + st * 2 * kKeys;
    const size_t slot0 = static_cast<size_t>(kt % ring);
    const uint8_t* k8 = reinterpret_cast<const uint8_t*>(kc);
    const uint8_t* v8 = reinterpret_cast<const uint8_t*>(vc);
    for (int e = threadIdx.x; e < kKeys * (kDim / 16); e += kThreads) {
        const int key = e >> 3, col = (e & 7) * 16;
        const int kp = kt + key;
        const bool in = kp >= k_lo && kp <= k_hi;
        const size_t at = in ? head_base + (slot0 + key) * kDim + col : head_base;
        tf_common::cp16z(rk + key * kDim + col, k8 + at, in);
        tf_common::cp16z(rv + key * kDim + col, v8 + at, in);
    }
    if (threadIdx.x < kKeys) {
        const int key = threadIdx.x;
        const int kp = kt + key;
        const bool in = kp >= k_lo && kp <= k_hi;
        const size_t sidx = (head_base + (slot0 + key) * kDim) / kDim;
        sc_buf[key] = in ? ksc[sidx] : 0.0f;
        sc_buf[kKeys + key] = in ? vsc[sidx] : 0.0f;
    }
    tf_common::cp_commit();
}

__device__ __forceinline__ void deqRaw8(uint16_t* smem, int st, int nst = kStages) {
    uint16_t* ks = smem;
    uint16_t* vs = smem + kTile;
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(smem + kStage) + st * kRawStageBytes;
    const uint8_t* rk = raw;
    const uint8_t* rv = raw + kRawTileBytes;
    const float* sc_buf = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(smem + kStage) + nst * kRawStageBytes) + st * 2 * kKeys;
    for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += kThreads) {
        const int key = e >> 4, c = e & 15, col = c * 8;
        const uint2 kc2 = *reinterpret_cast<const uint2*>(rk + key * kDim + col);
        const uint2 vc2 = *reinterpret_cast<const uint2*>(rv + key * kDim + col);
        *reinterpret_cast<uint4*>(ks + piece(key, c)) = deq8_fast(kc2, sc_buf[key]);
        *reinterpret_cast<uint4*>(vs + piece(key, c)) = deq8_fast(vc2, sc_buf[kKeys + key]);
    }
}

// The K/V tile load: keys kt..kt+63 of a key head into the stage's bf16 tiles, zeros outside [k_lo, k_hi] (async;
// KV8: fp8 codes dequantized and stored in place, the group committed empty so the stage count stays the same).
template <bool KV8>
__device__ __forceinline__ void loadTile(uint16_t* ks, uint16_t* vs, const uint16_t* __restrict__ kc,
                                         const uint16_t* __restrict__ vc, size_t head_base, int ring, int kt,
                                         int k_lo, int k_hi, const float* __restrict__ ksc,
                                         const float* __restrict__ vsc) {
    const size_t slot0 = static_cast<size_t>(kt % ring);
    for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += kThreads) {
        const int key = e >> 4, col = (e & 15) * 8;
        const int kp = kt + key;
        const bool in = kp >= k_lo && kp <= k_hi;
        const size_t at = in ? head_base + (slot0 + key) * kDim + col : head_base;
        if constexpr (KV8) {
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (in) {
                kv = deq8(*reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(kc) + at), ksc[at / kDim]);
                vv = deq8(*reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(vc) + at), vsc[at / kDim]);
            }
            *reinterpret_cast<uint4*>(ks + piece(key, e & 15)) = kv;
            *reinterpret_cast<uint4*>(vs + piece(key, e & 15)) = vv;
        } else {
            tf_common::cp16z(ks + piece(key, e & 15), kc + at, in);
            tf_common::cp16z(vs + piece(key, e & 15), vc + at, in);
        }
    }
    tf_common::cp_commit();
}

// V2 over fp8 caches (REL && ASYNC8): two raw stages, and each warp's 16 Q rows in shared memory after the scales
// (swizzled like the K/V tiles), read per 16-dim step with ldmatrix: 32 registers a thread fewer than Q fragments.
constexpr int kQStages = 2;
constexpr int kQByte = kStage * 2 + kQStages * kRawStageBytes + kQStages * 2 * kKeys * 4;
constexpr int kQSharedBytes = kQByte + kPairs * kDim * 2;  // 99,328 bytes

// A block's pair slots. Slot m is row m / group, head m % group; V2's global launches (STRIP): 8-row strips, a
// strip's slots head-major (slot 8h + r of strip k is row 8k + r, head h), rows past the segment idle; blocks and warps
// start at multiples of 8 slots, so a warp's MMA rows g and g + 8 are one row (two heads) or rows 8 apart,
// warp-uniformly, and their biases share proj columns. A pair's sums do not depend on its block or warp (keys outside its rows are exact
// no-ops), so the order changes no bit.
template <bool STRIP>
__device__ __forceinline__ void slotPair(int m, int group, int n, int slots, int& lr, int& hh, bool& ok) {
    if constexpr (STRIP) {
        const int strip = m / (8 * group), within = m - strip * 8 * group;
        lr = strip * 8 + (within & 7);
        hh = within >> 3;
        ok = m < slots && lr < n;
    } else {
        lr = m / group;
        hh = m % group;
        ok = m < slots;
    }
    if (!ok) lr = hh = 0;
}

template <bool STRIP>
__device__ __forceinline__ int slotCount(int n, int group) { return STRIP ? (n + 7) / 8 * 8 * group : n * group; }

// The first and last rows of slots a..b (a a multiple of 8 when STRIP: whole strips), clamped to the segment.
template <bool STRIP>
__device__ __forceinline__ void slotRows(int a, int b, int group, int n, int& lo, int& hi) {
    if constexpr (STRIP) {
        lo = a / (8 * group) * 8;
        hi = min(b / (8 * group) * 8 + 7, n - 1);
    } else {
        lo = a / group;
        hi = b / group;
    }
}

// A warp's 16 pair slots w0.. of Q into its shared rows (zeros past the segment), in the kernel's slot order.
template <bool STRIP>
__device__ __forceinline__ void stageQ(uint16_t* qs, const uint16_t* __restrict__ q, const Seg& s, int w0, int slots,
                                       int group, int heads, int kvh, int lane) {
    for (int e = lane; e < 16 * (kDim / 8); e += 32) {
        const int row = e >> 4, c = e & 15;
        int lr, hh;
        bool ok;
        slotPair<STRIP>(w0 + row, group, s.n, slots, lr, hh, ok);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (ok) {
            const size_t pr = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + hh;
            v = *reinterpret_cast<const uint4*>(q + pr * kDim + c * 8);
        }
        *reinterpret_cast<uint4*>(qs + piece(row, c)) = v;
    }
    __syncwarp();
}

// sc[j] = Q K^T for the tile's keys 8j..8j+7, each sc[j] summed over the 16-dim steps in order (as the fragment loop).
__device__ __forceinline__ void qkShared(float (&sc)[8][4], const uint16_t* qs, const uint16_t* ks, int lane) {
    const int q_row = (lane & 7) + ((lane >> 3) & 1) * 8, q_pc = lane >> 4;
    const int k_row = lane & 7, k_pc = lane >> 3;
#pragma unroll
    for (int j = 0; j < 8; ++j) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; k += 2) {
        uint32_t a0[4], a1[4];
        qmm_frag::ldmatrix4(a0, tf_common::smem(qs + piece(q_row, 2 * k + q_pc)));
        qmm_frag::ldmatrix4(a1, tf_common::smem(qs + piece(q_row, 2 * k + 2 + q_pc)));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t b[4];
            qmm_frag::ldmatrix4(b, tf_common::smem(ks + piece(8 * j + k_row, 2 * k + k_pc)));
            qmm_frag::mma(sc[j], a0[0], a0[1], a0[2], a0[3], b[0], b[1]);
            qmm_frag::mma(sc[j], a1[0], a1[1], a1[2], a1[3], b[2], b[3]);
        }
    }
}

// The keys' relative bias in-kernel (TF_INKLING2_PROMPT_ATTN_V2): a (row, head)'s 16 rel taps and the layer's
// rel_logits_proj transposed to [1024][16] (`pt`, tf_ink2_proj_t), the bias at distance d tf_ink2_rel_table's bits:
// bf16 of the fp32 fma chain over the taps in order from 0. No [rows, heads, 1024] table.
constexpr int kRel = 16;

__device__ __forceinline__ void relTaps(float (&r)[kRel], const uint16_t* __restrict__ rel, size_t rh, bool ok) {
    uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
    if (ok) {
        const uint4* p = reinterpret_cast<const uint4*>(rel + rh * kRel);
        a = __ldg(p);
        b = __ldg(p + 1);
    }
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        r[2 * i] = __uint_as_float(w[i] << 16);
        r[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

// Four keys' biases (distances d[0..3], clamped into the table; the caller masks), their loads first and the four
// chains interleaved: no branch, so a tile's biases overlap instead of each waiting out its load and its 16 fmas.
__device__ __forceinline__ void relBias4(const float (&r)[kRel], const uint16_t* __restrict__ pt, const int (&d)[4],
                                         float (&b)[4]) {
    uint32_t w[4][8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4* p = reinterpret_cast<const uint4*>(pt + min(max(d[k], 0), kExtent - 1) * kRel);
        const uint4 x = __ldg(p), y = __ldg(p + 1);
        w[k][0] = x.x; w[k][1] = x.y; w[k][2] = x.z; w[k][3] = x.w;
        w[k][4] = y.x; w[k][5] = y.y; w[k][6] = y.z; w[k][7] = y.w;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[k] = __fmaf_rn(r[2 * i], __uint_as_float(w[k][i] << 16), acc[k]);
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[k] = __fmaf_rn(r[2 * i + 1], __uint_as_float(w[k][i] & 0xffff0000u), acc[k]);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) b[k] = bf(tobf(acc[k]));
}

// A tile's biases in V2's global slot order: pair 1 (MMA row g + 8) sits SH * 8 rows after pair 0, so its keys' distances
// at key group j are pair 0's at group j - SH. Column group c (distances base - 8c - h, h = 0, 1) is loaded once and
// serves pair 0's keys 8c + 2t + h and pair 1's 8(c + SH) + 2t + h: four fma chains, interleaved, a load of 2 columns.
// apply(i, j, h, bias) takes each bias (clamped distances; the caller masks).
template <int SH, typename Apply>
__device__ __forceinline__ void relBiasTile(const float (&r0)[kRel], const float (&r1)[kRel], const uint16_t* __restrict__ pt, int base,
                                            Apply apply) {
#pragma unroll
    for (int c = -SH; c < 8; ++c) {
        uint32_t w[2][8];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4* p = reinterpret_cast<const uint4*>(pt + min(max(base - 8 * c - h, 0), kExtent - 1) * kRel);
            const uint4 x = __ldg(p), y = __ldg(p + 1);
            w[h][0] = x.x; w[h][1] = x.y; w[h][2] = x.z; w[h][3] = x.w;
            w[h][4] = y.x; w[h][5] = y.y; w[h][6] = y.z; w[h][7] = y.w;
        }
        const bool p0 = c >= 0, p1 = c + SH < 8;
        float a[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};  // [pair][h]
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float lo = __uint_as_float(w[h][i] << 16), hi = __uint_as_float(w[h][i] & 0xffff0000u);
                if (p0) a[0][h] = __fmaf_rn(r0[2 * i + 1], hi, __fmaf_rn(r0[2 * i], lo, a[0][h]));
                if (p1) a[1][h] = __fmaf_rn(r1[2 * i + 1], hi, __fmaf_rn(r1[2 * i], lo, a[1][h]));
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (p0) apply(0, c, h, bf(tobf(a[0][h])));
            if (p1) apply(1, c + SH, h, bf(tobf(a[1][h])));
        }
    }
}

// A block's prompt pairs (tile of kPairs pairs, key head, chunk).
template <bool KV8, bool ASYNC8 = false, bool REL = false>
__device__ __forceinline__ void promptTile(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                           const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                           const Seg* __restrict__ segs, float* __restrict__ part_o,
                                           float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                                           int chunk, int c0, int chunks, float scale, uint16_t* smem,
                                           const float* __restrict__ ksc, const float* __restrict__ vsc,
                                           const uint16_t* __restrict__ pt = nullptr) {
    constexpr bool QS = REL && ASYNC8;
    constexpr int NS = QS ? kQStages : kStages;
    const Seg s = segs[0];
    const int group = heads / kv_heads;
    const int total = slotCount<REL>(s.n, group);
    const int m0 = static_cast<int>(blockIdx.x) * kPairs;
    if (m0 >= total) return;
    int row_lo, row_hi;
    slotRows<REL>(m0, min(m0 + kPairs - 1, total - 1), group, s.n, row_lo, row_hi);
    const int tile_hi = s.p0 + row_hi;
    const int kvh = blockIdx.y;
    const int c = c0 + static_cast<int>(blockIdx.z);
    const int b_lo = c * chunk, b_hi = b_lo + chunk - 1;
    if (b_lo > tile_hi) return;
    const int k_hi = min(b_hi, tile_hi);
    const int n_tiles = (k_hi - b_lo) / kKeys + 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int w0 = m0 + warp * 16;
    const bool busy = w0 < total;
    int wr_lo = 0, wr_hi = 0;
    if (busy) slotRows<REL>(w0, min(w0 + 15, total - 1), group, s.n, wr_lo, wr_hi);
    const bool full = w0 + 15 < total && (!REL || (w0 + 8) / (8 * group) * 8 + 7 < s.n);  // all 16 slots live
    const int w_first = s.p0 + wr_lo, w_last = s.p0 + wr_hi;
    const bool d8 = REL && (w0 + 8) / (8 * group) != w0 / (8 * group);  // V2: pair 1 eight rows after pair 0
    int pos[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[QS ? 1 : 8][4];
    for (int i = 0; i < 2; ++i) {
        int lr, hh;
        slotPair<REL>(w0 + g + i * 8, group, s.n, total, lr, hh, ok[i]);
        pos[i] = ok[i] ? s.p0 + lr : -1;
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + hh;
    }
    uint16_t* qs = smem + kQByte / 2 + warp * 16 * kDim;
    if constexpr (QS) {
        stageQ<true>(qs, q, s, w0, total, group, heads, kvh, lane);
    } else {
        for (int k = 0; k < 8; ++k) {
            for (int i = 0; i < 2; ++i) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(q + prow[i] * kDim + 16 * k + 2 * t);
                qa[k][i] = ok[i] ? src[0] : 0u;
                qa[k][i + 2] = ok[i] ? src[4] : 0u;
            }
        }
    }
    float acc[16][4];
    float m[2], l[2];
    float O[16][4];
    float M[2] = {-INFINITY, -INFINITY}, L[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) O[n][0] = O[n][1] = O[n][2] = O[n][3] = 0.0f;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    // ldmatrix lanes: K rows 8j + (lane & 7), pieces 2k + lane / 8; V rows 16u + lane % 16, pieces n + lane / 16
    const int k_row = lane & 7, k_pc = lane >> 3;
    const int v_row = lane & 15, v_pc = lane >> 4;
    const uint16_t* k16 = kc;
    const uint16_t* v16 = vc;
    for (int st = 0; st < NS - 1; ++st) {
        if (st < n_tiles) {
            if constexpr (ASYNC8) loadRaw8(smem, st, k16, v16, head_base, ring, b_lo + st * kKeys, b_lo, k_hi, ksc, vsc, NS);
            else loadTile<KV8>(smem + st * kStage, smem + st * kStage + kTile, k16, v16, head_base, ring, b_lo + st * kKeys, b_lo, k_hi, ksc, vsc);
        } else tf_common::cp_commit();
    }
    for (int it = 0; it < n_tiles; ++it) {
        const int kt = b_lo + it * kKeys;
        const int s_lo = b_lo + (it / (kSub / kKeys)) * kSub, s_hi = s_lo + kSub - 1;
        if (it % (kSub / kKeys) == 0) {
            for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
            m[0] = m[1] = -INFINITY;
            l[0] = l[1] = 0.0f;
        }
        tf_common::cp_wait<NS - 2>();
        __syncthreads();  // tile `it` is in; every warp is past tile it-1, whose stage the next load takes
        if constexpr (ASYNC8) {
            deqRaw8(smem, it % NS, NS);
            __syncthreads();
            if (it + NS - 1 < n_tiles) loadRaw8(smem, (it + NS - 1) % NS, k16, v16, head_base, ring, kt + (NS - 1) * kKeys, b_lo, k_hi, ksc, vsc, NS);
            else tf_common::cp_commit();
        } else {
            if (it + NS - 1 < n_tiles) {
                uint16_t* nx = smem + ((it + NS - 1) % NS) * kStage;
                loadTile<KV8>(nx, nx + kTile, k16, v16, head_base, ring, kt + (NS - 1) * kKeys, b_lo, k_hi, ksc, vsc);
            } else {
                tf_common::cp_commit();
            }
        }
        const uint16_t* ks = ASYNC8 ? smem : smem + (it % NS) * kStage;
        const uint16_t* vs = ks + kTile;
        if (busy && kt <= w_last) {  // a tile past all of a warp's rows is an exact no-op
            float sc[8][4];
            if constexpr (QS) {
                qkShared(sc, qs, ks, lane);
            } else {
                for (int j = 0; j < 8; ++j) {
                    sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                    for (int k = 0; k < 8; k += 2) {
                        uint32_t b[4];
                        qmm_frag::ldmatrix4(b, tf_common::smem(ks + piece(8 * j + k_row, 2 * k + k_pc)));
                        qmm_frag::mma(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                        qmm_frag::mma(sc[j], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
                    }
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            if (full && kt + kKeys - 1 + kExtent <= w_first) {  // every key live, every bias 0
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const float bias = 0.0f;
                        sc[j][e] = (sc[j][e] * scale + bias) * kLog2e;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            } else if constexpr (REL) {  // tab is the rows' rel taps; each bias as tf_ink2_rel_table rounds it
                float r0[kRel], r1[kRel];
                relTaps(r0, tab, prow[0], ok[0]);
                relTaps(r1, tab, prow[1], ok[1]);
                auto apply = [&](int i, int j, int h, float b) {
                    const int kp = kt + 8 * j + 2 * t + h;
                    const bool live = ok[i] && kp <= pos[i] && kp >= s_lo && kp <= s_hi;
                    const float bias = live && pos[i] - kp < kExtent ? b : 0.0f;
                    sc[j][2 * i + h] = live ? (sc[j][2 * i + h] * scale + bias) * kLog2e : -INFINITY;
                    mx[i] = fmaxf(mx[i], sc[j][2 * i + h]);
                };
                const int base = pos[0] - kt - 2 * t;
                if (d8) relBiasTile<1>(r0, r1, pt, base, apply);
                else relBiasTile<0>(r0, r1, pt, base, apply);
            } else {
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const int kp = kt + 8 * j + 2 * t + (e & 1);
                        const bool live = ok[i] && kp <= pos[i] && kp >= s_lo && kp <= s_hi;
                        const int d = pos[i] - kp;
                        const float bias = live && d < kExtent ? bf(tab[prow[i] * kExtent + d]) : 0.0f;
                        sc[j][e] = live ? (sc[j][e] * scale + bias) * kLog2e : -INFINITY;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            }
            float alpha[2], mu[2];
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = mn == -INFINITY ? 0.0f : mn;
                alpha[i] = exp2f(m[i] - mu[i]);
                m[i] = mn;
                l[i] *= alpha[i];
            }
            uint32_t pk[8][2];  // P as the A fragments: pk[j][i] packs keys 8j+2t, +1 of row g + 8i
            for (int j = 0; j < 8; ++j) {
                uint16_t p[4];
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    p[e] = tobf(exp2f(sc[j][e] - mu[i]));
                    l[i] += bf(p[e]);
                }
                pk[j][0] = pack(p[0], p[1]);
                pk[j][1] = pack(p[2], p[3]);
            }
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pk[2 * u][0], a1 = pk[2 * u][1], a2 = pk[2 * u + 1][0], a3 = pk[2 * u + 1][1];
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4t(b, tf_common::smem(vs + piece(16 * u + v_row, n + v_pc)));
                    qmm_frag::mma(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    qmm_frag::mma(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
        if (busy && (it % (kSub / kKeys) == kSub / kKeys - 1 || it == n_tiles - 1)) {
            for (int i = 0; i < 2; ++i) {
                l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
                l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            }
            for (int i = 0; i < 2; ++i) {
                if (!ok[i] || s_lo > pos[i]) continue;  // the merge folds a row's sub-chunks up to its own
                float a, b;
                fold(M[i], L[i], m[i], l[i], a, b);
                for (int n = 0; n < 16; ++n) {
                    O[n][2 * i] = scaled(O[n][2 * i], a, acc[n][2 * i], b);
                    O[n][2 * i + 1] = scaled(O[n][2 * i + 1], a, acc[n][2 * i + 1], b);
                }
            }
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (!ok[i] || b_lo > pos[i]) continue;  // the merge reads chunks up to the row's own
        const size_t at = prow[i] * chunks + (c - c0);
        if (t == 0) part_ml[at] = make_float2(M[i], L[i]);
        float* o = part_o + at * kDim + 2 * t;
        for (int n = 0; n < 16; ++n) *reinterpret_cast<float2*>(o + 8 * n) = make_float2(O[n][2 * i], O[n][2 * i + 1]);
    }
}


// A sliding layer's prompt rows: 128 (row, head) pairs a block share each K/V tile; every 256-key chunk of a row's
// window gives tf_ink2_attn's partial bits (the same 64-key tiles, masks and sums: keys a 64-pair tile would load as
// zeros are masked for these rows), folded in tf_ink2_merge's order and roundings, then its sink and gate. No partials.
template <bool KV8, bool PART = false, bool ASYNC8 = false, bool REL = false>
__device__ __forceinline__ void slideTile(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                          const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                          const Seg* __restrict__ segs, const uint16_t* __restrict__ sink,
                                          const uint16_t* __restrict__ gate, uint16_t* __restrict__ out, int heads,
                                          int kv_heads, int ring, int window, int chunk, float scale, uint16_t* smem,
                                          const float* __restrict__ ksc, const float* __restrict__ vsc,
                                          float* __restrict__ part_o = nullptr, float2* __restrict__ part_ml = nullptr,
                                          int chunks = 0, const uint16_t* __restrict__ pt = nullptr) {
    constexpr bool QS = REL && ASYNC8;
    constexpr int NS = QS ? kQStages : kStages;
    const Seg s = segs[0];
    const int group = heads / kv_heads;
    const int total = slotCount<false>(s.n, group);
    const int m0 = static_cast<int>(blockIdx.x) * kPairs;
    if (m0 >= total) return;
    int row_lo, row_hi;
    slotRows<false>(m0, min(m0 + kPairs - 1, total - 1), group, s.n, row_lo, row_hi);
    const int tile_hi = s.p0 + row_hi;
    const int tile_lo = max(0, s.p0 + row_lo - window + 1);
    const int kvh = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int w0 = m0 + warp * 16;
    const bool busy = w0 < total;
    int wr_lo = 0, wr_hi = 0;
    if (busy) slotRows<false>(w0, min(w0 + 15, total - 1), group, s.n, wr_lo, wr_hi);
    const int w_last = s.p0 + wr_hi;
    int pos[2], lo[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[QS ? 1 : 8][4];
    for (int i = 0; i < 2; ++i) {
        int lr, hh;
        slotPair<false>(w0 + g + i * 8, group, s.n, total, lr, hh, ok[i]);
        pos[i] = ok[i] ? s.p0 + lr : -1;
        lo[i] = max(0, pos[i] - window + 1);
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + hh;
    }
    uint16_t* qs = smem + kQByte / 2 + warp * 16 * kDim;
    if constexpr (QS) {
        stageQ<false>(qs, q, s, w0, total, group, heads, kvh, lane);
    } else {
        for (int k = 0; k < 8; ++k) {
            for (int i = 0; i < 2; ++i) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(q + prow[i] * kDim + 16 * k + 2 * t);
                qa[k][i] = ok[i] ? src[0] : 0u;
                qa[k][i + 2] = ok[i] ? src[4] : 0u;
            }
        }
    }
    float acc[16][4];
    float m[2], l[2];
    float O[16][4];  // the merge's running o, ll and mm a row
    float MM[2] = {-INFINITY, -INFINITY}, LL[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) O[n][0] = O[n][1] = O[n][2] = O[n][3] = 0.0f;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    const int k_row = lane & 7, k_pc = lane >> 3;
    const int v_row = lane & 15, v_pc = lane >> 4;
    // the block's 64-key tiles, chunk by chunk: tile it is chunk c's keys [kt, kt + 63]
    const int c_lo = tile_lo / chunk, c_hi = tile_hi / chunk;
    auto first = [&](int c) { return max(c * chunk, tile_lo) & ~(kKeys - 1); };
    auto tilesOf = [&](int c) { return (min(c * chunk + chunk - 1, tile_hi) - first(c)) / kKeys + 1; };
    int n_tiles = 0;
    for (int c = c_lo; c <= c_hi; ++c) n_tiles += tilesOf(c);
    // tile `it`'s chunk and key start
    auto at = [&](int it, int& c, int& kt) {
        c = c_lo;
        while (it >= tilesOf(c)) { it -= tilesOf(c); ++c; }
        kt = first(c) + it * kKeys;
    };
    for (int st = 0; st < NS - 1; ++st) {
        if (st < n_tiles) {
            int c, kt;
            at(st, c, kt);
            if constexpr (ASYNC8) loadRaw8(smem, st, kc, vc, head_base, ring, kt, max(c * chunk, tile_lo), min(c * chunk + chunk - 1, tile_hi), ksc, vsc, NS);
            else loadTile<KV8>(smem + st * kStage, smem + st * kStage + kTile, kc, vc, head_base, ring, kt,
                               max(c * chunk, tile_lo), min(c * chunk + chunk - 1, tile_hi), ksc, vsc);
        } else {
            tf_common::cp_commit();
        }
    }
    int c = c_lo, kt = first(c_lo), left = tilesOf(c_lo);
    for (int it = 0; it < n_tiles; ++it) {
        const int s_lo = c * chunk, s_hi = s_lo + chunk - 1;
        if (kt == first(c)) {
            for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
            m[0] = m[1] = -INFINITY;
            l[0] = l[1] = 0.0f;
        }
        tf_common::cp_wait<NS - 2>();
        __syncthreads();
        if constexpr (ASYNC8) {
            deqRaw8(smem, it % NS, NS);
            __syncthreads();
            if (it + NS - 1 < n_tiles) {
                int c2, kt2;
                at(it + NS - 1, c2, kt2);
                loadRaw8(smem, (it + NS - 1) % NS, kc, vc, head_base, ring, kt2, max(c2 * chunk, tile_lo),
                         min(c2 * chunk + chunk - 1, tile_hi), ksc, vsc, NS);
            } else {
                tf_common::cp_commit();
            }
        } else {
            if (it + NS - 1 < n_tiles) {
                int c2, kt2;
                at(it + NS - 1, c2, kt2);
                uint16_t* nx = smem + ((it + NS - 1) % NS) * kStage;
                loadTile<KV8>(nx, nx + kTile, kc, vc, head_base, ring, kt2, max(c2 * chunk, tile_lo),
                              min(c2 * chunk + chunk - 1, tile_hi), ksc, vsc);
            } else {
                tf_common::cp_commit();
            }
        }
        const uint16_t* ks = ASYNC8 ? smem : smem + (it % NS) * kStage;
        const uint16_t* vs = ks + kTile;
        if (busy && kt <= w_last) {
            float sc[8][4];
            if constexpr (QS) {
                qkShared(sc, qs, ks, lane);
            } else {
                for (int j = 0; j < 8; ++j) {
                    sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                    for (int k = 0; k < 8; k += 2) {
                        uint32_t b[4];
                        qmm_frag::ldmatrix4(b, tf_common::smem(ks + piece(8 * j + k_row, 2 * k + k_pc)));
                        qmm_frag::mma(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                        qmm_frag::mma(sc[j], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
                    }
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            if constexpr (REL) {  // tab is the rows' rel taps; each bias as tf_ink2_rel_table rounds it
                // one pair at a time (16 tap registers): the sliding tile's O and acc leave few for two
                for (int i = 0; i < 2; ++i) {
                    float r[kRel];
                    relTaps(r, tab, prow[i], ok[i]);
#pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        int d[4];
                        float b[4];
#pragma unroll
                        for (int k = 0; k < 4; ++k) d[k] = pos[i] - (kt + 8 * (j + (k >> 1)) + 2 * t + (k & 1));
                        relBias4(r, pt, d, b);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int jj = j + (k >> 1), e = 2 * i + (k & 1);
                            const int kp = kt + 8 * jj + 2 * t + (k & 1);
                            const bool live = ok[i] && kp >= lo[i] && kp <= pos[i] && kp >= s_lo && kp <= s_hi;
                            const float bias = live && d[k] < kExtent ? b[k] : 0.0f;
                            sc[jj][e] = live ? (sc[jj][e] * scale + bias) * kLog2e : -INFINITY;
                            mx[i] = fmaxf(mx[i], sc[jj][e]);
                        }
                    }
                }
            } else {
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const int kp = kt + 8 * j + 2 * t + (e & 1);
                        const bool live = ok[i] && kp >= lo[i] && kp <= pos[i] && kp >= s_lo && kp <= s_hi;
                        const int d = pos[i] - kp;
                        const float bias = live && d < kExtent ? bf(tab[prow[i] * kExtent + d]) : 0.0f;
                        sc[j][e] = live ? (sc[j][e] * scale + bias) * kLog2e : -INFINITY;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            }
            float alpha[2], mu[2];
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = mn == -INFINITY ? 0.0f : mn;
                alpha[i] = exp2f(m[i] - mu[i]);
                m[i] = mn;
                l[i] *= alpha[i];
            }
            uint32_t pk[8][2];
            for (int j = 0; j < 8; ++j) {
                uint16_t p[4];
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    p[e] = tobf(exp2f(sc[j][e] - mu[i]));
                    l[i] += bf(p[e]);
                }
                pk[j][0] = pack(p[0], p[1]);
                pk[j][1] = pack(p[2], p[3]);
            }
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pk[2 * u][0], a1 = pk[2 * u][1], a2 = pk[2 * u + 1][0], a3 = pk[2 * u + 1][1];
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4t(b, tf_common::smem(vs + piece(16 * u + v_row, n + v_pc)));
                    qmm_frag::mma(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    qmm_frag::mma(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
        if (--left == 0) {  // the chunk's last tile: its partial, folded as the merge folds it
            if (busy) {
                for (int i = 0; i < 2; ++i) {
                    l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
                    l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
                }
                for (int i = 0; i < 2; ++i) {
                    // the merge reads chunks lo / chunk .. pos / chunk of a row, and attnTile stored nothing else
                    if (!ok[i] || c < lo[i] / chunk || c > pos[i] / chunk) continue;
                    if constexpr (PART) {
                        const size_t at = prow[i] * chunks + (c - lo[i] / chunk);
                        if (t == 0) part_ml[at] = make_float2(m[i], l[i]);
                        float* o = part_o + at * kDim + 2 * t;
                        for (int n = 0; n < 16; ++n) *reinterpret_cast<float2*>(o + 8 * n) = make_float2(acc[n][2 * i], acc[n][2 * i + 1]);
                        continue;
                    }
                    const float mn = fmaxf(MM[i], m[i]);
                    const float a = exp2f(MM[i] - mn), b = exp2f(m[i] - mn);
                    // tf_ink2_merge's (one chunk a slot) roundings: ll = fma(a, ll, l b), o = fma(a, o, po b)
                    LL[i] = __fmaf_rn(a, LL[i], __fmul_rn(l[i], b));
                    for (int n = 0; n < 16; ++n) {
                        O[n][2 * i] = __fmaf_rn(a, O[n][2 * i], __fmul_rn(acc[n][2 * i], b));
                        O[n][2 * i + 1] = __fmaf_rn(a, O[n][2 * i + 1], __fmul_rn(acc[n][2 * i + 1], b));
                    }
                    MM[i] = mn;
                }
            }
            if (c < c_hi) {
                ++c;
                kt = first(c);
                left = tilesOf(c);
            }
        } else {
            kt += kKeys;
        }
    }
    if (!busy || PART) return;
    for (int i = 0; i < 2; ++i) {
        if (!ok[i]) continue;
        const size_t rh = prow[i];
        const float sk = bf(sink[rh]) * kLog2e;
        const float mf = fmaxf(MM[i], sk);
        const float a = exp2f(MM[i] - mf);
        // tf_ink2_merge's roundings: ll a + exp2(sk - mf) as one fma, then (o a) / den
        const float den = __fmaf_rn(a, LL[i], exp2f(sk - mf));
        for (int n = 0; n < 16; ++n)
            for (int h = 0; h < 2; ++h) {
                const int d = 8 * n + 2 * t + h;
                const float y = __fdiv_rn(__fmul_rn(a, O[n][2 * i + h]), den);
                const float gv = bf(gate[rh * kDim + d]);
                out[rh * kDim + d] = tobf(y * (1.0f / (1.0f + expf(-gv))));
            }
    }
}
}  // namespace ink2p

#define TF_INK2_PROMPT_ARGS                                                                                       \
    const uint16_t *__restrict__ q, const uint16_t *__restrict__ kc, const uint16_t *__restrict__ vc,             \
        const uint16_t *__restrict__ tab, const ink2p::Seg *__restrict__ segs, float *__restrict__ part_o,      \
        float2 *__restrict__ part_ml, int heads, int kv_heads, int ring, int chunk, int c0, int chunks, float scale

// One stream's prompt rows on a global layer with bf16 caches.
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1) tf_ink2_attn_prompt(TF_INK2_PROMPT_ARGS) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<false>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks, scale,
                             smem, nullptr, nullptr);
}

// tf_ink2_attn_prompt over fp8 caches.
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1)
    tf_ink2_attn_prompt8(TF_INK2_PROMPT_ARGS, const float* __restrict__ ksc, const float* __restrict__ vsc) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<true>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks, scale,
                            smem, ksc, vsc);
}

// P4a: tf_ink2_attn_prompt over fp8 caches with async raw code staging and pairwise native dequantization.
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1)
    tf_ink2_attn_prompt8_fast(TF_INK2_PROMPT_ARGS, const float* __restrict__ ksc, const float* __restrict__ vsc) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<true, true>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks, scale,
                                  smem, ksc, vsc);
}

// TF_INKLING2_PROMPT_ATTN_V2: the same launches with the bias computed in-kernel. `tab` is the rows' rel taps
// ([rows, heads, 16], tf_ink2_prep's), `pt` the layer's rel_logits_proj as tf_ink2_proj_t transposes it.
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1)
    tf_ink2_attn_prompt_rel(TF_INK2_PROMPT_ARGS, const uint16_t* __restrict__ pt) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<false, false, true>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks,
                                          scale, smem, nullptr, nullptr, pt);
}

extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1)
    tf_ink2_attn_prompt8_rel(TF_INK2_PROMPT_ARGS, const float* __restrict__ ksc, const float* __restrict__ vsc,
                             const uint16_t* __restrict__ pt) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<true, true, true>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks,
                                        scale, smem, ksc, vsc, pt);
}

// pt[d][j] = proj[j][d]: rel_logits_proj [16][1024] as the in-kernel bias reads it (16 taps of a distance in 32 bytes).
extern "C" __global__ void tf_ink2_proj_t(const uint16_t* __restrict__ proj, uint16_t* __restrict__ pt) {
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= ink2p::kExtent) return;
    uint16_t v[ink2p::kRel];
    for (int j = 0; j < ink2p::kRel; ++j) v[j] = proj[j * ink2p::kExtent + d];
    uint4* o = reinterpret_cast<uint4*>(pt + d * ink2p::kRel);
    o[0] = make_uint4(ink2p::pack(v[0], v[1]), ink2p::pack(v[2], v[3]), ink2p::pack(v[4], v[5]), ink2p::pack(v[6], v[7]));
    o[1] = make_uint4(ink2p::pack(v[8], v[9]), ink2p::pack(v[10], v[11]), ink2p::pack(v[12], v[13]), ink2p::pack(v[14], v[15]));
}

#define TF_INK2_SLIDE_ARGS                                                                                        \
    const uint16_t *__restrict__ q, const uint16_t *__restrict__ kc, const uint16_t *__restrict__ vc,             \
        const uint16_t *__restrict__ tab, const ink2p::Seg *__restrict__ segs, const uint16_t *__restrict__ sink, \
        const uint16_t *__restrict__ gate, uint16_t *__restrict__ out, int heads, int kv_heads, int ring, int window, \
        int chunk, float scale

// One stream's prompt rows on a sliding layer, attention through the sink and gate in one launch (bf16 caches).
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1) tf_ink2_attn_slide(TF_INK2_SLIDE_ARGS) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::slideTile<false>(q, kc, vc, tab, segs, sink, gate, out, heads, kv_heads, ring, window, chunk, scale, smem,
                            nullptr, nullptr);
}

// tf_ink2_attn_slide over fp8 caches.
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1)
    tf_ink2_attn_slide8(TF_INK2_SLIDE_ARGS, const float* __restrict__ ksc, const float* __restrict__ vsc) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::slideTile<true>(q, kc, vc, tab, segs, sink, gate, out, heads, kv_heads, ring, window, chunk, scale, smem,
                           ksc, vsc);
}

// P4a: tf_ink2_attn_slide over fp8 caches with async raw code staging and pairwise native dequantization.
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1)
    tf_ink2_attn_slide8_fast(TF_INK2_SLIDE_ARGS, const float* __restrict__ ksc, const float* __restrict__ vsc) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::slideTile<true, false, true>(q, kc, vc, tab, segs, sink, gate, out, heads, kv_heads, ring, window, chunk,
                                        scale, smem, ksc, vsc);
}

extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1)
    tf_ink2_attn_slide_rel(TF_INK2_SLIDE_ARGS, const uint16_t* __restrict__ pt) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::slideTile<false, false, false, true>(q, kc, vc, tab, segs, sink, gate, out, heads, kv_heads, ring, window,
                                                chunk, scale, smem, nullptr, nullptr, nullptr, nullptr, 0, pt);
}

extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1)
    tf_ink2_attn_slide8_rel(TF_INK2_SLIDE_ARGS, const float* __restrict__ ksc, const float* __restrict__ vsc,
                            const uint16_t* __restrict__ pt) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::slideTile<true, false, true, true>(q, kc, vc, tab, segs, sink, gate, out, heads, kv_heads, ring, window,
                                              chunk, scale, smem, ksc, vsc, nullptr, nullptr, 0, pt);
}

// Debug (TF_INKLING2_SLIDE_CHECK): count differing bf16 words of a and b; record the first difference.
extern "C" __global__ void tf_ink2_slide_cmp(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, long long n,
                                             unsigned* __restrict__ res) {
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<long long>(gridDim.x) * blockDim.x)
        if (a[i] != b[i]) {
            if (atomicAdd(res, 1u) == 0) { res[1] = static_cast<unsigned>(i); res[2] = a[i]; res[3] = b[i]; }
        }
}

// Debug: tf_ink2_attn_slide's chunk partials into tf_ink2_attn's slots (no fold), for tf_ink2_merge.
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1)
    tf_ink2_attn_slidep(TF_INK2_SLIDE_ARGS, float* __restrict__ part_o, float2* __restrict__ part_ml, int chunks) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::slideTile<false, true>(q, kc, vc, tab, segs, sink, gate, out, heads, kv_heads, ring, window, chunk, scale,
                                  smem, nullptr, nullptr, part_o, part_ml, chunks);
}

// ---------------------------------------------------------------------------------------------------------------
// TF_INKLING2_PROMPT_ATTN_FA2 (default on): one stream's prompt rows, sliding and global layers, as FlashAttention-2:
// one fp32 accumulator a row over all its keys (no chunk partials folded in tf_ink2_merge's order, no second
// accumulator), the sink and gate in the epilogue. Exact math; the fp32 sums run in another order than the merge.
//
// - A warp is 16 consecutive rows of one query head (task rb * group + h); a block's kFW warps are consecutive tasks,
//   so the group's heads share every K/V tile (one tile fill for kFW * 16 * 64 scores).
// - Bias: each warp's [16, 16] rel taps are an MMA A fragment; times the packed proj columns of the tile's 79
//   distances (10 m16n8k16 MMAs, tf_ink2_proj_p), rounded to bf16 (the table's value up to fp32 order), staged in
//   shared memory (stmatrix on sliding layers) and read back sheared: score (a, b) takes column a + 63 - b.
// - fp8 caches: raw codes cp.async'd two stages ahead, dequantized once a tile into the bf16 tile (deq8_fast's bits).
//   bf16 caches: two bf16 stages.
// - Global calls with few blocks (PART): blockIdx.y is a 16384-key chunk, partials for tf_ink2_merge as before.
namespace ink2p {

constexpr int kFW = 8;
constexpr int kFThreads = kFW * 32;
constexpr int kTStride = 88;                         // bf16 a staged bias row (<= 2-way bank conflicts)
constexpr int kTOff = 2 * kStage * 2 + 2 * kKeys * 4 * 2;  // bytes: bf16 stages (or tile + raw stages) then scales
constexpr int kFa2Shared = kTOff + kFW * 16 * kTStride * 2;  // 89,088 bytes

__device__ __forceinline__ float ex2a(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void cp4z(void* dst, const void* src, bool read) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(tf_common::smem(dst)), "l"(src), "r"(read ? 4 : 0));
}

__device__ __forceinline__ uint32_t pack2f(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <bool KV8, bool LOCAL, bool PART>
__device__ __forceinline__ void fa2Tile(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                        const uint16_t* __restrict__ vc, const uint16_t* __restrict__ rel,
                                        const Seg* __restrict__ segs, const uint16_t* __restrict__ projp,
                                        const uint16_t* __restrict__ sink, const uint16_t* __restrict__ gate,
                                        uint16_t* __restrict__ out, float* __restrict__ part_o,
                                        float2* __restrict__ part_ml, int heads, int kv_heads, int ring, int window,
                                        int chunk, int chunks, float scale, const float* __restrict__ ksc,
                                        const float* __restrict__ vsc, uint16_t* smem) {
    const Seg s = segs[0];
    const int group = heads / kv_heads;
    const int ntask = (s.n + 15) / 16 * group;
    const int lin = static_cast<int>(gridDim.x - 1 - blockIdx.x);  // the last rows (most keys) first
    const int kvh = lin % kv_heads, blk = lin / kv_heads;
    const int t0 = blk * kFW;
    if (t0 >= ntask) return;
    const int t1 = min(t0 + kFW, ntask) - 1;
    const int row_lo = t0 / group * 16, row_hi = min(s.n - 1, t1 / group * 16 + 15);
    const int c = PART ? static_cast<int>(blockIdx.y) : 0;
    int lo_key = LOCAL ? max(0, s.p0 + row_lo - window + 1) : (PART ? c * chunk : 0);
    int hi_key = s.p0 + row_hi;
    if (PART) {
        if (lo_key > hi_key) return;
        hi_key = min(hi_key, c * chunk + chunk - 1);
    }
    const int nb_lo = lo_key / kKeys;
    const int ntile = hi_key / kKeys - nb_lo + 1;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int task = t0 + warp;
    const bool wok = task < ntask;
    const int wrow0 = wok ? task / group * 16 : 0;
    const int head = kvh * group + (wok ? task % group : 0);
    const int pw0 = s.p0 + wrow0;
    const int r0 = wrow0 + g, r1 = r0 + 8;
    const bool v0 = wok && r0 < s.n, v1 = wok && r1 < s.n;
    const size_t pr0 = static_cast<size_t>(s.row0 + (v0 ? r0 : 0)) * heads + head;
    const size_t pr1 = static_cast<size_t>(s.row0 + (v1 ? r1 : 0)) * heads + head;

    uint32_t qa[8][4], ra[4];
    {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + pr0 * kDim);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q + pr1 * kDim);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int cw = 8 * kk + t;  // u32 words: dims 16kk + 2t
            qa[kk][0] = v0 ? __ldg(q0 + cw) : 0u;
            qa[kk][1] = v1 ? __ldg(q1 + cw) : 0u;
            qa[kk][2] = v0 ? __ldg(q0 + cw + 4) : 0u;
            qa[kk][3] = v1 ? __ldg(q1 + cw + 4) : 0u;
        }
        const uint32_t* e0 = reinterpret_cast<const uint32_t*>(rel + pr0 * kRel);
        const uint32_t* e1 = reinterpret_cast<const uint32_t*>(rel + pr1 * kRel);
        ra[0] = v0 ? __ldg(e0 + t) : 0u;
        ra[1] = v1 ? __ldg(e1 + t) : 0u;
        ra[2] = v0 ? __ldg(e0 + t + 4) : 0u;
        ra[3] = v1 ? __ldg(e1 + t + 4) : 0u;
    }

    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.0f, 0.0f};

    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    uint8_t* sb = reinterpret_cast<uint8_t*>(smem);
    uint16_t* tw = reinterpret_cast<uint16_t*>(sb + kTOff) + warp * 16 * kTStride;
    const int par = g & 1;

    // bf16: stage st's K at smem + st * kStage, V after it. fp8: the bf16 K, V tile at smem, raw stages after it.
    auto loadB = [&](int st, int nb) {
        uint16_t* ks = smem + st * kStage;
        uint16_t* vs = ks + kTile;
        const int n0 = nb * kKeys;
        const size_t slot0 = static_cast<size_t>(n0 % ring);
#pragma unroll
        for (int i = 0; i < kKeys * 16 / kFThreads; ++i) {
            const int e = threadIdx.x + i * kFThreads;
            const int key = e >> 4, cc = e & 15;
            const int kp = n0 + key;
            const bool in = kp >= lo_key && kp <= hi_key;
            const size_t at = in ? head_base + (slot0 + key) * kDim + cc * 8 : head_base;
            tf_common::cp16z(ks + piece(key, cc), kc + at, in);
            tf_common::cp16z(vs + piece(key, cc), vc + at, in);
        }
        tf_common::cp_commit();
    };
    auto rawAt = [&](int st) { return sb + 2 * kTile * 2 + st * kRawStageBytes; };
    auto scAt = [&](int st) { return reinterpret_cast<float*>(sb + 2 * kTile * 2 + 2 * kRawStageBytes) + st * 2 * kKeys; };
    auto loadR = [&](int st, int nb) {
        uint8_t* rk = rawAt(st);
        uint8_t* rv = rk + kRawTileBytes;
        float* scb = scAt(st);
        const int n0 = nb * kKeys;
        const size_t slot0 = static_cast<size_t>(n0 % ring);
        const uint8_t* k8 = reinterpret_cast<const uint8_t*>(kc);
        const uint8_t* v8 = reinterpret_cast<const uint8_t*>(vc);
#pragma unroll
        for (int i = 0; i < kKeys * 8 / kFThreads; ++i) {
            const int e = threadIdx.x + i * kFThreads;
            const int key = e >> 3, col = (e & 7) * 16;
            const int kp = n0 + key;
            const bool in = kp >= lo_key && kp <= hi_key;
            const size_t at = in ? head_base + (slot0 + key) * kDim + col : head_base;
            tf_common::cp16z(rk + key * kDim + col, k8 + at, in);
            tf_common::cp16z(rv + key * kDim + col, v8 + at, in);
        }
        if (threadIdx.x < 2 * kKeys) {
            const int key = threadIdx.x & (kKeys - 1);
            const int kp = n0 + key;
            const bool in = kp >= lo_key && kp <= hi_key;
            const size_t si = in ? head_base / kDim + slot0 + key : 0;
            cp4z(scb + threadIdx.x, (threadIdx.x < kKeys ? ksc : vsc) + si, in);
        }
        tf_common::cp_commit();
    };
    auto deq = [&](int st) {
        uint16_t* ks = smem;
        uint16_t* vs = smem + kTile;
        const uint8_t* rk = rawAt(st);
        const uint8_t* rv = rk + kRawTileBytes;
        const float* scb = scAt(st);
#pragma unroll
        for (int i = 0; i < kKeys * 16 / kFThreads; ++i) {
            const int e = threadIdx.x + i * kFThreads;
            const int key = e >> 4, cc = e & 15;
            const uint2 k2 = *reinterpret_cast<const uint2*>(rk + key * kDim + cc * 8);
            const uint2 v2 = *reinterpret_cast<const uint2*>(rv + key * kDim + cc * 8);
            *reinterpret_cast<uint4*>(ks + piece(key, cc)) = deq8_fast(k2, scb[key]);
            *reinterpret_cast<uint4*>(vs + piece(key, cc)) = deq8_fast(v2, scb[kKeys + key]);
        }
    };

    const float sl = scale * kLog2e;
    if constexpr (KV8) loadR(0, nb_lo);
    else loadB(0, nb_lo);
    for (int it = 0; it < ntile; ++it) {
        const int nb = nb_lo + it;
        const int n0 = nb * kKeys;
        const uint16_t* ks;
        if constexpr (KV8) {
            if (it + 1 < ntile) loadR((it + 1) & 1, nb + 1);
            else tf_common::cp_commit();
            tf_common::cp_wait<1>();
            __syncthreads();  // raw tile `it` in; every warp is past tile it - 1's bf16 tile
            deq(it & 1);
            __syncthreads();
            ks = smem;
        } else {
            tf_common::cp_wait<0>();
            __syncthreads();  // tile `it` in; every warp is past tile it - 1, whose stage the next load takes
            if (it + 1 < ntile) loadB((it + 1) & 1, nb + 1);
            ks = smem + (it & 1) * kStage;
        }
        const uint16_t* vs = ks + kTile;
        const bool active = wok && n0 <= pw0 + 15 && (!LOCAL || n0 + kKeys - 1 >= pw0 - window + 1);
        if (!active) continue;
        // the bias tile first (its 40 accumulators die before the scores live): d(a, b) = dbase + a + 63 - b
        const int dbase = pw0 - n0 - (kKeys - 1);
        const bool biased = dbase < kExtent;
        if (biased) {
            float tb[10][4];
#pragma unroll
            for (int ct = 0; ct < 10; ++ct) {
                tb[ct][0] = tb[ct][1] = tb[ct][2] = tb[ct][3] = 0.0f;
                const int d = dbase + 8 * ct + g;
                const int row = d >= 0 && d < kExtent ? d : kExtent;  // the zero row
                const uint2 w = __ldg(reinterpret_cast<const uint2*>(projp + static_cast<size_t>(row) * kRel) + t);
                qmm_frag::mma(tb[ct], ra, w.x, w.y);
            }
            if constexpr (LOCAL) {  // every tile biased: 5 stmatrix, the odd rows' reads unaligned (two words)
                const int mi = lane >> 3, rr = (mi & 1) * 8 + (lane & 7);
#pragma unroll
                for (int ct = 0; ct < 10; ct += 2) {
                    const uint32_t a0 = pack2f(tb[ct][0], tb[ct][1]), a1 = pack2f(tb[ct][2], tb[ct][3]);
                    const uint32_t a2 = pack2f(tb[ct + 1][0], tb[ct + 1][1]), a3 = pack2f(tb[ct + 1][2], tb[ct + 1][3]);
                    const uint32_t ad = tf_common::smem(tw + rr * kTStride + 8 * (ct + (mi >> 1)));
                    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(ad), "r"(a0),
                                 "r"(a1), "r"(a2), "r"(a3)
                                 : "memory");
                }
            } else {  // odd rows staged one column right: the sheared reads are 4-byte aligned
#pragma unroll
                for (int ct = 0; ct < 10; ++ct) {
                    const int col = 8 * ct + 2 * t + par;
                    tw[g * kTStride + col] = tobf(tb[ct][0]);
                    tw[g * kTStride + col + 1] = tobf(tb[ct][1]);
                    tw[(g + 8) * kTStride + col] = tobf(tb[ct][2]);
                    tw[(g + 8) * kTStride + col + 1] = tobf(tb[ct][3]);
                }
            }
        }
        float sc[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int key = 8 * (2 * np + (lane >> 4)) + (lane & 7);
                const int cc = 2 * kk + ((lane >> 3) & 1);
                uint32_t b[4];
                qmm_frag::ldmatrix4(b, ks + piece(key, cc));
                qmm_frag::mma(sc[2 * np], qa[kk], b[0], b[1]);
                qmm_frag::mma(sc[2 * np + 1], qa[kk], b[2], b[3]);
            }
        }
        if (biased) {
            __syncwarp();
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int a = g + 8 * h;
                    uint32_t w;  // low half: column a + 62 - 8nt - 2t (key b + 1), high: the next (key b)
                    if constexpr (LOCAL) {
                        const int s1 = a + (kKeys - 2) - 8 * nt - 2 * t - par;  // even
                        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(tw + a * kTStride + s1);
                        const uint32_t w1 = *reinterpret_cast<const uint32_t*>(tw + a * kTStride + s1 + 2);
                        w = par ? __byte_perm(w0, w1, 0x5432) : w0;
                    } else {
                        const int s1 = a + (kKeys - 2) - 8 * nt - 2 * t + par;  // even
                        w = *reinterpret_cast<const uint32_t*>(tw + a * kTStride + s1);
                    }
                    sc[nt][2 * h] = __fmaf_rn(sc[nt][2 * h], sl, __uint_as_float(w & 0xffff0000u) * kLog2e);
                    sc[nt][2 * h + 1] = __fmaf_rn(sc[nt][2 * h + 1], sl, __uint_as_float(w << 16) * kLog2e);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int e = 0; e < 4; ++e) sc[i][e] *= sl;
        }
        // causal diagonal and window edge (rows past the segment see zero keys and are never stored)
        if (n0 + kKeys - 1 > pw0 || (LOCAL && n0 < pw0 + 15 - window + 1)) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int pr = pw0 + g + 8 * (e >> 1);
                    const int j = n0 + 8 * nt + 2 * t + (e & 1);
                    if (j > pr || (LOCAL && j < pr - window + 1)) sc[nt][e] = -INFINITY;
                }
        }
        uint32_t pa[8][2];  // P as bf16 pairs: pa[nt][h] keys 8nt + 2t, +1 of row g + 8h
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) mx = fmaxf(mx, fmaxf(sc[nt][2 * h], sc[nt][2 * h + 1]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float mn = fmaxf(mrow[h], mx);
            const float mu = mn == -INFINITY ? 0.0f : mn;
            const float alpha = ex2a(mrow[h] - mu);
            mrow[h] = mn;
            float sum = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t w = pack2f(ex2a(sc[nt][2 * h] - mu), ex2a(sc[nt][2 * h + 1] - mu));
                pa[nt][h] = w;
                sum += __uint_as_float(w << 16) + __uint_as_float(w & 0xffff0000u);  // the bf16 P the MMA sums
            }
            lrow[h] = __fmaf_rn(lrow[h], alpha, sum);
#pragma unroll
            for (int dn = 0; dn < 16; ++dn) {
                o[dn][2 * h] *= alpha;
                o[dn][2 * h + 1] *= alpha;
            }
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint32_t a[4] = {pa[2 * kk][0], pa[2 * kk][1], pa[2 * kk + 1][0], pa[2 * kk + 1][1]};
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                const int i4 = lane >> 3;
                const int key = 16 * kk + 8 * (i4 & 1) + (lane & 7);
                const int cc = 2 * dp + (i4 >> 1);
                uint32_t b[4];
                qmm_frag::ldmatrix4t(b, vs + piece(key, cc));
                qmm_frag::mma(o[2 * dp], a, b[0], b[1]);
                qmm_frag::mma(o[2 * dp + 1], a, b[2], b[3]);
            }
        }
    }
    tf_common::cp_wait<0>();
    if (!wok) return;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float l = lrow[h];
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);
        const bool v = h ? v1 : v0;
        const size_t rh = h ? pr1 : pr0;
        if (!v) continue;
        if constexpr (PART) {
            if (s.p0 + wrow0 + g + 8 * h < c * chunk) continue;  // the merge reads chunks up to the row's own
            const size_t at = rh * chunks + c;
            if (t == 0) part_ml[at] = make_float2(mrow[h], l);
            float* po = part_o + at * kDim + 2 * t;
#pragma unroll
            for (int dn = 0; dn < 16; ++dn) *reinterpret_cast<float2*>(po + 8 * dn) = make_float2(o[dn][2 * h], o[dn][2 * h + 1]);
        } else {
            const float sk = bf(sink[rh]) * kLog2e;
            const float mf = fmaxf(mrow[h], sk);
            const float a = exp2f(mrow[h] - mf);
            const float inv = a / (l * a + exp2f(sk - mf));
            const uint32_t* gr = reinterpret_cast<const uint32_t*>(gate + rh * kDim) + t;
            uint32_t* orow = reinterpret_cast<uint32_t*>(out + rh * kDim) + t;
#pragma unroll
            for (int dn = 0; dn < 16; ++dn) {
                const uint32_t gw = __ldg(gr + 4 * dn);
                const float g0 = __uint_as_float(gw << 16), g1 = __uint_as_float(gw & 0xffff0000u);
                const float y0 = o[dn][2 * h] * inv * (1.0f / (1.0f + expf(-g0)));
                const float y1 = o[dn][2 * h + 1] * inv * (1.0f / (1.0f + expf(-g1)));
                orow[4 * dn] = pack(tobf(y0), tobf(y1));
            }
        }
    }
}

}  // namespace ink2p

// proj [16][1024] -> projp [1025][16]: row d {P(0,d), P(1,d), P(8,d), P(9,d), P(2,d), P(3,d), P(10,d), P(11,d), ...},
// lane t's B-fragment words {P(2t,d), P(2t+1,d)}, {P(2t+8,d), P(2t+9,d)} in 8 bytes; row 1024 zero (beyond the extent).
extern "C" __global__ void tf_ink2_proj_p(const uint16_t* __restrict__ proj, uint16_t* __restrict__ projp) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= (ink2p::kExtent + 1) * ink2p::kRel) return;
    const int d = i / ink2p::kRel, slot = i % ink2p::kRel;
    const int qd = slot / 4, w = slot % 4;
    const int e = 2 * qd + (w & 1) + 8 * (w >> 1);
    projp[i] = d < ink2p::kExtent ? proj[e * ink2p::kExtent + d] : 0;
}

#define TF_INK2_FA2_ARGS                                                                                          \
    const uint16_t *__restrict__ q, const uint16_t *__restrict__ kc, const uint16_t *__restrict__ vc,             \
        const uint16_t *__restrict__ rel, const ink2p::Seg *__restrict__ segs, const uint16_t *__restrict__ projp, \
        const uint16_t *__restrict__ sink, const uint16_t *__restrict__ gate, uint16_t *__restrict__ out,          \
        float *__restrict__ part_o, float2 *__restrict__ part_ml, int heads, int kv_heads, int ring, int window,  \
        int chunk, int chunks, float scale, const float *__restrict__ ksc, const float *__restrict__ vsc
#define TF_INK2_FA2_PASS                                                                                          \
    q, kc, vc, rel, segs, projp, sink, gate, out, part_o, part_ml, heads, kv_heads, ring, window, chunk, chunks,   \
        scale, ksc, vsc, smem
#define TF_INK2_FA2(name, KV8, LOCAL, PART)                                                                       \
    extern "C" __global__ void __launch_bounds__(ink2p::kFThreads, 1) name(TF_INK2_FA2_ARGS) {                    \
        extern __shared__ __align__(16) uint16_t smem[];                                                          \
        ink2p::fa2Tile<KV8, LOCAL, PART>(TF_INK2_FA2_PASS);                                                       \
    }
TF_INK2_FA2(tf_ink2_fa2_slide, false, true, false)
TF_INK2_FA2(tf_ink2_fa2_slide8, true, true, false)
TF_INK2_FA2(tf_ink2_fa2_prompt, false, false, false)
TF_INK2_FA2(tf_ink2_fa2_prompt8, true, false, false)
TF_INK2_FA2(tf_ink2_fa2_promptp, false, false, true)
TF_INK2_FA2(tf_ink2_fa2_prompt8p, true, false, true)

// TF_INKLING2_FA2_KV8_EXPAND (default on): one stream's fp8 global K and V for keys [0, keys) expanded once into
// bf16 rows [kv_heads][sring][128] (deq8_fast's bits, the tile fp8 FA2 dequantizes in each block), so the bf16 FA2
// launch reads them instead of every query block dequantizing the same prefix. `off` the stream's element offset,
// `ring` the layer's slots a key head. A thread: 16 codes of one key (one 16-byte load, two 16-byte stores).
extern "C" __global__ void tf_ink2_kv8_expand(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                              const float* __restrict__ ksc, const float* __restrict__ vsc,
                                              uint16_t* __restrict__ ko, uint16_t* __restrict__ vo, long long off,
                                              int ring, int sring, int keys, int kv_heads) {
    const long long per = static_cast<long long>(keys) * (ink2p::kDim / 16);
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= per * kv_heads) return;
    const int kvh = static_cast<int>(i / per);
    const long long r = i - kvh * per;
    const int key = static_cast<int>(r >> 3), col = static_cast<int>(r & 7) * 16;
    const bool v = blockIdx.y != 0;
    const size_t src = static_cast<size_t>(off) + (static_cast<size_t>(kvh) * ring + key) * ink2p::kDim;
    const size_t dst = (static_cast<size_t>(kvh) * sring + key) * ink2p::kDim + col;
    const uint4 c = __ldg(reinterpret_cast<const uint4*>((v ? vc : kc) + src + col));
    const float sc = __ldg((v ? vsc : ksc) + src / ink2p::kDim);
    uint16_t* o = (v ? vo : ko) + dst;
    reinterpret_cast<uint4*>(o)[0] = ink2p::deq8_fast(make_uint2(c.x, c.y), sc);
    reinterpret_cast<uint4*>(o)[1] = ink2p::deq8_fast(make_uint2(c.z, c.w), sc);
}
