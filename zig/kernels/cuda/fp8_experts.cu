// Device code of fp8/experts.cu (lines 12-326, host launchers, comments and ATen dropped) and its instances.

#include <cuda_bf16.h>
#include <stdint.h>

#include "experts.cuh"
#include "common/fp_pairs.cuh"

namespace tf_fp8_experts {

constexpr int LANE4 = 2;
constexpr int BLOCK4 = 32 * LANE4;
constexpr int PER_SCALE = 4;

__device__ __forceinline__ uint4 ld_nc(const uint4* p) { return tf_common::ld_nc(p); }

using tf_common::fp8pair;

template <int M>
struct Stage {
  uint4 w[M][LANE4];
  uint2 xa[2], xb[2];
};

template <int M>
__device__ __forceinline__ void load_stage(Stage<M>& st, const uint4* blk, int g, int lane, int t,
                                           const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0, bool v1) {
  const uint4* b = blk + (size_t)g * (M * BLOCK4) + lane * LANE4;
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int h = 0; h < LANE4; ++h) st.w[m][h] = ld_nc(b + m * BLOCK4 + h);
  const uint2 zero = make_uint2(0u, 0u);
  const int k0 = g * 32 + 4 * t;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    st.xa[h] = v0 ? __ldg(reinterpret_cast<const uint2*>(x0 + k0 + 16 * h)) : zero;
    st.xb[h] = v1 ? __ldg(reinterpret_cast<const uint2*>(x1 + k0 + 16 * h)) : zero;
  }
}

template <int M>
__device__ __forceinline__ void compute_stage(float (&part)[M][NTW][4], const Stage<M>& st) {
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t a0 = st.xa[h].x, a2 = st.xa[h].y, a1 = st.xb[h].x, a3 = st.xb[h].y;
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        const uint32_t word = comp(st.w[m][h], j);
        mma(part[m][j], a0, a1, a2, a3, fp8pair(word), fp8pair(word >> 16));
      }
    }
}

template <int M>
__device__ __forceinline__ void k_loop(float (&acc)[M][1][NTW][4], const uint4* blk, const float* sc, int KG,
                                       int lane, int t, const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0,
                                       bool v1, int sstride) {
  constexpr int D = 2;
  Stage<M> st[D];
  float part[M][NTW][4];
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < KG) load_stage<M>(st[d], blk, d, lane, t, x0, x1, v0, v1);
  for (int g0 = 0; g0 < KG; g0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      const int g = g0 + d;
      if (g < KG) {
        if (g % PER_SCALE == 0) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j) part[m][j][0] = part[m][j][1] = part[m][j][2] = part[m][j][3] = 0.f;
        }
        compute_stage<M>(part, st[d]);
        if (g + D < KG) load_stage<M>(st[d], blk, g + D, lane, t, x0, x1, v0, v1);
        if (g % PER_SCALE == PER_SCALE - 1) {
          const int sg = g / PER_SCALE;
#pragma unroll
          for (int m = 0; m < M; ++m) {
            const float s = __ldg(sc + m * sstride + sg);
#pragma unroll
            for (int j = 0; j < NTW; ++j)
#pragma unroll
              for (int q = 0; q < 4; ++q) acc[m][0][j][q] = fmaf(part[m][j][q], s, acc[m][0][j][q]);
          }
        }
      }
    }
  }
}

template <int M, int EPI, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
    fp8_expert_kernel(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                      const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                      const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                      float limit, int skip) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const int x0r = slots ? pr0 / slots : pr0, x1r = slots ? pr1 / slots : pr1;
      const __nv_bfloat16* x0 = X + (size_t)x0r * x_stride;
      const __nv_bfloat16* x1 = X + (size_t)x1r * x_stride;
      float acc[M][1][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][0][j][0] = acc[m][0][j][1] = acc[m][0][j][2] = acc[m][0][j][3] = 0.f;
      k_loop<M>(acc, blk, sc, KG, lane, t, x0, x1, v0, v1, NR * SG);
      epilogue<EPI, M, 1>(acc, 0, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, limit);
    }
  }
}

constexpr int PWARPS = 4, PSTAGES = 4, PMIN = 1;

template <int M, int RT, int CW>
struct PromptCfg {
  static constexpr int RW = PWARPS / CW;
  static_assert(RW * RT * 16 == 64, "a prompt item holds 64 pairs");
};

template <int M, int EPI, int RT, int CW>
__global__ void __launch_bounds__(PWARPS * 32, PMIN)
    fp8_expert_prompt_kernel(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                             const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                             const int* __restrict__ items, const int* __restrict__ counts,
                             const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip) {
  constexpr int RW = PromptCfg<M, RT, CW>::RW;
  __shared__ uint4 sw[PSTAGES][CW][M * BLOCK4];
  __shared__ uint4 sx[PSTAGES][64][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int cw = warp % CW, rw = warp / CW;
  const int groups = NB / CW;
  const int units = __ldg(counts) * groups;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / groups, cg = unit - it * groups;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const int cb = cg * CW + cw;
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    int pr0[RT], pr1[RT];
    bool v0[RT], v1[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int r0 = (rw * RT + r) * 16;
      v0[r] = r0 + gq < cnt;
      v1[r] = r0 + gq + 8 < cnt;
      pr0[r] = v0[r] ? __ldg(members + first + r0 + gq) : 0;
      pr1[r] = v1[r] ? __ldg(members + first + r0 + gq + 8) : 0;
    }
    const __nv_bfloat16* xrow[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int p = min((threadIdx.x + c * PWARPS * 32) / 4, cnt - 1);
      const int pr = __ldg(members + first + p);
      xrow[c] = X + (size_t)(slots ? pr / slots : pr) * x_stride + ((threadIdx.x + c * PWARPS * 32) % 4) * 8;
    }
    const uint4* base = W + ((size_t)e * NB + cg * CW) * (size_t)KG * (M * BLOCK4);
    auto stage = [&](int g) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int i = threadIdx.x + c * PWARPS * 32;
        cp16(&sx[g % PSTAGES][i / 4][i % 4], xrow[c] + g * 32);
      }
      for (int i = threadIdx.x; i < CW * M * BLOCK4; i += PWARPS * 32) {
        const int c = i / (M * BLOCK4), j = i % (M * BLOCK4);
        cp16(&sw[g % PSTAGES][c][j], base + ((size_t)c * KG + g) * (M * BLOCK4) + j);
      }
    };
    __syncthreads();
#pragma unroll
    for (int g = 0; g < PSTAGES - 1; ++g) {
      if (g < KG) stage(g);
      cp_commit();
    }
    float acc[M][RT][NTW][4];
    float part[M][RT][NTW][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;
    const bool live = rw * RT * 16 < cnt;
    for (int g = 0; g < KG; ++g) {
      cp_wait<PSTAGES - 2>();
      __syncthreads();
      if (g + PSTAGES - 1 < KG) stage(g + PSTAGES - 1);
      cp_commit();
      if (!live) continue;
      if (g % PER_SCALE == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int j = 0; j < NTW; ++j)
              part[m][r][j][0] = part[m][r][j][1] = part[m][r][j][2] = part[m][r][j][3] = 0.f;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint2 xa[RT], xb[RT];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          const int r0 = (rw * RT + r) * 16 + gq;
          xa[r] = reinterpret_cast<const uint2*>(&sx[g % PSTAGES][r0][0])[4 * h + t];
          xb[r] = reinterpret_cast<const uint2*>(&sx[g % PSTAGES][r0 + 8][0])[4 * h + t];
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const uint4 wv = sw[g % PSTAGES][cw][m * BLOCK4 + lane * LANE4 + h];
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            const uint32_t word = comp(wv, j);
#if TF_FP_NATIVE
            const uint32_t b0 = tf_common::e4m3x2(word), b1 = tf_common::e4m3x2(word >> 16);
#else
            const uint32_t b0 = fp8pair(word), b1 = fp8pair(word >> 16);
#endif
#pragma unroll
            for (int r = 0; r < RT; ++r) mma(part[m][r][j], xa[r].x, xb[r].x, xa[r].y, xb[r].y, b0, b1);
          }
        }
      }
      if (g % PER_SCALE == PER_SCALE - 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const float s = __ldg(sc + m * NR * SG + g / PER_SCALE);
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int j = 0; j < NTW; ++j)
#pragma unroll
              for (int q = 0; q < 4; ++q) acc[m][r][j][q] = fmaf(part[m][r][j][q], s, acc[m][r][j][q]);
        }
      }
    }
    cp_wait<0>();
    if (live) {
#pragma unroll
      for (int r = 0; r < RT; ++r)
        epilogue<EPI, M, RT>(acc, r, out, N, cb * COLS + 2 * t, pr0[r], pr1[r], v0[r], v1[r], limit);
    }
  }
}

// The instances fp8_experts_cuda and fp8_experts_prompt_cuda launch: SwiGLU gate-up, fp32 and bf16 down.
template __global__ void fp8_expert_kernel<2, 2, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_kernel<1, 0, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_kernel<1, 3, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_prompt_kernel<2, 2, 2, 2>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_prompt_kernel<1, 0, 4, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_prompt_kernel<1, 3, 4, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
}

// MXFP8 experts (Inkling 2 Mini's layers 20-23): e4m3 codes, one E8M0 scale per output row per 32 inputs. Each code
// times its scale is exact in bf16 (a power of two), so the weights enter the mma decoded and the sums stay fp32.
namespace tf_mxfp8_experts {

using tf_common::fp8pair;
using tf_common::mul2;

constexpr int MXB = 66;  // uint4 a (32 columns, 32 inputs) block: fp8g's 64 of codes, then 32 E8M0 bytes
constexpr int PWARPS = 4, PSTAGES = 4;

// 2^(e - 127) in both bf16 halves: code 0 is 2^-127 (a bf16 subnormal), 255 is NaN.
__device__ __forceinline__ uint32_t e8m0x2(uint32_t e) {
  const uint32_t b = e == 0u ? 0x0040u : e == 255u ? 0x7FC0u : e << 7;
  return b | (b << 16);
}

// Column j * 8 + gq's decoded pair (inputs 4t, 4t + 1) and (4t + 2, 4t + 3) of a lane's word.
template <bool NATIVE = false>
__device__ __forceinline__ void pairs(uint32_t word, uint32_t sv, uint32_t& b0, uint32_t& b1) {
#if TF_FP_NATIVE
  if constexpr (NATIVE) {
    b0 = mul2(tf_common::e4m3x2(word), sv);
    b1 = mul2(tf_common::e4m3x2(word >> 16), sv);
    return;
  }
#endif
  b0 = mul2(fp8pair(word), sv);
  b1 = mul2(fp8pair(word >> 16), sv);
}

template <int M>
struct Stage {
  uint4 w[M][2];
  uint32_t s[M];  // byte j: column j * 8 + gq's scale
  uint2 xa[2], xb[2];
};

template <int M>
__device__ __forceinline__ void load(Stage<M>& st, const uint4* blk, int g, int lane, int gq, int t,
                                     const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0, bool v1) {
  const uint4* b = blk + (size_t)g * (M * MXB);
#pragma unroll
  for (int m = 0; m < M; ++m) {
    st.w[m][0] = tf_common::ld_nc(b + m * MXB + 2 * lane);
    st.w[m][1] = tf_common::ld_nc(b + m * MXB + 2 * lane + 1);
    st.s[m] = __ldg(reinterpret_cast<const unsigned*>(b + m * MXB + 64) + gq);
  }
  const uint2 zero = make_uint2(0u, 0u);
  const int k0 = g * 32 + 4 * t;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    st.xa[h] = v0 ? __ldg(reinterpret_cast<const uint2*>(x0 + k0 + 16 * h)) : zero;
    st.xb[h] = v1 ? __ldg(reinterpret_cast<const uint2*>(x1 + k0 + 16 * h)) : zero;
  }
}

template <int M, bool NATIVE = false>
__device__ __forceinline__ void sum(float (&acc)[M][1][NTW][4], const Stage<M>& st) {
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int j = 0; j < NTW; ++j) {
      const uint32_t sv = e8m0x2((st.s[m] >> (8 * j)) & 0xFFu);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t b0, b1;
        pairs<NATIVE>(comp(st.w[m][h], j), sv, b0, b1);
        mma(acc[m][0][j], st.xa[h].x, st.xb[h].x, st.xa[h].y, st.xb[h].y, b0, b1);
      }
    }
}

// Decode rows: a warp's 32 columns of an item over all K, 16 pairs at a time, two k32 stages in registers.
template <int M, int EPI, bool NATIVE = false>
__device__ __forceinline__ void decode_body(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                            const uint4* __restrict__ W, int KG, int NB, const int* __restrict__ items,
                                            const int* __restrict__ counts, const int* __restrict__ members,
                                            void* __restrict__ out, int N, float cap0, float cap1, int skip) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB;
  for (int unit = blockIdx.x * 4 + (threadIdx.x >> 5); unit < units; unit += gridDim.x * 4) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * MXB);
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const __nv_bfloat16* x0 = X + (size_t)(slots ? pr0 / slots : pr0) * x_stride;
      const __nv_bfloat16* x1 = X + (size_t)(slots ? pr1 / slots : pr1) * x_stride;
      float acc[M][1][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][0][j][0] = acc[m][0][j][1] = acc[m][0][j][2] = acc[m][0][j][3] = 0.f;
      Stage<M> st[2];
#pragma unroll
      for (int d = 0; d < 2; ++d)
        if (d < KG) load<M>(st[d], blk, d, lane, gq, t, x0, x1, v0, v1);
      for (int g0 = 0; g0 < KG; g0 += 2) {
#pragma unroll
        for (int d = 0; d < 2; ++d) {
          if (g0 + d >= KG) break;
          sum<M, NATIVE>(acc, st[d]);
          if (g0 + d + 2 < KG) load<M>(st[d], blk, g0 + d + 2, lane, gq, t, x0, x1, v0, v1);
        }
      }
      epilogue<EPI, M, 1>(acc, 0, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, cap0, cap1);
    }
  }
}

// Prompt rows: items of 64 pairs, CW warps of columns by 4 / CW warps of rows, k32 groups staged in shared memory.
template <int M, int EPI, int RT, int CW>
__device__ __forceinline__ void prompt_body(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                            const uint4* __restrict__ W, int KG, int NB, const int* __restrict__ items,
                                            const int* __restrict__ counts, const int* __restrict__ members,
                                            void* __restrict__ out, int N, float cap0, float cap1, int skip) {
  static_assert((PWARPS / CW) * RT * 16 == 64, "a prompt item holds 64 pairs");
  __shared__ uint4 sw[PSTAGES][CW][M * MXB];
  __shared__ uint4 sx[PSTAGES][64][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int cw = warp % CW, rw = warp / CW;
  const int groups = NB / CW, units = __ldg(counts) * groups;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / groups, cg = unit - it * groups;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const int cb = cg * CW + cw;
    int pr0[RT], pr1[RT];
    bool v0[RT], v1[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int r0 = (rw * RT + r) * 16;
      v0[r] = r0 + gq < cnt;
      v1[r] = r0 + gq + 8 < cnt;
      pr0[r] = v0[r] ? __ldg(members + first + r0 + gq) : 0;
      pr1[r] = v1[r] ? __ldg(members + first + r0 + gq + 8) : 0;
    }
    const __nv_bfloat16* xrow[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int i = threadIdx.x + c * PWARPS * 32, pr = __ldg(members + first + min(i / 4, cnt - 1));
      xrow[c] = X + (size_t)(slots ? pr / slots : pr) * x_stride + (i % 4) * 8;
    }
    const uint4* base = W + ((size_t)e * NB + cg * CW) * (size_t)KG * (M * MXB);
    auto stage = [&](int g) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int i = threadIdx.x + c * PWARPS * 32;
        cp16(&sx[g % PSTAGES][i / 4][i % 4], xrow[c] + g * 32);
      }
      for (int i = threadIdx.x; i < CW * M * MXB; i += PWARPS * 32) {
        const int c = i / (M * MXB), j = i % (M * MXB);
        cp16(&sw[g % PSTAGES][c][j], base + ((size_t)c * KG + g) * (M * MXB) + j);
      }
    };
    __syncthreads();
#pragma unroll
    for (int g = 0; g < PSTAGES - 1; ++g) {
      if (g < KG) stage(g);
      cp_commit();
    }
    float acc[M][RT][NTW][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;
    const bool live = rw * RT * 16 < cnt;
    for (int g = 0; g < KG; ++g) {
      cp_wait<PSTAGES - 2>();
      __syncthreads();
      if (g + PSTAGES - 1 < KG) stage(g + PSTAGES - 1);
      cp_commit();
      if (!live) continue;
      const int sg = g % PSTAGES;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint2 xa[RT], xb[RT];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          const int r0 = (rw * RT + r) * 16 + gq;
          xa[r] = reinterpret_cast<const uint2*>(&sx[sg][r0][0])[4 * h + t];
          xb[r] = reinterpret_cast<const uint2*>(&sx[sg][r0 + 8][0])[4 * h + t];
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const uint4 wv = sw[sg][cw][m * MXB + 2 * lane + h];
          const uint32_t s4 = reinterpret_cast<const uint32_t*>(&sw[sg][cw][m * MXB + 64])[gq];
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            uint32_t b0, b1;
            pairs(comp(wv, j), e8m0x2((s4 >> (8 * j)) & 0xFFu), b0, b1);
#pragma unroll
            for (int r = 0; r < RT; ++r) mma(acc[m][r][j], xa[r].x, xb[r].x, xa[r].y, xb[r].y, b0, b1);
          }
        }
      }
    }
    cp_wait<0>();
    if (live) {
#pragma unroll
      for (int r = 0; r < RT; ++r)
        epilogue<EPI, M, RT>(acc, r, out, N, cb * COLS + 2 * t, pr0[r], pr1[r], v0[r], v1[r], cap0, cap1);
    }
  }
}

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
__device__ __forceinline__ void mma_mxfp8(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                          uint32_t sfa, uint32_t sfb) {
  const uint16_t z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
}
#else
__device__ __forceinline__ void mma_mxfp8(float (&)[4], const uint32_t (&)[4], uint32_t, uint32_t, uint32_t,
                                          uint32_t) {
  __trap();
}
#endif

// Pre-quantized MXFP8 prompt rows on Blackwell native MXFP8 block-scaled tensor cores (sm_120a / sm_121a).
template <int M, int EPI, int RT, int CW, bool QUANT_OUT = false>
__device__ __forceinline__ void prompt_body_tc_q(const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xsc,
                                                 int x_stride, int slots, const uint4* __restrict__ W, int KG, int NB,
                                                 const int* __restrict__ items, const int* __restrict__ counts,
                                                 const int* __restrict__ members, void* __restrict__ out, int N,
                                                 float cap0, float cap1, int skip,
                                                 uint8_t* __restrict__ out_sc = nullptr) {
  static_assert((PWARPS / CW) * RT * 16 == 64, "a prompt item holds 64 pairs");
  __shared__ uint4 sw[PSTAGES][CW][M * MXB];
  __shared__ uint4 sx[PSTAGES][64][2];
  __shared__ uint8_t asc[PSTAGES][64];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
  const int cw = warp % CW, rw = warp / CW;
  const int groups = NB / CW, units = __ldg(counts) * groups;
  const int s_stride = x_stride >> 5;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / groups, cg = unit - it * groups;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const int cb = cg * CW + cw;
    int pr0[RT], pr1[RT];
    bool v0[RT], v1[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int r0 = (rw * RT + r) * 16;
      v0[r] = r0 + gq < cnt;
      v1[r] = r0 + gq + 8 < cnt;
      pr0[r] = v0[r] ? __ldg(members + first + r0 + gq) : 0;
      pr1[r] = v1[r] ? __ldg(members + first + r0 + gq + 8) : 0;
    }
    const int pr_c = __ldg(members + first + min(tid >> 1, cnt - 1));
    const uint8_t* xrow = xc + (size_t)(slots ? pr_c / slots : pr_c) * x_stride + (tid & 1) * 16;
    const uint8_t* srow = nullptr;
    if (tid < 64) {
      const int pr_s = __ldg(members + first + min(tid, cnt - 1));
      srow = xsc + (size_t)(slots ? pr_s / slots : pr_s) * s_stride;
    }
    const uint4* base = W + ((size_t)e * NB + cg * CW) * (size_t)KG * (M * MXB);
    auto stage = [&](int g) {
      cp16(&sx[g % PSTAGES][tid >> 1][tid & 1], xrow + g * 32);
      if (tid < 64) asc[g % PSTAGES][tid] = srow[g];
      for (int i = tid; i < CW * M * MXB; i += PWARPS * 32) {
        const int c = i / (M * MXB), j = i % (M * MXB);
        cp16(&sw[g % PSTAGES][c][j], base + ((size_t)c * KG + g) * (M * MXB) + j);
      }
    };
    __syncthreads();
#pragma unroll
    for (int g = 0; g < PSTAGES - 1; ++g) {
      if (g < KG) stage(g);
      cp_commit();
    }
    float acc[M][RT][NTW][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;
    const bool live = rw * RT * 16 < cnt;
    for (int g = 0; g < KG; ++g) {
      cp_wait<PSTAGES - 2>();
      __syncthreads();
      if (g + PSTAGES - 1 < KG) stage(g + PSTAGES - 1);
      cp_commit();
      if (!live) continue;
      const int sg = g % PSTAGES;
      uint32_t a[RT][4];
      uint32_t sfa[RT];
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const int r0 = (rw * RT + r) * 16;
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&sx[sg][r0 + gq][0]);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&sx[sg][r0 + gq + 8][0]);
        a[r][0] = p0[t];
        a[r][1] = p1[t];
        a[r][2] = p0[4 + t];
        a[r][3] = p1[4 + t];
        sfa[r] = (lane & 1) ? static_cast<uint32_t>(asc[sg][r0 + gq + 8]) : static_cast<uint32_t>(asc[sg][r0 + gq]);
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 wv0 = sw[sg][cw][m * MXB + 2 * lane];
        const uint4 wv1 = sw[sg][cw][m * MXB + 2 * lane + 1];
        const uint32_t s4 = reinterpret_cast<const uint32_t*>(&sw[sg][cw][m * MXB + 64])[gq];
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
          const uint32_t b0 = comp(wv0, j), b1 = comp(wv1, j);
          const uint32_t sfb = (s4 >> (8 * j)) & 0xFFu;
#pragma unroll
          for (int r = 0; r < RT; ++r) mma_mxfp8(acc[m][r][j], a[r], b0, b1, sfa[r], sfb);
        }
      }
    }
    cp_wait<0>();
    if (live) {
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        if constexpr (QUANT_OUT && EPI == 4 && M == 2) {
          const int kb = N >> 5;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const bool live_h = h ? v1[r] : v0[r];
            const int row = h ? pr1[r] : pr0[r];
            float vf[4][2];
            float amax = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float a0 = acc[0][r][j][2 * h], a1 = acc[0][r][j][2 * h + 1];
              const float u0 = acc[1][r][j][2 * h], u1 = acc[1][r][j][2 * h + 1];
              float o0, o1;
              if (cap1 < 0.f) {
                o0 = softcap_swiglu(bf(a0), bf(u0), cap0, -cap1);
                o1 = softcap_swiglu(bf(a1), bf(u1), cap0, -cap1);
              } else {
                o0 = softcap_swiglu(a0, u0, cap0, cap1);
                o1 = softcap_swiglu(a1, u1, cap0, cap1);
              }
              vf[j][0] = bf(o0);
              vf[j][1] = bf(o1);
              amax = fmaxf(amax, fmaxf(fabsf(vf[j][0]), fabsf(vf[j][1])));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            uint32_t ue = 127u;
            float inv = 1.f;
            if (amax > 0.f) {
              const uint32_t u = __float_as_uint(amax * (1.f / 448.f));
              ue = ((u >> 23) & 0xFFu) + ((u & 0x7FFFFFu) != 0u ? 1u : 0u);
              if (ue < 1u) ue = 1u;
              if (ue > 254u) ue = 254u;
              inv = __uint_as_float((254u - ue) << 23);
            }
            if (live_h) {
              uint8_t* dst = reinterpret_cast<uint8_t*>(out) + static_cast<size_t>(row) * N + cb * 32;
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const uint32_t b0 = __nv_cvt_float_to_fp8(vf[j][0] * inv, __NV_SATFINITE, __NV_E4M3);
                const uint32_t b1 = __nv_cvt_float_to_fp8(vf[j][1] * inv, __NV_SATFINITE, __NV_E4M3);
                *reinterpret_cast<uint16_t*>(dst + j * 8 + 2 * t) = static_cast<uint16_t>(b0 | (b1 << 8));
              }
              if (t == 0) out_sc[static_cast<size_t>(row) * kb + cb] = static_cast<uint8_t>(ue);
            }
          }
        } else {
          epilogue<EPI, M, RT>(acc, r, out, N, cb * COLS + 2 * t, pr0[r], pr1[r], v0[r], v1[r], cap0, cap1);
        }
      }
    }
  }
}

}  // namespace tf_mxfp8_experts

// Pre-quantize BF16 rows [M, K] into E4M3 codes [M, K] and UE8M0 scales [M, K/32] (one thread per 32-value block).
extern "C" __global__ void __launch_bounds__(256)
    tf_mxfp8_quant_x(const __nv_bfloat16* __restrict__ X, int x_stride, int M, int K, uint8_t* __restrict__ codes,
                     uint8_t* __restrict__ scales) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int kb = K >> 5;
  if (idx >= static_cast<long long>(M) * kb) return;
  const int row = static_cast<int>(idx / kb), blk = static_cast<int>(idx % kb);
  const __nv_bfloat16* src = X + static_cast<size_t>(row) * x_stride + blk * 32;
  float f[32];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 v = *reinterpret_cast<const uint4*>(src + i * 8);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 ab = __bfloat1622float2(p[j]);
      f[i * 8 + 2 * j] = ab.x;
      f[i * 8 + 2 * j + 1] = ab.y;
      amax = fmaxf(amax, fmaxf(fabsf(ab.x), fabsf(ab.y)));
    }
  }
  uint32_t ue = 127u;
  float inv = 1.f;
  if (amax > 0.f) {
    const uint32_t u = __float_as_uint(amax * (1.f / 448.f));
    ue = ((u >> 23) & 0xFFu) + ((u & 0x7FFFFFu) != 0u ? 1u : 0u);
    if (ue < 1u) ue = 1u;
    if (ue > 254u) ue = 254u;
    inv = __uint_as_float((254u - ue) << 23);
  }
  scales[static_cast<size_t>(row) * kb + blk] = static_cast<uint8_t>(ue);
  uint32_t* dst = reinterpret_cast<uint32_t*>(codes + static_cast<size_t>(row) * K + blk * 32);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t b0 = __nv_cvt_float_to_fp8(f[4 * k + 0] * inv, __NV_SATFINITE, __NV_E4M3);
    const uint32_t b1 = __nv_cvt_float_to_fp8(f[4 * k + 1] * inv, __NV_SATFINITE, __NV_E4M3);
    const uint32_t b2 = __nv_cvt_float_to_fp8(f[4 * k + 2] * inv, __NV_SATFINITE, __NV_E4M3);
    const uint32_t b3 = __nv_cvt_float_to_fp8(f[4 * k + 3] * inv, __NV_SATFINITE, __NV_E4M3);
    dst[k] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
}

// The MXFP8 entries (cap0, cap1: the gate's and the up's caps; the downs ignore them), 128 threads each.
#define TF_MX_ENTRY(NAME, BODY)                                                                                     \
  extern "C" __global__ void __launch_bounds__(128)                                                                 \
      NAME(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W, int KG,       \
           int NB, const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, \
           void* __restrict__ out, int N, float cap0, float cap1, int skip) {                                      \
    tf_mxfp8_experts::BODY(X, x_stride, slots, W, KG, NB, items, counts, members, out, N, cap0, cap1, skip);      \
  }
#define TF_MX_ARGS(...) __VA_ARGS__
TF_MX_ENTRY(tf_mxfp8_softcap, decode_body<TF_MX_ARGS(2, 4)>)
TF_MX_ENTRY(tf_mxfp8_softcap_nat, decode_body<TF_MX_ARGS(2, 4, true)>)
TF_MX_ENTRY(tf_mxfp8_down_f32, decode_body<TF_MX_ARGS(1, 0)>)
TF_MX_ENTRY(tf_mxfp8_down_f32_nat, decode_body<TF_MX_ARGS(1, 0, true)>)
TF_MX_ENTRY(tf_mxfp8_down_bf16, decode_body<TF_MX_ARGS(1, 3)>)
TF_MX_ENTRY(tf_mxfp8_prompt_softcap, prompt_body<TF_MX_ARGS(2, 4, 2, 2)>)
TF_MX_ENTRY(tf_mxfp8_prompt_down, prompt_body<TF_MX_ARGS(1, 3, 4, 4)>)

#define TF_MX_TCQ(NAME, BODY)                                                                                        \
  extern "C" __global__ void __launch_bounds__(128)                                                                  \
      NAME(const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xsc, int x_stride, int slots,                 \
           const uint4* __restrict__ W, int KG, int NB, const int* __restrict__ items,                               \
           const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,           \
           float cap0, float cap1, int skip) {                                                                       \
    tf_mxfp8_experts::BODY(xc, xsc, x_stride, slots, W, KG, NB, items, counts, members, out, N, cap0, cap1, skip);  \
  }
TF_MX_TCQ(tf_mxfp8_prompt_softcap_tc_q, prompt_body_tc_q<TF_MX_ARGS(2, 4, 2, 2)>)
TF_MX_TCQ(tf_mxfp8_prompt_down_tc_q, prompt_body_tc_q<TF_MX_ARGS(1, 3, 4, 4)>)

extern "C" __global__ void __launch_bounds__(128)
    tf_mxfp8_prompt_softcap_tc_qq(const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xsc, int x_stride,
                                  int slots, const uint4* __restrict__ W, int KG, int NB,
                                  const int* __restrict__ items, const int* __restrict__ counts,
                                  const int* __restrict__ members, void* __restrict__ out_codes,
                                  uint8_t* __restrict__ out_scales, int N, float cap0, float cap1, int skip) {
  tf_mxfp8_experts::prompt_body_tc_q<2, 4, 2, 2, true>(xc, xsc, x_stride, slots, W, KG, NB, items, counts, members,
                                                       out_codes, N, cap0, cap1, skip, out_scales);
}
