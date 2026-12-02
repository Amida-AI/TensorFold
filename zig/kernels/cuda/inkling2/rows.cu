// Inkling 2's prompt-row kernels: the router's row dots in tiles (tf_ink2_rowdot's bits), the dense GEMM's epilogue.
#include <cstdint>

#include "exl3_candidate.cuh"

namespace ink2r {

constexpr int kRows = 32, kOuts = 16, kCols = 128;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

}  // namespace ink2r

// fp32 sigmoid?(x[row] . W[j]): lane l sums columns l, l + 32, ... then the xor tree, as tf_ink2_rowdot; C % 128 == 0.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_rowdot_tiles(const uint16_t* __restrict__ x,
                                                                       const uint16_t* __restrict__ W,
                                                                       float* __restrict__ out, int rows, int J,
                                                                       int C, int act) {
    using namespace ink2r;
    __shared__ float xs[kRows][kCols];
    __shared__ float ws[kOuts][kCols];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = blockIdx.x * kRows, j0 = blockIdx.y * kOuts;
    float acc[4][kOuts];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < kOuts; ++j) acc[i][j] = 0.0f;
    for (int c0 = 0; c0 < C; c0 += kCols) {
        __syncthreads();
        for (int e = threadIdx.x; e < (kRows + kOuts) * kCols / 8; e += 256) {
            const int r = e / (kCols / 8), c = (e % (kCols / 8)) * 8;
            const bool wrow = r >= kRows;
            const int src = wrow ? j0 + r - kRows : r0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (src < (wrow ? J : rows))
                v = *reinterpret_cast<const uint4*>((wrow ? W : x) + static_cast<size_t>(src) * C + c0 + c);
            float* d = wrow ? &ws[r - kRows][c] : &xs[r][c];
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};
            for (int k = 0; k < 4; ++k) {
                d[2 * k] = ink2r::bf(static_cast<uint16_t>(u[k] & 0xffffu));
                d[2 * k + 1] = ink2r::bf(static_cast<uint16_t>(u[k] >> 16));
            }
        }
        __syncthreads();
        for (int m = 0; m < kCols / 32; ++m) {
            const int c = m * 32 + lane;
            float xv[4], wv[kOuts];
#pragma unroll
            for (int i = 0; i < 4; ++i) xv[i] = xs[warp * 4 + i][c];
#pragma unroll
            for (int j = 0; j < kOuts; ++j) wv[j] = ws[j][c];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < kOuts; ++j) acc[i][j] += xv[i] * wv[j];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = r0 + warp * 4 + i;
#pragma unroll
        for (int j = 0; j < kOuts; ++j) {
            float s = acc[i][j];
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane != 0 || row >= rows || j0 + j >= J) continue;
            out[static_cast<size_t>(row) * J + j0 + j] = act == 1 ? 1.0f / (1.0f + expf(-s)) : s;
        }
    }
}

// A warp a (row, 128-column block) of a prompt GEMM's fp32 sums: transform, svh, 2^-3 (tf_exl3_prompt_job's tail).
extern "C" __global__ void __launch_bounds__(32) tf_ink2_prompt_tail(const float* __restrict__ z, const __half* svh,
                                                                     unsigned n, uint8_t* y, unsigned y_f32) {
    const unsigned lane = threadIdx.x, row = blockIdx.y, ob = blockIdx.x;
    float v[4];
    for (int q = 0; q < 4; ++q) v[q] = z[static_cast<uint64_t>(row) * n + ob * 128 + lane + 32 * q];
    tf_exl3_fwht(v, lane);
    for (int q = 0; q < 4; ++q) {
        const unsigned c = ob * 128 + lane + 32 * q;
        tf_exl3_store(y, static_cast<uint64_t>(row) * n + c, __fmul_rn(v[q], __fmul_rn(__half2float(svh[c]), 0.125f)), y_f32);
    }
}

// ---- TF_INKLING2_ROWS_TC: prompt-row dots on bf16 tensor cores (E2: the same products, fp32 sums reordered). ----
// out[row * ostride + j] = act(x[row] . W[j]) for C % 64 == 0: a warp 16 rows, 8 NT outputs; a block 64 rows.
// act 0: the sum; 1: sigmoid (the router); 2: float(bf16(sum)) * scale[j] (the conv taps, torch's bf16 linear).
// Lane t's operands of k step s are physical columns 16 t + 4 s + {0, 1} and 16 t + 4 s + {2, 3}: 16 consecutive bf16 a row.
namespace ink2r {

__device__ __forceinline__ void ld16(uint32_t (&p)[8], const uint16_t* src) {
    const uint4 u0 = *reinterpret_cast<const uint4*>(src), u1 = *reinterpret_cast<const uint4*>(src + 8);
    p[0] = u0.x; p[1] = u0.y; p[2] = u0.z; p[3] = u0.w; p[4] = u1.x; p[5] = u1.y; p[6] = u1.z; p[7] = u1.w;
}

__device__ __forceinline__ void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

template <int NT>
__device__ __forceinline__ void rowdotTc(const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, float* __restrict__ out,
                                         const float* __restrict__ scale, int rows, int J, int C, long long ostride, int act) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, gq = lane >> 2, t = lane & 3;
    const int r0 = blockIdx.x * 64 + w * 16, j0 = blockIdx.y * 8 * NT;
    const int rl = r0 + gq, rh = r0 + gq + 8;
    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[n][q] = 0.0f;
    for (int k0 = 0; k0 < C; k0 += 64) {
        uint32_t xl[8], xh[8];
        const int c = k0 + 16 * t;
        if (rl < rows) ld16(xl, x + static_cast<size_t>(rl) * C + c);
        else
#pragma unroll
            for (int q = 0; q < 8; ++q) xl[q] = 0u;
        if (rh < rows) ld16(xh, x + static_cast<size_t>(rh) * C + c);
        else
#pragma unroll
            for (int q = 0; q < 8; ++q) xh[q] = 0u;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int jn = j0 + 8 * n + gq;
            uint32_t b[8];
            if (jn < J) ld16(b, W + static_cast<size_t>(jn) * C + c);
            else
#pragma unroll
                for (int q = 0; q < 8; ++q) b[q] = 0u;
#pragma unroll
            for (int s = 0; s < 4; ++s) mma(acc[n], xl[2 * s], xh[2 * s], xl[2 * s + 1], xh[2 * s + 1], b[2 * s], b[2 * s + 1]);
        }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int row = q < 2 ? rl : rh, j = j0 + 8 * n + 2 * t + (q & 1);
            if (row >= rows || j >= J) continue;
            float v = acc[n][q];
            if (act == 1) v = 1.0f / (1.0f + expf(-v));
            else if (act == 2) v = __fmul_rn(__bfloat162float(__float2bfloat16_rn(v)), scale[j]);
            out[static_cast<size_t>(row) * ostride + j] = v;
        }
}

}  // namespace ink2r

extern "C" __global__ void __launch_bounds__(128) tf_ink2_rowdot_tc16(const uint16_t* x, const uint16_t* W, float* out, const float* scale,
                                                                    int rows, int J, int C, long long ostride, int act) {
    ink2r::rowdotTc<16>(x, W, out, scale, rows, J, C, ostride, act);
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2_rowdot_tc4(const uint16_t* x, const uint16_t* W, float* out, const float* scale,
                                                                   int rows, int J, int C, long long ostride, int act) {
    ink2r::rowdotTc<4>(x, W, out, scale, rows, J, C, ostride, act);
}
