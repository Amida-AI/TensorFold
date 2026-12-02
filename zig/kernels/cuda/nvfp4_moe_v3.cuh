// TF_INKLING2_PROMPT_MOE_V3: prompt_tiles_tc_q's prompt MoE tiles with fewer instructions and the loads kept in
// flight, every output bit for bit (each MMA chain's k order, operands and scales, each epilogue value):
// - the input scales stage by cp.async like the codes and weights: no warp waits on a global load in the k loop;
// - a gate-up item of two 64-row halves is one pipeline of 2 x KG/2 stages: the second half's first stages load
//   while the first half sums its last ones and writes its epilogue, rather than draining and restarting;
// - the gate-up sums two k steps a barrier (PAIR), loading the next two into the slots the last two left;
// - each B fragment is unpack_k4's nibbles by one byte permute and a nibble swap, its scale word by byte permutes;
// - the soft-capped SwiGLU divides without the division's per-value range branch when every live row's operands
//   are in range (otherwise the batch divides again as before), and the quad's FP4 bytes pack in two shuffles.
// Included inside namespace tf_nvfp4_experts, after prompt_tiles_tc_q.

// softcap_swiglu's value bit for bit: one division for the sigmoid's either branch, and g / gc as g * (1 / gc) when
// gc is a power of two (both the correctly rounded g / gc).
__device__ __forceinline__ float v3_softcap(float g, float u, float gc, float uc, bool p2, float igc) {
  const float e = expf(-fabsf(g)), sg = (g >= 0.f ? 1.f : e) / (1.f + e);
  return gc * tanhf(p2 ? g * igc : g / gc) * sg * (uc * tanhf(u / uc));
}

// a / b as the compiler's division takes it when its range check passes (reciprocal, one Newton step, a corrected
// quotient): within 2^-60 .. 2^60 for |a| and |b| that check passes and this is the correctly rounded quotient.
// `ok` drops when an operand is outside, and the caller then divides again.
__device__ __forceinline__ float v3_div(float a, float b, bool& ok) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(b));
  r = __fmaf_rn(r, __fmaf_rn(-b, r, 1.0f), r);
  const float q = __fmaf_rn(a, r, 0.0f);
  const float aa = fabsf(a), ab = fabsf(b);
  ok = ok && aa >= 0x1p-60f && aa <= 0x1p60f && ab >= 0x1p-60f && ab <= 0x1p60f;
  return __fmaf_rn(r, __fmaf_rn(-b, q, a), q);
}

// v3_softcap without branches in its divisions, for a batch whose `ok` the warp checks once.
__device__ __forceinline__ float v3_softcap_fast(float g, float u, float gc, float uc, bool p2, float igc, bool& ok) {
  const float e = expf(-fabsf(g)), sg = v3_div(g >= 0.f ? 1.f : e, 1.f + e, ok);
  const float gx = p2 ? g * igc : v3_div(g, gc, ok);
  return gc * tanhf(gx) * sg * (uc * tanhf(v3_div(u, uc, ok)));
}

template <int M, int RT, int WN, int NT, bool QUANT_OUT, int EPI, int RIO, int TA>
__device__ __forceinline__ void v3_epilogue(float (&acc)[M][TA][NTW][4], const float* __restrict__ scale, int e,
                                            const int* __restrict__ members, void* __restrict__ out, int N, float limit,
                                            float limit2, uint8_t* __restrict__ out_sc, int cb, int first, int cnt,
                                            int gq, int t) {
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const float g = __ldg(scale + e * M + m);
#pragma unroll
    for (int r = 0; r < NT; ++r)
#pragma unroll
      for (int j = 0; j < NTW; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[m][r][j][q] *= g;
  }
  // a power-of-two gate cap divides as its reciprocal multiplies: the same correctly rounded quotient
  const bool p2 = (__float_as_uint(limit) & 0x007FFFFFu) == 0u && limit > 0.f && !isinf(limit);
  const float igc = 1.0f / limit;
#pragma unroll
  for (int r = 0; r < NT; ++r) {
    const int m0 = 16 * r + gq, m1 = m0 + 8;
    const bool v0 = m0 < cnt, v1 = m1 < cnt;
    const int p0 = v0 ? __ldg(members + first + m0) : 0, p1 = v1 ? __ldg(members + first + m1) : 0;
    if constexpr (QUANT_OUT && EPI == 4 && M == 2) {
      const int kb = N >> 4;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const bool live_h = h ? v1 : v0;
        const int row = RIO == 2 ? first + (h ? m1 : m0) : (h ? p1 : p0);
        // the soft caps' inputs as softcap_swiglu takes them (bf16-rounded with round caps)
        const bool rc = limit2 < 0.f;
        const float uc = rc ? -limit2 : limit2;
        float gi[4][2], ui[4][2], vf[4][2];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            gi[j][c] = rc ? bf(acc[0][r][j][2 * h + c]) : acc[0][r][j][2 * h + c];
            ui[j][c] = rc ? bf(acc[1][r][j][2 * h + c]) : acc[1][r][j][2 * h + c];
          }
        bool ok = true;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int c = 0; c < 2; ++c) vf[j][c] = v3_softcap_fast(gi[j][c], ui[j][c], limit, uc, p2, igc, ok);
        if (__any_sync(0xffffffffu, live_h && !ok)) {  // rows past the item's end are never written
#pragma unroll
          for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int c = 0; c < 2; ++c) vf[j][c] = v3_softcap(gi[j][c], ui[j][c], limit, uc, p2, igc);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) vf[j][0] = bf(vf[j][0]), vf[j][1] = bf(vf[j][1]);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          const int j0 = 2 * b, j1 = 2 * b + 1;
          float amax = fmaxf(fmaxf(fabsf(vf[j0][0]), fabsf(vf[j0][1])), fmaxf(fabsf(vf[j1][0]), fabsf(vf[j1][1])));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
          const nvfp4q::Scale sc = nvfp4q::block_scale(amax, 1.0f);
          const uint32_t b0 = nvfp4q::e2m1(vf[j0][0] * sc.mul) | (nvfp4q::e2m1(vf[j0][1] * sc.mul) << 4);
          const uint32_t b1 = nvfp4q::e2m1(vf[j1][0] * sc.mul) | (nvfp4q::e2m1(vf[j1][1] * sc.mul) << 4);
          // the quad's bytes in lane order, two shuffles: lane t + 1's pair beside t's, then t + 2's pairs above
          const uint32_t x = b0 | (b1 << 16);
          const uint32_t y = x | (__shfl_down_sync(0xffffffffu, x, 1) << 8);
          const uint32_t z = __shfl_down_sync(0xffffffffu, y, 2);
          const uint32_t w0 = (y & 0xFFFFu) | (z << 16), w1 = (y >> 16) | (z & 0xFFFF0000u);
          if (live_h && t == 0) {
            const int blk = cb * 2 + b;
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out) + static_cast<size_t>(row) * (N >> 1) + blk * 8) =
                make_uint2(w0, w1);
            out_sc[static_cast<size_t>(row) * kb + blk] = static_cast<uint8_t>(sc.sf8);
          }
        }
      }
    } else {
      epilogue<EPI, M, TA>(acc, r, out, N, cb * COLS + 2 * t, p0, p1, v0, v1, limit, limit2);
    }
  }
}

// unpack_k4(lo, half) | unpack_k4(hi, half) << 16 in three operations: the four bytes it reads, then each half word's
// middle nibbles swapped (n0 n1 n4 n5 -> n0 n4 n1 n5).
__device__ __forceinline__ uint32_t v3_nib(uint32_t lo, uint32_t hi, uint32_t sel) {
  const uint32_t t = __byte_perm(lo, hi, sel);
  return (t & 0xF00FF00Fu) | ((t >> 4) & 0x00F000F0u) | ((t << 4) & 0x0F000F00u);
}

// One k step's sums over the stage at `xcs` (prompt_tiles_tc_q's loop body, bit for bit).
template <int M, int RT, int WN, int NT, int TA>
__device__ __forceinline__ void v3_sum(float (&acc)[M][TA][NTW][4], const uint4* xcs, int wn, int gq, int t) {
  using P = Prompt4Q<M, RT, 1, WN>;
  const int t_lo = (t & 1) * 2, t_hi = t_lo + 1, thalf = t >> 1;
  // the lane's fragment bytes (unpack_k4's nibbles: bytes 0 and 2, or 1 and 3, of each word) and its scale bytes
  const uint32_t wsel = thalf ? 0x7531u : 0x6420u;
  const uint32_t sb0 = gq & 1, ssel0 = sb0 | ((4 + sb0) << 4), ssel1 = (2 + sb0) | ((6 + sb0) << 4);
  const uint32_t* xss = reinterpret_cast<const uint32_t*>(xcs + P::XU);
  const uint4* ws0 = xcs + P::XU + P::XSU + (wn * P::SG) * P::WB;
  const uint4* ws1 = ws0 + P::WB;
  uint32_t a[TA][4], sa[TA];
#pragma unroll
  for (int r = 0; r < NT; ++r) {
    const int r0 = 16 * r;
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(xcs + (r0 + gq) * P::XC);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(xcs + (r0 + gq + 8) * P::XC);
    a[r][0] = p0[t];
    a[r][1] = p1[t];
    a[r][2] = p0[4 + t];
    a[r][3] = p1[4 + t];
    sa[r] = (t & 1) ? xss[r0 + gq + 8] : xss[r0 + gq];
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const uint4 w0_lo = ws0[m * BLOCK4 + gq * 4 + t_lo];
    const uint4 w0_hi = ws0[m * BLOCK4 + gq * 4 + t_hi];
    const uint4 w1_lo = ws1[m * BLOCK4 + gq * 4 + t_lo];
    const uint4 w1_hi = ws1[m * BLOCK4 + gq * 4 + t_hi];
    const uint2 sc0_0 = reinterpret_cast<const uint2*>(ws0 + m * BLOCK4 + 32)[(gq >> 1) * 2 + 0];
    const uint2 sc0_1 = reinterpret_cast<const uint2*>(ws0 + m * BLOCK4 + 32)[(gq >> 1) * 2 + 1];
    const uint2 sc1_0 = reinterpret_cast<const uint2*>(ws1 + m * BLOCK4 + 32)[(gq >> 1) * 2 + 0];
    const uint2 sc1_1 = reinterpret_cast<const uint2*>(ws1 + m * BLOCK4 + 32)[(gq >> 1) * 2 + 1];
#pragma unroll
    for (int j = 0; j < NTW; ++j) {
      const uint32_t b0 = v3_nib(comp(w0_lo, j), comp(w0_hi, j), wsel);
      const uint32_t b1 = v3_nib(comp(w1_lo, j), comp(w1_hi, j), wsel);
      const uint32_t ssel = (j & 1) ? ssel1 : ssel0;
      const uint32_t p = __byte_perm(j < 2 ? sc0_0.x : sc0_0.y, j < 2 ? sc0_1.x : sc0_1.y, ssel);
      const uint32_t q = __byte_perm(j < 2 ? sc1_0.x : sc1_0.y, j < 2 ? sc1_1.x : sc1_1.y, ssel);
      const uint32_t sb = __byte_perm(p, q, 0x5410u);
#pragma unroll
      for (int r = 0; r < NT; ++r) mma4::mma_fp4(acc[m][r][j], a[r], b0, b1, sa[r], sb);
    }
  }
}

// An item's rows as NT0 row tiles (rows first .. first + 16 RT) and, when NT1 > 0, a second part of NT1 tiles (the
// next 16 RT rows) on the same weights, one cp.async pipeline over both parts' k steps.
template <int M, int EPI, int RT, int WN, int NT0, int NT1, bool QUANT_OUT, int RIO, bool PAIR>
__device__ __forceinline__ void prompt_tiles_v3(const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xsc,
                                                int x_stride, int slots, const uint4* __restrict__ W,
                                                const float* __restrict__ scale, int KG, int NB,
                                                const int* __restrict__ members, void* __restrict__ out, int N,
                                                float limit, int cbt, int e, int first, int cnt, float limit2,
                                                uint8_t* __restrict__ out_sc) {
  using P = Prompt4Q<M, RT, 1, WN>;
  constexpr int STAGES = P::STAGES, BM = P::BM, TA = NT0 > NT1 ? NT0 : NT1;
  static_assert(P::XPT == 1 || P::XPT == 2, "one or two input copies a thread");
  extern __shared__ uint4 sm[];
  const int tid = threadIdx.x, lane = tid & 31, wn = tid >> 5;
  const int t = lane & 3, gq = lane >> 2, cb = cbt * WN + wn, cbs = min(WN, NB - cbt * WN);
  const int c_stride = x_stride >> 1, s_stride = x_stride >> 4;
  // each thread's input copies and scale word for part 0 and part 1 (null past the item's rows)
  const uint8_t* xs0[P::XPT];
  const uint8_t* xs1[P::XPT];
  int xdst[P::XPT];
#pragma unroll
  for (int i = 0; i < P::XPT; ++i) {
    const int q = tid + i * P::THREADS, r = q / P::XC, c = q - r * P::XC;
    xdst[i] = r * P::XC + c;
    xs0[i] = xs1[i] = nullptr;
    if (q < P::XU && r < cnt) {
      const int p = RIO == 1 ? first + r : __ldg(members + first + r);
      xs0[i] = xc + (size_t)(slots ? p / slots : p) * c_stride + 16 * c;
    }
    if (NT1 > 0 && q < P::XU && BM + r < cnt) {
      const int p = RIO == 1 ? first + BM + r : __ldg(members + first + BM + r);
      xs1[i] = xc + (size_t)(slots ? p / slots : p) * c_stride + 16 * c;
    }
  }
  const uint8_t* ss0 = nullptr;
  const uint8_t* ss1 = nullptr;
  if (tid < BM && tid < cnt) {
    const int p = RIO == 1 ? first + tid : __ldg(members + first + tid);
    ss0 = xsc + (size_t)(slots ? p / slots : p) * s_stride;
  }
  if (NT1 > 0 && tid < BM && BM + tid < cnt) {
    const int p = RIO == 1 ? first + BM + tid : __ldg(members + first + BM + tid);
    ss1 = xsc + (size_t)(slots ? p / slots : p) * s_stride;
  }
  const uint4* wsrc = W + ((size_t)e * NB + cbt * WN) * (size_t)KG * P::WB;
  const int sph = KG >> 1, total = NT1 > 0 ? 2 * sph : sph;
  auto stage = [&](int s, int g) {
    const bool h = NT1 > 0 && g >= sph;
    const int g0 = (h ? g - sph : g) * P::SG;
    uint4* xcs = sm + s * P::SU;
    uint32_t* xss = reinterpret_cast<uint32_t*>(xcs + P::XU);
    uint4* ws = xcs + P::XU + P::XSU;
#pragma unroll
    for (int i = 0; i < P::XPT; ++i) {
      const uint8_t* src = h ? xs1[i] : xs0[i];
      if (src) cp16(xcs + xdst[i], src + (size_t)g0 * 16);
    }
    if (tid < BM) {
      const uint8_t* src = h ? ss1 : ss0;
      if (src) tf_common::cp4(xss + tid, src + (size_t)g0 * 2);
      else xss[tid] = 0u;
    }
    for (int q = tid; q < cbs * P::SG * P::WB; q += P::THREADS) {
      const int j = q / (P::SG * P::WB), o = q - j * P::SG * P::WB;
      cp16(ws + q, wsrc + ((size_t)j * KG + g0) * P::WB + o);
    }
  };
  const bool active = cb < NB;
  float acc[M][TA][NTW][4];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < TA; ++r)
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;
  if (PAIR && STAGES == 4 && (sph & 1) == 0) {
    // two k steps a barrier: steps g, g + 1 sum while g + 2, g + 3 load into the slots g - 2, g - 1 left
    stage(0, 0);
    if (1 < total) stage(1, 1);
    cp_commit();
    for (int g = 0; g < sph; g += 2) {
      cp_wait<0>();
      __syncthreads();
      if (g + 2 < total) stage((g + 2) & 3, g + 2);
      if (g + 3 < total) stage((g + 3) & 3, g + 3);
      cp_commit();
      if (active) {
        v3_sum<M, RT, WN, NT0, TA>(acc, sm + (g & 3) * P::SU, wn, gq, t);
        v3_sum<M, RT, WN, NT0, TA>(acc, sm + ((g + 1) & 3) * P::SU, wn, gq, t);
      }
    }
  } else {
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < total) stage(s, s);
      cp_commit();
    }
    for (int g = 0; g < sph; ++g) {
      cp_wait<STAGES - 2>();
      __syncthreads();
      if (g + STAGES - 1 < total) stage((g + STAGES - 1) % STAGES, g + STAGES - 1);
      cp_commit();
      if (active) v3_sum<M, RT, WN, NT0, TA>(acc, sm + (g % STAGES) * P::SU, wn, gq, t);
    }
  }
  if (active)
    v3_epilogue<M, RT, WN, NT0, QUANT_OUT, EPI, RIO, TA>(acc, scale, e, members, out, N, limit, limit2, out_sc, cb,
                                                         first, cnt, gq, t);
  if constexpr (NT1 > 0) {
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < TA; ++r)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;
    if (PAIR && STAGES == 4 && (sph & 1) == 0) {
      for (int g = sph; g < total; g += 2) {
        cp_wait<0>();
        __syncthreads();
        if (g + 2 < total) stage((g + 2) & 3, g + 2);
        if (g + 3 < total) stage((g + 3) & 3, g + 3);
        cp_commit();
        if (active) {
          v3_sum<M, RT, WN, NT1, TA>(acc, sm + (g & 3) * P::SU, wn, gq, t);
          v3_sum<M, RT, WN, NT1, TA>(acc, sm + ((g + 1) & 3) * P::SU, wn, gq, t);
        }
      }
    } else {
      for (int g = sph; g < total; ++g) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        if (g + STAGES - 1 < total) stage((g + STAGES - 1) % STAGES, g + STAGES - 1);
        cp_commit();
        if (active) v3_sum<M, RT, WN, NT1, TA>(acc, sm + (g % STAGES) * P::SU, wn, gq, t);
      }
    }
    if (active)
      v3_epilogue<M, RT, WN, NT1, QUANT_OUT, EPI, RIO, TA>(acc, scale, e, members, out, N, limit, limit2, out_sc, cb,
                                                           first + BM, cnt - BM, gq, t);
  }
}

// The gate-up's items of up to 128 pairs: part 0 the first 64 rows, part 1 the rest.
template <int M, int EPI, int WN, bool QUANT_OUT, int RIO, bool PAIR>
__device__ __forceinline__ void prompt_body_v3_halves(const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xsc,
                                                      int x_stride, int slots, const uint4* __restrict__ W,
                                                      const float* __restrict__ scale, int KG, int NB,
                                                      const int* __restrict__ items, const int* __restrict__ counts,
                                                      const int* __restrict__ members, void* __restrict__ out, int N,
                                                      float limit, int skip, float limit2, uint8_t* __restrict__ out_sc) {
  const int nbt = (NB + WN - 1) / WN, it = blockIdx.x / nbt, cbt = blockIdx.x - it * nbt;
  if (it >= __ldg(counts)) return;
  const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
  if (e == skip || cnt <= 0) return;
  const int nt0 = min(4, (cnt + 15) >> 4), nt1 = cnt > 64 ? min(4, (cnt - 64 + 15) >> 4) : 0;
#define TF_V3H(A, B)                                                                                              \
  prompt_tiles_v3<M, EPI, 4, WN, A, B, QUANT_OUT, RIO, PAIR>(xc, xsc, x_stride, slots, W, scale, KG, NB, members, out, N, \
                                                       limit, cbt, e, first, cnt, limit2, out_sc)
  switch (nt1) {
    case 4: TF_V3H(4, 4); break;
    case 3: TF_V3H(4, 3); break;
    case 2: TF_V3H(4, 2); break;
    case 1: TF_V3H(4, 1); break;
    default:
      switch (nt0) {
        case 4: TF_V3H(4, 0); break;
        case 3: TF_V3H(3, 0); break;
        case 2: TF_V3H(2, 0); break;
        default: TF_V3H(1, 0);
      }
  }
#undef TF_V3H
}

// The down's items of up to 128 pairs, 8 row tiles a warp (prompt_body_tc_q8's tiles).
template <int M, int EPI, int WN, int RIO, bool PAIR>
__device__ __forceinline__ void prompt_body_v3_8(const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xsc,
                                                 int x_stride, int slots, const uint4* __restrict__ W,
                                                 const float* __restrict__ scale, int KG, int NB,
                                                 const int* __restrict__ items, const int* __restrict__ counts,
                                                 const int* __restrict__ members, void* __restrict__ out, int N,
                                                 float limit, int skip) {
  const int nbt = (NB + WN - 1) / WN, it = blockIdx.x / nbt, cbt = blockIdx.x - it * nbt;
  if (it >= __ldg(counts)) return;
  const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
  if (e == skip || cnt <= 0) return;
  const int nt = min(8, (cnt + 15) >> 4);
#define TF_V38(A)                                                                                                \
  prompt_tiles_v3<M, EPI, 8, WN, A, 0, false, RIO, PAIR>(xc, xsc, x_stride, slots, W, scale, KG, NB, members, out, N, \
                                                   limit, cbt, e, first, cnt, 0.f, nullptr)
  switch (nt) {
    case 8: TF_V38(8); break;
    case 7: TF_V38(7); break;
    case 6: TF_V38(6); break;
    case 5: TF_V38(5); break;
    case 4: TF_V38(4); break;
    case 3: TF_V38(3); break;
    case 2: TF_V38(2); break;
    default: TF_V38(1);
  }
#undef TF_V38
}
