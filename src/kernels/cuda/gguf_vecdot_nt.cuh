// llama.cpp's vec_dot_*_q8_1 (kernels/cuda/ggml/ggml_cuda_quants.cuh) for several activation rows at once: the weights'
// decode (the codebook lookups, signs, scales) done once, then the dot for each row. Each line is the copied
// function's, in its order, so a row's sum is bit for bit what that function returns for it: a verify step of nt rows
// decodes its weights once instead of nt times (llama.cpp's mul_mat_vec_q calls vec_dot once per row and column).
// y + rows[t] · ys + kby: row t's q8_1 blocks of this weight block.
#pragma once
#include "kernels/cuda/ggml/ggml_cuda_quants.cuh"

template <int NT>
static __device__ __forceinline__ void vec_dot_iq2_xxs_q8_1_nt(const void* __restrict__ vbq,
                                                               const block_q8_1* __restrict__ y, int ys,
                                                               const int* rows, int nt, int kby, const int& kbx,
                                                               const int& iqs, float (&acc)[NT]) {
  const block_iq2_xxs* bq2 = (const block_iq2_xxs*)vbq + kbx;
  const int q2 = get_int_b2(bq2->qs, iqs);
  const uint8_t* aux8 = (const uint8_t*)&q2;
  const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
  int g[8];
#pragma unroll
  for (int k0 = 0; k0 < 8; k0 += 2) {
    const uint2 grid_pos = ((const uint2*)iq2xxs_grid)[aux8[k0 / 2]];
    const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
    const int signs0 = __vcmpne4(signs & 0x08040201, 0);
    g[k0] = __vsub4(grid_pos.x ^ signs0, signs0);
    const int signs1 = __vcmpne4(signs & 0x80402010, 0);
    g[k0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
  }
  const int ls = aux32 >> 27 | 1;
  const float dw = __half2float(bq2->d);
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    if (t >= nt) break;
    const block_q8_1* bq8_1 = y + (size_t)rows[t] * ys + kby;
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
      sumi = ggml_cuda_dp4a(g[k0], get_int_b4(bq8_1[iqs / 2].qs, k0 + 0), sumi);
      sumi = ggml_cuda_dp4a(g[k0 + 1], get_int_b4(bq8_1[iqs / 2].qs, k0 + 1), sumi);
    }
    sumi = sumi * ls / 8;
    const float d = dw * __low2float(bq8_1[iqs / 2].ds);
    acc[t] += d * sumi;
  }
}

template <int NT>
static __device__ __forceinline__ void vec_dot_iq2_xs_q8_1_nt(const void* __restrict__ vbq,
                                                              const block_q8_1* __restrict__ y, int ys, const int* rows,
                                                              int nt, int kby, const int& kbx, const int& iqs,
                                                              float (&acc)[NT]) {
  const block_iq2_xs* bq2 = (const block_iq2_xs*)vbq + kbx;
  const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
  const uint16_t* q2 = (const uint16_t*)&q2_packed;
  const int ls0 = bq2->scales[iqs / 2] & 0x0F;
  const int ls1 = bq2->scales[iqs / 2] >> 4;
  int gl[4], gh[4];
#pragma unroll
  for (int l0 = 0; l0 < 8; l0 += 2) {
    const uint2 grid_pos = ((const uint2*)iq2xs_grid)[q2[l0 / 2] & 0x1FF];
    const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
    const int signs0 = __vcmpne4(signs & 0x08040201, 0);
    gl[l0 / 2] = __vsub4(grid_pos.x ^ signs0, signs0);
    const int signs1 = __vcmpne4(signs & 0x80402010, 0);
    gh[l0 / 2] = __vsub4(grid_pos.y ^ signs1, signs1);
  }
  const float dw = __half2float(bq2->d);
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    if (t >= nt) break;
    const block_q8_1* bq8_1 = y + (size_t)rows[t] * ys + kby;
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
      const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
      const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
      if (l0 < 4) {
        sumi0 = ggml_cuda_dp4a(gl[l0 / 2], u0, sumi0);
        sumi0 = ggml_cuda_dp4a(gh[l0 / 2], u1, sumi0);
      } else {
        sumi1 = ggml_cuda_dp4a(gl[l0 / 2], u0, sumi1);
        sumi1 = ggml_cuda_dp4a(gh[l0 / 2], u1, sumi1);
      }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = dw * __low2float(bq8_1[iqs / 2].ds);
    acc[t] += d * sumi;
  }
}

template <int NT>
static __device__ __forceinline__ void vec_dot_iq2_s_q8_1_nt(const void* __restrict__ vbq,
                                                             const block_q8_1* __restrict__ y, int ys, const int* rows,
                                                             int nt, int kby, const int& kbx, const int& iqs,
                                                             float (&acc)[NT]) {
  const block_iq2_s* bq2 = (const block_iq2_s*)vbq + kbx;
  const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
  const uint8_t* qs = (const uint8_t*)&qs_packed;
  const int qh = bq2->qh[iqs / 2];
  const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
  const uint8_t* signs_packed_8 = (const uint8_t*)&signs_packed_32;
  const int ls0 = bq2->scales[iqs / 2] & 0x0F;
  const int ls1 = bq2->scales[iqs / 2] >> 4;
  int gl[4], gh[4];
#pragma unroll
  for (int l0 = 0; l0 < 8; l0 += 2) {
    const int* grid_pos = (const int*)(iq2s_grid + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));
    const int signs0 =
        __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
    const int signs1 =
        __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
    gl[l0 / 2] = __vsub4(grid_pos[0] ^ signs0, signs0);
    gh[l0 / 2] = __vsub4(grid_pos[1] ^ signs1, signs1);
  }
  const float dw = __half2float(bq2->d);
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    if (t >= nt) break;
    const block_q8_1* bq8_1 = y + (size_t)rows[t] * ys + kby;
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
      const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
      const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
      if (l0 < 4) {
        sumi0 = ggml_cuda_dp4a(gl[l0 / 2], u0, sumi0);
        sumi0 = ggml_cuda_dp4a(gh[l0 / 2], u1, sumi0);
      } else {
        sumi1 = ggml_cuda_dp4a(gl[l0 / 2], u0, sumi1);
        sumi1 = ggml_cuda_dp4a(gh[l0 / 2], u1, sumi1);
      }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = dw * __low2float(bq8_1[iqs / 2].ds);
    acc[t] += d * sumi;
  }
}

template <int NT>
static __device__ __forceinline__ void vec_dot_iq3_xxs_q8_1_nt(const void* __restrict__ vbq,
                                                               const block_q8_1* __restrict__ y, int ys,
                                                               const int* rows, int nt, int kby, const int& kbx,
                                                               const int& iqs, float (&acc)[NT]) {
  const block_iq3_xxs* bq3 = (const block_iq3_xxs*)vbq + kbx;
  const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
  const uint8_t* q3 = (const uint8_t*)&q3_packed;
  const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
  int gl[4], gh[4];
#pragma unroll
  for (int l0 = 0; l0 < 8; l0 += 2) {
    const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
    const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
    const int signs0 = __vcmpne4(signs & 0x08040201, 0);
    gl[l0 / 2] = __vsub4(grid_pos.x ^ signs0, signs0);
    const int signs1 = __vcmpne4(signs & 0x80402010, 0);
    gh[l0 / 2] = __vsub4(grid_pos.y ^ signs1, signs1);
  }
  const int ls = aux32 >> 28;
  const float dw = __half2float(bq3->d);
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    if (t >= nt) break;
    const block_q8_1* bq8_1 = y + (size_t)rows[t] * ys + kby;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
      sumi = ggml_cuda_dp4a(gl[l0 / 2], get_int_b4(bq8_1[iqs / 2].qs, l0 + 0), sumi);
      sumi = ggml_cuda_dp4a(gh[l0 / 2], get_int_b4(bq8_1[iqs / 2].qs, l0 + 1), sumi);
    }
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = dw * __low2float(bq8_1[iqs / 2].ds);
    acc[t] += d * sumi;
  }
}

template <int NT>
static __device__ __forceinline__ void vec_dot_q5_K_q8_1_nt(const void* __restrict__ vbq,
                                                            const block_q8_1* __restrict__ y, int ys, const int* rows,
                                                            int nt, int kby, const int& kbx, const int& iqs,
                                                            float (&acc)[NT]) {
  const block_q5_K* bq5_K = (const block_q5_K*)vbq + kbx;
  int vl[2];
  int vh[2];
  const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
  const int* ql = (const int*)(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
  const int* qh = (const int*)(bq5_K->qh + 4 * ((iqs / 2) % 4));
  vl[0] = ql[0];
  vl[1] = ql[4];
  vh[0] = qh[0] >> bq8_offset;
  vh[1] = qh[4] >> bq8_offset;
  const uint16_t* scales = (const uint16_t*)bq5_K->scales;
  const int j = bq8_offset / 2;
  const int jm = j & 1;
  const uint32_t s0 = scales[jm + 0];
  const uint32_t s2 = scales[jm + 2];
  const uint32_t s4 = scales[jm + 4];
  const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
  uint16_t aux[2];
  aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
  aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
  const uint8_t* sc = (const uint8_t*)aux;
  const uint8_t* m = sc + 2;
  int v0[QR5_K], v1[QR5_K];  // vec_dot_q5_K_q8_1_impl_vmmq's v0i, v1i
#pragma unroll
  for (int i = 0; i < QR5_K; ++i) {
    const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
    const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
    const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
    const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
    v0[i] = vl0i | vh0i;
    v1[i] = vl1i | vh1i;
  }
  const float2 dm5f = __half22float2(bq5_K->dm);
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    if (t >= nt) break;
    const block_q8_1* bq8_1 = y + (size_t)rows[t] * ys + kby;
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
      const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
      const float d8 = __low2float(bq8i->ds);
      const int* q8 = (const int*)bq8i->qs + ((iqs / 2) % 4);
      const int u0 = q8[0], u1 = q8[4];
      const int dot1 = ggml_cuda_dp4a(v0[i], u0, ggml_cuda_dp4a(v1[i], u1, 0));
      const int dot2 = ggml_cuda_dp4a(0x01010101, u0, ggml_cuda_dp4a(0x01010101, u1, 0));
      sumf_d += d8 * (dot1 * sc[i]);
      sumf_m += d8 * (dot2 * m[i]);
    }
    acc[t] += dm5f.x * sumf_d - dm5f.y * sumf_m;
  }
}

template <int NT>
static __device__ __forceinline__ void vec_dot_q8_0_q8_1_nt(const void* __restrict__ vbq,
                                                            const block_q8_1* __restrict__ y, int ys, const int* rows,
                                                            int nt, int kby, const int& kbx, const int& iqs,
                                                            float (&acc)[NT]) {
  const block_q8_0* bq8_0 = (const block_q8_0*)vbq + kbx;
  int v[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
  for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) v[i] = get_int_b2(bq8_0->qs, iqs + i);
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    if (t >= nt) break;
    const block_q8_1* bq8_1 = y + (size_t)rows[t] * ys + kby;
    int u[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
    for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) u[i] = get_int_b4(bq8_1->qs, iqs + i);
    acc[t] += vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, bq8_0->d, __low2half(bq8_1->ds));
  }
}

template <int NT>
static __device__ __forceinline__ void vec_dot_iq1_s_q8_1_nt(const void* __restrict__ vbq,
                                                             const block_q8_1* __restrict__ y, int ys, const int* rows,
                                                             int nt, int kby, const int& kbx, const int& iqs,
                                                             float (&acc)[NT]) {
  const block_iq1_s* bq1 = (const block_iq1_s*)vbq + kbx;
  const int qs_packed = get_int_b2(bq1->qs, iqs);
  const uint8_t* qs = (const uint8_t*)&qs_packed;
  const int qh = bq1->qh[iqs];
  int g0[4], g1[4];
#pragma unroll
  for (int l0 = 0; l0 < 8; l0 += 2) {
    const int grid = iq1s_grid_gpu[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
    g0[l0 / 2] = (grid >> 0) & 0x0F0F0F0F;
    g1[l0 / 2] = (grid >> 4) & 0x0F0F0F0F;
  }
  const float d1q = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
  const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    if (t >= nt) break;
    const block_q8_1* bq8_1 = y + (size_t)rows[t] * ys + kby;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
      const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
      const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
      sumi = ggml_cuda_dp4a(g0[l0 / 2], u0, sumi);
      sumi = ggml_cuda_dp4a(g1[l0 / 2], u1, sumi);
    }
    const float2 ds = __half22float2(bq8_1[iqs].ds);
    acc[t] += d1q * (ds.x * sumi + ds.y * delta);
  }
}

template <int NT>
static __device__ __forceinline__ void vec_dot_q2_K_q8_1_nt(const void* __restrict__ vbq,
                                                            const block_q8_1* __restrict__ y, int ys, const int* rows,
                                                            int nt, int kby, const int& kbx, const int& iqs,
                                                            float (&acc)[NT]) {
  const block_q2_K* bq2_K = (const block_q2_K*)vbq + kbx;
  const int bq8_offset = QR2_K * (iqs / QI8_1);
  const int iqs8 = iqs % QI8_1;
  int v[VDR_Q2_K_Q8_1_MMVQ];
#pragma unroll
  for (int j = 0; j < VDR_Q2_K_Q8_1_MMVQ; ++j) v[j] = get_int_b4(bq2_K->qs, iqs + j);
  const int sc_shift = 8 * (iqs8 / (QI8_1 / 2));
  int scales[2];
  scales[0] = get_int_b4(bq2_K->scales, 2 * (iqs / QI8_1) + 0) >> sc_shift;
  scales[1] = get_int_b4(bq2_K->scales, 2 * (iqs / QI8_1) + 1) >> sc_shift;
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    if (t >= nt) break;
    const block_q8_1* bq8_1 = y + (size_t)rows[t] * ys + kby;
    int u[VDR_Q2_K_Q8_1_MMVQ * QR2_K];
    float d8[QR2_K];
#pragma unroll
    for (int i = 0; i < QR2_K; ++i) {
#pragma unroll
      for (int j = 0; j < VDR_Q2_K_Q8_1_MMVQ; ++j)
        u[VDR_Q2_K_Q8_1_MMVQ * i + j] = get_int_b4(bq8_1[bq8_offset + i].qs, iqs8 + j);
      d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
    }
    acc[t] += vec_dot_q2_K_q8_1_impl_mmvq(v, u, scales, bq2_K->dm, d8);
  }
}

template <int NT>
static __device__ __forceinline__ void vec_dot_q6_K_q8_1_nt(const void* __restrict__ vbq,
                                                            const block_q8_1* __restrict__ y, int ys, const int* rows,
                                                            int nt, int kby, const int& kbx, const int& iqs,
                                                            float (&acc)[NT]) {
  const block_q6_K* bq6_K = (const block_q6_K*)vbq + kbx;
  const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
  const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
  const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
  int vl[VDR_Q6_K_Q8_1_MMVQ];
  int vh[VDR_Q6_K_Q8_1_MMVQ];
#pragma unroll
  for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
    vl[j] = get_int_b2(bq6_K->ql, iqs + j);
    vh[j] = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4) + j) >> vh_shift;
  }
  const int8_t* scales = bq6_K->scales + scale_offset;
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    if (t >= nt) break;
    const block_q8_1* bq8_1 = y + (size_t)rows[t] * ys + kby;
    int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
    float d8[QR6_K];
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
#pragma unroll
      for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j)
        u[VDR_Q6_K_Q8_1_MMVQ * i + j] = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1 + j);
      d8[i] = __low2float(bq8_1[bq8_offset + 2 * i].ds);
    }
    acc[t] += vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, bq6_K->d, d8);
  }
}
