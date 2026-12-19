// muse_sm_fq4.cl - Small-M (M <= 16) XMX DPAS linear kernels for Muse Glimmer 1.5's DFlash 2 drafter:
//   muse_sm_fq4(A, QW, SC, OF, C, M, K, N, n_off, ld_n)
//     A    bf16 [M][K] row-major (M in 1..16)
//     QW   u32  [K/8][ld_n] layout-0 fractional_q4 packed (signed-flipped ^= 0x88888888u at upload)
//     SC   f16  [K/256][ld_n]
//     OF   f16  [K/256][ld_n]
//     C    f32  [M][N] row-major (columns [n_off, n_off + N) of the weight matrix)
//   muse_sm_bf16(A, B, C, M, K, N)
//     A    bf16 [M][K] row-major (M in 1..16)
//     B    bf16 [K][N] row-major (transposed once at load)
//     C    f32  [M][N] row-major
//
// Both kernels accumulate in fp32 through bf16 k16 XMX DPAS (2 row blocks of 8 rows = up to 16 rows).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL FP_CONTRACT OFF

#define SG 16
#define WG_K 32
#define GROUP 64
#define FQ_KS 4
#define PFD 2
#define rne_bf16(x) intel_convert_bfloat16_as_ushort(x)

inline uint fq4_pair(uint w, int p, float o, float s) {
  const float lo = (float)((w >> (8 * p)) & 0xFu);
  const float hi = (float)((w >> (8 * p + 4)) & 0xFu);
  return ((uint)rne_bf16((hi + o) * s) << 16) | (uint)rne_bf16((lo + o) * s);
}

inline int8 fq4_half(uint w0, uint w1, float o, float s) {
  uint8 v;
  v.s0 = fq4_pair(w0, 0, o, s);
  v.s1 = fq4_pair(w0, 1, o, s);
  v.s2 = fq4_pair(w0, 2, o, s);
  v.s3 = fq4_pair(w0, 3, o, s);
  v.s4 = fq4_pair(w1, 0, o, s);
  v.s5 = fq4_pair(w1, 1, o, s);
  v.s6 = fq4_pair(w1, 2, o, s);
  v.s7 = fq4_pair(w1, 3, o, s);
  return as_int8(v);
}

inline void load_group(__global const uint* QW, __global const half* SC, __global const half* OF, uint K, uint ld_n,
                       uint g, uint col, __private uint* w, __private float* scale, __private float* off) {
  intel_sub_group_2d_block_read_32b_8r16x1c((__global void*)QW, (int)(ld_n * 4u), (int)(K / 8u), (int)(ld_n * 4u),
                                            (int2)((int)col, (int)(g * 8u)), w);
#pragma unroll
  for (int i = 0; i < 8; ++i) w[i] ^= 0x88888888u;
  const size_t qg = (size_t)(g >> 2) * ld_n + col;
  *scale = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)SC + qg));
  *off = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)OF + qg));
}

// Grid: (N / 16, 1, 1), WG: 16 * FQ_KS (64 threads). 4 sub-groups split K over 16 output columns and reduce in SLM.
__attribute__((reqd_work_group_size(SG * FQ_KS, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void muse_sm_fq4(__global const ushort* restrict A, __global const uint* restrict QW,
                          __global const half* restrict SC, __global const half* restrict OF,
                          __global float* restrict C, uint M, uint K, uint N, uint n_off, uint ld_n) {
  __local float red[FQ_KS][16][SG];
  const uint ks = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint n_local = get_group_id(0) * 16u;
  const uint col = n_off + n_local;
  const int a_w = (int)(K * 2u), a_h = (int)M, a_p = (int)(K * 2u);
  const uint num_groups = K / GROUP;
  const uint g_beg = (num_groups * ks) / FQ_KS;
  const uint g_end = (num_groups * (ks + 1u)) / FQ_KS;

  float8 acc0 = (float8)(0.0f);
  float8 acc1 = (float8)(0.0f);

  if (g_beg < g_end) {
#pragma unroll
    for (int d = 1; d <= PFD; ++d) {
      if (g_beg + (uint)d < g_end) {
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void*)QW, (int)(ld_n * 4u), (int)(K / 8u),
                                                      (int)(ld_n * 4u), (int2)((int)col, (int)((g_beg + (uint)d) * 8u)));
      }
    }

    uint wq[8];
    float sc, of;
    load_group(QW, SC, OF, K, ld_n, g_beg, col, wq, &sc, &of);

    for (uint g = g_beg; g < g_end; ++g) {
      uint wn[8];
      float sn_, on_;
      if (g + 1u < g_end) {
        load_group(QW, SC, OF, K, ld_n, g + 1u, col, wn, &sn_, &on_);
      }
      if (g + 1u + (uint)PFD < g_end) {
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void*)QW, (int)(ld_n * 4u), (int)(K / 8u),
                                                      (int)(ld_n * 4u),
                                                      (int2)((int)col, (int)((g + 1u + (uint)PFD) * 8u)));
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint k0 = g * GROUP + (uint)h * WG_K;
        ushort a0[16], a1[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)(A + k0), a_w - (int)(2u * k0), a_h, a_p,
                                                  (int2)(0, 0), a0);
        if (M > 8u) {
          intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)(A + k0), a_w - (int)(2u * k0), a_h, a_p,
                                                    (int2)(0, 8), a1);
        }
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const short8 af0 = as_short8(vload8(0, a0 + s * 8));
          const int8 bv = fq4_half(wq[4 * h + 2 * s], wq[4 * h + 2 * s + 1], of, sc);
          acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(af0, bv, acc0);
          if (M > 8u) {
            const short8 af1 = as_short8(vload8(0, a1 + s * 8));
            acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(af1, bv, acc1);
          }
        }
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) wq[j] = wn[j];
      sc = sn_;
      of = on_;
    }
  }

  const float o0[8] = {acc0.s0, acc0.s1, acc0.s2, acc0.s3, acc0.s4, acc0.s5, acc0.s6, acc0.s7};
  for (uint r = 0; r < 8u && r < M; ++r) red[ks][r][lane] = o0[r];
  if (M > 8u) {
    const float o1[8] = {acc1.s0, acc1.s1, acc1.s2, acc1.s3, acc1.s4, acc1.s5, acc1.s6, acc1.s7};
    for (uint r = 8u; r < M; ++r) red[ks][r][lane] = o1[r - 8u];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (ks == 0u) {
    for (uint r = 0; r < M; ++r) {
      float sum = red[0][r][lane];
#pragma unroll
      for (uint k = 1; k < FQ_KS; ++k) sum = sum + red[k][r][lane];
      C[(size_t)r * N + n_local + lane] = sum;
    }
  }
}

// Small-M bf16 DPAS GEMM with in-WG K-split (KS = 4) for narrow N (conv kernel_projection N=1664, selector N=256).
// Grid: (N / 16, 1, 1), WG: 16 * 4 (64 threads). B is bf16 [K][N] row-major; K a multiple of 32.
#define BF_KS 4
__attribute__((reqd_work_group_size(SG * BF_KS, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void muse_sm_bf16(__global const ushort* restrict A, __global const ushort* restrict B,
                           __global float* restrict C, uint M, uint K, uint N) {
  __local float red[BF_KS][16][SG];
  const uint ks = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nb = get_group_id(0) * 16u;
  const int a_w = (int)(K * 2u), a_h = (int)M, a_p = (int)(K * 2u);
  const int b_w = (int)(N * 2u), b_h = (int)K, b_p = (int)(N * 2u);
  const uint nkt = K / WG_K;
  const uint t_beg = (nkt * ks) / BF_KS;
  const uint t_end = (nkt * (ks + 1u)) / BF_KS;

  float8 acc0 = (float8)(0.0f);
  float8 acc1 = (float8)(0.0f);

  for (uint t = t_beg; t < t_end; ++t) {
    const uint k0 = t * WG_K;
    ushort a0[16], a1[16];
    uint bt[16];
    intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)(A + k0), a_w - (int)(2u * k0), a_h, a_p,
                                              (int2)(0, 0), a0);
    if (M > 8u) {
      intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)(A + k0), a_w - (int)(2u * k0), a_h, a_p,
                                                (int2)(0, 8), a1);
    }
    intel_sub_group_2d_block_read_transform_16b_32r16x1c((__global void*)B, b_w, b_h, b_p,
                                                         (int2)((int)nb, (int)k0), bt);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const short8 af0 = as_short8(vload8(0, a0 + s * 8));
      const int8 bv = as_int8(vload8(0, bt + s * 8));
      acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(af0, bv, acc0);
      if (M > 8u) {
        const short8 af1 = as_short8(vload8(0, a1 + s * 8));
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(af1, bv, acc1);
      }
    }
  }

  const float o0[8] = {acc0.s0, acc0.s1, acc0.s2, acc0.s3, acc0.s4, acc0.s5, acc0.s6, acc0.s7};
  for (uint r = 0; r < 8u && r < M; ++r) red[ks][r][lane] = o0[r];
  if (M > 8u) {
    const float o1[8] = {acc1.s0, acc1.s1, acc1.s2, acc1.s3, acc1.s4, acc1.s5, acc1.s6, acc1.s7};
    for (uint r = 8u; r < M; ++r) red[ks][r][lane] = o1[r - 8u];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (ks == 0u) {
    for (uint r = 0; r < M; ++r) {
      float sum = red[0][r][lane];
#pragma unroll
      for (uint k = 1; k < BF_KS; ++k) sum = sum + red[k][r][lane];
      C[(size_t)r * N + nb + lane] = sum;
    }
  }
}
