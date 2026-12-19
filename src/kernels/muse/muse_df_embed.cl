// muse_df_embed.cl - Muse Glimmer 1.5 DFlash 2 glue kernels:
//   muse_df_embed    grid (1, M), WG 256: row 0 dequantizes ctrl[CTRL_CUR] directly from Muse's fractional_q4
//                    embed_tokens (raw bf16((q + o) * s), no embed_norm) into fp32 resid[0]; rows 1..M-1 copy
//                    mask_row (fp32 [H]) into resid[r].
//   muse_df_tap_copy grid (H / 256, n_rows), WG 256: copies bf16 residual [n_rows][H] into tap slot `tap_idx` of
//                    [n_rows][n_taps][H] (used by both decode/verify and prefill tap capture).
//   muse_df_bf16_to_f32 grid (N / 256, n_rows), WG 256: widens bf16 [n_rows][N] to fp32 [n_rows][N] for prefill
//                    context projection (df_w_norm / df_w_ctx_store take fp32 inputs).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL FP_CONTRACT OFF
#include "bf16.h"

#ifndef H
#define H 6656
#endif
#ifndef CTRL_CUR
#define CTRL_CUR 32
#endif
#define WG 256
#define rne_bf16(x) intel_convert_bfloat16_as_ushort(x)

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void muse_df_embed(__global const uint* restrict ctrl, __global const uchar* restrict emb_codes,
                            __global const half* restrict emb_scale, __global const half* restrict emb_offset,
                            __global const float* restrict mask_row, __global float* restrict resid) {
  const uint r = get_group_id(1), lid = get_local_id(0);
  const uint anchor = ctrl[CTRL_CUR];
  __global float* out = resid + (size_t)r * H;
  if (r == 0u) {
    __global const uchar* cr = emb_codes + (size_t)anchor * (H / 2);
    __global const half* sr = emb_scale + (size_t)anchor * (H / 256);
    __global const half* or_ = emb_offset + (size_t)anchor * (H / 256);
    for (uint i = lid; i < H; i += WG) {
      const uchar b = cr[i >> 1];
      const float q = (float)((i & 1u) ? (b >> 4) : (b & 0xFu));
      const uint g = i >> 8;
      const float v = (q + (float)or_[g]) * (float)sr[g];
      out[i] = bf16f(rne_bf16(v));
    }
  } else {
    for (uint i = lid; i < H; i += WG) out[i] = mask_row[i];
  }
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void muse_df_tap_copy(__global const ushort* restrict src, __global ushort* restrict dst,
                               const uint tap_idx, const uint n_taps, const uint dst_row0) {
  const uint r = get_group_id(1);
  const uint i = get_group_id(0) * WG + get_local_id(0);
  if (i < H) {
    dst[((size_t)(dst_row0 + r) * n_taps + tap_idx) * H + i] = src[(size_t)r * H + i];
  }
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void muse_df_bf16_to_f32(__global const ushort* restrict src, __global float* restrict dst,
                                  const uint N, const uint n_off, const uint ld_src) {
  const uint r = get_group_id(1);
  const uint i = get_group_id(0) * WG + get_local_id(0);
  if (i < N) {
    dst[(size_t)r * N + i] = bf16f(src[(size_t)r * ld_src + n_off + i]);
  }
}
