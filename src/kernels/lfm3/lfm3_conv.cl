// lfm3_conv.cl - LFM3's short convolution over one pass's rows (d1-Omni-2B's conv layers), between in_proj and
// out_proj:
//
//   lfm3_short_conv(partials, taps, y, C)   grid (HIDDEN / 256, C), WG 256; work-item = (row t, channel c)
//     partials  fp32 [C][LD]       in_proj's sums, columns B | C | x (HIDDEN each, in that order)
//     taps      fp32 [HIDDEN][7]   the depthwise weights (bf16 values), tap 0 the oldest
//     y         bf16 [C][HIDDEN]   out_proj's A operand
//
//   b, c, x = rne(partials)                             the linear's bf16 output
//   bx[t']  = rne(b[t'] x[t'])                         B * x, bf16
//   acc     = Σ_{k = 0..6, t + k - 6 >= 0} bx[t + k - 6] · taps[c][k]   fp32, k ascending: each product rounded
//             to fp32, then added (no fused multiply-add) - the GPU kernel LFM3 serves with (transformers'
//             integrations/lfm3.py `_prefill`, Triton with fp fusion off), one bf16 rounding of acc
//   y[t][c] = rne(c[t] · rne(acc))                     C * conv, bf16
//
// One pass is one sequence (rows 0 .. C - 1 from position 0): a row's window never reaches past row 0.
#pragma OPENCL FP_CONTRACT OFF
#ifndef HIDDEN
#error "lfm3_conv: HIDDEN must be defined"
#endif
#ifndef LD
#define LD (3 * HIDDEN)
#endif
#define TAPS 7
#define WG_CONV 256
#if HIDDEN % WG_CONV
#error "lfm3_conv: HIDDEN is whole work-groups"
#endif

#include "bf16.h"
inline float rf(float f) { return bf16f(rne_bf16(f)); }

__attribute__((reqd_work_group_size(WG_CONV, 1, 1)))
__kernel void lfm3_short_conv(__global const float* restrict partials, __global const float* restrict taps,
                              __global ushort* restrict y, uint C) {
  const uint c = get_group_id(0) * WG_CONV + get_local_id(0);
  const uint t = get_group_id(1);
  if (t >= C) return;
  float acc = 0.0f;
  for (uint k = 0; k < TAPS; ++k) {
    if (t + k < TAPS - 1) continue;   // position t + k - 6 before row 0
    const size_t row = (size_t)(t + k - (TAPS - 1)) * LD;
    const float bx = rf(rf(partials[row + c]) * rf(partials[row + 2 * HIDDEN + c]));
    const float p = bx * taps[(size_t)c * TAPS + k];
    acc = acc + p;
  }
  y[(size_t)t * HIDDEN + c] = rne_bf16(rf(partials[(size_t)t * LD + HIDDEN + c]) * rf(acc));
}
