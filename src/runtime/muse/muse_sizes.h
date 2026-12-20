#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "model/muse15.h"
#include "runtime/gpu_state.h"

// Pure-host VRAM planner and C++26 gpu_state reflection contract for Muse Glimmer 1.5 (runtime::muse::MuseEngine).
// Covers both prefill backends (--prefill-backend l0 bf16 and --prefill-backend l0-int8 native W4A8) and optional
// vision tower headroom (vision_bytes). Zero Level Zero dependencies.
namespace runtime::muse {

namespace gs = runtime::gpu_state;

inline constexpr uint32_t kRing = 8192;
inline constexpr uint32_t kRingKeep = 2047;       // sliding window 2048 includes the query -> 2047 past keys kept
inline constexpr uint32_t kBlock = 2048;          // prefix cache block stride
inline constexpr uint32_t kSlidingTgt = 34;
inline constexpr uint32_t kFullTgt = 256;
inline constexpr uint32_t kPrefillChunk = 4096;
inline constexpr uint32_t kMaxLenQuantum = 256;
inline constexpr uint32_t kMaxSeqs = 8;

enum class SnapTensor : uint32_t { RingK, RingV, GlobalK, GlobalV, GlobalKvSo };
using Snap = gs::Snapshot<SnapTensor>;

struct WeightSizes {
  [[=gs::constant]] size_t linears = 0;      // packed FQ4 linears + lm_head + embed_tokens
  [[=gs::constant]] size_t norms = 0;        // 4 fp32 norms/layer + final fp32 norm
  [[=gs::constant]] size_t rope = 0;         // fp32 RoPE table [max_len][head_dim]
};

struct PersistentSizes {
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("restoring the sequence position reconstructs control")]]
  size_t ctrl = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::RingK}]] size_t ring_k = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::RingV}]] size_t ring_v = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::GlobalK}]] size_t global_k = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::GlobalV}]] size_t global_v = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::GlobalKvSo}]] size_t global_kv_so = 0;
};

struct DecodeScratchSizes {
  [[=gs::scratch]] size_t h = 0;
  [[=gs::scratch]] size_t xq = 0;
  [[=gs::scratch]] size_t part = 0;
  [[=gs::scratch]] size_t qv = 0;
  [[=gs::scratch]] size_t g = 0;
  [[=gs::scratch]] size_t attn_acc = 0;
  [[=gs::scratch]] size_t attn_ms = 0;
  [[=gs::scratch]] size_t attn_out = 0;
  [[=gs::scratch]] size_t logits = 0;
  [[=gs::scratch]] size_t argmax_part = 0;
  [[=gs::scratch]] size_t sw_h = 0;
  [[=gs::scratch]] size_t sw_amax = 0;
  [[=gs::scratch]] size_t post_a = 0;
  [[=gs::scratch]] size_t post_ssa = 0;
  [[=gs::scratch]] size_t post_ssh = 0;
  [[=gs::scratch]] size_t post_mh = 0;
  [[=gs::scratch]] size_t post_mn = 0;
};

struct PrefillScratchSizes {
  [[=gs::scratch]] size_t pf_ids = 0;
  [[=gs::scratch]] size_t pf_h = 0;
  [[=gs::scratch]] size_t pf_xq = 0;
  [[=gs::scratch]] size_t pf_part = 0;
  [[=gs::scratch]] size_t pf_q = 0;
  [[=gs::scratch]] size_t pf_g = 0;
  [[=gs::scratch]] size_t pf_attn = 0;
  [[=gs::scratch]] size_t pf_wk = 0;
  [[=gs::scratch]] size_t pf_wv = 0;
  [[=gs::constant]] size_t pf_silu_tab = 0;
  [[=gs::constant]] size_t pf_sig_tab = 0;
  [[=gs::scratch]] size_t pf_w = 0;
  [[=gs::scratch]] size_t pf_xq_i8 = 0;
  [[=gs::scratch]] size_t pf_xs = 0;
  [[=gs::scratch]] size_t pf_xsum = 0;
};

static_assert(gs::sizes_problem<WeightSizes, SnapTensor>().empty(),
              gs::sizes_problem<WeightSizes, SnapTensor>());
static_assert(gs::sizes_problem<PersistentSizes, SnapTensor>().empty(),
              gs::sizes_problem<PersistentSizes, SnapTensor>());
static_assert(gs::sizes_problem<DecodeScratchSizes, SnapTensor>().empty(),
              gs::sizes_problem<DecodeScratchSizes, SnapTensor>());
static_assert(gs::sizes_problem<PrefillScratchSizes, SnapTensor>().empty(),
              gs::sizes_problem<PrefillScratchSizes, SnapTensor>());
static_assert(gs::snapshot_problem<SnapTensor, PersistentSizes>().empty(),
              gs::snapshot_problem<SnapTensor, PersistentSizes>());

struct Plan {
  WeightSizes weight;
  PersistentSizes persistent;
  DecodeScratchSizes decode;
  PrefillScratchSizes prefill;
};

struct Sizes {
  size_t weights = 0;       // packed FQ4 linears + lm_head + embed + norms + RoPE table
  size_t kv = 0;            // sliding bf16 rings + global packed 4-bit K/V + scale/offset
  size_t decode = 0;        // decode scratch + control block
  size_t prefill = 0;       // prompt-pass scratch + LUTs (l0 bf16 or l0-int8 W4A8)

  size_t total() const { return weights + kv + decode + prefill; }
};

inline constexpr uint32_t kDflashM = 16;
inline constexpr uint32_t kDflashRing = 2048;
inline constexpr uint32_t kDflashLayers = 5;
inline constexpr uint32_t kDflashTaps = 5;

// Device VRAM of Muse Glimmer 1.5's DFlash 2 drafter (fractional_q4 g256 linears + bf16 conv/selector + seqs x 5 x
// 2048-slot bf16 KV rings + M=16 draft/verify/project scratch + 5-tap staging up to kDflashRing rows).
inline size_t muse_dflash_bytes(const model::Muse15Desc& d, uint32_t seqs = 1) {
  auto fq4 = [](size_t K, size_t N) { return K * N / 2 + (K / 256) * N * 4; };
  const size_t H = d.hidden, I = d.inter, q_n = 32u * 128u, kv_n = 8u * 128u, qkv_n = q_n + 2 * kv_n;
  const size_t kproj_n = 2u * 2u * (H / 16u), rank = 256u;
  // Weights: fc + 5 layers (qkv, o, gate_up, down in FQ4; 2 x kproj, base_kernel, norms in bf16/fp32) + selector + mask.
  size_t w = fq4(kDflashTaps * H, H) + H * 4 * 2;  // fc + hidden_norm + final_norm
  w += kDflashLayers * (fq4(H, qkv_n) + fq4(q_n, H) + fq4(H, 2 * I) + fq4(I, H) +
                        2 * H * kproj_n * 2 + 2 * 4 * H * 4 + 2 * H * 4 + 2 * 128 * 4);
  w += H * rank * 2 + 2 * size_t(d.vocab) * rank * 2 + H * 4;  // sel_proj + pred/succ + mask_row
  // Persistent rings: seqs x 5 layers x 2048 x 1024 bf16 K and V.
  const size_t rings = size_t(seqs) * 2 * kDflashLayers * kDflashRing * kv_n * 2;
  // Draft/project scratch (M = 16) + target verify M=16 scratch + staged prefill taps (up to kDflashRing rows).
  const size_t m = kDflashM;
  size_t sc = 64 + 16384 + 64 * 4;                                           // dctl + out + inv_freq
  sc += (seqs > 1 ? 2 : 1) * m * kDflashTaps * H * 2;                        // step taps (+ commit taps for seqs > 1)
  sc += size_t(kDflashRing) * kDflashTaps * H * 2;                           // prefill tap staging (last 2048 rows)
  sc += m * H * (4 + 4 + 2) + m * I * 2;                                     // resid, h, x, xa
  sc += m * (2 * I) * 4 + m * kproj_n * 4;                                   // gout, co
  sc += m * q_n * (4 + 6) + 2 * m * kv_n * 4;                                // q (+ split3), kb, vb
  sc += size_t(32) * (kDflashRing / 64) * m * (128 + 2) * 4;                 // attn part
  sc += size_t(kDflashLayers) * m * 2 * kv_n * 4;                            // proj kv
  sc += (m - 1) * size_t(d.vocab) * 4;                                       // draft logits (15 x 202048 f32)
  sc += (m - 1) * ((d.vocab + 4095) / 4096) * 16 * 8 + (m - 1) * 16 * 8;     // topk part + cand/unary
  sc += m * rank * 4;                                                        // selector hid
  // Target verify M=16 scratch (VerifyBufs).
  sc += size_t(m) * (H * 2 + I * 2 + 4 * d.vocab * 4 + 3 * q_n * 2 + d.vocab * 4 + I * 2 + H * 2);
  sc += size_t(d.q_heads) * kFullTgt * m * (d.head_dim * 4 + 8);
  return w + rings + sc;
}

inline size_t max_linear_kn(const model::Muse15Desc& d) {
  size_t m = 0;
  for (model::MuseLinearId id : d.layer_linears()) {
    const model::MuseLinear w = d.linear(id);
    m = std::max(m, size_t(w.K) * w.N);
  }
  return m;
}

inline Plan plan(const model::Muse15Desc& d, uint32_t max_len, bool pf_w4a8, uint32_t seqs = 1) {
  Plan p{};
  const uint32_t n_global = d.global_before(d.layers);
  const uint32_t n_sliding = d.sliding_before(d.layers);

  p.weight.linears = d.text_weight_bytes();
  p.weight.norms = size_t(d.layers) * 4 * d.hidden * 4 + size_t(d.hidden) * 4;
  p.weight.rope = size_t(max_len) * d.head_dim * 4;

  p.persistent.ctrl = 832u;
  p.persistent.ring_k = size_t(seqs) * n_sliding * kRing * d.kv_n() * 2;
  p.persistent.ring_v = size_t(seqs) * n_sliding * kRing * d.kv_n() * 2;
  p.persistent.global_k = size_t(seqs) * n_global * max_len * (d.kv_n() / 2);
  p.persistent.global_v = size_t(seqs) * n_global * max_len * (d.kv_n() / 2);
  p.persistent.global_kv_so = size_t(seqs) * n_global * max_len * (d.kv_n() / d.kv_group) * 8;

  const uint32_t argmax_groups = (d.vocab + 1023u) / 1024u;
  const size_t part_elems = std::max({size_t(2) * d.qkvg_n(), size_t(4) * d.hidden, size_t(1) * 2 * d.inter,
                                      size_t(4) * d.vocab});
  const uint32_t max_tgt = std::max(kSlidingTgt, kFullTgt);
  p.decode.h = size_t(d.hidden) * 2;
  p.decode.xq = size_t(d.inter) * 2;
  p.decode.part = part_elems * 4;
  p.decode.qv = size_t(d.q_n()) * 2;
  p.decode.g = size_t(d.q_n()) * 2;
  p.decode.attn_acc = size_t(d.q_heads) * max_tgt * d.head_dim * 4;
  p.decode.attn_ms = size_t(d.q_heads) * max_tgt * 8;
  p.decode.attn_out = size_t(d.q_n()) * 2;
  p.decode.logits = size_t(d.vocab) * 4;
  p.decode.argmax_part = size_t(argmax_groups) * 8;
  p.decode.sw_h = size_t(d.inter) * 2;
  p.decode.sw_amax = size_t(d.inter / 256) * 4;
  p.decode.post_a = size_t(d.hidden) * 2;
  p.decode.post_ssa = size_t(d.hidden / 256) * 4;
  p.decode.post_ssh = size_t(d.hidden / 256) * 4;
  p.decode.post_mh = size_t(d.hidden / 256) * 4;
  p.decode.post_mn = size_t(d.hidden / 256) * 4;

  p.prefill.pf_ids = size_t(kPrefillChunk) * 4;
  p.prefill.pf_h = size_t(kPrefillChunk) * d.hidden * 2;
  p.prefill.pf_xq = size_t(kPrefillChunk) * d.inter * 2;
  p.prefill.pf_part = size_t(kPrefillChunk) * 2 * d.inter * 2;
  p.prefill.pf_q = size_t(kPrefillChunk) * d.q_n() * 2;
  p.prefill.pf_g = size_t(kPrefillChunk) * d.q_n() * 2;
  p.prefill.pf_attn = size_t(kPrefillChunk) * d.q_n() * 2;
  p.prefill.pf_wk = size_t(max_len) * d.kv_n() * 2;
  p.prefill.pf_wv = size_t(max_len) * d.kv_n() * 2;
  p.prefill.pf_silu_tab = size_t(65536) * 4;
  p.prefill.pf_sig_tab = size_t(65536) * 2;
  if (pf_w4a8) {
    p.prefill.pf_xq_i8 = size_t(kPrefillChunk) * d.inter;
    p.prefill.pf_xs = size_t(kPrefillChunk) * 4;
    p.prefill.pf_xsum = size_t(kPrefillChunk) * (d.inter / 256) * 4;
  } else {
    p.prefill.pf_w = max_linear_kn(d) * 2;
  }
  return p;
}

inline Sizes sizes(const model::Muse15Desc& d, uint32_t max_len, bool pf_w4a8, uint32_t seqs = 1) {
  const Plan p = plan(d, max_len, pf_w4a8, seqs);
  Sizes s;
  s.weights = gs::bytes(p.weight);
  s.kv = gs::bytes(p.persistent, gs::Group::Kv);
  s.decode = gs::bytes(p.persistent, gs::Group::State) + gs::bytes(p.decode);
  s.prefill = gs::bytes(p.prefill);
  // Multi-slot batched decode uses M = 16 verify scratch even without a drafter.
  if (seqs > 1) {
    const size_t m = kDflashM, q_n = d.q_n(), H = d.hidden, I = d.inter;
    s.decode += m * (H * 2 + I * 2 + 4 * size_t(d.vocab) * 4 + 3 * q_n * 2 + size_t(d.vocab) * 4 + I * 2 + H * 2) +
                size_t(d.q_heads) * kFullTgt * m * (d.head_dim * 4 + 8);
  }
  return s;
}

inline size_t bytes_per_pos(const model::Muse15Desc& d, uint32_t seqs = 1) {
  const uint32_t n_global = d.global_before(d.layers);
  // seqs x global 4-bit KV + shared widened global bf16 scratch (pf_wk_/pf_wv_) + shared fp32 RoPE table.
  return size_t(seqs) * n_global * d.global_kv_bytes() + size_t(d.kv_n()) * 4 + size_t(d.head_dim) * 4;
}

inline uint32_t max_len_that_fits(const model::Muse15Desc& d, size_t capacity, size_t reserve, bool pf_w4a8,
                                  size_t vision_bytes = 0, size_t drafter_bytes = 0, uint32_t seqs = 1) {
  const size_t hold = reserve + vision_bytes + drafter_bytes;
  if (capacity <= hold) return 0;
  const size_t avail = capacity - hold;
  const size_t fixed = sizes(d, 0, pf_w4a8, seqs).total();
  if (fixed >= avail) return 0;
  const size_t per = bytes_per_pos(d, seqs);
  const size_t raw = (avail - fixed) / per;
  const uint32_t capped = uint32_t(std::min<size_t>(raw, d.trained_max_len));
  return capped / kMaxLenQuantum * kMaxLenQuantum;
}

inline uint32_t served_max_len(const model::Muse15Desc& d, size_t capacity, size_t reserve, bool is_auto,
                               uint32_t explicit_len, bool pf_w4a8, size_t vision_bytes = 0,
                               size_t drafter_bytes = 0, uint32_t seqs = 1) {
  const uint32_t fit = max_len_that_fits(d, capacity, reserve, pf_w4a8, vision_bytes, drafter_bytes, seqs);
  const uint32_t len = is_auto ? fit : explicit_len;
  const size_t hold = reserve + vision_bytes + drafter_bytes;
  if (len == 0 || capacity <= hold || sizes(d, len, pf_w4a8, seqs).total() > capacity - hold) {
    throw std::runtime_error("Muse Glimmer 1.5 does not fit one card at --max-len " +
                             std::to_string(len ? len : explicit_len) + " (" +
                             (pf_w4a8 ? "l0-int8" : "l0") + ", --max-num-seqs " + std::to_string(seqs) +
                             "): max_len that fits is " + std::to_string(fit) + ".");
  }
  return len;
}

}  // namespace runtime::muse
