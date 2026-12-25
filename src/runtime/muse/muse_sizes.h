#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "model/muse15.h"
#include "runtime/gpu_state.h"
#include "runtime/prefill_chunks.h"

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
// --max-len auto on the l0 pass (auto_max_len): its shortest and longest pick, and the weight copies it gives up for a
// longer context, on one card and on each of two.
inline constexpr uint32_t kAutoMinLen = 65536, kAutoMaxLen = 262144;
inline constexpr size_t kAutoCopiesOne = 3000000000, kAutoCopiesTp = 1000000000;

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
  [[=gs::scratch]] size_t tp_mail = 0;       // mailbox landing + chunk counters + shared state (two cards use them)
};

struct PrefillScratchSizes {
  [[=gs::scratch]] size_t pf_ids = 0;
  [[=gs::scratch]] size_t pf_h = 0;
  [[=gs::scratch]] size_t pf_xq = 0;
  [[=gs::scratch]] size_t pf_part = 0;
  [[=gs::scratch]] size_t pf_q = 0;
  [[=gs::scratch]] size_t pf_g = 0;
  [[=gs::scratch]] size_t pf_attn = 0;
  [[=gs::scratch]] size_t pf_peer = 0;       // TP=2 2-lane P2P DMA landing for o_proj / down_proj (0 on 1-card)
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
inline constexpr uint32_t kRowsMost = 2 * kDflashM;   // several requests: the most rows of a verify list
inline constexpr uint32_t kDflashRing = 2048;
inline constexpr uint32_t kDflashLayers = 5;
inline constexpr uint32_t kDflashTaps = 5;

// A step's mailbox for the all-reduce of 16 rows: 2 slots x 16 rows x hidden fp32, and its (hidden / 256 x 16) counters.
inline constexpr size_t tp_mail_bytes(uint32_t hidden) { return size_t(2) * kDflashM * hidden * 4; }
inline constexpr size_t tp_ctr_bytes(uint32_t hidden) { return size_t(hidden / 256) * kDflashM * 4; }

// The target's scratch for a list of up to 16 rows on a card (MuseEngine's VerifyBufs, local widths; a global layer's
// kFullTgt x tp_world key blocks a row, as the plain step's): the drafter's verify with one request, every row step
// with several (`rows` 32: the attention's partials stay 16 rows). sizes() counts it with several requests,
// muse_dflash_bytes with one.
inline size_t verify_scratch_bytes(const model::Muse15Desc& d, uint32_t tp_world = 1, uint32_t rows = kDflashM) {
  const size_t m = rows, H = d.hidden, I = d.inter / tp_world, V = d.vocab / tp_world;
  const size_t q_heads = d.q_heads / tp_world, q_n = q_heads * d.head_dim, kv_n = d.kv_heads / tp_world * d.head_dim;
  const size_t part = std::max({2 * (2 * q_n + 2 * kv_n), 4 * H, 2 * I, 4 * V});
  const size_t tgt = std::max<size_t>(kSlidingTgt, size_t(kFullTgt) * tp_world);
  return m * (H * 2 + I * 2 + part * 4 + 3 * q_n * 2 + V * 4 + (V + 1023) / 1024 * 8 + I * 2 + I / 256 * 4 + H * 2 +
              4 * (H / 256) * 4) +
         q_heads * tgt * kDflashM * (d.head_dim * 4 + 8);
}

// Device VRAM of Muse Glimmer 1.5's DFlash 2 drafter per card (fractional_q4 g256 linears + bf16 conv/selector +
// seqs x 5 x 2048-slot bf16 KV rings + draft/verify/project scratch + 5-tap staging up to kDflashRing rows).
// Under TP=2 the 5-layer drafter body (qkv/o/gate_up/down + KV rings + attention scratch) and target M=16 verify
// scratch shard across both cards; selector tables live on Card 0 only (upper bound returned here).
inline size_t muse_dflash_bytes(const model::Muse15Desc& d, uint32_t seqs = 1, uint32_t tp_world = 1) {
  auto fq4 = [](size_t K, size_t N) { return K * N / 2 + (K / 256) * N * 4; };
  const size_t H = d.hidden, I_loc = d.inter / tp_world;
  const size_t q_heads_loc = 32u / tp_world, kv_heads_loc = 8u / tp_world;
  const size_t q_n_loc = q_heads_loc * 128u, kv_n_loc = kv_heads_loc * 128u, qkv_n_loc = q_n_loc + 2 * kv_n_loc;
  const size_t kproj_n = 2u * 2u * (H / 16u), rank = 256u;
  const size_t vocab_loc = d.vocab / tp_world;
  // Weights: fc + 5 layers (sharded FQ4 linears + replicated conv/norms) + selector (Card 0 upper bound) + mask.
  size_t w = fq4(kDflashTaps * H, H) + H * 4 * 2;  // fc + hidden_norm + final_norm
  w += kDflashLayers * (fq4(H, qkv_n_loc) + fq4(q_n_loc, H) + fq4(H, 2 * I_loc) + fq4(I_loc, H) +
                        2 * H * kproj_n * 2 + 2 * 4 * H * 4 + 2 * H * 4 + 2 * 128 * 4);
  w += H * rank * 2 + 2 * size_t(d.vocab) * rank * 2 + H * 4;  // sel_proj + pred/succ + mask_row
  // Persistent rings: seqs x 5 layers x 2048 x kv_n_loc bf16 K and V.
  const size_t rings = size_t(seqs) * 2 * kDflashLayers * kDflashRing * kv_n_loc * 2;
  // Draft/project scratch + target verify M=16 scratch + staged prefill taps (up to kDflashRing rows).
  const size_t m = kDflashM, dm = seqs > 1 ? 2 * m : m;   // dm: a draft pass's rows, 32 over several requests
  size_t sc = 64 + 16384 + 64 * 4;                                           // dctl + out + inv_freq
  sc += size_t(seqs) * 128;                                                  // two control blocks a request
  if (seqs > 1) sc += 96 * 4 + 64 * 4 + 8 * 256 + 8 * 24576;                 // the row table, its ids, Controls, readbacks
  sc += (seqs > 1 ? 3 : 1) * m * kDflashTaps * H * 2;                        // step taps (+ commit taps for seqs > 1)
  sc += (tp_world > 1 ? 2 : 1) * size_t(kDflashRing) * kDflashTaps * H * 2;  // prefill tap staging (2 lanes under TP)
  sc += dm * H * (4 + 4 + 2) + dm * I_loc * 2;                               // resid, h, x, xa
  sc += dm * (2 * I_loc) * 4 + dm * kproj_n * 4;                             // gout, co
  sc += dm * q_n_loc * (4 + 6) + 2 * dm * kv_n_loc * 4;                      // q (+ split3), kb, vb
  sc += q_heads_loc * (kDflashRing / 64) * dm * (128 + 2) * 4;               // attn part
  sc += size_t(kDflashLayers) * dm * 2 * kv_n_loc * 4;                       // proj kv
  sc += (dm - 1) * vocab_loc * 4;                                            // draft logits (a row less than the pass)
  sc += (dm - 1) * ((vocab_loc + 4095) / 4096) * 16 * 8 + (dm - 1) * 16 * 8;   // topk part + cand/unary
  sc += dm * rank * 4;                                                       // selector hid
  sc += 64 * (std::max(H, qkv_n_loc) * 2 + std::max(H, 2 * kv_n_loc) * 4 + H * 2);   // prompt rows' projection
  if (tp_world > 1u) {
    // a 2-slot bf16-packed P2P mailbox + (H/256 x 16) WG counters a 16 rows, a 2-slot top-16 merge box + counters a 15
    const size_t boxes = (dm - 1 + m - 2) / (m - 1);
    sc += size_t(2) * dm * (H / 2) * 4 + (H / 256) * dm * 4 + boxes * (size_t(2) * (m - 1) * 32 * 4 + (m - 1) * 4);
  }
  if (seqs == 1) sc += verify_scratch_bytes(d, tp_world);   // several requests: sizes() has it, drafter or not
  return w + rings + sc;
}

// The rows of a prompt-pass chunk whose taps reach the drafter: the chunk [c0, c0 + rows) of a prefill call that ends
// at `end`. With a block hook the drafter's ring is current at every chunk end (a snapshot may follow any of them), so
// each chunk stages its last kDflashRing rows; without one only the rows inside the last kDflashRing positions of the
// call do. Never more than kDflashRing rows, what the staging of a chunk in flight holds (muse_dflash_bytes).
struct TapRows {
  uint32_t row0 = 0, rows = 0;   // the chunk's rows [row0, row0 + rows)
};
inline TapRows prefill_tap_rows(uint32_t c0, uint32_t rows, uint32_t end, bool hooked) {
  if (hooked) {
    const uint32_t n = std::min(rows, kDflashRing);
    return {rows - n, n};
  }
  const uint32_t a = std::max(c0, end > kDflashRing ? end - kDflashRing : 0u), b = c0 + rows;
  return a < b ? TapRows{a - c0, b - a} : TapRows{};
}

// l0-int8 without --deterministic: a chunk of at most this many rows, 4,096 positions deep or more, reads the global
// layers' keys in spans cut from its own length and depth, so its rows round as no wider chunk's do.
inline constexpr uint32_t split_rows(uint32_t tp_world) { return 192u * tp_world; }
// `l0` chunks of up to this many rows multiply straight from the packed weights; longer ones unpack each weight to bf16
// first, the same bits: one card's 384 rows take 298 ms against 385, 512 rows 398 against 399.
inline constexpr uint32_t direct_rows(uint32_t tp_world) { return tp_world == 1 ? 448u : 320u; }

// The widest chunk of a prefill call of `n` ids: MuseEngine::prefill's and MuseTpEngine::prefill's one rule. Two cards
// split a call of 1,024 to 4,096 ids in two when nothing fixes the cut (no explicit `chunk_rows`, no --deterministic,
// no hook), so two chunks are in flight.
inline uint32_t prefill_chunk_limit(uint32_t n, uint32_t chunk_rows, bool hooked, bool deterministic,
                                    uint32_t tp_world) {
  if (tp_world > 1u && chunk_rows == 0 && !deterministic && !hooked && n >= 1024u && n <= kPrefillChunk)
    return (n / 2u + 255u) & ~255u;
  return std::clamp(chunk_rows ? chunk_rows : kPrefillChunk, 1u, kPrefillChunk);
}
// The rows of the chunk at position `c0` with `remaining` ids left: with a hook it ends at the next snapshot point.
inline uint32_t prefill_rows(uint32_t c0, uint32_t remaining, uint32_t limit, bool hooked, bool grid) {
  return hooked ? runtime::prefill_chunk_rows(c0, remaining, limit, true, kBlock, false, 0, grid)
                : std::min(limit, remaining);
}
// The chunks a prefill call of `n` ids from `start` runs, in order: f(offset in the call, position, rows).
template <class F>
inline void for_prefill_chunks(uint32_t start, uint32_t n, uint32_t chunk_rows, bool hooked, bool grid,
                               bool deterministic, uint32_t tp_world, F&& f) {
  const uint32_t limit = prefill_chunk_limit(n, chunk_rows, hooked, deterministic, tp_world);
  for (uint32_t off = 0; off < n;) {
    const uint32_t rows = prefill_rows(start + off, n - off, limit, hooked, grid);
    f(off, start + off, rows);
    off += rows;
  }
}

inline size_t max_linear_kn(const model::Muse15Desc& d, uint32_t tp_world = 1) {
  size_t m = 0;
  for (model::MuseLinearId id : d.layer_linears()) {
    const model::MuseLinear w = d.linear(id);
    m = std::max(m, size_t(w.K) * w.N / tp_world);
  }
  return m;
}

inline Plan plan(const model::Muse15Desc& d, uint32_t max_len, bool pf_w4a8, uint32_t seqs = 1,
                 uint32_t tp_world = 1) {
  if (tp_world != 1u && tp_world != 2u)
    throw std::invalid_argument("runtime::muse::plan: unsupported tp_world=" + std::to_string(tp_world));
  Plan p{};
  const uint32_t n_global = d.global_before(d.layers);
  const uint32_t n_sliding = d.sliding_before(d.layers);
  const uint32_t q_heads_loc = d.q_heads / tp_world;
  const uint32_t kv_heads_loc = d.kv_heads / tp_world;
  const uint32_t q_n_loc = q_heads_loc * d.head_dim;
  const uint32_t kv_n_loc = kv_heads_loc * d.head_dim;
  const uint32_t qkvg_n_loc = 2 * q_n_loc + 2 * kv_n_loc;
  const uint32_t inter_loc = d.inter / tp_world;
  const uint32_t vocab_loc = d.vocab / tp_world;

  if (tp_world == 1u) {
    p.weight.linears = d.text_weight_bytes();
  } else {
    const size_t layer_lin = d.fq4_bytes(d.hidden, qkvg_n_loc) + d.fq4_bytes(q_n_loc, d.hidden) +
                             d.fq4_bytes(d.hidden, 2 * inter_loc) + d.fq4_bytes(inter_loc, d.hidden);
    p.weight.linears = size_t(d.layers) * layer_lin + d.fq4_bytes(d.hidden, d.vocab) +
                       d.fq4_bytes(d.hidden, vocab_loc);
  }
  p.weight.norms = size_t(d.layers) * 4 * d.hidden * 4 + size_t(d.hidden) * 4;
  p.weight.rope = size_t(max_len) * d.head_dim * 4;

  p.persistent.ctrl = 832u;
  p.persistent.ring_k = size_t(seqs) * n_sliding * kRing * kv_n_loc * 2;
  p.persistent.ring_v = size_t(seqs) * n_sliding * kRing * kv_n_loc * 2;
  p.persistent.global_k = size_t(seqs) * n_global * max_len * (kv_n_loc / 2);
  p.persistent.global_v = size_t(seqs) * n_global * max_len * (kv_n_loc / 2);
  p.persistent.global_kv_so = size_t(seqs) * n_global * max_len * (kv_n_loc / d.kv_group) * 8;

  const uint32_t argmax_groups = (vocab_loc + 1023u) / 1024u;
  const size_t part_elems = std::max({size_t(2) * qkvg_n_loc, size_t(4) * d.hidden, size_t(1) * 2 * inter_loc,
                                      size_t(4) * vocab_loc});
  const uint32_t max_tgt = std::max(kSlidingTgt, kFullTgt * tp_world);
  p.decode.h = size_t(d.hidden) * 2;
  p.decode.xq = size_t(inter_loc) * 2;
  p.decode.part = part_elems * 4;
  p.decode.qv = size_t(q_n_loc) * 2;
  p.decode.g = size_t(q_n_loc) * 2;
  p.decode.attn_acc = size_t(q_heads_loc) * max_tgt * d.head_dim * 4;
  p.decode.attn_ms = size_t(q_heads_loc) * max_tgt * 8;
  p.decode.attn_out = size_t(q_n_loc) * 2;
  p.decode.logits = size_t(vocab_loc) * 4;
  p.decode.argmax_part = size_t(argmax_groups) * 8;
  p.decode.sw_h = size_t(inter_loc) * 2;
  p.decode.sw_amax = size_t(inter_loc / 256) * 4;
  p.decode.post_a = size_t(d.hidden) * 2;
  p.decode.post_ssa = size_t(d.hidden / 256) * 4;
  p.decode.post_ssh = size_t(d.hidden / 256) * 4;
  p.decode.post_mh = size_t(d.hidden / 256) * 4;
  p.decode.post_mn = size_t(d.hidden / 256) * 4;
  // The mailbox (two with several requests: one a half of a 32-row list) and its counters + 8 u32 shared state words:
  // one card allocates them too.
  p.decode.tp_mail = (seqs > 1 ? 2 : 1) * (tp_mail_bytes(d.hidden) + tp_ctr_bytes(d.hidden)) + 32u;

  const size_t lanes = tp_world > 1u ? 2u : 1u;
  p.prefill.pf_ids = lanes * kPrefillChunk * 4;
  p.prefill.pf_h = lanes * kPrefillChunk * d.hidden * 2;
  p.prefill.pf_xq = lanes * kPrefillChunk * inter_loc * 2;
  p.prefill.pf_part = lanes * kPrefillChunk * 2 * inter_loc * 2;
  p.prefill.pf_q = lanes * kPrefillChunk * q_n_loc * 2;
  p.prefill.pf_g = lanes * kPrefillChunk * q_n_loc * 2;
  p.prefill.pf_attn = lanes * kPrefillChunk * q_n_loc * 2;
  p.prefill.pf_peer = tp_world > 1u ? size_t(2) * lanes * kPrefillChunk * d.hidden * 2 : 0u;
  p.prefill.pf_wk = size_t(max_len) * kv_n_loc * 2;
  p.prefill.pf_wv = size_t(max_len) * kv_n_loc * 2;
  p.prefill.pf_silu_tab = size_t(65536) * 4;
  p.prefill.pf_sig_tab = size_t(65536) * 2;
  if (pf_w4a8) {
    p.prefill.pf_xq_i8 = lanes * kPrefillChunk * inter_loc;
    p.prefill.pf_xs = lanes * kPrefillChunk * 4;
    p.prefill.pf_xsum = lanes * kPrefillChunk * (inter_loc / 256) * 4;
  } else {
    p.prefill.pf_w = max_linear_kn(d, tp_world) * 2;
  }
  return p;
}

inline Sizes sizes(const model::Muse15Desc& d, uint32_t max_len, bool pf_w4a8, uint32_t seqs = 1,
                   uint32_t tp_world = 1) {
  const Plan p = plan(d, max_len, pf_w4a8, seqs, tp_world);
  Sizes s;
  s.weights = gs::bytes(p.weight);
  s.kv = gs::bytes(p.persistent, gs::Group::Kv);
  s.decode = gs::bytes(p.persistent, gs::Group::State) + gs::bytes(p.decode);
  s.prefill = gs::bytes(p.prefill);
  // Several requests decode in row steps, with a drafter or without.
  if (seqs > 1) s.decode += verify_scratch_bytes(d, tp_world, kRowsMost);
  return s;
}

// --prefill-backend l0 keeps bf16 copies of whole linears where a card has room after the plan (a linear without one
// is unpacked again on every chunk): in layer order, each that still fits `budget`. The bytes they take.
inline size_t weight_cache_bytes(const model::Muse15Desc& d, size_t budget, uint32_t tp_world = 1) {
  size_t used = 0;
  for (uint32_t l = 0; l < d.layers; ++l) {
    for (model::MuseLinearId id : d.layer_linears()) {
      const model::MuseLinear w = d.linear(id);
      const size_t bytes = size_t(w.K) * w.N / tp_world * 2;
      if (bytes <= budget - used) used += bytes;
    }
  }
  return used;
}

// What a card of `capacity` bytes has left for those copies once the reserve, the vision tower, the drafter and the
// plan at `max_len` are set aside; nothing under l0-int8, whose GEMM reads the packed weights.
inline size_t weight_cache_budget(const model::Muse15Desc& d, size_t capacity, size_t reserve, uint32_t max_len,
                                  bool pf_w4a8, size_t vision_bytes = 0, size_t drafter_bytes = 0, uint32_t seqs = 1,
                                  uint32_t tp_world = 1) {
  if (pf_w4a8) return 0;
  const size_t hold = reserve + vision_bytes + drafter_bytes + sizes(d, max_len, false, seqs, tp_world).total();
  return capacity > hold ? capacity - hold : 0;
}

inline size_t bytes_per_pos(const model::Muse15Desc& d, uint32_t seqs = 1, uint32_t tp_world = 1) {
  const uint32_t n_global = d.global_before(d.layers);
  const size_t kv_n_loc = d.kv_n() / tp_world;
  const size_t global_kv_loc = size_t(2) * (kv_n_loc / 2 + kv_n_loc / d.kv_group * 4);
  // seqs x global 4-bit KV + shared widened global bf16 scratch (pf_wk_/pf_wv_) + shared fp32 RoPE table.
  return size_t(seqs) * n_global * global_kv_loc + kv_n_loc * 4 + size_t(d.head_dim) * 4;
}

inline uint32_t max_len_that_fits(const model::Muse15Desc& d, size_t capacity, size_t reserve, bool pf_w4a8,
                                  size_t vision_bytes = 0, size_t drafter_bytes = 0, uint32_t seqs = 1,
                                  uint32_t tp_world = 1) {
  const size_t hold = reserve + vision_bytes + drafter_bytes;
  if (capacity <= hold) return 0;
  const size_t avail = capacity - hold;
  const size_t fixed = sizes(d, 0, pf_w4a8, seqs, tp_world).total();
  if (fixed >= avail) return 0;
  const size_t per = bytes_per_pos(d, seqs, tp_world);
  const size_t raw = (avail - fixed) / per;
  const uint32_t capped = uint32_t(std::min<size_t>(raw, d.trained_max_len));
  return capped / kMaxLenQuantum * kMaxLenQuantum;
}

// --max-len auto: the longest of 65,536, 131,072 and 262,144 that fits and keeps the l0 pass within 1 % of its speed at
// 65,536. Each position takes room from that pass's bf16 weight copies, and prompts of 4k and 33k read slower by about
// 0.3 % a GB of copies on one card and 1 % a GB on each of two (measured at 1 and 8 requests), so auto gives up 3 GB
// of them on one card and 1 GB on two. l0-int8 keeps no copies: the longest that fits.
inline uint32_t auto_max_len(const model::Muse15Desc& d, size_t capacity, size_t reserve, bool pf_w4a8,
                             size_t vision_bytes = 0, size_t drafter_bytes = 0, uint32_t seqs = 1,
                             uint32_t tp_world = 1) {
  const uint32_t fit = max_len_that_fits(d, capacity, reserve, pf_w4a8, vision_bytes, drafter_bytes, seqs, tp_world);
  if (pf_w4a8 || fit <= kAutoMinLen) return fit;
  const auto cached = [&](uint32_t len) {
    return weight_cache_bytes(
        d, weight_cache_budget(d, capacity, reserve, len, pf_w4a8, vision_bytes, drafter_bytes, seqs, tp_world),
        tp_world);
  };
  const size_t at_min = cached(kAutoMinLen), give = tp_world > 1 ? kAutoCopiesTp : kAutoCopiesOne;
  uint32_t best = kAutoMinLen;
  while (best < std::min(fit, kAutoMaxLen)) {
    const uint32_t len = std::min({2 * best, fit, kAutoMaxLen});
    if (cached(len) + give < at_min) break;
    best = len;
  }
  return best;
}

inline uint32_t served_max_len(const model::Muse15Desc& d, size_t capacity, size_t reserve, bool is_auto,
                               uint32_t explicit_len, bool pf_w4a8, size_t vision_bytes = 0,
                               size_t drafter_bytes = 0, uint32_t seqs = 1, uint32_t tp_world = 1) {
  const uint32_t fit = max_len_that_fits(d, capacity, reserve, pf_w4a8, vision_bytes, drafter_bytes, seqs, tp_world);
  const uint32_t len =
      is_auto ? auto_max_len(d, capacity, reserve, pf_w4a8, vision_bytes, drafter_bytes, seqs, tp_world) : explicit_len;
  const size_t hold = reserve + vision_bytes + drafter_bytes;
  if (len == 0 || capacity <= hold || sizes(d, len, pf_w4a8, seqs, tp_world).total() > capacity - hold) {
    throw std::runtime_error(std::string("Muse Glimmer 1.5 does not fit ") +
                             (tp_world > 1u ? "TP=" + std::to_string(tp_world) : "one card") + " at --max-len " +
                             std::to_string(len ? len : explicit_len) + " (" +
                             (pf_w4a8 ? "l0-int8" : "l0") + ", --max-num-seqs " + std::to_string(seqs) +
                             "): max_len that fits is " + std::to_string(fit) + ".");
  }
  return len;
}

}  // namespace runtime::muse
