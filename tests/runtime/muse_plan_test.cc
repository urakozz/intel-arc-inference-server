// Host-only planner test for Muse Glimmer 1.5 (runtime/muse/muse_sizes.h):
// covers every supported prefill backend (l0 bf16, l0-int8 W4A8), default (--max-len auto) and largest context
// (trained_max_len = 1,048,576), tight-VRAM capacities, refusal messages, and vision headroom; --max-len auto's rule
// and the l0 pass's weight copies on one card and two with 1 to 8 requests; and the drafter's staging of a prompt
// pass's tapped rows over every way a prompt is cut.
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "common/json.h"
#include "model/dflash.h"
#include "model/muse15.h"
#include "runtime/muse/muse_sizes.h"

int main() {
  namespace rm = runtime::muse;
  const model::Muse15Desc& d = model::muse15();
  const size_t reserve = size_t(2500) << 20;      // 2.5 GiB
  const size_t card_32g = size_t(32650) << 20;    // Arc Pro B70 usable VRAM
  const size_t vision_2g = size_t(2200) << 20;    // vision tower + scratch headroom

  // Per-position cost: 13 * 320 (global 4-bit KV) + 1024 (widened bf16 K/V) + 512 (RoPE) = 5,696 B/pos.
  CHECK_EQ(rm::bytes_per_pos(d), size_t(5696));

  // Both prefill backends (l0 bf16 and l0-int8 W4A8) must fit default auto and trained_max_len on a 32 GB B70,
  // with and without vision headroom, and cleanly size down when the DFlash 2 drafter is also loaded.
  const size_t dflash_bytes = rm::muse_dflash_bytes(d);
  CHECK(dflash_bytes > size_t(1800) << 20 && dflash_bytes < size_t(2600) << 20);
  for (bool pf_w4a8 : {false, true}) {
    for (size_t vbytes : {size_t(0), vision_2g}) {
      // auto: the trained context under l0-int8, whose pass caches no weights; 65,536 under l0, where every further
      // position takes room from the weight copies
      const uint32_t auto_len = rm::served_max_len(d, card_32g, reserve, true, 0, pf_w4a8, vbytes);
      CHECK_EQ(auto_len, pf_w4a8 ? d.trained_max_len : rm::kAutoMaxLen);
      CHECK_EQ(rm::max_len_that_fits(d, card_32g, reserve, pf_w4a8, vbytes), d.trained_max_len);
      const uint32_t max_len = rm::served_max_len(d, card_32g, reserve, false, d.trained_max_len, pf_w4a8, vbytes);
      CHECK_EQ(max_len, d.trained_max_len);
      const rm::Sizes s = rm::sizes(d, max_len, pf_w4a8);
      CHECK(s.total() <= card_32g - reserve - vbytes);
      // With DFlash 2 drafter (+ optional vision) on one 32 GB B70: > 1M still fits (or >= 800k with vision).
      const uint32_t df_len = rm::max_len_that_fits(d, card_32g, reserve, pf_w4a8, vbytes, dflash_bytes);
      CHECK(df_len >= 800000u && df_len <= d.trained_max_len);
      CHECK(rm::sizes(d, df_len, pf_w4a8).total() <= card_32g - reserve - vbytes - dflash_bytes);
    }
    // l0-int8 uses less prefill scratch than l0 (no 531 MB pf_w_).
    CHECK(rm::sizes(d, 8192, true).prefill < rm::sizes(d, 8192, false).prefill);
  }

  // Muse DFlash 2 descriptor validation (fractional_q4 g256).
  {
    const std::string cfg = R"({
      "architectures": ["DFlash2DraftModel"], "model_type": "qwen3",
      "hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 5,
      "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
      "rms_norm_eps": 1e-5, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
      "vocab_size": 202048, "hidden_act": "silu", "attention_bias": false,
      "is_causal": false, "num_target_layers": 52, "sliding_window": 2048,
      "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
      "dflash_config": {"block_size": 16, "mask_token_id": 201818, "target_layer_ids": [1,13,25,37,49],
                        "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16},
      "quantization_config": {"quant_method": "fractional_q4", "bits": 4, "group_size": 256}
    })";
    const model::DFlashDesc df = model::dflash_desc_from_config(common::json::parse(cfg));
    model::check_muse_dflash2(df);
    bool refused = false;
    try {
      model::DFlashDesc bad = df;
      bad.block = 8;
      model::check_muse_dflash2(bad);
    } catch (const std::runtime_error&) {
      refused = true;
    }
    CHECK(refused);
  }

  // Tight card (~19.5 GiB): auto scales down below trained_max_len cleanly; explicit above fit refuses cleanly.
  const size_t tight = size_t(19500) << 20;
  for (bool pf_w4a8 : {false, true}) {
    const uint32_t fit = rm::max_len_that_fits(d, tight, reserve, pf_w4a8);
    CHECK(fit >= 65536u && fit < d.trained_max_len);
    CHECK_EQ(fit % rm::kMaxLenQuantum, 0u);
    const uint32_t tight_auto = rm::served_max_len(d, tight, reserve, true, 0, pf_w4a8, 0);
    CHECK_EQ(tight_auto, pf_w4a8 ? fit : std::min(fit, rm::kAutoMaxLen));
    bool refused = false;
    try {
      (void)rm::served_max_len(d, tight, reserve, false, fit + 256, pf_w4a8, 0);
    } catch (const std::runtime_error& e) {
      refused = std::string(e.what()).find(std::to_string(fit)) != std::string::npos;
    }
    CHECK(refused);
  }

  // Card too small even for fixed weights: fit == 0 and auto refuses cleanly.
  CHECK_EQ(rm::max_len_that_fits(d, size_t(16000) << 20, reserve, false), 0u);
  bool refused_small = false;
  try {
    (void)rm::served_max_len(d, size_t(16000) << 20, reserve, true, 0, true);
  } catch (const std::runtime_error&) {
    refused_small = true;
  }
  CHECK(refused_small);

  // Multi-slot single-card batching (--max-num-seqs 2, 4, 8) across l0 and l0-int8 with optional vision + DFlash 2.
  for (uint32_t seqs : {2u, 4u, 8u}) {
    const size_t df_s = rm::muse_dflash_bytes(d, seqs);
    for (bool pf_w4a8 : {false, true}) {
      for (size_t vbytes : {size_t(0), vision_2g}) {
        const uint32_t len_plain = rm::max_len_that_fits(d, card_32g, reserve, pf_w4a8, vbytes, 0, seqs);
        CHECK(len_plain >= 200000u && len_plain <= d.trained_max_len);
        CHECK(rm::sizes(d, len_plain, pf_w4a8, seqs).total() <= card_32g - reserve - vbytes);
        const uint32_t len_df = rm::max_len_that_fits(d, card_32g, reserve, pf_w4a8, vbytes, df_s, seqs);
        CHECK(len_df >= 150000u && len_df <= d.trained_max_len);
        CHECK(rm::sizes(d, len_df, pf_w4a8, seqs).total() <= card_32g - reserve - vbytes - df_s);
      }
    }
  }

  // Two-card tensor parallel (--parallel tp, tp_world = 2): per-position cost is 13*160 + 512 + 512 = 3,104 B/pos.
  CHECK_EQ(rm::bytes_per_pos(d, 1, 2), size_t(3104));
  // Linearity check: sizes(len) == sizes(0) + len * bytes_per_pos for both l0 and l0-int8 and seqs = 1..8.
  for (uint32_t seqs : {1u, 2u, 4u, 8u}) {
    const size_t df_tp = rm::muse_dflash_bytes(d, seqs, 2);
    for (bool pf_w4a8 : {false, true}) {
      CHECK_EQ(rm::sizes(d, 65536, pf_w4a8, seqs, 2).total(),
               rm::sizes(d, 0, pf_w4a8, seqs, 2).total() + size_t(65536) * rm::bytes_per_pos(d, seqs, 2));
      for (size_t vbytes : {size_t(0), vision_2g}) {
        const uint32_t len_plain = rm::max_len_that_fits(d, card_32g, reserve, pf_w4a8, vbytes, 0, seqs, 2);
        CHECK(len_plain >= 500000u && len_plain <= d.trained_max_len);
        if (seqs <= 4u) CHECK_EQ(len_plain, d.trained_max_len);
        CHECK(rm::sizes(d, len_plain, pf_w4a8, seqs, 2).total() <= card_32g - reserve - vbytes);
        const uint32_t len_df = rm::max_len_that_fits(d, card_32g, reserve, pf_w4a8, vbytes, df_tp, seqs, 2);
        CHECK(len_df >= 500000u && len_df <= d.trained_max_len);
        if (seqs <= 4u) CHECK_EQ(len_df, d.trained_max_len);
        CHECK(rm::sizes(d, len_df, pf_w4a8, seqs, 2).total() <= card_32g - reserve - vbytes - df_tp);
        // Explicit max_len at trained_max_len when seqs <= 4 must succeed.
        if (seqs <= 4u) {
          CHECK_EQ(rm::served_max_len(d, card_32g, reserve, false, d.trained_max_len, pf_w4a8, vbytes, df_tp, seqs, 2),
                   d.trained_max_len);
        }
      }
    }
  }
  // The verify lists' scratch on a card of two holds the plain step's 512 key blocks a row at 16 rows.
  CHECK(rm::sizes(d, 0, false, 2, 2).decode - rm::sizes(d, 0, false, 1, 2).decode >=
        size_t(d.q_heads / 2) * 512 * 16 * (d.head_dim * 4 + 8));
  // Tight card under TP=2 (~13 GiB): auto scales cleanly and explicit above fit refuses naming the fit limit.
  const size_t tight_tp = size_t(13000) << 20;
  for (bool pf_w4a8 : {false, true}) {
    const uint32_t fit = rm::max_len_that_fits(d, tight_tp, reserve, pf_w4a8, 0, 0, 1, 2);
    CHECK(fit >= 65536u && fit < d.trained_max_len);
    bool refused = false;
    try {
      (void)rm::served_max_len(d, tight_tp, reserve, false, fit + 256, pf_w4a8, 0, 0, 1, 2);
    } catch (const std::runtime_error& e) {
      const std::string msg = e.what();
      refused = msg.find("TP=2") != std::string::npos && msg.find(std::to_string(fit)) != std::string::npos;
    }
    CHECK(refused);
  }

  // --max-len auto and the l0 pass's weight copies: one card and two, 1 to 8 requests, both passes, with and without
  // the vision tower and the drafter. Auto under l0 is the longest of 65,536, 131,072 and 262,144 that takes
  // no more of the copies than kAutoCopiesOne / kAutoCopiesTp; under l0-int8 the longest that fits. The copies never take the tower's, the drafter's or the reserve's room, at auto and at the largest
  // context.
  size_t every_linear[3] = {0, 0, 0};   // every layer linear's bf16 copy, by cards
  for (uint32_t tw : {1u, 2u})
    for (model::MuseLinearId id : d.layer_linears())
      every_linear[tw] += size_t(d.layers) * d.linear(id).K * d.linear(id).N / tw * 2;
  for (uint32_t tw : {1u, 2u}) {
    CHECK_EQ(rm::weight_cache_bytes(d, ~size_t(0), tw), every_linear[tw]);
    CHECK_EQ(rm::weight_cache_bytes(d, 0, tw), size_t(0));
    for (uint32_t seqs : {1u, 2u, 4u, 8u}) {
      for (bool pf_w4a8 : {false, true}) {
        for (size_t vbytes : {size_t(0), vision_2g}) {
          for (size_t df : {size_t(0), rm::muse_dflash_bytes(d, seqs, tw)}) {
            const auto cached = [&](uint32_t len) {
              return rm::weight_cache_bytes(
                  d, rm::weight_cache_budget(d, card_32g, reserve, len, pf_w4a8, vbytes, df, seqs, tw), tw);
            };
            const uint32_t fit = rm::max_len_that_fits(d, card_32g, reserve, pf_w4a8, vbytes, df, seqs, tw);
            const uint32_t len = rm::served_max_len(d, card_32g, reserve, true, 0, pf_w4a8, vbytes, df, seqs, tw);
            CHECK(fit >= 2 * rm::kAutoMinLen);
            if (pf_w4a8) {
              CHECK_EQ(len, fit);
              CHECK_EQ(cached(len), size_t(0));
            } else {
              const size_t give = tw == 1 ? rm::kAutoCopiesOne : rm::kAutoCopiesTp, at_min = cached(rm::kAutoMinLen);
              CHECK(len == 65536u || len == 131072u || len == 262144u);
              CHECK(cached(len) > 0 && cached(len) + give >= at_min && at_min < every_linear[tw]);
              if (len < rm::kAutoMaxLen) CHECK(cached(std::min(2 * len, fit)) + give < at_min);
              // the lengths measured within 1 % of 65,536 at 1 and 8 requests
              if (seqs == 1) CHECK_EQ(len, 262144u);
              if (seqs == 8) CHECK_EQ(len, tw == 1 ? 131072u : 65536u);
              std::printf("auto: %u cards, %u requests, vision %d, drafter %d: %u ids, copies %.2f GB (%.2f at 65,536)\n",
                          tw, seqs, vbytes != 0, df != 0, len, double(cached(len)) / 1e9, double(at_min) / 1e9);
            }
            // the tower's bytes come out of the copies' room, byte for byte
            if (!pf_w4a8 && vbytes != 0) {
              const size_t with = rm::weight_cache_budget(d, card_32g, reserve, len, false, vbytes, df, seqs, tw);
              CHECK(with > 0);
              CHECK_EQ(with + vbytes, rm::weight_cache_budget(d, card_32g, reserve, len, false, 0, df, seqs, tw));
            }
            for (uint32_t at : {len, fit}) {
              CHECK(rm::sizes(d, at, pf_w4a8, seqs, tw).total() + cached(at) + vbytes + df + reserve <= card_32g);
              CHECK_EQ(rm::served_max_len(d, card_32g, reserve, false, at, pf_w4a8, vbytes, df, seqs, tw), at);
            }
          }
        }
      }
    }
  }

  // The drafter's staging of a prompt pass's tapped rows. Each prefill call is one request's pass: a chunk stages at
  // most kDflashRing rows, a lane's staging, and its rows are projected before the lane's next chunk starts. So the
  // staging does not grow with the requests, and the drafter's ring holds its window's rows at every snapshot point
  // and at the call's end: one card and two, both passes, with and without --deterministic and the hook, a call that
  // starts at 0 or at a restart position of a prefix cache hit, and the cuts the scheduler makes for several requests.
  {
    const size_t staging = size_t(rm::kDflashRing) * rm::kDflashTaps * d.hidden * 2;
    const size_t ring_pair = size_t(2) * rm::kDflashLayers * rm::kDflashRing * 128 * 2;   // a kv head's K and V rings
    const size_t commit_taps = size_t(rm::kDflashM) * rm::kDflashTaps * d.hidden * 2;      // a row step's kept rows
    for (uint32_t tw : {1u, 2u}) {
      CHECK(rm::muse_dflash_bytes(d, 1, tw) > tw * staging);
      // the verify scratch is the plan's with several requests (sizes), the drafter's with one: counted once; several
      // also have the kept rows' staging and the scratch of a draft pass of 32 rows in place of 16 (at most 64 MB)
      const size_t one = rm::muse_dflash_bytes(d, 1, tw) + ring_pair * (8u / tw) + commit_taps;
      const size_t two = rm::muse_dflash_bytes(d, 2, tw) + rm::verify_scratch_bytes(d, tw);
      CHECK(two > one && two - one < (size_t(64) << 20));
      for (uint32_t seqs = 3; seqs <= rm::kMaxSeqs; ++seqs)   // each further request: its rings and a control block
        CHECK_EQ(rm::muse_dflash_bytes(d, seqs, tw),
                 rm::muse_dflash_bytes(d, 2, tw) + (seqs - 2) * (ring_pair * (8u / tw) + 128));
      for (bool pf_w4a8 : {false, true}) {   // a second request: its rings, its global K/V and the row steps' scratch
        const rm::Plan one = rm::plan(d, 4096, pf_w4a8, 1, tw);
        CHECK_EQ(rm::sizes(d, 4096, pf_w4a8, 2, tw).total() - rm::sizes(d, 4096, pf_w4a8, 1, tw).total(),
                 one.persistent.ring_k + one.persistent.ring_v +
                     size_t(4096) * (rm::bytes_per_pos(d, 2, tw) - rm::bytes_per_pos(d, 1, tw)) +
                     rm::verify_scratch_bytes(d, tw, rm::kRowsMost) + rm::tp_mail_bytes(d.hidden) + rm::tp_ctr_bytes(d.hidden));
      }
    }
    // a call's chunks: (tapped positions, the ring's window whole at `at`)
    const auto walk = [&](uint32_t start, uint32_t n, uint32_t chunk_rows, bool hooked, bool grid, bool det,
                          uint32_t tw, std::vector<bool>& in_ring) {
      const uint32_t end = start + n;
      uint32_t at = start, chunks = 0;
      const auto chunk = [&](uint32_t off, uint32_t c0, uint32_t rows) {
        CHECK_EQ(c0, at);
        CHECK_EQ(off, at - start);
        CHECK(rows > 0 && rows <= rm::kPrefillChunk && c0 + rows <= end);
        const rm::TapRows t = rm::prefill_tap_rows(c0, rows, end, hooked);
        CHECK(t.rows <= rm::kDflashRing && t.row0 + t.rows <= rows);
        for (uint32_t r = 0; r < t.rows; ++r) in_ring[c0 + t.row0 + r] = true;
        at = c0 + rows;
        ++chunks;
        // a snapshot may follow a hooked chunk, and the call's end is decoded from: the window's rows are in the ring
        if (hooked || at == end)
          for (uint32_t q = at > rm::kDflashRing ? at - rm::kDflashRing : 0; q < at; ++q) CHECK(in_ring[q]);
      };
      rm::for_prefill_chunks(start, n, chunk_rows, hooked, grid, det, tw, chunk);
      CHECK_EQ(at, end);
      return chunks;
    };
    const uint32_t starts[] = {0, 64, 1984, 2048, 4096, 6144, 12352};
    const uint32_t lens[] = {1, 63, 64, 320, 384, 448, 449, 1023, 1024, 2047, 2048, 2049, 4095, 4096, 4097, 8191, 10000, 32785};
    for (uint32_t tw : {1u, 2u}) {
      for (bool pf_w4a8 : {false, true}) {
        for (bool det : {false, true}) {
          const bool grid = !pf_w4a8 || det;   // MuseEngine::restore_grid_on
          for (bool hooked : {false, true}) {
            for (uint32_t chunk_rows : {0u, 64u, 1024u, 4096u}) {
              for (uint32_t start : starts) {
                for (uint32_t n : lens) {
                  // the rows before `start` are the ring's already: a reset (nothing) or a restored snapshot
                  std::vector<bool> in_ring(start + n, false);
                  std::fill(in_ring.begin(), in_ring.begin() + start, true);
                  const uint32_t chunks = walk(start, n, chunk_rows, hooked, grid, det, tw, in_ring);
                  // two cards keep two chunks in flight from 1,024 ids on
                  if (tw == 2u && chunk_rows == 0 && !det && !hooked && n >= 1024) CHECK(chunks >= 2u);
                }
              }
            }
          }
          // Several requests: the scheduler cuts each prompt (the adapter's prefill_cut) and each cut is a call of
          // its own with no hook, snapshots between the calls; up to 8 prompts in turn, beside decoding requests,
          // whose row step stages its 16 rows apart from the prompt's (commit_taps above).
          for (bool cache_on : {false, true}) {
            for (uint32_t start : starts) {
              for (uint32_t n : lens) {
                std::vector<bool> in_ring(start + n, false);
                std::fill(in_ring.begin(), in_ring.begin() + start, true);
                for (uint32_t pos = start; pos < start + n;) {
                  const uint32_t cut = runtime::prefill_chunk_rows(pos, start + n - pos, rm::kPrefillChunk, cache_on,
                                                                   rm::kBlock, false, 0, grid);
                  CHECK(cut > 0 && cut <= rm::kPrefillChunk);
                  (void)walk(pos, cut, 0, false, grid, det, tw, in_ring);
                  pos += cut;
                }
              }
            }
          }
        }
      }
    }
  }

  std::printf("muse_plan_test OK (1M total: 1-card l0 %.2f / l0-int8 %.2f GB, TP=2 l0 %.2f / l0-int8 %.2f GB/card)\n",
              double(rm::sizes(d, d.trained_max_len, false).total()) / 1e9,
              double(rm::sizes(d, d.trained_max_len, true).total()) / 1e9,
              double(rm::sizes(d, d.trained_max_len, false, 1, 2).total()) / 1e9,
              double(rm::sizes(d, d.trained_max_len, true, 1, 2).total()) / 1e9);
  return 0;
}
