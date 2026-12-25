// Bitwise verify-rows test for Muse Glimmer 1.5 (runtime::muse::MuseEngine and MuseTpEngine):
//   muse_verify_rows_bitwise_test <snapshot> <prompts-dir> [--tp] [--seqs N] [--draft <snapshot>]
//   muse_verify_rows_bitwise_test <snapshot> <prompts-dir> --time <depth>[,<depth>...] [--draft <snapshot>] [--tp]
//
// A verify row's bits do not depend on the list that computes it. After a prompt pass over a prefix, the next
// positions are computed three ways and compared bit for bit (every row's soft-capped fp32 logits, and the
// persistent state after the walk byte for byte):
//   - the plain one-row step, the reference;
//   - one request's lists of 2, 4, 8 and 16 rows, full and part-filled (3, 5, 11, 13 rows);
//   - with --seqs 2 or more, several requests' lists: rows of two requests at different depths in one list, in every
//     list size.
// Prefixes: the three short golden prompts from position 0, then about 600, 1,100, 2,100, 4,200 and 9,000 positions,
// 2,032 (rows across the 2,048-position sliding window) and 8,180 (rows on both sides of 8,192 keys, where a global
// layer's key blocks grow past 32 keys on one card) and 16,372 (the same place on two cards).
// --draft: the drafter attached; the persistent state then holds its cache, which the lists' commits fill. With several
// requests also one draft pass over their blocks against each request's own.
// --tp: both cards (`--parallel tp`). Exits 77 (SKIP) when the snapshot is absent or --tp finds no two cards.
//
// --time compares nothing: after a prompt pass to each depth it times a verify list and its commit at 1, 2, 4, 8 and
// 16 rows (and with --draft a 15-row draft), 9 rounds interleaved, and prints the medians in units of the one-row
// list as server::MtpCost's muse_stepped_cost(r2, r4, r8, r16, rd) rows (src/server/adaptive_k.cc).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/muse/muse_engine.h"
#include "runtime/muse/muse_tp_engine.h"

namespace {

using RowRun = runtime::muse::MuseEngine::RowRun;

std::vector<uint32_t> read_ids(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::vector<uint32_t> ids;
  uint32_t id = 0;
  while (f >> id) ids.push_back(id);
  return ids;
}

// `n` ids of `src`, repeated from its second id on when it is shorter (the first is the start token).
std::vector<uint32_t> take(const std::vector<uint32_t>& src, size_t n) {
  std::vector<uint32_t> out(src.begin(), src.begin() + std::min(n, src.size()));
  while (out.size() < n) out.push_back(src[1 + (out.size() - 1) % (src.size() - 1)]);
  return out;
}

bool same_row(const std::string& what, uint32_t pos, const float* ref, const float* got, uint32_t vocab) {
  if (std::memcmp(ref, got, size_t(vocab) * sizeof(float)) == 0) return true;
  float max_abs = 0.0f;
  size_t n_diff = 0, first_i = 0;
  for (uint32_t j = 0; j < vocab; ++j) {
    if (std::memcmp(&ref[j], &got[j], sizeof(float)) != 0) {
      if (n_diff == 0) first_i = j;
      ++n_diff;
      max_abs = std::max(max_abs, std::fabs(ref[j] - got[j]));
    }
  }
  std::fprintf(stderr, "FAIL %s pos=%u: %zu/%u logits differ (first=%zu: %.9g vs %.9g, max_abs=%.9g)\n", what.c_str(),
               pos, n_diff, vocab, first_i, ref[first_i], got[first_i], max_abs);
  return false;
}

struct Saved {
  std::vector<uint8_t> state, kv;
  bool operator==(const Saved&) const = default;
};

template <class Engine>
Saved save(Engine& eng) {
  Saved s{std::vector<uint8_t>(eng.state_bytes()), std::vector<uint8_t>(eng.kv_bytes(eng.position()))};
  eng.save_state(s.state.data());
  eng.save_kv(0, eng.position(), s.kv.data());
  return s;
}

template <class Engine>
void start(Engine& eng, uint32_t slot, const std::vector<uint32_t>& seq, uint32_t prefix_len) {
  eng.select_slot(slot);
  eng.reset();
  if (prefix_len) (void)eng.prefill(std::vector<uint32_t>(seq.begin(), seq.begin() + prefix_len));
}

// The plain step's logits of seq[prefix_len ..) on `slot`, and the state it leaves.
template <class Engine>
std::vector<float> reference(Engine& eng, uint32_t slot, const std::vector<uint32_t>& seq, uint32_t prefix_len,
                             Saved& state) {
  const uint32_t vocab = eng.desc().vocab, n = uint32_t(seq.size()) - prefix_len;
  start(eng, slot, seq, prefix_len);
  std::vector<float> ref(size_t(n) * vocab);
  for (uint32_t i = 0; i < n; ++i) {
    (void)eng.step(seq[prefix_len + i], prefix_len + i);
    eng.read_logits({ref.data() + size_t(i) * vocab, vocab});
  }
  state = save(eng);
  return ref;
}

// One request's lists: every list size, full, then part-filled lists.
template <class Engine>
size_t check_one_request(Engine& eng, const std::string& name, const std::vector<uint32_t>& seq, uint32_t prefix_len) {
  const uint32_t vocab = eng.desc().vocab, n_check = uint32_t(seq.size()) - prefix_len;
  Saved ref_state;
  const std::vector<float> ref = reference(eng, 0, seq, prefix_len, ref_state);
  size_t bad = 0;
  auto walk = [&](const std::string& what, const std::vector<uint32_t>& sizes) {
    start(eng, 0, seq, prefix_len);
    std::vector<float> got;
    uint32_t off = 0;
    for (size_t k = 0; off < n_check; ++k) {
      const uint32_t rows = std::min(sizes[k % sizes.size()], n_check - off);
      eng.verify(std::vector<uint32_t>(seq.begin() + prefix_len + off, seq.begin() + prefix_len + off + rows), got);
      for (uint32_t r = 0; r < rows; ++r)
        if (!same_row(name + " " + what + " rows=" + std::to_string(rows), prefix_len + off + r,
                      ref.data() + size_t(off + r) * vocab, got.data() + size_t(r) * vocab, vocab))
          ++bad;
      off += rows;
    }
    CHECK_EQ(eng.position(), uint32_t(seq.size()));
    if (!(save(eng) == ref_state)) {
      std::fprintf(stderr, "FAIL %s %s: the state after the walk differs from the plain step's\n", name.c_str(),
                   what.c_str());
      ++bad;
    }
  };
  for (uint32_t M : {2u, 4u, 8u, 16u}) walk("lists of " + std::to_string(M), {M});
  walk("part-filled lists", {3u, 5u, 11u, 13u});
  std::printf("  [%s] %-12s one request, %u rows from pos %u: lists of 2, 4, 8, 16 and part-filled\n",
              bad ? "FAIL" : "PASS", name.c_str(), n_check, prefix_len);
  return bad;
}

// Several requests' lists: slot 0 after `prefix0` of seq0 and slot 1 after `prefix1` of seq1, their rows in one list.
template <class Engine>
size_t check_two_requests(Engine& eng, const std::string& name, const std::vector<uint32_t>& seq0, uint32_t prefix0,
                          const std::vector<uint32_t>& seq1, uint32_t prefix1) {
  const uint32_t vocab = eng.desc().vocab;
  // rows of slot 0 and of slot 1 in each list: 2, 4, 4, 8, 8, 16, 16, 16 rows a list, then the 32-row list where the
  // engine takes one (17, 24, 31 and 32 of its rows; a request's rows in both halves)
  std::vector<std::array<uint32_t, 2>> mix = {{1, 1}, {1, 3}, {3, 1}, {5, 3}, {2, 6}, {8, 8}, {15, 1}, {1, 15}};
  if (eng.max_rows() > 16) mix.insert(mix.end(), {{12, 5}, {8, 16}, {15, 16}, {16, 16}});
  uint32_t need[2] = {0, 0};
  for (const auto& m : mix) {
    need[0] += m[0];
    need[1] += m[1];
  }
  CHECK(seq0.size() >= prefix0 + need[0] && seq1.size() >= prefix1 + need[1]);
  const std::vector<uint32_t> s0(seq0.begin(), seq0.begin() + prefix0 + need[0]);
  const std::vector<uint32_t> s1(seq1.begin(), seq1.begin() + prefix1 + need[1]);
  Saved ref_state[2];
  const std::vector<float> ref0 = reference(eng, 0, s0, prefix0, ref_state[0]);
  const std::vector<float> ref1 = reference(eng, 1, s1, prefix1, ref_state[1]);

  start(eng, 0, s0, prefix0);
  start(eng, 1, s1, prefix1);
  size_t bad = 0;
  uint32_t off0 = 0, off1 = 0;
  std::vector<float> got;
  for (const auto& m : mix) {
    const std::vector<uint32_t> ids0(s0.begin() + prefix0 + off0, s0.begin() + prefix0 + off0 + m[0]);
    const std::vector<uint32_t> ids1(s1.begin() + prefix1 + off1, s1.begin() + prefix1 + off1 + m[1]);
    (void)eng.verify_rows({RowRun{0, ids0}, RowRun{1, ids1}}, &got);
    const std::string what = name + " two requests " + std::to_string(m[0]) + "+" + std::to_string(m[1]);
    for (uint32_t r = 0; r < m[0]; ++r)
      if (!same_row(what + " slot 0", prefix0 + off0 + r, ref0.data() + size_t(off0 + r) * vocab,
                    got.data() + size_t(r) * vocab, vocab))
        ++bad;
    for (uint32_t r = 0; r < m[1]; ++r)
      if (!same_row(what + " slot 1", prefix1 + off1 + r, ref1.data() + size_t(off1 + r) * vocab,
                    got.data() + size_t(m[0] + r) * vocab, vocab))
        ++bad;
    eng.commit_rows({{0, m[0], 0}, {1, m[1], m[0]}});
    off0 += m[0];
    off1 += m[1];
  }
  for (uint32_t s = 0; s < 2; ++s) {
    eng.select_slot(s);
    if (!(save(eng) == ref_state[s])) {
      std::fprintf(stderr, "FAIL %s two requests: slot %u's state differs from the plain step's\n", name.c_str(), s);
      ++bad;
    }
  }
  eng.select_slot(0);
  std::printf("  [%s] %-12s two requests in one list, from pos %u and %u: %zu lists of 2 to %u rows\n",
              bad ? "FAIL" : "PASS", name.c_str(), prefix0, prefix1, mix.size(), eng.max_rows());
  return bad;
}

// One draft pass over several requests against each request's own pass: the ids, the candidates and their scores, greedy
// and sampled, from two requests to all of them, in the 16-row and the 32-row list.
template <class Engine>
size_t check_draft_rows(Engine& eng, const std::vector<uint32_t>& ids, uint32_t seqs) {
  using DraftRun = typename Engine::DraftRun;
  using Out = runtime::dflash::DFlashDraftOut;
  const uint32_t depths[] = {610, 40, 2300, 1030, 3000, 77, 2047, 900};
  std::vector<uint32_t> head;
  for (uint32_t s = 0; s < seqs; ++s) {
    eng.select_slot(s);
    eng.reset();
    head.push_back(eng.prefill(take(ids, depths[s])));
  }
  // each mix: the requests' drafts, request 0 first (0: it does not draft)
  const std::vector<std::vector<uint32_t>> mixes = {{7, 7}, {3, 3, 3, 3}, {0, 5, 1, 0, 2, 3}, {0, 0, 7, 0, 0, 0, 0, 7},
                                                    {3, 3, 3, 3, 3, 3, 3, 3}, {7, 7, 7}, {1, 1, 1, 1, 1, 1, 1, 1},
                                                    {5, 2, 6, 1, 4, 0, 2}};
  size_t bad = 0, passes = 0;
  for (const auto& mix : mixes)
    for (const float t : {0.0f, 0.7f}) {
      if (mix.size() > seqs) continue;
      std::vector<DraftRun> runs;
      std::vector<Out> alone;
      std::vector<uint32_t> ks;
      for (uint32_t s = 0; s < mix.size(); ++s) {
        if (mix[s] == 0) continue;
        runs.push_back({s, head[s], mix[s], t, 0x1234567890ull + s});
        ks.push_back(mix[s]);
        eng.select_slot(s);
        alone.push_back(eng.propose(head[s], mix[s], t, 0x1234567890ull + s));
      }
      if (eng.draft_pass_rows(ks) == 0) continue;   // the build holds no list for it: a pass a request
      eng.draft_rows(runs);
      ++passes;
      for (size_t i = 0; i < runs.size(); ++i) {
        const Out &a = alone[i], &b = eng.slot_draft(runs[i].slot);
        bool ok = a.k == b.k && a.anchor == b.anchor && a.pos == b.pos;
        for (uint32_t j = 0; j < runs[i].k; ++j)
          ok = ok && a.id(j) == b.id(j) && std::memcmp(a.cand_row(j), b.cand_row(j), 64) == 0 &&
               std::memcmp(a.unary_row(j), b.unary_row(j), 64) == 0 &&
               std::memcmp(a.scores_row(j), b.scores_row(j), 64) == 0;
        if (!ok) {
          std::fprintf(stderr, "FAIL draft pass %zu, temperature %.1f: request %u's %u drafts are not its own pass's\n",
                       passes, double(t), runs[i].slot, runs[i].k);
          ++bad;
        }
      }
    }
  eng.select_slot(0);
  std::printf("  [%s] %zu draft passes over 2 to %u requests: each request's drafts its own pass's\n",
              bad ? "FAIL" : "PASS", passes, seqs);
  return bad;
}

template <class Engine>
size_t run_all(Engine& eng, const std::string& pdir, uint32_t seqs) {
  size_t bad = 0;
  constexpr uint32_t kRows = 48;
  for (const char* name : {"prose", "code", "cjk"})
    bad += check_one_request(eng, name, take(read_ids(pdir + "/muse_" + name + ".ids"), 256), 0);
  const std::vector<uint32_t> agentic = read_ids(pdir + "/muse_agentic.ids");
  const std::vector<uint32_t> other = read_ids(pdir + "/muse_long.ids");
  if (seqs > 1 && eng.has_drafter()) bad += check_draft_rows(eng, agentic, std::min(seqs, 8u));
  const std::vector<uint32_t> prefixes = {600, 1100, 2032, 2100, 4200, 8180, 9000, 16372};
  for (uint32_t prefix : prefixes) {
    const std::string name = "prefix_" + std::to_string(prefix);
    const std::vector<uint32_t> seq = take(agentic, prefix + kRows);
    bad += check_one_request(eng, name, seq, prefix);
    // the other request sits at another depth: near 600 positions, or deep when this one is shallow
    if (seqs > 1) bad += check_two_requests(eng, name, take(agentic, prefix + 2 * kRows), prefix, other, prefix < 2000 ? 3000 : 610);
  }
  return bad;
}

// --time: the cost of a verify list of 1, 2, 4, 8 and 16 rows with its commit, and of a 15-row draft, at each depth.
template <class Engine>
void time_lists(Engine& eng, const std::vector<uint32_t>& ids, const std::vector<uint32_t>& depths) {
  constexpr uint32_t kRounds = 9, kSizes[] = {1, 2, 4, 8, 16};
  for (uint32_t depth : depths) {
    eng.reset();
    uint32_t head = eng.prefill(take(ids, depth));
    std::vector<double> ms[6];
    for (uint32_t round = 0; round < kRounds + 1; ++round) {   // the first round warms the lists up
      for (uint32_t i = 0; i < 6; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        if (i < 5) {
          const std::vector<uint32_t> out = eng.verify_spec_greedy(std::vector<uint32_t>(kSizes[i], head));
          eng.commit_spec(kSizes[i]);
          head = out.back();
        } else if (eng.has_drafter()) {
          (void)eng.propose(head, 15);
        }
        const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - t0;
        if (round) ms[i].push_back(took.count());
      }
    }
    double med[6];
    for (uint32_t i = 0; i < 6; ++i) {
      std::sort(ms[i].begin(), ms[i].end());
      med[i] = ms[i][ms[i].size() / 2];
      if (i == 5 && !eng.has_drafter()) med[i] = 0.0;   // no --draft: nothing was timed
    }
    std::printf("{%uu, muse_stepped_cost(%.3f, %.3f, %.3f, %.3f, %.3f)},   // plain step %.2f ms, draft %.2f ms\n",
                depth, med[1] / med[0], med[2] / med[0], med[3] / med[0], med[4] / med[0], med[5] / med[0], med[0],
                med[5]);
  }
}

// --time with --seqs: a step of 8 requests at each depth, ms: the verify of 8, 16 and 32 rows (1, 2 and 4 a request)
// with its commit, and the shared draft pass of 1 and 3 drafts a request.
template <class Engine>
void time_rows(Engine& eng, const std::vector<uint32_t>& ids, const std::vector<uint32_t>& depths, uint32_t seqs) {
  for (uint32_t depth : depths) {
    std::vector<uint32_t> head;
    for (uint32_t s = 0; s < seqs; ++s) {
      eng.select_slot(s);
      eng.reset();
      head.push_back(eng.prefill(take(ids, depth)));
    }
    std::vector<double> verify[3], draft[2];
    for (uint32_t round = 0; round < 12; ++round)
      for (uint32_t i = 0; i < 3; ++i) {
        const uint32_t n = 1u << i;
        if (n * seqs > eng.max_rows()) continue;
        if (n > 1 && eng.has_drafter()) {
          std::vector<typename Engine::DraftRun> d;
          for (uint32_t s = 0; s < seqs; ++s) d.push_back({s, head[s], n - 1});
          if (eng.draft_pass_rows(std::vector<uint32_t>(seqs, n - 1)) != 0) {
            const auto t0 = std::chrono::steady_clock::now();
            eng.draft_rows(d);
            if (round > 1)
              draft[i - 1].push_back(
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
          }
        }
        std::vector<RowRun> runs;
        std::vector<typename Engine::CommitRun> keep;
        for (uint32_t s = 0; s < seqs; ++s) {
          runs.push_back({s, std::vector<uint32_t>(n, head[s])});
          keep.push_back({s, n, s * n});
        }
        const auto t0 = std::chrono::steady_clock::now();
        (void)eng.verify_rows(runs);
        eng.commit_rows(keep);
        if (round > 1)
          verify[i].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      }
    const auto med = [](std::vector<double>& v) {
      std::ranges::sort(v);
      return v.empty() ? 0.0 : v[v.size() / 2];
    };
    std::printf("depth %6u, %u requests: verify %u / %u / %u rows %.2f / %.2f / %.2f ms, draft pass 1 / 3 each %.2f / "
                "%.2f ms\n", depth, seqs, seqs, 2 * seqs, 4 * seqs, med(verify[0]), med(verify[1]), med(verify[2]),
                med(draft[0]), med(draft[1]));
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: muse_verify_rows_bitwise_test <snapshot> <prompts-dir> [--tp] [--seqs N] [--draft <snapshot>]\n"
                         "       muse_verify_rows_bitwise_test <snapshot> <prompts-dir> --time <depth>[,<depth>...] "
                         "[--draft <snapshot>] [--tp] [--seqs N]\n");
    return 2;
  }
  const std::string snap = argv[1];
  const std::string pdir = argv[2];
  bool tp = false;
  uint32_t seqs = 1;
  std::vector<uint32_t> depths;
  std::string draft;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--tp") {
      tp = true;
    } else if (a == "--seqs" && i + 1 < argc) {
      seqs = uint32_t(std::stoul(argv[++i]));
    } else if (a == "--time" && i + 1 < argc) {
      const std::string list = argv[++i];
      for (size_t at = 0; at < list.size();) {
        depths.push_back(uint32_t(std::stoul(list.substr(at))));
        const size_t comma = list.find(',', at);
        at = comma == std::string::npos ? list.size() : comma + 1;
      }
    } else if (a == "--draft" && i + 1 < argc) {
      draft = argv[++i];
    } else {
      std::fprintf(stderr, "muse_verify_rows_bitwise_test: unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (!std::filesystem::exists(snap + "/config.json")) {
    std::printf("muse_verify_rows_bitwise_test: SKIP (no %s/config.json)\n", snap.c_str());
    return 77;
  }
  // --time: room for the deepest prompt and the timed lists, a multiple of 256
  const bool timing = !depths.empty();
  const uint32_t kMaxLen =
      timing ? (*std::max_element(depths.begin(), depths.end()) + 2048 + 255) / 256 * 256 : 16640;
  std::printf("muse_verify_rows_bitwise_test (%s, %s, %u request%s):\n", snap.c_str(), tp ? "two cards" : "one card",
              seqs, seqs == 1 ? "" : "s");
  size_t bad = 0;
  l0::Context d0(0);
  if (tp) {
    if (l0::Context::gpu_count() < 2) {
      std::printf("muse_verify_rows_bitwise_test: SKIP (--tp needs two cards)\n");
      return 77;
    }
    l0::Context d1(d0, 1);
    if (!d0.can_access_peer(d1) || !d1.can_access_peer(d0)) {
      std::printf("muse_verify_rows_bitwise_test: SKIP (--tp: the cards cannot reach each other's memory)\n");
      return 77;
    }
    // --time reads its prompts with the faster int8 pass: only the lists are timed
    runtime::muse::MuseTpEngine eng(d0, d1, snap, kMaxLen, /*taps=*/false, /*pf_w4a8=*/timing,
                                    /*deterministic=*/false, seqs);
    if (!draft.empty()) eng.attach_drafter(draft);
    if (timing) {
      const std::vector<uint32_t> ids = read_ids(pdir + "/muse_agentic.ids");
      if (seqs > 1)
        time_rows(eng, ids, depths, seqs);
      else
        time_lists(eng, ids, depths);
      return 0;
    }
    bad = run_all(eng, pdir, seqs);
  } else {
    runtime::muse::MuseEngine eng(d0, snap, kMaxLen, /*taps=*/false, /*pf_w4a8=*/timing, /*deterministic=*/false,
                                  seqs);
    if (!draft.empty()) eng.attach_drafter(draft);
    if (timing) {
      const std::vector<uint32_t> ids = read_ids(pdir + "/muse_agentic.ids");
      if (seqs > 1)
        time_rows(eng, ids, depths, seqs);
      else
        time_lists(eng, ids, depths);
      return 0;
    }
    bad = run_all(eng, pdir, seqs);
  }
  CHECK_EQ(bad, size_t(0));
  std::printf("muse_verify_rows_bitwise_test OK\n");
  return 0;
}
