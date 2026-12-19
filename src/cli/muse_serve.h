#pragma once
// Muse Glimmer 1.5 behind b70-serve - runtime::muse::MuseEngine as a server::EngineIface.
// Pure header (no Level Zero types named) so host tests and b70-serve share the same adapter.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cli/round_times.h"
#include "loader/loader.h"
#include "loader/snapshot.h"
#include "model/muse15.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/prefill_chunks.h"
#include "server/adaptive_k.h"
#include "server/deps.h"
#include "server/spec_accept.h"

namespace cli::muse {

inline constexpr uint64_t kMuse15StoreKey = 0x4D555345'31350000ull;
inline constexpr const char* kDflashRepo = "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant";

inline bool is_muse15(const std::string& path) {
  try {
    const auto dir = loader::resolve_snapshot(path);
    return model::is_muse15_model_type(loader::model_type_of(loader::read_json(dir + "config.json")));
  } catch (const std::exception&) {
    return false;
  }
}

template <class Engine>
struct MuseEngineAdapterT : server::EngineIface {
  static constexpr uint32_t kMaxK = 15;   // 16-row DFlash 2 block: 1 anchor + up to 15 drafts

  MuseEngineAdapterT(Engine& engine, uint32_t vocab, uint32_t spec_k = 0)
      : eng(engine), vocab_(vocab), host_logits_(vocab), k_(spec_k) {
    if (k_ > kMaxK)
      throw std::runtime_error("--spec-max " + std::to_string(k_) + ": Muse Glimmer 1.5's DFlash 2 drafter verifies 1..15");
    if (k_ > 0 && !eng.drafter())
      throw std::runtime_error("Muse Glimmer 1.5 DFlash 2 drafter is not loaded");
    if (k_ > 0) spec_logits_.reserve(size_t(kMaxK + 1) * vocab_);
  }

  void set_live_costs(server::LiveCost* live) { live_ = live; }

  void reset() override {
    pending_ = false;
    eng.reset();
    fresh_ = false;
    head_host_ = false;
    key_set_ = false;
  }

  void set_media(std::shared_ptr<const runtime::PromptMedia> m) override { eng.set_media(std::move(m)); }

  void prefill(const std::vector<uint32_t>& ids) override {
    report();
    flush_commit();
    key_set_ = false;
    next_ = eng.prefill(ids);
    fresh_ = true;
    head_host_ = false;
    gen_start_ = std::chrono::steady_clock::now();
  }

  std::optional<uint32_t> pending_id(const server::Sampling& sampling) override {
    if (pending_) return std::nullopt;
    settle_first(sampling);
    return next_;
  }

  uint32_t step(const server::Sampling& sampling) override {
    flush_commit();
    settle_first(sampling);
    const uint32_t id = next_;
    const uint32_t at = eng.position();
    if (at < eng.max_len()) {
      next_ = eng.step(id, at);
      if (!sampling.greedy) {
        eng.read_logits(host_logits_);
        next_ = draw(sampling, host_logits_.data(), at, {&id, 1});
      }
    }
    ++gen_tokens_;
    return id;
  }

  void ingest(const std::vector<uint32_t>& ids) override {
    flush_commit();
    key_set_ = false;
    for (size_t i = 0; i < ids.size(); ++i) {
      next_ = eng.step(ids[i], eng.position());
      if (i + 1 == ids.size()) eng.read_logits(host_logits_);
    }
    fresh_ = true;
    head_host_ = true;
  }

  uint32_t max_len() override { return eng.max_len(); }
  uint32_t pos() override { return pending_ ? pending_pos_ + pending_j_ + 1 : eng.position(); }

  // --- DFlash 2 speculative decoding ---
  uint32_t mtp_k() override { return k_; }
  uint32_t drafted(uint32_t k) override { return std::min(k, verified_); }
  uint64_t drafter_key() override { return eng.drafter_key(); }

  std::vector<uint32_t> step_many(const server::Sampling& sampling, uint32_t k_req) override {
    flush_commit();
    settle_first(sampling);
    const uint32_t n = eng.position();
    const uint32_t left = eng.max_len() > n ? eng.max_len() - n : 0;
    const uint32_t room = left > 1 ? std::min(kMaxK, left - 1) : 0;
    const uint32_t k = std::min({k_req, k_, room});
    verified_ = k;
    if (k == 0) {
      ++iters_at_k_[0];
      return {step(sampling)};
    }
    float T = 0.f;
    uint64_t seed = 0;
    if (!sampling.greedy) {
      seed_key(sampling);
      T = server::dflash_temperature(sampling);
      seed = key_;
    }
    rt_.begin();
    const runtime::dflash::DFlashDraftOut& o = eng.propose(next_, k, T, seed);
    rt_.drafted();
    const uint32_t x = next_;
    std::vector<uint32_t> drafts(k);
    for (uint32_t j = 0; j < k; ++j) drafts[j] = o.id(j);
    std::vector<uint32_t> rows;
    rows.reserve(size_t(k) + 1);
    rows.push_back(x);
    rows.insert(rows.end(), drafts.begin(), drafts.end());
    eng.verify_spec(rows, spec_logits_);
    rt_.verified(k + 1);
    server::AcceptResult a{};
    if (sampling.greedy) {
      uint32_t pred[kMaxK + 1];
      for (uint32_t r = 0; r <= k; ++r) pred[r] = argmax_row(spec_logits_.data() + size_t(r) * vocab_, vocab_);
      a = server::accept_greedy(pred, drafts.data(), k);
    } else {
      seed_key(sampling);
      const auto history = sampling.seen ? std::span<const uint32_t>(rows) : std::span<const uint32_t>{};
      a = server::accept_sampled(spec_logits_.data(), drafts.data(), k, vocab_, vocab_, sampling, noise(n), history);
    }
    rt_.checked();
    pending_ = true;
    pending_pos_ = n;
    pending_j_ = a.accepted;
    pending_next_ = a.next_token;
    pending_drafts_ = std::move(drafts);
    ++iters_;
    ++iters_at_k_[k];
    drafted_ += k;
    accepted_ += a.accepted;
    std::vector<uint32_t> out;
    out.reserve(size_t(a.accepted) + 1);
    out.push_back(x);
    out.insert(out.end(), pending_drafts_.begin(), pending_drafts_.begin() + a.accepted);
    gen_tokens_ += uint32_t(out.size());
    return out;
  }

  void truncate_to(uint32_t p) override {
    if (!pending_) {
      if (p == eng.position()) return;
      throw std::logic_error("MuseEngineAdapter::truncate_to: no speculative run to shorten");
    }
    if (p < pending_pos_ + 1 || p > pending_pos_ + pending_j_ + 1)
      throw std::logic_error("MuseEngineAdapter::truncate_to: pos " + std::to_string(p) + " is outside the last run");
    const uint32_t m = p - pending_pos_ - 1;
    gen_tokens_ -= pending_j_ - m;
    pending_ = false;
    eng.commit_spec(m + 1);
    next_ = m < pending_j_ ? pending_drafts_[m] : pending_next_;
  }

  void flush_commit() {
    if (!pending_) return;
    pending_ = false;
    eng.commit_spec(pending_j_ + 1);
    next_ = pending_next_;
  }

  // --- prefix cache snapshots ---
  uint32_t block() override { return Engine::kBlock; }
  uint32_t restore_grid() override { return eng.restore_grid_on() ? runtime::kRestoreGrid : 1; }
  size_t state_bytes() override { return eng.state_bytes(); }
  size_t kv_bytes(uint32_t n) override { return eng.kv_bytes(n); }
  uint64_t kv_form() override { return kMuse15StoreKey | (eng.pf_w4a8() ? 1ull : 0ull); }
  void save_state(void* host) override {
    flush_commit();
    eng.save_state(host);
  }
  void load_state(const void* host, uint32_t p) override {
    pending_ = false;
    eng.load_state(host, p);
    fresh_ = false;
    head_host_ = false;
  }
  void save_kv(uint32_t b, uint32_t e, void* host) override {
    flush_commit();
    eng.save_kv(b, e, host);
  }
  void load_kv(uint32_t b, uint32_t e, const void* host) override { eng.load_kv(b, e, host); }
  void set_block_hook(BlockHook hook) override { eng.set_block_hook(std::move(hook)); }
  size_t head_bytes() override { return size_t(vocab_) * sizeof(float) + sizeof(uint32_t); }
  void save_head(void* host) override {
    auto* h = static_cast<std::byte*>(host);
    eng.read_logits({reinterpret_cast<float*>(h), vocab_});
    const uint32_t id = eng.head_id();
    std::memcpy(h + size_t(vocab_) * sizeof(float), &id, sizeof(id));
  }
  void load_head(const void* host) override {
    report();
    key_set_ = false;
    const auto* h = static_cast<const std::byte*>(host);
    std::memcpy(host_logits_.data(), h, size_t(vocab_) * sizeof(float));
    std::memcpy(&next_, h + size_t(vocab_) * sizeof(float), sizeof(next_));
    fresh_ = true;
    head_host_ = true;
    gen_start_ = std::chrono::steady_clock::now();
  }

  void report() {
    if (iters_ > 0) {
      std::print(stderr, "dflash: K <= {:d}, {:d} iterations, {:d}/{:d} drafts accepted ({:.3f}), {:.3f} ids/verify",
                 k_, (unsigned long long)iters_, (unsigned long long)accepted_, (unsigned long long)drafted_,
                 drafted_ ? double(accepted_) / double(drafted_) : 0.0,
                 iters_ ? 1.0 + double(accepted_) / double(iters_) : 0.0);
      rt_.print();
      std::print(stderr, "\n");
    }
    rt_ = {};
    iters_ = accepted_ = drafted_ = 0;
    for (auto& c : iters_at_k_) c = 0;
    if (gen_tokens_ == 0) return;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gen_start_).count();
    std::print(stderr, "gen: {:d} tokens, {:.3f} ms, {:.4f} ms/token ({:.2f} t/s)\n", gen_tokens_, ms,
               ms / gen_tokens_, ms > 0.0 ? double(gen_tokens_) * 1000.0 / ms : 0.0);
    std::fflush(stderr);
    gen_tokens_ = 0;
  }

  Engine& eng;

 private:
  static uint32_t argmax_row(const float* row, uint32_t n) {
    uint32_t best = 0;
    float best_v = row[0];
    for (uint32_t i = 1; i < n; ++i) {
      if (row[i] > best_v) {
        best_v = row[i];
        best = i;
      }
    }
    return best;
  }

  void seed_key(const server::Sampling& sampling) {
    if (!key_set_) {
      key_ = server::noise_key(sampling);
      key_set_ = true;
    }
  }

  server::Noise noise(uint32_t pos) const { return {key_, pos}; }

  uint32_t draw(const server::Sampling& sampling, const float* row, uint32_t at,
                std::span<const uint32_t> tail = {}) {
    seed_key(sampling);
    return server::draw(server::filter_probs(row, vocab_, sampling, tail), noise(at));
  }

  void settle_first(const server::Sampling& sampling) {
    if (!fresh_) return;
    fresh_ = false;
    if (sampling.greedy) return;
    if (!head_host_) eng.read_logits(host_logits_);
    head_host_ = false;
    const uint32_t at = eng.position() ? eng.position() - 1 : 0;
    next_ = draw(sampling, host_logits_.data(), at);
  }

  uint32_t vocab_;
  std::vector<float> host_logits_, spec_logits_;
  uint64_t key_ = 0;
  bool key_set_ = false;
  uint32_t next_ = 0;
  bool fresh_ = false;
  bool head_host_ = false;
  uint32_t k_ = 0;
  uint32_t verified_ = 0;
  server::LiveCost* live_ = nullptr;
  bool pending_ = false;
  uint32_t pending_pos_ = 0, pending_j_ = 0, pending_next_ = 0;
  std::vector<uint32_t> pending_drafts_;
  uint32_t gen_tokens_ = 0;
  std::chrono::steady_clock::time_point gen_start_{};
  uint64_t iters_ = 0, drafted_ = 0, accepted_ = 0;
  uint64_t iters_at_k_[kMaxK + 1] = {};
  RoundTimes rt_;
};

}  // namespace cli::muse
