#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "model/dflash.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/muse/muse_sizes.h"

// Muse Glimmer 1.5's DFlash 2 drafter on one card (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant):
//   - 5 sliding-window (2,048) non-causal layers, hidden 6656, 32 q / 8 kv heads x 128, inter 19968, eps 1e-5,
//     RoPE theta 500000 (inv_freq), grouped 2-tap convolutions (group 16), selector rank 256 / top-16, block 16
//     (anchor + up to 15 drafts, mask_token_id 201818), 5 target residual taps [1, 13, 25, 37, 49].
//   - 36 fractional_q4 g256 linears (W4A16, XMX DPAS via muse_sm_fq4) + 11 bf16 conv/selector projections (XMX DPAS
//     via muse_sm_bf16). Shares MuseEngine's fractional_q4 embed_tokens (raw, no embed_norm) and lm_head (raw dots,
//     output_multiplier 1.0, no softcapping).
namespace runtime::muse {

class MuseDFlash {
 public:
  struct TargetView {
    void* ctrl = nullptr;
    const void* emb_codes = nullptr;
    const void* emb_scale = nullptr;
    const void* emb_offset = nullptr;
    const void* head_codes = nullptr;
    const void* head_scale = nullptr;
    const void* head_offset = nullptr;
    uint32_t head_K = 0;
    uint32_t head_N = 0;
    uint32_t tp_rank = 0;
    uint32_t tp_world = 1;
    // Host-side copy of the mask token's dequantized raw embedding row (fp32 [hidden]).
    std::vector<float> mask_row;
  };

  MuseDFlash(l0::Context& ctx, l0::Queue& q, l0::CmdList& imm, const std::string& draft_snapshot,
             const TargetView& target, uint32_t seqs = 1);

  void select_slot(uint32_t slot);
  uint32_t slots() const { return seqs_; }

  // Runs one captured M=16 draft pass at position `pos` with anchor token `anchor`, proposing `k` (1..15) drafts.
  // Writes drafts into ctrl->wide_cur[1..k] (and ctrl->cur_token[1..min(k, 7)]) and returns the host-visible readback.
  const dflash::DFlashDraftOut& draft(uint32_t anchor, uint32_t pos, uint32_t k, float temperature = 0.0f,
                                      uint64_t seed = 0);

  // Projects `n` (1..16) committed tap rows starting at `row_off` in step_taps_ into the active slot's 5 sliding KV
  // rings at positions [pos, pos + n).
  void project_commit(uint32_t pos, uint32_t n, uint32_t row_off = 0);

  // Projects `n` (1..2048) prefill tap rows from pf_taps_ lane `lane` into the active slot's 5 sliding KV rings at
  // [pos0, pos0 + n).
  void project_prefill(uint32_t pos0, uint32_t n, uint32_t lane = 0);

  // Two-card TP split-draft hooks: prepare_draft writes Control/DFlashCtl and returns the list ending after
  // df_topk + sel_proj + host copy of (cand, unary); after merging top-16 across cards into cand_host()/unary_host(),
  // run_select() executes df_select on card 0 and returns DFlashDraftOut.
  l0::CmdList& prepare_draft(uint32_t anchor, uint32_t pos, uint32_t k, float temperature = 0.0f, uint64_t seed = 0);
  uint32_t* cand_host() const { return cand_host_ ? cand_host_->as<uint32_t>() : nullptr; }
  float* unary_host() const { return unary_host_ ? unary_host_->as<float>() : nullptr; }
  const dflash::DFlashDraftOut& run_select();
  l0::CmdList& prepare_project_commit(uint32_t pos, uint32_t n, uint32_t row_off = 0);

  void reset();

  size_t ring_bytes() const { return ring_k_[0]->size() + ring_v_[0]->size(); }
  void save_ring(void* host, l0::CmdList* copy_list = nullptr);
  void load_ring(const void* host, l0::CmdList* copy_list = nullptr);

  void* step_taps_ptr() const { return step_taps_->ptr(); }
  void* pf_taps_ptr(uint32_t lane = 0) const;

  const model::DFlashDesc& desc() const { return d_; }
  uint64_t key() const { return key_; }
  size_t device_bytes() const { return device_bytes_; }
  double load_seconds() const { return load_seconds_; }

 private:
  struct Fq4Linear {
    std::unique_ptr<l0::Mem> codes, scale, offset;
    uint32_t K = 0, N = 0;
  };
  struct Layer {
    Fq4Linear qkv, o, gate_up, down;
    std::unique_ptr<l0::Mem> attn_kproj, mlp_kproj;  // transposed bf16 [K][N]
    std::unique_ptr<l0::Mem> attn_base, mlp_base;    // fp32 [2][2][H]
    std::unique_ptr<l0::Mem> in_norm, post_norm;     // fp32 [H]
  };

  l0::Kernel& kernel(const std::string& bin, const std::string& entry);
  std::unique_ptr<l0::Mem> alloc_dev(const void* src, size_t bytes);
  void upload_fq4(const std::string& bin_name, const std::vector<uint32_t>& codes, const std::vector<uint16_t>& scale,
                  const std::vector<uint16_t>& offset, uint32_t K, uint32_t N, Fq4Linear& dst);
  void record_draft_list(uint32_t slot);
  void record_select_list();
  void record_project_list(uint32_t slot);
  void launch_sm_fq4(l0::CmdList& L, const Fq4Linear& w, const void* A, void* C, uint32_t M, uint32_t N,
                     uint32_t n_off = 0);
  void launch_sm_fq4_raw(l0::CmdList& L, const void* codes, const void* scale, const void* offset, uint32_t K,
                         uint32_t ld_n, const void* A, void* C, uint32_t M, uint32_t N, uint32_t n_off = 0);
  void launch_sm_bf16(l0::CmdList& L, const void* B, const void* A, void* C, uint32_t M, uint32_t K, uint32_t N);

  l0::Context& ctx_;
  l0::Queue& q_;
  l0::CmdList& imm_;
  TargetView target_;
  model::DFlashDesc d_;

  std::map<std::string, std::unique_ptr<l0::Module>> mods_;
  std::map<std::pair<std::string, std::string>, std::unique_ptr<l0::Kernel>> kerns_;

  // Weights
  Fq4Linear fc_;
  std::unique_ptr<l0::Mem> hidden_norm_, final_norm_, qk_norm_;
  std::vector<Layer> layers_;
  std::unique_ptr<l0::Mem> sel_proj_, pred_, succ_, mask_row_, inv_freq_;

  // Persistent state & shared control/readback (one KV ring pair per slot)
  uint32_t seqs_ = 1;
  uint32_t slot_ = 0;
  std::unique_ptr<l0::Mem> dctl_, out_;
  std::vector<std::unique_ptr<l0::Mem>> ring_k_, ring_v_;
  std::unique_ptr<l0::Mem> step_taps_, commit_taps_, pf_taps_;

  // Scratch (M = 16)
  std::unique_ptr<l0::Mem> resid_, h_, x_, xa_, gout_, co_, qbuf_, kb_, vb_, part_, kv_;
  std::unique_ptr<l0::Mem> logits_, tpart_, cand_, unary_, hid_;
  std::unique_ptr<l0::Mem> cand_host_, unary_host_;  // TP=2 host staging for cross-card top-16 merge
  // Prefill context projection scratch (up to 64 rows per batch)
  std::unique_ptr<l0::Mem> pf_bf16_, pf_f32_, pf_x_;

  std::vector<l0::CmdList> draft_lists_, project_lists_;
  std::unique_ptr<l0::CmdList> select_list_;
  l0::Fence fence_;
  uint64_t key_ = 0;
  size_t device_bytes_ = 0;
  double load_seconds_ = 0.0;
};

}  // namespace runtime::muse
