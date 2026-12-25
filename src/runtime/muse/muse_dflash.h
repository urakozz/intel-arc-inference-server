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
#include "runtime/dflash/dflash_rows.h"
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
    void* ctrl_in_host = nullptr;    // TP=2 pinned host Control mirror (copied into ctrl inside draft list)
    void* tp_state = nullptr;        // TP=2 target crossing status words (device)
    void* tp_state_host = nullptr;   // TP=2 target crossing status mirror (host)
    size_t tp_state_bytes = 0;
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

  // One request's kept rows of a step of several requests: rows [row_off, row_off + n) of step_taps_ into `slot`'s
  // rings at [pos, pos + n).
  struct SlotRows {
    uint32_t slot = 0, pos = 0, n = 0, row_off = 0;
  };
  // The projection of the kept rows of every request of one step, as one submission: the step's rows (at most kM) go
  // through fc, the norm and the layers' k||v once, then each request's rows are stored into its rings. A row's bits are
  // project_commit's.
  void project_rows(const std::vector<SlotRows>& rows);
  // The closed lists of project_rows, in order; valid until the next call.
  std::vector<ze_command_list_handle_t>& prepare_project_rows(const std::vector<SlotRows>& rows);

  // Projects `n` (1..2048) prefill tap rows from pf_taps_ lane `lane` into the active slot's 5 sliding KV rings at
  // [pos0, pos0 + n).
  void project_prefill(uint32_t pos0, uint32_t n, uint32_t lane = 0);

  // Two-card TP hooks: finish_tp_init binds peer mailbox pointers and records draft lists; prepare_draft stages
  // Control/DFlashCtl for single-submit TP execution (parallel P2P mailbox all-reduce + GPU top-16 merge -> df_select).
  void finish_tp_init(void* peer_tp_landing, void* peer_topk_box, uint32_t spin_limit);
  void reset_tp_crossings();
  void* tp_landing_ptr() const { return tp_landing_ ? tp_landing_->ptr() : nullptr; }
  void* topk_box_ptr() const { return topk_box_ ? topk_box_->ptr() : nullptr; }
  l0::CmdList& prepare_draft(uint32_t anchor, uint32_t pos, uint32_t k, float temperature = 0.0f, uint64_t seed = 0);
  const dflash::DFlashDraftOut& draft_out() const { return *static_cast<const dflash::DFlashDraftOut*>(out_->ptr()); }
  l0::CmdList& prepare_project_commit(uint32_t pos, uint32_t n, uint32_t row_off = 0);

  // One request's part of a draft pass over several: k (1..7) drafts after `anchor` at `pos`.
  struct SlotDraft {
    uint32_t slot = 0, anchor = 0, pos = 0, k = 0;
    float temperature = 0.0f;
    uint64_t seed = 0;
  };
  static constexpr uint32_t kRowsDraftMost = kernels::dflash::kR;   // a request's drafts in such a pass
  // The rows of the list one pass over these requests' drafts takes, their blocks packed; 0: no list whose kernels the
  // build holds takes them.
  uint32_t pass_rows(const std::vector<uint32_t>& ks) const;
  // Drafts for every request of `runs` in one pass, each what draft() gives it alone; slot_out reads a request's.
  void draft_rows(const std::vector<SlotDraft>& runs);
  l0::CmdList& prepare_draft_rows(const std::vector<SlotDraft>& runs);
  const dflash::DFlashDraftOut& slot_out(uint32_t slot) const {
    return rows_out_->as<const dflash::DFlashDraftOut>()[rows_block_.at(slot)];
  }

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
  // The pass over several requests: its rows, its blocks (requests), the rings its blocks read.
  struct RowsList {
    uint32_t M = 0, blocks = 0;
    std::vector<uint32_t> slots;   // block z reads slots[z]'s rings
    l0::CmdList list;
  };
  void record_draft_rows(RowsList& r);
  // launch_sm_* over M > 16 rows, 16 at a time
  void launch_rows_fq4(l0::CmdList& L, const Fq4Linear& w, const void* A, void* C, uint32_t M, uint32_t N);
  void launch_rows_bf16(l0::CmdList& L, const void* B, const void* A, void* C, uint32_t M, uint32_t K, uint32_t N);
  void record_project_list(uint32_t slot);
  void record_project_kv(l0::CmdList& L, const void* taps, uint32_t M, void* kv);
  void record_ctx_store(l0::CmdList& L, const void* ctl, uint32_t slot, uint32_t row_off);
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
  // TP=2 mailbox buffers (allocated only when target_.tp_world > 1).
  std::unique_ptr<l0::Mem> tp_landing_, tp_ctr_, topk_box_, topk_ctr_;
  void* peer_tp_landing_ = nullptr;
  void* peer_topk_box_ = nullptr;
  uint32_t spin_limit_ = 1u << 22;
  // Prefill context projection scratch (up to 64 rows per batch)
  std::unique_ptr<l0::Mem> pf_bf16_, pf_f32_, pf_x_;

  std::vector<l0::CmdList> draft_lists_, project_lists_;
  // project_rows: the step's rows to kv_ (at most 8 rows, at most 16), and one ring store a (slot, first row), recorded
  // when first used; rows_ctl_: two control blocks a slot, one a half
  std::vector<l0::CmdList> rows_kv_lists_;
  std::map<std::pair<uint32_t, uint32_t>, l0::CmdList> rows_store_lists_;
  std::vector<ze_command_list_handle_t> rows_handles_;
  std::unique_ptr<l0::Mem> rows_ctl_;
  // draft_rows: its lists, the row table and each row's id to embed, and per block a Control and a readback
  std::vector<std::unique_ptr<RowsList>> rows_lists_;
  std::unique_ptr<l0::Mem> rows_table_, rows_ids_, rows_cur_, rows_out_;
  std::vector<uint32_t> rows_block_;   // per slot its block in the last pass
  std::vector<dflash::SeqsList> rows_forms_;   // the lists whose kernels the build holds, ascending
  l0::Fence fence_;
  uint64_t key_ = 0;
  size_t device_bytes_ = 0;
  double load_seconds_ = 0.0;
};

}  // namespace runtime::muse
