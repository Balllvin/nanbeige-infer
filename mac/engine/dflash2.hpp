#pragma once

#include "abi.hpp"
#include "gguf_loader.hpp"
#include "kv_pool.hpp"
#include "metal_context.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace nb {

struct DFlashLayerWeights {
    QuantMatrix attn_conv_proj; // [3072 -> 768] Q8_0
    QuantMatrix ffn_conv_proj;  // [3072 -> 768] Q8_0
    QuantMatrix wq;             // [3072 -> 6144] Q8_0
    QuantMatrix wk;             // [3072 -> 1024] Q8_0
    QuantMatrix wv;             // [3072 -> 1024] Q8_0
    QuantMatrix wo;             // [6144 -> 3072] Q8_0
    QuantMatrix gate;           // [3072 -> 10752] Q8_0
    QuantMatrix up;             // [3072 -> 10752] Q8_0
    QuantMatrix down;           // [10752 -> 3072] Q8_0

#ifdef __OBJC__
    id<MTLBuffer> attn_norm = nil;      // F32 [3072]
    id<MTLBuffer> ffn_norm = nil;       // F32 [3072]
    id<MTLBuffer> q_norm = nil;         // F32 [128]
    id<MTLBuffer> k_norm = nil;         // F32 [128]
    id<MTLBuffer> attn_conv_base = nil; // F32 [3072, 2, 2]
    id<MTLBuffer> ffn_conv_base = nil;  // F32 [3072, 2, 2]
#else
    void* attn_norm = nullptr;
    void* ffn_norm = nullptr;
    void* q_norm = nullptr;
    void* k_norm = nullptr;
    void* attn_conv_base = nullptr;
    void* ffn_conv_base = nullptr;
#endif
};

struct DFlashSlotState {
    std::vector<uint32_t> pages;
    uint32_t kv_len = 0;
    double ema_accept = 2.5;
    uint32_t cooldown = 0;
};

class DFlash2Drafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter() = default;

    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    bool init(MetalContext& ctx,
              const std::string& gguf_path,
              uint32_t kv_fmt,
              double draft_kv_budget_gb,
              int32_t max_slots,
              uint32_t vocab_size,
              std::string* err = nullptr);

    const GgufModelMeta& meta() const { return meta_; }
    size_t weights_bytes() const { return weights_bytes_; }
    size_t kv_bytes_cap() const { return kv_bytes_cap_; }
    uint32_t block_size() const { return meta_.dflash_block_size; }
    const std::vector<uint32_t>& target_layers() const { return meta_.dflash_target_layers; }

    void reset_slot(int slot_id);
    bool ensure_kv_capacity(int slot_id, uint32_t target_kv_len);
    uint32_t kv_len(int slot_id) const { return slots_[slot_id].kv_len; }
    bool should_draft(int slot_id);
    void record_acceptance(int slot_id, uint32_t n_accepted);

#ifdef __OBJC__
    // Project captured [n_tokens, 5*3072] target hidden states and inject K/V at [pos_start .. pos_start + n_tokens - 1]
    bool inject_captured(int slot_id,
                         uint32_t pos_start,
                         uint32_t n_tokens,
                         id<MTLBuffer> captured_buf,
                         uint32_t cap_tok_offset,
                         std::string* err = nullptr);

    // Run 5-layer diffusion draft + shared lm_head + GPU top-16 + Markov selector lattice for 1..4 slots.
    bool draft_blocks(const std::vector<int>& slot_ids,
                      const std::vector<int32_t>& anchor_tokens,
                      const QuantMatrix& lm_head,
                      id<MTLBuffer> tok_embd_raw,
                      uint32_t tok_embd_row_bytes,
                      std::vector<std::vector<int32_t>>& out_drafts,
                      std::string* err = nullptr);
#endif

private:
    bool ensure_scratch(uint32_t m_rows, uint32_t max_attn_splits, uint32_t total_pt_entries);

    MetalContext* ctx_ = nullptr;
    GgufModelMeta meta_{};
    PagedKvPool kv_pool_;
    std::vector<DFlashSlotState> slots_;

    uint32_t kv_fmt_ = NB_KV_FMT_NVFP4;
    uint32_t vocab_size_ = 166144;
    size_t weights_bytes_ = 0;
    size_t kv_bytes_cap_ = 0;

    QuantMatrix fc_;
    QuantMatrix selector_hidden_;
    std::vector<DFlashLayerWeights> layers_;

#ifdef __OBJC__
    id<MTLBuffer> enc_output_norm_ = nil;
    id<MTLBuffer> output_norm_ = nil;
    id<MTLBuffer> sel_prev_raw_ = nil; // raw Q8_0 [vocab, 256]
    id<MTLBuffer> sel_next_raw_ = nil; // raw Q8_0 [vocab, 256]

    id<MTLBuffer> kv_k_pool_ = nil;
    id<MTLBuffer> kv_v_pool_ = nil;

    uint32_t scratch_m_ = 0;
    uint32_t scratch_splits_ = 0;
    uint32_t scratch_pt_ = 0;

    id<MTLBuffer> buf_tok_ids_ = nil;
    id<MTLBuffer> buf_positions_ = nil;
    id<MTLBuffer> buf_dst_slots_ = nil;
    id<MTLBuffer> buf_page_tables_ = nil;
    id<MTLBuffer> buf_seq_descs_ = nil;
    id<MTLBuffer> buf_all_vis_mask_ = nil;

    id<MTLBuffer> buf_x_ = nil;
    id<MTLBuffer> buf_norm_ = nil;
    id<MTLBuffer> buf_conv_dyn_ = nil;
    id<MTLBuffer> buf_conv_tmp_ = nil;
    id<MTLBuffer> buf_ffn_inp_ = nil;
    id<MTLBuffer> buf_q_ = nil;
    id<MTLBuffer> buf_k_ = nil;
    id<MTLBuffer> buf_v_ = nil;
    id<MTLBuffer> buf_attn_out_ = nil;
    id<MTLBuffer> buf_ffn_gate_ = nil;
    id<MTLBuffer> buf_ffn_act_ = nil;
    id<MTLBuffer> buf_pred_embd_ = nil;
    id<MTLBuffer> buf_logits_ = nil;
    id<MTLBuffer> buf_sel_gate_ = nil;
    id<MTLBuffer> buf_shard_ids_ = nil;
    id<MTLBuffer> buf_shard_vals_ = nil;
    id<MTLBuffer> buf_cand_ids_ = nil;
    id<MTLBuffer> buf_unary_ = nil;
    id<MTLBuffer> buf_anchor_toks_ = nil;
    id<MTLBuffer> buf_lattice_ = nil;

    id<MTLBuffer> buf_gemm_part_ = nil;
    id<MTLBuffer> buf_gemm_cnt_ = nil;
    id<MTLBuffer> buf_attn_part_ = nil;
    id<MTLBuffer> buf_attn_stat_ = nil;
    id<MTLBuffer> buf_dummy_ = nil;
#endif
};

} // namespace nb
