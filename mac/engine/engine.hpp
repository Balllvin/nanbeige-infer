#pragma once

#include "abi.hpp"
#include "c_api.h"
#include "gguf_loader.hpp"
#include "kv_pool.hpp"
#include "metal_context.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace nb {

class DFlash2Drafter;
class LoraAdapter;

struct LayerWeights {
    QuantMatrix qk;      // fused q + k (N = 7168, Q4_K)
    QuantMatrix qkv;     // fused q + k + v when v is Q4_K (N = 8192, Q4_K)
    QuantMatrix v_only;  // v_proj when v is Q6_K (N = 1024)
    bool fused_qkv = false;

    QuantMatrix o_proj;  // N = 3072, K = 6144
    QuantMatrix gate;    // N = 10752, K = 3072
    QuantMatrix up;      // N = 10752, K = 3072
    QuantMatrix down;    // N = 3072, K = 10752

#ifdef __OBJC__
    id<MTLBuffer> attn_norm = nil; // F32 [3072]
    id<MTLBuffer> ffn_norm = nil;  // F32 [3072]
#else
    void* attn_norm = nullptr;
    void* ffn_norm = nullptr;
#endif
};

struct StepItem {
    uint32_t slot_id = 0;
    const int32_t* tokens = nullptr;
    uint32_t n_tokens = 0;
    uint32_t pos_start = 0;
    const uint32_t* page_table = nullptr;
    uint32_t n_pages = 0;
    uint32_t kv_len = 0; // total visible KV length AFTER appending these tokens
    const uint32_t* dst_slots = nullptr; // packed (page_id << 5) | tok_in_page for each token
};

struct StageProfile {
    double total_gpu_ms = 0.0;
    double total_wall_ms = 0.0;
    double embed_ms = 0.0;
    double qkv_ms = 0.0;
    double rope_kv_ms = 0.0;
    double attn_ms = 0.0;
    double o_proj_ms = 0.0;
    double ffn_ms = 0.0;
    double norm_ms = 0.0;
    double lm_head_ms = 0.0;
    double argmax_ms = 0.0;
};

struct SequenceSlot {
    bool active = false;
    std::vector<int32_t> tokens;
    std::vector<uint32_t> pages;
    uint32_t kv_len = 0;
    uint32_t sealed_pages = 0;
    uint64_t running_hash = 0;
};

class Engine {
public:
    Engine();
    ~Engine();

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    bool init(const NbEngineConfig& cfg, std::string* err = nullptr);

    const GgufModelMeta& meta() const { return meta_; }
    uint32_t n_logical_layers() const { return meta_.n_phys_layers * meta_.n_loops; }
    uint32_t kv_format() const { return kv_fmt_; }
    void set_profile_stages(bool enabled) { profile_stages_ = enabled; }
    bool set_lora(const std::string& lora_dir, std::string* err = nullptr);
    bool use_dflash2() const { return use_dflash2_; }
    uint32_t dflash2_max_batch() const { return dflash2_max_batch_; }
    NbEngineStats get_stats() const;

    // Sequence slot lifecycle (uses PagedKvPool + PrefixCache)
    int alloc_slot();
    void free_slot(int slot_id);
    bool ensure_kv_capacity(int slot_id, uint32_t target_kv_len);
    uint32_t prepare_prompt(int slot_id, const int32_t* prompt_tokens, uint32_t n_prompt);
    void seal_completed_pages(int slot_id);
    const SequenceSlot& slot(int slot_id) const { return slots_[slot_id]; }

    // High-level slot helpers for continuous batching & benchmarking
    bool prefill_slot_chunk(int slot_id, uint32_t max_chunk, bool is_final, int32_t* out_next_tok,
                            std::string* err = nullptr, float* out_logits_f32 = nullptr,
                            bool capture_dflash = true);
    bool decode_slots_step(const std::vector<int>& slot_ids, const std::vector<int32_t>& next_tokens,
                           std::vector<int32_t>& out_tokens, StageProfile* prof = nullptr,
                           std::string* err = nullptr, float* out_logits_f32 = nullptr,
                           bool capture_dflash = true);
    bool decode_slots_dflash2_step(const std::vector<int>& slot_ids,
                                   const std::vector<int32_t>& anchor_tokens,
                                   std::vector<std::vector<int32_t>>& out_emitted_per_slot,
                                   StageProfile* prof = nullptr,
                                   std::string* err = nullptr);
    bool bench_batched(int concurrency, uint32_t prompt_len, uint32_t gen_len,
                       double& out_pp_tok_s, double& out_agg_dec_tok_s, double& out_per_stream_tok_s,
                       double& out_gpu_ms, double& out_phys_gb, std::string* err = nullptr,
                       double* out_mean_accept = nullptr);

    // Core forward pass: runs all 44 logical layers in 1 Metal command buffer.
    // - If all_logits_out != nullptr, computes lm_head for ALL M tokens and writes BF16->F32 logits.
    // - Else computes lm_head only for the last token of each item in `items`.
    // - If out_argmax != nullptr, runs GPU 2-stage argmax and writes 1 token per item.
    bool forward_batch(
        const std::vector<StepItem>& items,
        bool compute_all_logits,
        int32_t* out_argmax,
        float* out_logits_f32,
        StageProfile* prof = nullptr,
        std::string* err = nullptr,
        bool capture_hidden = false,
        uint32_t* out_capture_stride = nullptr);

    bool generate_greedy(
        const int32_t* prompt_tokens,
        uint32_t n_prompt,
        uint32_t max_tokens,
        std::vector<int32_t>& out_tokens,
        double* out_prefill_s = nullptr,
        double* out_decode_s = nullptr,
        StageProfile* last_decode_prof = nullptr,
        std::string* err = nullptr,
        double* out_mean_accept = nullptr);

    // Compute exact cross-entropy loss over token chunks (for WikiText-2 PPL verification)
    bool eval_ppl(
        const int32_t* tokens,
        size_t n_tokens,
        uint32_t ctx_len,
        double& out_ppl,
        double& out_tok_s,
        std::string* err = nullptr);

private:
    bool load_weights(const GgufFile& gf, std::string* err);
    bool alloc_scratch(uint32_t max_m, uint32_t max_splits);
    void ensure_scratch(uint32_t m_rows, uint32_t total_attn_splits, uint32_t total_pt_entries);

    NbEngineConfig cfg_{};
    GgufModelMeta meta_{};
    MetalContext ctx_;
    PagedKvPool kv_pool_;
    std::vector<SequenceSlot> slots_;

    uint32_t kv_fmt_ = NB_KV_FMT_Q4_0;
    bool profile_stages_ = false;
    bool use_dflash2_ = false;
    uint32_t dflash2_max_batch_ = 4;
    std::unique_ptr<DFlash2Drafter> dflash2_;
    std::unique_ptr<LoraAdapter> lora_;
    size_t weights_bytes_ = 0;
    size_t kv_bytes_cap_ = 0;

    std::vector<LayerWeights> layers_;
    QuantMatrix lm_head_;
#ifdef __OBJC__
    id<MTLBuffer> tok_embd_raw_ = nil;
    uint32_t tok_embd_row_bytes_ = 0;
    id<MTLBuffer> output_norm_ = nil;

    id<MTLBuffer> kv_k_pool_ = nil;
    id<MTLBuffer> kv_v_pool_ = nil;

    // Reusable scratch buffers (sized for max_m_ rows)
    uint32_t scratch_max_m_ = 0;
    uint32_t scratch_max_splits_ = 0;
    uint32_t scratch_max_pt_ = 0;

    id<MTLBuffer> buf_tok_ids_ = nil;
    id<MTLBuffer> buf_positions_ = nil;
    id<MTLBuffer> buf_dst_slots_ = nil;
    id<MTLBuffer> buf_page_tables_ = nil;
    id<MTLBuffer> buf_seq_descs_ = nil;

    id<MTLBuffer> buf_x_ = nil;
    id<MTLBuffer> buf_norm_ = nil;
    id<MTLBuffer> buf_qkv_ = nil;
    id<MTLBuffer> buf_q_packed_ = nil;
    id<MTLBuffer> buf_attn_out_ = nil;
    id<MTLBuffer> buf_ffn_gate_ = nil;
    id<MTLBuffer> buf_ffn_act_ = nil;
    id<MTLBuffer> buf_logits_ = nil;

    id<MTLBuffer> buf_gemm_part_ = nil;
    id<MTLBuffer> buf_gemm_cnt_ = nil;
    id<MTLBuffer> buf_attn_part_ = nil;
    id<MTLBuffer> buf_attn_stat_ = nil;
    id<MTLBuffer> buf_argmax_vals_ = nil;
    id<MTLBuffer> buf_argmax_idxs_ = nil;
    id<MTLBuffer> buf_argmax_out_ = nil;
    id<MTLBuffer> buf_dflash_cap_ = nil;
    uint32_t dflash_cap_max_m_ = 0;
    id<MTLBuffer> buf_lora_tmp_ = nil;
    uint32_t lora_tmp_elems_ = 0;
    id<MTLBuffer> buf_dummy_ = nil;
#endif
};

} // namespace nb
