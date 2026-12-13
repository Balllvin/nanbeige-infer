#pragma once
#include "gguf.h"
#include "tokenizer.h"
#include "vk_ctx.h"

#include <cstdint>
#include <string>
#include <vector>

namespace nbvk {

struct ModelConfig {
    uint32_t n_vocab = 166144;
    uint32_t n_embd = 3072;
    uint32_t n_ff = 10752;
    uint32_t n_head = 48;
    uint32_t n_head_kv = 8;
    uint32_t head_dim = 128;
    uint32_t n_layer_phys = 22;
    uint32_t n_loops = 2;
    uint32_t n_layer_logical = 44;
    bool skip_loop_final_norm = false;
    float rms_eps = 1e-5f;
    float rope_theta = 120000000.0f;
};

struct GpuMatrix {
    GgmlType type = GgmlType::Q4_K;
    uint32_t rows = 0; // out_features (ne1)
    uint32_t cols = 0; // in_features (ne0)
    // Q4_K repacked SoA
    GpuBuffer q4k_meta{};
    GpuBuffer q4k_qs{};
    // Q6_K repacked SoA
    GpuBuffer q6k_ql{};
    GpuBuffer q6k_qh{};
    GpuBuffer q6k_scales{};
    GpuBuffer q6k_d{};

    // Pre-allocated descriptor sets bound to this matrix + fixed scratch slots
    VkDescriptorSet ds_matvec = VK_NULL_HANDLE;
    VkDescriptorSet ds_gemm = VK_NULL_HANDLE;
};

struct LoraTensorPair {
    GpuBuffer a{}; // [rank, in_features] fp32
    GpuBuffer b{}; // [out_features, rank] fp32
    uint32_t rank = 0;
    float scale = 0.0f;
};

struct LoraLayer {
    LoraTensorPair q, k, v, o, gate, up, down;
};

struct LoraAdapter {
    bool loaded = false;
    std::string path;
    std::vector<LoraLayer> layers; // size n_layer_phys
};

struct PhysicalLayer {
    GpuBuffer attn_norm{}; // [n_embd] F32
    GpuBuffer ffn_norm{};  // [n_embd] F32
    GpuMatrix wq{};
    GpuMatrix wk{};
    GpuMatrix wv{};
    GpuMatrix wo{};
    GpuMatrix ffn_gate{};
    GpuMatrix ffn_up{};
    GpuMatrix ffn_down{};

    // Pre-allocated descriptor sets per physical layer
    VkDescriptorSet ds_attn_norm_init = VK_NULL_HANDLE; // mode=0 (layer 0 or after loop_norm)
    VkDescriptorSet ds_attn_norm_res = VK_NULL_HANDLE;  // mode=1 (add ffn_down residual + norm)
    VkDescriptorSet ds_ffn_norm_res = VK_NULL_HANDLE;   // mode=1 (add attn_out residual + norm)
    VkDescriptorSet ds_wq = VK_NULL_HANDLE;
    VkDescriptorSet ds_wk = VK_NULL_HANDLE;
    VkDescriptorSet ds_wv = VK_NULL_HANDLE;
    VkDescriptorSet ds_wo = VK_NULL_HANDLE;
    VkDescriptorSet ds_gate = VK_NULL_HANDLE;
    VkDescriptorSet ds_up = VK_NULL_HANDLE;
    VkDescriptorSet ds_gateup_swiglu = VK_NULL_HANDLE;
    VkDescriptorSet ds_down = VK_NULL_HANDLE;
    VkDescriptorSet ds_swiglu = VK_NULL_HANDLE;

    // Per loop (0, 1) KV descriptor sets
    VkDescriptorSet ds_rope_kv[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSet ds_flash_attn[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
};

struct BatchToken {
    int32_t token_id = 0;
    int32_t pos = 0;
    int32_t seq_idx = 0;
    int32_t kv_len = 0;       // total visible kv length including this token (usually pos+1)
    int32_t kv_slot = 0;      // physical slot = page_id * 16 + tok_in_page
    bool need_logits = false;
};

struct RuntimeConfig {
    uint32_t max_ctx_total = 65536;
    uint32_t max_seqs = 8;
    uint32_t max_batch = 512;
    bool use_hadamard = true;
    std::string lora_path;
};

class NanbeigeModel {
public:
    static constexpr uint32_t PAGE_TOKENS = 16;

    NanbeigeModel() = default;
    ~NanbeigeModel();

    bool load(VkContext& vk, const std::string& gguf_path, const RuntimeConfig& cfg);
    void unload();

    // Forward pass for a batch of tokens.
    // page_tables_flat: [n_seqs * max_pages_per_seq]
    // If out_logits != nullptr, fills logits for tokens with need_logits=true (or all if single last token).
    // If out_argmax != nullptr, returns argmax token for the last token.
    bool forward_batch(
        const std::vector<BatchToken>& batch,
        const int32_t* page_tables_flat,
        uint32_t n_seqs,
        uint32_t max_pages_per_seq,
        std::vector<float>* out_logits,
        int32_t* out_argmax = nullptr,
        bool all_logits = false);

    // Convenience benchmarks & evals
    bool eval_perplexity(const std::string& text_path, uint32_t ctx_len = 512, uint32_t max_chunks = 0);
    bool run_generate(const std::string& prompt, uint32_t max_tokens, bool chat_mode);
    bool run_microbench(uint32_t pp_tokens, uint32_t tg_tokens, uint32_t batch_size);
    bool run_ctx_bench(uint32_t filled_ctx, uint32_t tg_tokens);

    // DFlash2 integration & buffer sharing
    bool enable_dflash_taps(bool enable);
    bool dflash_taps_enabled() const { return capture_taps_; }
    const GpuBuffer& target_tap_buf() const { return target_tap_buf_; }
    const GpuMatrix& tok_embd() const { return tok_embd_; }
    const GpuMatrix& lm_head() const { return lm_head_; }
    VkContext* vk_ctx() const { return vk_; }

    const ModelConfig& config() const { return cfg_; }
    const RuntimeConfig& runtime_config() const { return rcfg_; }
    const Tokenizer& tokenizer() const { return tok_; }
    uint32_t total_pages() const { return total_pages_; }

private:
    VkContext* vk_ = nullptr;
    ModelConfig cfg_{};
    RuntimeConfig rcfg_{};
    Tokenizer tok_{};
    LoraAdapter lora_{};

    // Weights
    GpuMatrix tok_embd_{};
    GpuMatrix lm_head_{};
    GpuBuffer output_norm_{};
    std::vector<PhysicalLayer> layers_;

    // Paged q4_0 KV cache split across loop 0 and loop 1 slabs
    uint32_t total_pages_ = 0;
    uint32_t layer_stride_qs_ = 0; // uvec4s per layer
    uint32_t layer_stride_d_ = 0;  // uint32s per layer
    GpuBuffer kv_k_qs_[2]{};
    GpuBuffer kv_k_d_[2]{};
    GpuBuffer kv_v_qs_[2]{};
    GpuBuffer kv_v_d_[2]{};

    // Scratch buffers
    GpuBuffer tok_ids_buf_{};
    GpuBuffer pos_buf_{};
    GpuBuffer slot_buf_{};
    GpuBuffer page_table_buf_{};
    GpuBuffer seq_meta_buf_{};
    GpuBuffer x_buf_{};
    GpuBuffer x_norm_buf_{};
    GpuBuffer sum32_buf_{};
    GpuBuffer q_buf_{};
    GpuBuffer q_rot_buf_{};
    GpuBuffer k_buf_{};
    GpuBuffer v_buf_{};
    GpuBuffer attn_out_buf_{};
    GpuBuffer ffn_gate_buf_{};
    GpuBuffer ffn_up_buf_{};
    GpuBuffer ffn_act_buf_{};
    GpuBuffer fa_partial_buf_{};
    GpuBuffer logits_buf_{};
    GpuBuffer argmax_pval_buf_{};
    GpuBuffer argmax_pidx_buf_{};
    GpuBuffer argmax_out_buf_{};
    GpuBuffer target_tap_buf_{};
    bool capture_taps_ = false;
    uint32_t logits_cap_rows_ = 64;

    // Pipelines
    const ComputePipeline* p_embed_ = nullptr;
    const ComputePipeline* p_rmsnorm_ = nullptr;
    const ComputePipeline* p_q4k_mv_1_ = nullptr;
    const ComputePipeline* p_q4k_mv_2_ = nullptr;
    const ComputePipeline* p_q4k_mv_4_ = nullptr;
    const ComputePipeline* p_q4k_mv_8_ = nullptr;
    const ComputePipeline* p_q4k_b2_r1_ = nullptr;
    const ComputePipeline* p_q4k_b2_r2_ = nullptr;
    const ComputePipeline* p_q4k_coop4_r1_ = nullptr;
    const ComputePipeline* p_q4k_coop4_r2_ = nullptr;
    const ComputePipeline* p_q4k_gemm_8_ = nullptr;
    const ComputePipeline* p_q4k_gemm_16_ = nullptr;
    const ComputePipeline* p_q4k_gemm_32_ = nullptr;
    const ComputePipeline* p_q4k_gemm_64_ = nullptr;
    const ComputePipeline* p_q4k_gemm_128_64_ = nullptr;
    const ComputePipeline* p_q4k_gateup_ = nullptr;
    const ComputePipeline* p_q4k_gateup_b2_ = nullptr;
    const ComputePipeline* p_q4k_gateup_coop4_ = nullptr;
    const ComputePipeline* p_q6k_mv_1_ = nullptr;
    const ComputePipeline* p_q6k_mv_2_ = nullptr;
    const ComputePipeline* p_q6k_mv_4_ = nullptr;
    const ComputePipeline* p_q6k_b2_r2_ = nullptr;
    const ComputePipeline* p_q6k_coop2_r1_ = nullptr;
    const ComputePipeline* p_q6k_coop2_r2_ = nullptr;
    const ComputePipeline* p_q6k_gemm_8_ = nullptr;
    const ComputePipeline* p_q6k_gemm_16_ = nullptr;
    const ComputePipeline* p_q6k_gemm_32_ = nullptr;
    const ComputePipeline* p_q6k_gemm_64_ = nullptr;
    const ComputePipeline* p_rope_kv_ = nullptr;
    const ComputePipeline* p_flash_attn_ = nullptr;
    const ComputePipeline* p_flash_attn_red_ = nullptr;
    const ComputePipeline* p_swiglu_ = nullptr;
    const ComputePipeline* p_argmax_ = nullptr;
    const ComputePipeline* p_copy_tap_ = nullptr;

    // Global descriptor sets
    VkDescriptorSet ds_embed_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_loop_norm_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_final_norm_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_fa_reduce_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_lm_head_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_argmax_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_copy_tap_ = VK_NULL_HANDLE;

    bool upload_matrix(const GgufTensor& t, GpuMatrix& out);
    void destroy_matrix(GpuMatrix& m);
    bool upload_f32_tensor(const GgufTensor& t, GpuBuffer& out);
    bool init_pipelines_and_descriptors();
    void dispatch_matmul(const GpuMatrix& mat, VkDescriptorSet ds, uint32_t n_tokens, bool add_to_dst, const char* label);

    friend class DFlash2Drafter;
};

} // namespace nbvk
