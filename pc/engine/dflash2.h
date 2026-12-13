#pragma once
#include "model.h"

#include <cstdint>
#include <string>
#include <vector>

namespace nbvk {

struct DFlash2Layer {
    GpuBuffer attn_norm{};
    GpuBuffer ffn_norm{};
    GpuBuffer attn_q_norm{};
    GpuBuffer attn_k_norm{};
    GpuBuffer attn_conv_base{};
    GpuBuffer ffn_conv_base{};

    GpuMatrix attn_conv_proj{};
    GpuMatrix wq{};
    GpuMatrix wk{};
    GpuMatrix wv{};
    GpuMatrix wo{};
    GpuMatrix ffn_conv_proj{};
    GpuMatrix ffn_gate{};
    GpuMatrix ffn_up{};
    GpuMatrix ffn_down{};

    VkDescriptorSet ds_attn_norm = VK_NULL_HANDLE;
    VkDescriptorSet ds_ffn_norm = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_conv_proj = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_conv0 = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_conv1 = VK_NULL_HANDLE;
    VkDescriptorSet ds_wq = VK_NULL_HANDLE;
    VkDescriptorSet ds_wk = VK_NULL_HANDLE;
    VkDescriptorSet ds_wv = VK_NULL_HANDLE;
    VkDescriptorSet ds_enc_wk = VK_NULL_HANDLE;
    VkDescriptorSet ds_enc_wv = VK_NULL_HANDLE;
    VkDescriptorSet ds_wo = VK_NULL_HANDLE;
    VkDescriptorSet ds_ffn_conv_proj = VK_NULL_HANDLE;
    VkDescriptorSet ds_ffn_conv0 = VK_NULL_HANDLE;
    VkDescriptorSet ds_ffn_conv1 = VK_NULL_HANDLE;
    VkDescriptorSet ds_gate = VK_NULL_HANDLE;
    VkDescriptorSet ds_up = VK_NULL_HANDLE;
    VkDescriptorSet ds_swiglu = VK_NULL_HANDLE;
    VkDescriptorSet ds_down = VK_NULL_HANDLE;

    VkDescriptorSet ds_rope_kv_enc = VK_NULL_HANDLE;
    VkDescriptorSet ds_rope_kv_dec = VK_NULL_HANDLE;
    VkDescriptorSet ds_flash_attn = VK_NULL_HANDLE;
};

class DFlash2Drafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    bool load(NanbeigeModel& target, const std::string& gguf_path, uint32_t max_ctx_total, uint32_t max_seqs);
    void unload();
    bool is_loaded() const { return loaded_; }

    uint32_t block_size() const { return block_size_; }
    uint32_t mask_token_id() const { return mask_token_id_; }

    // Run encoder on target's captured target_tap_buf() [offset_tok .. offset_tok + n_tokens - 1]
    // and inject K/V into draft 5-layer KV cache at pos[i], slots[i].
    bool inject_context(uint32_t tap_offset, uint32_t n_tokens, const int32_t* pos_host, const int32_t* slots_host);

    // Propose block_size - 1 (7) draft tokens conditioned on anchor_tok at anchor_pos.
    // draft_slots has size block_size (written temporarily at [anchor_pos .. anchor_pos + block_size - 1]).
    bool draft_block(
        int32_t anchor_tok,
        int32_t anchor_pos,
        int32_t seq_idx,
        const int32_t* page_table_flat,
        uint32_t n_seqs,
        uint32_t max_pages_per_seq,
        const int32_t* draft_slots,
        std::vector<int32_t>& out_draft_tokens,
        float temperature = 0.0f);

private:
    NanbeigeModel* target_ = nullptr;
    VkContext* vk_ = nullptr;
    GgufFile gguf_{}; // Kept open mmaped for zero-VRAM CPU selector_prev / selector_next lookups
    bool loaded_ = false;

    uint32_t n_layer_ = 5;
    uint32_t n_embd_ = 3072;
    uint32_t n_ff_ = 10752;
    uint32_t n_head_ = 48;
    uint32_t n_head_kv_ = 8;
    uint32_t head_dim_ = 128;
    uint32_t n_vocab_ = 166144;
    uint32_t block_size_ = 8;
    uint32_t conv_kernel_ = 2;
    uint32_t conv_group_ = 16;
    uint32_t selector_rank_ = 256;
    uint32_t selector_top_k_ = 16;
    int32_t mask_token_id_ = 166143;
    float rms_eps_ = 1e-5f;
    float rope_theta_ = 120000000.0f;

    // Weights
    GpuMatrix fc_{};
    GpuBuffer enc_output_norm_{};
    GpuBuffer output_norm_{};
    GpuMatrix selector_hidden_{};
    const GgufTensor* t_sel_prev_ = nullptr;
    const GgufTensor* t_sel_next_ = nullptr;
    std::vector<DFlash2Layer> layers_;

    // Draft 5-layer q4_0 paged KV cache
    uint32_t total_pages_ = 0;
    uint32_t layer_stride_qs_ = 0;
    uint32_t layer_stride_d_ = 0;
    GpuBuffer kv_k_qs_{};
    GpuBuffer kv_k_d_{};
    GpuBuffer kv_v_qs_{};
    GpuBuffer kv_v_d_{};

    // Scratch buffers
    GpuBuffer tok_ids_buf_{};
    GpuBuffer pos_buf_{};
    GpuBuffer slot_buf_{};
    GpuBuffer page_table_buf_{};
    GpuBuffer seq_meta_buf_{};
    GpuBuffer x_buf_{};
    GpuBuffer x_norm_buf_{};
    GpuBuffer conv_dyn_buf_{};
    GpuBuffer conv_out_buf_{};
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
    GpuBuffer gate_buf_{};

    // Pipelines
    const ComputePipeline* p_dflash2_conv_ = nullptr;
    const ComputePipeline* p_dflash2_rope_kv_ = nullptr;
    VkDescriptorSet ds_embed_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_fc_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_enc_norm_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_final_norm_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_lm_head_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_sel_hidden_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_fa_reduce_ = VK_NULL_HANDLE;

    void decode_selector_row(const GgufTensor* tensor, int32_t row_id, float* out_rank) const;
};

// Zero-VRAM prompt/history n-gram speculative drafter (used when --draft ngram or on 80K/96K splits)
class NgramDrafter {
public:
    static std::vector<int32_t> propose(const std::vector<int32_t>& history, uint32_t max_draft = 4) {
        std::vector<int32_t> out;
        if (history.size() < 4 || max_draft == 0) return out;
        for (int n = 4; n >= 2; --n) {
            if (history.size() <= static_cast<size_t>(n)) continue;
            size_t tail = history.size() - static_cast<size_t>(n);
            for (size_t i = tail; i-- > 0;) {
                bool match = true;
                for (int j = 0; j < n; ++j) {
                    if (history[i + j] != history[tail + j]) { match = false; break; }
                }
                if (match) {
                    for (uint32_t k = 0; k < max_draft && (i + n + k) < history.size(); ++k) {
                        out.push_back(history[i + n + k]);
                    }
                    return out;
                }
            }
        }
        return out;
    }
};

} // namespace nbvk
