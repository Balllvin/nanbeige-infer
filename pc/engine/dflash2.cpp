#include "dflash2.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>

namespace nbvk {

DFlash2Drafter::~DFlash2Drafter() {
    unload();
}

void DFlash2Drafter::unload() {
    if (!target_ || !vk_) return;
    target_->destroy_matrix(fc_);
    vk_->destroy_buffer(enc_output_norm_);
    vk_->destroy_buffer(output_norm_);
    target_->destroy_matrix(selector_hidden_);
    for (auto& l : layers_) {
        vk_->destroy_buffer(l.attn_norm);
        vk_->destroy_buffer(l.ffn_norm);
        vk_->destroy_buffer(l.attn_q_norm);
        vk_->destroy_buffer(l.attn_k_norm);
        vk_->destroy_buffer(l.attn_conv_base);
        vk_->destroy_buffer(l.ffn_conv_base);
        target_->destroy_matrix(l.attn_conv_proj);
        target_->destroy_matrix(l.wq);
        target_->destroy_matrix(l.wk);
        target_->destroy_matrix(l.wv);
        target_->destroy_matrix(l.wo);
        target_->destroy_matrix(l.ffn_conv_proj);
        target_->destroy_matrix(l.ffn_gate);
        target_->destroy_matrix(l.ffn_up);
        target_->destroy_matrix(l.ffn_down);
    }
    layers_.clear();
    vk_->destroy_buffer(kv_k_qs_);
    vk_->destroy_buffer(kv_k_d_);
    vk_->destroy_buffer(kv_v_qs_);
    vk_->destroy_buffer(kv_v_d_);
    vk_->destroy_buffer(tok_ids_buf_);
    vk_->destroy_buffer(pos_buf_);
    vk_->destroy_buffer(slot_buf_);
    vk_->destroy_buffer(page_table_buf_);
    vk_->destroy_buffer(seq_meta_buf_);
    vk_->destroy_buffer(x_buf_);
    vk_->destroy_buffer(x_norm_buf_);
    vk_->destroy_buffer(conv_dyn_buf_);
    vk_->destroy_buffer(conv_out_buf_);
    vk_->destroy_buffer(sum32_buf_);
    vk_->destroy_buffer(q_buf_);
    vk_->destroy_buffer(q_rot_buf_);
    vk_->destroy_buffer(k_buf_);
    vk_->destroy_buffer(v_buf_);
    vk_->destroy_buffer(attn_out_buf_);
    vk_->destroy_buffer(ffn_gate_buf_);
    vk_->destroy_buffer(ffn_up_buf_);
    vk_->destroy_buffer(ffn_act_buf_);
    vk_->destroy_buffer(fa_partial_buf_);
    vk_->destroy_buffer(logits_buf_);
    vk_->destroy_buffer(gate_buf_);
    gguf_.close();
    loaded_ = false;
    vk_ = nullptr;
    target_ = nullptr;
}

bool DFlash2Drafter::load(NanbeigeModel& target, const std::string& gguf_path, uint32_t max_ctx_total, uint32_t max_seqs) {
    unload();
    target_ = &target;
    vk_ = target.vk_ctx();
    if (!vk_ || !gguf_.open(gguf_path)) return false;

    n_layer_ = gguf_.get_u32("dflash.block_count", 5);
    n_embd_ = gguf_.get_u32("dflash.embedding_length", 3072);
    n_ff_ = gguf_.get_u32("dflash.feed_forward_length", 10752);
    n_head_ = gguf_.get_u32("dflash.attention.head_count", 48);
    n_head_kv_ = gguf_.get_u32("dflash.attention.head_count_kv", 8);
    head_dim_ = gguf_.get_u32("dflash.attention.key_length", 128);
    block_size_ = gguf_.get_u32("dflash.block_size", 8);
    conv_kernel_ = gguf_.get_u32("dflash.conv_kernel_size", 2);
    conv_group_ = gguf_.get_u32("dflash.conv_group_size", 16);
    selector_rank_ = gguf_.get_u32("dflash.selector_rank", 256);
    selector_top_k_ = gguf_.get_u32("dflash.selector_top_k", 16);
    mask_token_id_ = static_cast<int32_t>(gguf_.get_u32("tokenizer.ggml.mask_token_id", 166143));
    rms_eps_ = gguf_.get_f32("dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    rope_theta_ = gguf_.get_f32("dflash.rope.freq_base", 120000000.0f);
    n_vocab_ = target.config().n_vocab;

    auto req = [&](const std::string& name) -> const GgufTensor* {
        const GgufTensor* t = gguf_.find_tensor(name);
        if (!t) std::fprintf(stderr, "DFlash2 missing tensor: %s\n", name.c_str());
        return t;
    };

    const GgufTensor* t_fc = req("fc.weight");
    const GgufTensor* t_enc_norm = req("enc.output_norm.weight");
    const GgufTensor* t_out_norm = req("output_norm.weight");
    const GgufTensor* t_sel_hid = req("selector_hidden.weight");
    t_sel_prev_ = req("selector_predecessor.weight");
    t_sel_next_ = req("selector_successor.weight");
    if (!t_fc || !t_enc_norm || !t_out_norm || !t_sel_hid || !t_sel_prev_ || !t_sel_next_) return false;

    if (!target_->upload_matrix(*t_fc, fc_) ||
        !target_->upload_f32_tensor(*t_enc_norm, enc_output_norm_) ||
        !target_->upload_f32_tensor(*t_out_norm, output_norm_) ||
        !target_->upload_matrix(*t_sel_hid, selector_hidden_)) {
        return false;
    }

    layers_.resize(n_layer_);
    for (uint32_t i = 0; i < n_layer_; ++i) {
        auto& l = layers_[i];
        std::string pfx = "blk." + std::to_string(i) + ".";
        auto* an = req(pfx + "attn_norm.weight");
        auto* fn = req(pfx + "ffn_norm.weight");
        auto* qn = req(pfx + "attn_q_norm.weight");
        auto* kn = req(pfx + "attn_k_norm.weight");
        auto* acb = req(pfx + "attn_conv_base");
        auto* fcb = req(pfx + "ffn_conv_base");
        auto* acp = req(pfx + "attn_conv_proj.weight");
        auto* fcp = req(pfx + "ffn_conv_proj.weight");
        auto* wq = req(pfx + "attn_q.weight");
        auto* wk = req(pfx + "attn_k.weight");
        auto* wv = req(pfx + "attn_v.weight");
        auto* wo = req(pfx + "attn_output.weight");
        auto* fg = req(pfx + "ffn_gate.weight");
        auto* fu = req(pfx + "ffn_up.weight");
        auto* fd = req(pfx + "ffn_down.weight");
        if (!an || !fn || !qn || !kn || !acb || !fcb || !acp || !fcp || !wq || !wk || !wv || !wo || !fg || !fu || !fd) {
            return false;
        }
        if (!target_->upload_f32_tensor(*an, l.attn_norm) ||
            !target_->upload_f32_tensor(*fn, l.ffn_norm) ||
            !target_->upload_f32_tensor(*qn, l.attn_q_norm) ||
            !target_->upload_f32_tensor(*kn, l.attn_k_norm) ||
            !target_->upload_f32_tensor(*acb, l.attn_conv_base) ||
            !target_->upload_f32_tensor(*fcb, l.ffn_conv_base) ||
            !target_->upload_matrix(*acp, l.attn_conv_proj) ||
            !target_->upload_matrix(*fcp, l.ffn_conv_proj) ||
            !target_->upload_matrix(*wq, l.wq) ||
            !target_->upload_matrix(*wk, l.wk) ||
            !target_->upload_matrix(*wv, l.wv) ||
            !target_->upload_matrix(*wo, l.wo) ||
            !target_->upload_matrix(*fg, l.ffn_gate) ||
            !target_->upload_matrix(*fu, l.ffn_up) ||
            !target_->upload_matrix(*fd, l.ffn_down)) {
            return false;
        }
    }

    // Draft 5-layer q4_0 KV cache
    total_pages_ = (max_ctx_total + 32u + NanbeigeModel::PAGE_TOKENS - 1u) / NanbeigeModel::PAGE_TOKENS;
    const uint32_t qs_per_page = n_head_kv_ * NanbeigeModel::PAGE_TOKENS * (head_dim_ / 32u);
    const uint32_t d_per_page = n_head_kv_ * NanbeigeModel::PAGE_TOKENS * (head_dim_ / 64u);
    layer_stride_qs_ = total_pages_ * qs_per_page;
    layer_stride_d_ = total_pages_ * d_per_page;
    const VkDeviceSize slab_qs_bytes = static_cast<VkDeviceSize>(n_layer_) * layer_stride_qs_ * 16ull;
    const VkDeviceSize slab_d_bytes = static_cast<VkDeviceSize>(n_layer_) * layer_stride_d_ * 4ull;
    const VkFlags kv_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    kv_k_qs_ = vk_->create_buffer(slab_qs_bytes, kv_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, MemCategory::KvCache, "df_kv_k_qs");
    kv_k_d_ = vk_->create_buffer(slab_d_bytes, kv_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, MemCategory::KvCache, "df_kv_k_d");
    kv_v_qs_ = vk_->create_buffer(slab_qs_bytes, kv_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, MemCategory::KvCache, "df_kv_v_qs");
    kv_v_d_ = vk_->create_buffer(slab_d_bytes, kv_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, MemCategory::KvCache, "df_kv_v_d");
    if (!kv_k_qs_.buffer || !kv_k_d_.buffer || !kv_v_qs_.buffer || !kv_v_d_.buffer) return false;

    const uint32_t B_enc = target.runtime_config().max_batch;
    const uint32_t B_dec = std::max<uint32_t>(block_size_, 16u);
    const VkFlags sc_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    auto mk_sc = [&](VkDeviceSize bytes, const char* nm) {
        return vk_->create_buffer(bytes, sc_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, MemCategory::Scratch, nm);
    };
    tok_ids_buf_ = mk_sc(B_dec * 4ull, "df_tok_ids");
    pos_buf_ = mk_sc(B_enc * 4ull, "df_pos");
    slot_buf_ = mk_sc(B_enc * 4ull, "df_slot");
    page_table_buf_ = mk_sc(static_cast<VkDeviceSize>(max_seqs) * total_pages_ * 4ull, "df_pt");
    seq_meta_buf_ = mk_sc(B_dec * 16ull, "df_seq_meta");
    x_buf_ = mk_sc(static_cast<VkDeviceSize>(B_dec) * n_embd_ * 4ull, "df_x");
    x_norm_buf_ = mk_sc(static_cast<VkDeviceSize>(B_enc) * n_embd_ * 4ull, "df_x_norm");
    conv_dyn_buf_ = mk_sc(static_cast<VkDeviceSize>(B_dec) * 768ull * 4ull, "df_conv_dyn");
    conv_out_buf_ = mk_sc(static_cast<VkDeviceSize>(B_dec) * n_embd_ * 4ull, "df_conv_out");
    sum32_buf_ = mk_sc(static_cast<VkDeviceSize>(B_enc) * (n_ff_ / 32u) * 4ull, "df_sum32");
    q_buf_ = mk_sc(static_cast<VkDeviceSize>(B_dec) * n_head_ * head_dim_ * 4ull, "df_q");
    q_rot_buf_ = mk_sc(static_cast<VkDeviceSize>(B_dec) * n_head_ * head_dim_ * 4ull, "df_q_rot");
    k_buf_ = mk_sc(static_cast<VkDeviceSize>(B_enc) * n_head_kv_ * head_dim_ * 4ull, "df_k");
    v_buf_ = mk_sc(static_cast<VkDeviceSize>(B_enc) * n_head_kv_ * head_dim_ * 4ull, "df_v");
    attn_out_buf_ = mk_sc(static_cast<VkDeviceSize>(B_dec) * n_head_ * head_dim_ * 4ull, "df_attn_out");
    ffn_gate_buf_ = mk_sc(static_cast<VkDeviceSize>(B_dec) * n_ff_ * 4ull, "df_gate");
    ffn_up_buf_ = mk_sc(static_cast<VkDeviceSize>(B_dec) * n_ff_ * 4ull, "df_up");
    ffn_act_buf_ = mk_sc(static_cast<VkDeviceSize>(B_dec) * n_ff_ * 4ull, "df_act");
    fa_partial_buf_ = mk_sc(static_cast<VkDeviceSize>(B_dec) * n_head_ * 32ull * 130ull * 4ull, "df_fa_partial");
    logits_buf_ = mk_sc(static_cast<VkDeviceSize>(B_dec) * n_vocab_ * 4ull, "df_logits");
    gate_buf_ = mk_sc(static_cast<VkDeviceSize>(B_dec) * selector_rank_ * 4ull, "df_gate_sel");

    p_dflash2_conv_ = vk_->get_or_create_pipeline("dflash2_conv", 5, 16);
    p_dflash2_rope_kv_ = vk_->get_or_create_pipeline("dflash2_rope_kv", 12, 44);
    if (!p_dflash2_conv_ || !p_dflash2_rope_kv_) return false;
    if (!target_->enable_dflash_taps(true)) return false;

    auto bind_mm = [&](const GpuMatrix& m, const GpuBuffer& x, const GpuBuffer& dst) -> VkDescriptorSet {
        if (m.type == GgmlType::Q4_K) {
            VkDescriptorSet ds = vk_->alloc_descriptor_set(*target_->p_q4k_mv_2_);
            vk_->update_descriptor_set(ds, 0, m.q4k_meta);
            vk_->update_descriptor_set(ds, 1, m.q4k_qs);
            vk_->update_descriptor_set(ds, 2, x);
            vk_->update_descriptor_set(ds, 3, dst);
            return ds;
        }
        VkDescriptorSet ds = vk_->alloc_descriptor_set(*target_->p_q6k_mv_2_);
        vk_->update_descriptor_set(ds, 0, m.q6k_ql);
        vk_->update_descriptor_set(ds, 1, m.q6k_qh);
        vk_->update_descriptor_set(ds, 2, m.q6k_scales);
        vk_->update_descriptor_set(ds, 3, m.q6k_d);
        vk_->update_descriptor_set(ds, 4, x);
        vk_->update_descriptor_set(ds, 5, dst);
        return ds;
    };

    ds_embed_ = vk_->alloc_descriptor_set(*target_->p_embed_);
    vk_->update_descriptor_set(ds_embed_, 0, target_->tok_embd().q4k_meta);
    vk_->update_descriptor_set(ds_embed_, 1, target_->tok_embd().q4k_qs);
    vk_->update_descriptor_set(ds_embed_, 2, tok_ids_buf_);
    vk_->update_descriptor_set(ds_embed_, 3, x_buf_);

    ds_fc_ = bind_mm(fc_, target_->target_tap_buf(), x_buf_); // encoder temp writes to x_buf or attn_out? Wait: B_enc up to 512, so bind fc to conv_out or allocate x_buf? Let's bind fc_ -> conv_out -> no, B_enc=512 -> bind fc_ to attn_out_buf_? Look: x_norm_buf_ is size B_enc! Wait: x_norm_buf_ is destination of enc_norm too! So allocate B_enc for x_buf_ OR bind fc_->ffn_gate_buf_! Actually x_buf_ of B_enc * 3072 * 4 = only 6 MiB! Let's resize x_buf_ below!

    ds_enc_norm_ = vk_->alloc_descriptor_set(*target_->p_rmsnorm_);
    vk_->update_descriptor_set(ds_enc_norm_, 0, x_buf_);
    vk_->update_descriptor_set(ds_enc_norm_, 1, x_buf_);
    vk_->update_descriptor_set(ds_enc_norm_, 2, enc_output_norm_);
    vk_->update_descriptor_set(ds_enc_norm_, 3, x_norm_buf_);
    vk_->update_descriptor_set(ds_enc_norm_, 4, sum32_buf_);

    ds_final_norm_ = vk_->alloc_descriptor_set(*target_->p_rmsnorm_);
    vk_->update_descriptor_set(ds_final_norm_, 0, x_buf_);
    vk_->update_descriptor_set(ds_final_norm_, 1, x_buf_);
    vk_->update_descriptor_set(ds_final_norm_, 2, output_norm_);
    vk_->update_descriptor_set(ds_final_norm_, 3, x_norm_buf_);
    vk_->update_descriptor_set(ds_final_norm_, 4, sum32_buf_);

    ds_lm_head_ = bind_mm(target_->lm_head(), x_norm_buf_, logits_buf_);
    ds_sel_hidden_ = bind_mm(selector_hidden_, x_norm_buf_, gate_buf_);

    ds_fa_reduce_ = vk_->alloc_descriptor_set(*target_->p_flash_attn_red_);
    vk_->update_descriptor_set(ds_fa_reduce_, 0, fa_partial_buf_);
    vk_->update_descriptor_set(ds_fa_reduce_, 1, attn_out_buf_);

    for (uint32_t i = 0; i < n_layer_; ++i) {
        auto& l = layers_[i];
        l.ds_attn_norm = vk_->alloc_descriptor_set(*target_->p_rmsnorm_);
        vk_->update_descriptor_set(l.ds_attn_norm, 0, x_buf_);
        vk_->update_descriptor_set(l.ds_attn_norm, 1, x_buf_);
        vk_->update_descriptor_set(l.ds_attn_norm, 2, l.attn_norm);
        vk_->update_descriptor_set(l.ds_attn_norm, 3, x_norm_buf_);
        vk_->update_descriptor_set(l.ds_attn_norm, 4, sum32_buf_);

        l.ds_ffn_norm = vk_->alloc_descriptor_set(*target_->p_rmsnorm_);
        vk_->update_descriptor_set(l.ds_ffn_norm, 0, x_buf_);
        vk_->update_descriptor_set(l.ds_ffn_norm, 1, x_buf_);
        vk_->update_descriptor_set(l.ds_ffn_norm, 2, l.ffn_norm);
        vk_->update_descriptor_set(l.ds_ffn_norm, 3, x_norm_buf_);
        vk_->update_descriptor_set(l.ds_ffn_norm, 4, sum32_buf_);

        l.ds_attn_conv_proj = bind_mm(l.attn_conv_proj, x_norm_buf_, conv_dyn_buf_);
        l.ds_attn_conv0 = vk_->alloc_descriptor_set(*p_dflash2_conv_);
        vk_->update_descriptor_set(l.ds_attn_conv0, 0, x_norm_buf_);
        vk_->update_descriptor_set(l.ds_attn_conv0, 1, conv_dyn_buf_);
        vk_->update_descriptor_set(l.ds_attn_conv0, 2, l.attn_conv_base);
        vk_->update_descriptor_set(l.ds_attn_conv0, 3, x_buf_);
        vk_->update_descriptor_set(l.ds_attn_conv0, 4, conv_out_buf_);

        l.ds_wq = bind_mm(l.wq, conv_out_buf_, q_buf_);
        l.ds_wk = bind_mm(l.wk, conv_out_buf_, k_buf_);
        l.ds_wv = bind_mm(l.wv, conv_out_buf_, v_buf_);
        l.ds_wo = bind_mm(l.wo, attn_out_buf_, conv_out_buf_);

        l.ds_attn_conv1 = vk_->alloc_descriptor_set(*p_dflash2_conv_);
        vk_->update_descriptor_set(l.ds_attn_conv1, 0, conv_out_buf_);
        vk_->update_descriptor_set(l.ds_attn_conv1, 1, conv_dyn_buf_);
        vk_->update_descriptor_set(l.ds_attn_conv1, 2, l.attn_conv_base);
        vk_->update_descriptor_set(l.ds_attn_conv1, 3, x_buf_);
        vk_->update_descriptor_set(l.ds_attn_conv1, 4, conv_out_buf_);

        l.ds_ffn_conv_proj = bind_mm(l.ffn_conv_proj, x_norm_buf_, conv_dyn_buf_);
        l.ds_ffn_conv0 = vk_->alloc_descriptor_set(*p_dflash2_conv_);
        vk_->update_descriptor_set(l.ds_ffn_conv0, 0, x_norm_buf_);
        vk_->update_descriptor_set(l.ds_ffn_conv0, 1, conv_dyn_buf_);
        vk_->update_descriptor_set(l.ds_ffn_conv0, 2, l.ffn_conv_base);
        vk_->update_descriptor_set(l.ds_ffn_conv0, 3, x_buf_);
        vk_->update_descriptor_set(l.ds_ffn_conv0, 4, conv_out_buf_);

        l.ds_gate = bind_mm(l.ffn_gate, conv_out_buf_, ffn_gate_buf_);
        l.ds_up = bind_mm(l.ffn_up, conv_out_buf_, ffn_up_buf_);
        l.ds_swiglu = vk_->alloc_descriptor_set(*target_->p_swiglu_);
        vk_->update_descriptor_set(l.ds_swiglu, 0, ffn_gate_buf_);
        vk_->update_descriptor_set(l.ds_swiglu, 1, ffn_up_buf_);
        vk_->update_descriptor_set(l.ds_swiglu, 2, ffn_act_buf_);
        l.ds_down = bind_mm(l.ffn_down, ffn_act_buf_, conv_out_buf_);

        l.ds_ffn_conv1 = vk_->alloc_descriptor_set(*p_dflash2_conv_);
        vk_->update_descriptor_set(l.ds_ffn_conv1, 0, conv_out_buf_);
        vk_->update_descriptor_set(l.ds_ffn_conv1, 1, conv_dyn_buf_);
        vk_->update_descriptor_set(l.ds_ffn_conv1, 2, l.ffn_conv_base);
        vk_->update_descriptor_set(l.ds_ffn_conv1, 3, x_buf_);
        vk_->update_descriptor_set(l.ds_ffn_conv1, 4, conv_out_buf_);

        // Encoder uses wk/wv reading x_norm_buf_ directly
        // Allocate dedicated encoder wk/wv descriptors so Q4_K vs Q6_K bindings never collide
        l.ds_enc_wk = bind_mm(l.wk, x_norm_buf_, k_buf_);
        l.ds_enc_wv = bind_mm(l.wv, x_norm_buf_, v_buf_);
        l.ds_rope_kv_enc = vk_->alloc_descriptor_set(*p_dflash2_rope_kv_);
        vk_->update_descriptor_set(l.ds_rope_kv_enc, 0, q_buf_);
        vk_->update_descriptor_set(l.ds_rope_kv_enc, 1, k_buf_);
        vk_->update_descriptor_set(l.ds_rope_kv_enc, 2, v_buf_);
        vk_->update_descriptor_set(l.ds_rope_kv_enc, 3, q_rot_buf_);
        vk_->update_descriptor_set(l.ds_rope_kv_enc, 4, kv_k_qs_);
        vk_->update_descriptor_set(l.ds_rope_kv_enc, 5, kv_k_d_);
        vk_->update_descriptor_set(l.ds_rope_kv_enc, 6, kv_v_qs_);
        vk_->update_descriptor_set(l.ds_rope_kv_enc, 7, kv_v_d_);
        vk_->update_descriptor_set(l.ds_rope_kv_enc, 8, pos_buf_);
        vk_->update_descriptor_set(l.ds_rope_kv_enc, 9, slot_buf_);
        vk_->update_descriptor_set(l.ds_rope_kv_enc, 10, l.attn_q_norm);
        vk_->update_descriptor_set(l.ds_rope_kv_enc, 11, l.attn_k_norm);
        l.ds_rope_kv_dec = l.ds_rope_kv_enc;

        l.ds_flash_attn = vk_->alloc_descriptor_set(*target_->p_flash_attn_);
        vk_->update_descriptor_set(l.ds_flash_attn, 0, q_rot_buf_);
        vk_->update_descriptor_set(l.ds_flash_attn, 1, kv_k_qs_);
        vk_->update_descriptor_set(l.ds_flash_attn, 2, kv_k_d_);
        vk_->update_descriptor_set(l.ds_flash_attn, 3, kv_v_qs_);
        vk_->update_descriptor_set(l.ds_flash_attn, 4, kv_v_d_);
        vk_->update_descriptor_set(l.ds_flash_attn, 5, page_table_buf_);
        vk_->update_descriptor_set(l.ds_flash_attn, 6, seq_meta_buf_);
        vk_->update_descriptor_set(l.ds_flash_attn, 7, attn_out_buf_);
        vk_->update_descriptor_set(l.ds_flash_attn, 8, fa_partial_buf_);
    }

    // Notice x_buf_ needs size B_enc for encoder fc_ output! Let's reallocate x_buf_ to B_enc:
    vk_->destroy_buffer(x_buf_);
    x_buf_ = mk_sc(static_cast<VkDeviceSize>(B_enc) * n_embd_ * 4ull, "df_x");
    if (!x_buf_.buffer) return false;
    vk_->update_descriptor_set(ds_embed_, 3, x_buf_);
    vk_->update_descriptor_set(ds_fc_, 3, x_buf_);
    vk_->update_descriptor_set(ds_enc_norm_, 0, x_buf_);
    vk_->update_descriptor_set(ds_enc_norm_, 1, x_buf_);
    vk_->update_descriptor_set(ds_final_norm_, 0, x_buf_);
    vk_->update_descriptor_set(ds_final_norm_, 1, x_buf_);
    for (uint32_t i = 0; i < n_layer_; ++i) {
        auto& l = layers_[i];
        vk_->update_descriptor_set(l.ds_attn_norm, 0, x_buf_);
        vk_->update_descriptor_set(l.ds_attn_norm, 1, x_buf_);
        vk_->update_descriptor_set(l.ds_ffn_norm, 0, x_buf_);
        vk_->update_descriptor_set(l.ds_ffn_norm, 1, x_buf_);
        vk_->update_descriptor_set(l.ds_attn_conv0, 3, x_buf_);
        vk_->update_descriptor_set(l.ds_attn_conv1, 3, x_buf_);
        vk_->update_descriptor_set(l.ds_ffn_conv0, 3, x_buf_);
        vk_->update_descriptor_set(l.ds_ffn_conv1, 3, x_buf_);
    }

    loaded_ = true;
    std::printf("Loaded DFlash2 draft model %s | total_vram=%.1f MiB (draft_kv=%.1f MiB)\n",
                gguf_path.c_str(),
                vk_->total_tracked_device_bytes() / (1024.0 * 1024.0),
                (slab_qs_bytes * 2 + slab_d_bytes * 2) / (1024.0 * 1024.0));
    return true;
}

bool DFlash2Drafter::inject_context(uint32_t tap_offset, uint32_t n_tokens, const int32_t* pos_host, const int32_t* slots_host) {
    if (!loaded_ || n_tokens == 0) return true;
    const uint32_t B_enc = target_->runtime_config().max_batch;
    if (tap_offset + n_tokens > B_enc) return false;

    if (!vk_->upload_buffer(pos_buf_, 0, pos_host, n_tokens * sizeof(int32_t)) ||
        !vk_->upload_buffer(slot_buf_, 0, slots_host, n_tokens * sizeof(int32_t))) {
        return false;
    }

    // Bind fc_ at tap_offset if non-zero (typically tap_offset == 0)
    VkDeviceSize tap_byte_off = static_cast<VkDeviceSize>(tap_offset) * 5ull * n_embd_ * 4ull;
    vk_->update_descriptor_set(ds_fc_, 2, target_->target_tap_buf(), tap_byte_off);

    vk_->begin_cmd();
    // 1. fc: [n_tokens, 15360] -> x_buf_ [n_tokens, 3072]
    target_->dispatch_matmul(fc_, ds_fc_, n_tokens, false, "df_fc");
    vk_->cmd_barrier_compute();

    // 2. enc.output_norm -> x_norm_buf_
    {
        struct { uint32_t n_tokens, n_embd, mode, write_sum32; float eps; } pc{n_tokens, n_embd_, 0, 0, rms_eps_};
        vk_->cmd_bind_and_dispatch(*target_->p_rmsnorm_, ds_enc_norm_, &pc, sizeof(pc), n_tokens, 1u, 1u, "df_enc_norm");
        vk_->cmd_barrier_compute();
    }

    for (uint32_t i = 0; i < n_layer_; ++i) {
        const auto& l = layers_[i];
        target_->dispatch_matmul(l.wk, l.ds_enc_wk, n_tokens, false, "df_enc_k");
        target_->dispatch_matmul(l.wv, l.ds_enc_wv, n_tokens, false, "df_enc_v");
        vk_->cmd_barrier_compute();

        struct {
            uint32_t n_tokens, n_head, n_head_kv, layer_kv;
            uint32_t page_stride, layer_stride_qs, layer_stride_d, use_hadamard, skip_q;
            float rope_theta, eps;
        } rpc{n_tokens, n_head_, n_head_kv_, i,
              n_head_kv_ * NanbeigeModel::PAGE_TOKENS * (head_dim_ / 32u),
              layer_stride_qs_, layer_stride_d_,
              target_->runtime_config().use_hadamard ? 1u : 0u, 1u,
              rope_theta_, rms_eps_};
        vk_->cmd_bind_and_dispatch(*p_dflash2_rope_kv_, l.ds_rope_kv_enc, &rpc, sizeof(rpc),
                                   n_head_ + n_head_kv_, n_tokens, 1u, "df_enc_rope_kv");
        vk_->cmd_barrier_compute();
    }
    return vk_->submit_and_wait();
}

void DFlash2Drafter::decode_selector_row(const GgufTensor* tensor, int32_t row_id, float* out_rank) const {
    const uint8_t* row_ptr = tensor->data + static_cast<size_t>(row_id) * sizeof(BlockQ4_K); // rank=256 == 1 Q4_K block
    dequant_row_q4_k(row_ptr, out_rank, selector_rank_);
}

bool DFlash2Drafter::draft_block(
    int32_t anchor_tok,
    int32_t anchor_pos,
    int32_t seq_idx,
    const int32_t* page_table_flat,
    uint32_t n_seqs,
    uint32_t max_pages_per_seq,
    const int32_t* draft_slots,
    std::vector<int32_t>& out_draft_tokens,
    float temperature) {
    out_draft_tokens.clear();
    if (!loaded_) return false;

    const uint32_t B = block_size_; // 8
    std::vector<int32_t> tok_ids(B, mask_token_id_);
    tok_ids[0] = anchor_tok;
    std::vector<int32_t> pos(B), seq_meta(B * 4, 0);
    int32_t kv_visible = anchor_pos + static_cast<int32_t>(B);
    for (uint32_t i = 0; i < B; ++i) {
        pos[i] = anchor_pos + static_cast<int32_t>(i);
        seq_meta[i * 4 + 0] = kv_visible;
        seq_meta[i * 4 + 1] = kv_visible - 1; // Non-causal: attend over all context + all 8 draft tokens
        seq_meta[i * 4 + 2] = seq_idx;
    }

    if (!vk_->upload_buffer(tok_ids_buf_, 0, tok_ids.data(), B * sizeof(int32_t)) ||
        !vk_->upload_buffer(pos_buf_, 0, pos.data(), B * sizeof(int32_t)) ||
        !vk_->upload_buffer(slot_buf_, 0, draft_slots, B * sizeof(int32_t)) ||
        !vk_->upload_buffer(seq_meta_buf_, 0, seq_meta.data(), seq_meta.size() * sizeof(int32_t)) ||
        !vk_->upload_buffer(page_table_buf_, 0, page_table_flat, static_cast<size_t>(n_seqs) * max_pages_per_seq * sizeof(int32_t))) {
        return false;
    }

    uint32_t num_pages = (static_cast<uint32_t>(kv_visible) + NanbeigeModel::PAGE_TOKENS - 1u) / NanbeigeModel::PAGE_TOKENS;
    uint32_t num_splits = 1u;
    if (num_pages >= 8u) {
        num_splits = std::min<uint32_t>({4u, num_pages});
    }

    const bool use_h = target_->runtime_config().use_hadamard;
    vk_->begin_cmd();

    // 1. Embeddings
    {
        struct { uint32_t n_tokens, n_embd, nb_per_row, pad; } pc{B, n_embd_, n_embd_ / 256u, 0};
        vk_->cmd_bind_and_dispatch(*target_->p_embed_, ds_embed_, &pc, sizeof(pc), n_embd_ / 256u, B, 1u, "df_embed");
        vk_->cmd_barrier_compute();
    }

    // 2. 5 draft layers
    for (uint32_t i = 0; i < n_layer_; ++i) {
        const auto& l = layers_[i];
        {
            struct { uint32_t n_tokens, n_embd, mode, write_sum32; float eps; } pc{B, n_embd_, 0, 0, rms_eps_};
            vk_->cmd_bind_and_dispatch(*target_->p_rmsnorm_, l.ds_attn_norm, &pc, sizeof(pc), B, 1u, 1u, "df_anorm");
            vk_->cmd_barrier_compute();
        }
        target_->dispatch_matmul(l.attn_conv_proj, l.ds_attn_conv_proj, B, false, "df_acproj");
        vk_->cmd_barrier_compute();
        {
            struct { uint32_t n_tokens, n_embd, block_size, side; } cpc{B, n_embd_, B, 0u};
            vk_->cmd_bind_and_dispatch(*p_dflash2_conv_, l.ds_attn_conv0, &cpc, sizeof(cpc), n_embd_ / 256u, B, 1u, "df_aconv0");
            vk_->cmd_barrier_compute();
        }

        target_->dispatch_matmul(l.wq, l.ds_wq, B, false, "df_wq");
        target_->dispatch_matmul(l.wk, l.ds_wk, B, false, "df_wk");
        target_->dispatch_matmul(l.wv, l.ds_wv, B, false, "df_wv");
        vk_->cmd_barrier_compute();

        {
            struct {
                uint32_t n_tokens, n_head, n_head_kv, layer_kv;
                uint32_t page_stride, layer_stride_qs, layer_stride_d, use_hadamard, skip_q;
                float rope_theta, eps;
            } rpc{B, n_head_, n_head_kv_, i,
                  n_head_kv_ * NanbeigeModel::PAGE_TOKENS * (head_dim_ / 32u),
                  layer_stride_qs_, layer_stride_d_, use_h ? 1u : 0u, 0u, rope_theta_, rms_eps_};
            vk_->cmd_bind_and_dispatch(*p_dflash2_rope_kv_, l.ds_rope_kv_dec, &rpc, sizeof(rpc),
                                       n_head_ + n_head_kv_, B, 1u, "df_rope_kv");
            vk_->cmd_barrier_compute();
        }

        {
            struct {
                uint32_t n_tokens, n_head, n_head_kv, layer_kv;
                uint32_t layer_stride_qs, layer_stride_d, max_pages_per_seq, num_splits, use_hadamard;
                float scale;
            } fpc{B, n_head_, n_head_kv_, i, layer_stride_qs_, layer_stride_d_, max_pages_per_seq, num_splits,
                  use_h ? 1u : 0u, 1.0f / std::sqrt(static_cast<float>(head_dim_))};
            vk_->cmd_bind_and_dispatch(*target_->p_flash_attn_, l.ds_flash_attn, &fpc, sizeof(fpc),
                                       n_head_kv_, B, num_splits, "df_attn");
            vk_->cmd_barrier_compute();
            if (num_splits > 1u) {
                struct { uint32_t n_tokens, n_head, num_splits, use_hadamard; } rpc{B, n_head_, num_splits, use_h ? 1u : 0u};
                vk_->cmd_bind_and_dispatch(*target_->p_flash_attn_red_, ds_fa_reduce_, &rpc, sizeof(rpc), n_head_, B, 1u, "df_attn_red");
                vk_->cmd_barrier_compute();
            }
        }

        target_->dispatch_matmul(l.wo, l.ds_wo, B, false, "df_wo");
        vk_->cmd_barrier_compute();
        {
            struct { uint32_t n_tokens, n_embd, block_size, side; } cpc{B, n_embd_, B, 1u};
            vk_->cmd_bind_and_dispatch(*p_dflash2_conv_, l.ds_attn_conv1, &cpc, sizeof(cpc), n_embd_ / 256u, B, 1u, "df_aconv1");
            vk_->cmd_barrier_compute();
        }

        {
            struct { uint32_t n_tokens, n_embd, mode, write_sum32; float eps; } pc{B, n_embd_, 0, 0, rms_eps_};
            vk_->cmd_bind_and_dispatch(*target_->p_rmsnorm_, l.ds_ffn_norm, &pc, sizeof(pc), B, 1u, 1u, "df_fnorm");
            vk_->cmd_barrier_compute();
        }
        target_->dispatch_matmul(l.ffn_conv_proj, l.ds_ffn_conv_proj, B, false, "df_fcproj");
        vk_->cmd_barrier_compute();
        {
            struct { uint32_t n_tokens, n_embd, block_size, side; } cpc{B, n_embd_, B, 0u};
            vk_->cmd_bind_and_dispatch(*p_dflash2_conv_, l.ds_ffn_conv0, &cpc, sizeof(cpc), n_embd_ / 256u, B, 1u, "df_fconv0");
            vk_->cmd_barrier_compute();
        }
        target_->dispatch_matmul(l.ffn_gate, l.ds_gate, B, false, "df_gate");
        target_->dispatch_matmul(l.ffn_up, l.ds_up, B, false, "df_up");
        vk_->cmd_barrier_compute();
        {
            struct { uint32_t n_vec4; } spc{B * (n_ff_ >> 2u)};
            vk_->cmd_bind_and_dispatch(*target_->p_swiglu_, l.ds_swiglu, &spc, sizeof(spc), (spc.n_vec4 + 255u) / 256u, 1u, 1u, "df_swiglu");
            vk_->cmd_barrier_compute();
        }
        target_->dispatch_matmul(l.ffn_down, l.ds_down, B, false, "df_down");
        vk_->cmd_barrier_compute();
        {
            struct { uint32_t n_tokens, n_embd, block_size, side; } cpc{B, n_embd_, B, 1u};
            vk_->cmd_bind_and_dispatch(*p_dflash2_conv_, l.ds_ffn_conv1, &cpc, sizeof(cpc), n_embd_ / 256u, B, 1u, "df_fconv1");
            vk_->cmd_barrier_compute();
        }
    }

    // 3. Final output_norm -> x_norm_buf_ -> lm_head_ & selector_hidden_
    {
        struct { uint32_t n_tokens, n_embd, mode, write_sum32; float eps; } pc{B, n_embd_, 0, 0, rms_eps_};
        vk_->cmd_bind_and_dispatch(*target_->p_rmsnorm_, ds_final_norm_, &pc, sizeof(pc), B, 1u, 1u, "df_fnorm_out");
        vk_->cmd_barrier_compute();
    }
    target_->dispatch_matmul(target_->lm_head(), ds_lm_head_, B, false, "df_lm_head");
    target_->dispatch_matmul(selector_hidden_, ds_sel_hidden_, B, false, "df_sel_hid");
    if (!vk_->submit_and_wait()) return false;

    std::vector<float> logits(static_cast<size_t>(B) * n_vocab_);
    std::vector<float> gates(static_cast<size_t>(B) * selector_rank_);
    if (!vk_->download_buffer(logits_buf_, 0, logits.data(), logits.size() * sizeof(float)) ||
        !vk_->download_buffer(gate_buf_, 0, gates.data(), gates.size() * sizeof(float))) {
        return false;
    }

    // 4. DFlash2 selector lattice walk (top_k = 16)
    (void)temperature;
    std::vector<float> prev_vec(selector_rank_), next_vec(selector_rank_);
    std::vector<std::pair<float, int32_t>> cand(n_vocab_);
    int32_t cur_pred_tok = anchor_tok;
    for (uint32_t i = 1; i < B; ++i) {
        const float* row = logits.data() + static_cast<size_t>(i) * n_vocab_;
        for (uint32_t v = 0; v < n_vocab_; ++v) cand[v] = {row[v], static_cast<int32_t>(v)};
        std::partial_sort(cand.begin(), cand.begin() + selector_top_k_, cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });

        decode_selector_row(t_sel_prev_, cur_pred_tok, prev_vec.data());
        const float* g = gates.data() + static_cast<size_t>(i) * selector_rank_;
        std::vector<float> cond(selector_rank_);
        for (uint32_t r = 0; r < selector_rank_; ++r) cond[r] = prev_vec[r] * g[r];

        float best_score = -1e30f;
        int32_t best_tok = cand[0].second;
        for (uint32_t k = 0; k < selector_top_k_; ++k) {
            int32_t ctok = cand[k].second;
            decode_selector_row(t_sel_next_, ctok, next_vec.data());
            float dot_val = 0.0f;
            for (uint32_t r = 0; r < selector_rank_; ++r) dot_val += next_vec[r] * cond[r];
            float score = cand[k].first + dot_val;
            if (score > best_score) {
                best_score = score;
                best_tok = ctok;
            }
        }
        out_draft_tokens.push_back(best_tok);
        cur_pred_tok = best_tok;
    }
    return true;
}

} // namespace nbvk
