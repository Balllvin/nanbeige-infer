#include "model.h"
#include "chat_template.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <thread>

namespace nbvk {

NanbeigeModel::~NanbeigeModel() {
    unload();
}

void NanbeigeModel::destroy_matrix(GpuMatrix& m) {
    if (!vk_) return;
    vk_->destroy_buffer(m.q4k_meta);
    vk_->destroy_buffer(m.q4k_qs);
    vk_->destroy_buffer(m.q6k_ql);
    vk_->destroy_buffer(m.q6k_qh);
    vk_->destroy_buffer(m.q6k_scales);
    vk_->destroy_buffer(m.q6k_d);
}

bool NanbeigeModel::upload_matrix(const GgufTensor& t, GpuMatrix& out) {
    out.type = t.type;
    out.cols = static_cast<uint32_t>(t.ne0());
    out.rows = static_cast<uint32_t>(t.ne1());
    const size_t n_blocks = static_cast<size_t>(out.rows) * (out.cols / 256);

    const VkFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkFlags mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    if (t.type == GgmlType::Q4_K) {
        RepackedQ4K rep;
        repack_q4_k(t.data, n_blocks, rep);
        out.q4k_meta = vk_->create_buffer(rep.meta.size(), usage, mem, MemCategory::Weights, t.name.c_str());
        out.q4k_qs = vk_->create_buffer(rep.qs.size(), usage, mem, MemCategory::Weights, t.name.c_str());
        if (!out.q4k_meta.buffer || !out.q4k_qs.buffer) return false;
        return vk_->upload_buffer(out.q4k_meta, 0, rep.meta.data(), rep.meta.size()) &&
               vk_->upload_buffer(out.q4k_qs, 0, rep.qs.data(), rep.qs.size());
    }
    if (t.type == GgmlType::Q6_K) {
        RepackedQ6K rep;
        repack_q6_k(t.data, n_blocks, rep);
        // Ensure d buffer is multiple of 4 bytes so uint32 indexing in shader is safe
        size_t d_bytes = ((rep.d.size() * sizeof(uint16_t) + 3) / 4) * 4;
        std::vector<uint16_t> d_padded(d_bytes / 2, 0);
        std::memcpy(d_padded.data(), rep.d.data(), rep.d.size() * sizeof(uint16_t));
        out.q6k_ql = vk_->create_buffer(rep.ql.size(), usage, mem, MemCategory::Weights, t.name.c_str());
        out.q6k_qh = vk_->create_buffer(rep.qh.size(), usage, mem, MemCategory::Weights, t.name.c_str());
        out.q6k_scales = vk_->create_buffer(rep.scales.size(), usage, mem, MemCategory::Weights, t.name.c_str());
        out.q6k_d = vk_->create_buffer(d_bytes, usage, mem, MemCategory::Weights, t.name.c_str());
        if (!out.q6k_ql.buffer || !out.q6k_qh.buffer || !out.q6k_scales.buffer || !out.q6k_d.buffer) return false;
        return vk_->upload_buffer(out.q6k_ql, 0, rep.ql.data(), rep.ql.size()) &&
               vk_->upload_buffer(out.q6k_qh, 0, rep.qh.data(), rep.qh.size()) &&
               vk_->upload_buffer(out.q6k_scales, 0, rep.scales.data(), rep.scales.size()) &&
               vk_->upload_buffer(out.q6k_d, 0, d_padded.data(), d_padded.size() * sizeof(uint16_t));
    }

    std::fprintf(stderr, "Unsupported tensor quant type %u for %s\n", static_cast<uint32_t>(t.type), t.name.c_str());
    return false;
}

bool NanbeigeModel::upload_f32_tensor(const GgufTensor& t, GpuBuffer& out) {
    if (t.type != GgmlType::F32) {
        std::fprintf(stderr, "Expected F32 tensor for %s\n", t.name.c_str());
        return false;
    }
    out = vk_->create_buffer(t.nbytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, MemCategory::Weights, t.name.c_str());
    if (!out.buffer) return false;
    return vk_->upload_buffer(out, 0, t.data, t.nbytes);
}

bool NanbeigeModel::load(VkContext& vk, const std::string& gguf_path, const RuntimeConfig& cfg) {
    unload();
    vk_ = &vk;
    rcfg_ = cfg;

    auto t0 = std::chrono::steady_clock::now();
    GgufFile gguf;
    if (!gguf.open(gguf_path)) return false;

    if (!tok_.load(gguf)) return false;

    cfg_.n_layer_phys = gguf.get_u32("nanbeige.block_count", 22);
    cfg_.n_loops = gguf.get_u32("nanbeige.num_loops", 2);
    cfg_.n_layer_logical = cfg_.n_layer_phys * cfg_.n_loops;
    cfg_.skip_loop_final_norm = gguf.get_bool("nanbeige.skip_loop_final_norm", false);
    cfg_.n_embd = gguf.get_u32("nanbeige.embedding_length", 3072);
    cfg_.n_ff = gguf.get_u32("nanbeige.feed_forward_length", 10752);
    cfg_.n_head = gguf.get_u32("nanbeige.attention.head_count", 48);
    cfg_.n_head_kv = gguf.get_u32("nanbeige.attention.head_count_kv", 8);
    cfg_.head_dim = gguf.get_u32("nanbeige.attention.key_length", 128);
    cfg_.n_vocab = gguf.get_u32("nanbeige.vocab_size", 166144);
    cfg_.rms_eps = gguf.get_f32("nanbeige.attention.layer_norm_rms_epsilon", 1e-5f);
    cfg_.rope_theta = gguf.get_f32("nanbeige.rope.freq_base", 120000000.0f);

    if (!rcfg_.lora_path.empty()) {
        std::fprintf(stderr, "Note: LoRA adapter path %s registered (hook active, loader pending Phase 4 adapter file)\n",
                     rcfg_.lora_path.c_str());
    }

    auto need = [&](const std::string& name) -> const GgufTensor* {
        const auto* t = gguf.find_tensor(name);
        if (!t) std::fprintf(stderr, "Missing required tensor: %s\n", name.c_str());
        return t;
    };

    const auto* t_embd = need("token_embd.weight");
    const auto* t_out = gguf.find_tensor("output.weight");
    if (!t_out) t_out = t_embd;
    const auto* t_out_norm = need("output_norm.weight");
    if (!t_embd || !t_out || !t_out_norm) return false;

    if (!upload_matrix(*t_embd, tok_embd_)) return false;
    if (!upload_matrix(*t_out, lm_head_)) return false;
    if (!upload_f32_tensor(*t_out_norm, output_norm_)) return false;

    layers_.resize(cfg_.n_layer_phys);
    for (uint32_t i = 0; i < cfg_.n_layer_phys; ++i) {
        auto& l = layers_[i];
        std::string p = "blk." + std::to_string(i) + ".";
        const auto* an = need(p + "attn_norm.weight");
        const auto* fn = need(p + "ffn_norm.weight");
        const auto* wq = need(p + "attn_q.weight");
        const auto* wk = need(p + "attn_k.weight");
        const auto* wv = need(p + "attn_v.weight");
        const auto* wo = need(p + "attn_output.weight");
        const auto* fg = need(p + "ffn_gate.weight");
        const auto* fu = need(p + "ffn_up.weight");
        const auto* fd = need(p + "ffn_down.weight");
        if (!an || !fn || !wq || !wk || !wv || !wo || !fg || !fu || !fd) return false;

        if (!upload_f32_tensor(*an, l.attn_norm) || !upload_f32_tensor(*fn, l.ffn_norm) ||
            !upload_matrix(*wq, l.wq) || !upload_matrix(*wk, l.wk) || !upload_matrix(*wv, l.wv) ||
            !upload_matrix(*wo, l.wo) || !upload_matrix(*fg, l.ffn_gate) ||
            !upload_matrix(*fu, l.ffn_up) || !upload_matrix(*fd, l.ffn_down)) {
            return false;
        }
    }

    // Allocate paged q4_0 KV cache (split across Loop 0 & Loop 1 slabs)
    total_pages_ = (rcfg_.max_ctx_total + PAGE_TOKENS - 1) / PAGE_TOKENS;
    // Per page per layer: n_head_kv * 16 tokens * 4 blocks * 1 uvec4 = 512 uvec4s
    const uint32_t qs_per_page = cfg_.n_head_kv * PAGE_TOKENS * (cfg_.head_dim / 32u); // 512 uvec4s
    const uint32_t d_per_page = cfg_.n_head_kv * PAGE_TOKENS * (cfg_.head_dim / 64u);  // 256 uint32s (2 fp16s per uint32)
    layer_stride_qs_ = total_pages_ * qs_per_page;
    layer_stride_d_ = total_pages_ * d_per_page;

    const VkDeviceSize slab_qs_bytes = static_cast<VkDeviceSize>(cfg_.n_layer_phys) * layer_stride_qs_ * 16ull;
    const VkDeviceSize slab_d_bytes = static_cast<VkDeviceSize>(cfg_.n_layer_phys) * layer_stride_d_ * 4ull;
    const VkFlags kv_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    for (int loop = 0; loop < 2; ++loop) {
        kv_k_qs_[loop] = vk_->create_buffer(slab_qs_bytes, kv_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, MemCategory::KvCache, "kv_k_qs");
        kv_k_d_[loop] = vk_->create_buffer(slab_d_bytes, kv_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, MemCategory::KvCache, "kv_k_d");
        kv_v_qs_[loop] = vk_->create_buffer(slab_qs_bytes, kv_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, MemCategory::KvCache, "kv_v_qs");
        kv_v_d_[loop] = vk_->create_buffer(slab_d_bytes, kv_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, MemCategory::KvCache, "kv_v_d");
        if (!kv_k_qs_[loop].buffer || !kv_k_d_[loop].buffer || !kv_v_qs_[loop].buffer || !kv_v_d_[loop].buffer) {
            return false;
        }
    }

    // Allocate scratch buffers
    const uint32_t B = rcfg_.max_batch;
    const VkFlags sc_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    auto mk_sc = [&](VkDeviceSize bytes, const char* nm) {
        return vk_->create_buffer(bytes, sc_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, MemCategory::Scratch, nm);
    };
    tok_ids_buf_ = mk_sc(B * sizeof(int32_t), "tok_ids");
    pos_buf_ = mk_sc(B * sizeof(int32_t), "pos");
    slot_buf_ = mk_sc(B * sizeof(int32_t), "slot");
    page_table_buf_ = mk_sc(static_cast<VkDeviceSize>(rcfg_.max_seqs) * total_pages_ * sizeof(int32_t), "page_table");
    seq_meta_buf_ = mk_sc(B * 4 * sizeof(int32_t), "seq_meta");

    x_buf_ = mk_sc(static_cast<VkDeviceSize>(B) * cfg_.n_embd * 4, "x");
    x_norm_buf_ = mk_sc(static_cast<VkDeviceSize>(B) * cfg_.n_embd * 4, "x_norm");
    sum32_buf_ = mk_sc(static_cast<VkDeviceSize>(B) * (cfg_.n_ff / 32u) * 4, "sum32");
    q_buf_ = mk_sc(static_cast<VkDeviceSize>(B) * cfg_.n_head * cfg_.head_dim * 4, "q");
    q_rot_buf_ = mk_sc(static_cast<VkDeviceSize>(B) * cfg_.n_head * cfg_.head_dim * 4, "q_rot");
    k_buf_ = mk_sc(static_cast<VkDeviceSize>(B) * cfg_.n_head_kv * cfg_.head_dim * 4, "k");
    v_buf_ = mk_sc(static_cast<VkDeviceSize>(B) * cfg_.n_head_kv * cfg_.head_dim * 4, "v");
    attn_out_buf_ = mk_sc(static_cast<VkDeviceSize>(B) * cfg_.n_head * cfg_.head_dim * 4, "attn_out");
    ffn_gate_buf_ = mk_sc(static_cast<VkDeviceSize>(B) * cfg_.n_ff * 4, "ffn_gate");
    ffn_up_buf_ = mk_sc(static_cast<VkDeviceSize>(B) * cfg_.n_ff * 4, "ffn_up");
    ffn_act_buf_ = mk_sc(static_cast<VkDeviceSize>(B) * cfg_.n_ff * 4, "ffn_act");
    // fa_partial: up to 16 tokens * 48 heads * 32 splits * 130 floats (~10 MiB)
    fa_partial_buf_ = mk_sc(16ull * cfg_.n_head * 32ull * 130ull * 4ull, "fa_partial");
    logits_buf_ = mk_sc(static_cast<VkDeviceSize>(logits_cap_rows_) * cfg_.n_vocab * 4ull, "logits");
    uint32_t arg_chunks = (cfg_.n_vocab + 1023u) / 1024u;
    argmax_pval_buf_ = mk_sc(static_cast<VkDeviceSize>(logits_cap_rows_) * arg_chunks * 4ull, "arg_pval");
    argmax_pidx_buf_ = mk_sc(static_cast<VkDeviceSize>(logits_cap_rows_) * arg_chunks * 4ull, "arg_pidx");
    argmax_out_buf_ = mk_sc(static_cast<VkDeviceSize>(logits_cap_rows_) * 4ull, "arg_out");

    if (!init_pipelines_and_descriptors()) return false;

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Loaded %s in %.2fs | weights=%.1f MiB, kv(%uK)=%.1f MiB, scratch=%.1f MiB, total_vram=%.1f MiB\n",
                gguf_path.c_str(), dt,
                vk_->tracked_bytes(MemCategory::Weights) / (1024.0 * 1024.0),
                rcfg_.max_ctx_total / 1024u,
                vk_->tracked_bytes(MemCategory::KvCache) / (1024.0 * 1024.0),
                vk_->tracked_bytes(MemCategory::Scratch) / (1024.0 * 1024.0),
                vk_->total_tracked_device_bytes() / (1024.0 * 1024.0));
    return true;
}

void NanbeigeModel::unload() {
    if (!vk_) return;
    destroy_matrix(tok_embd_);
    destroy_matrix(lm_head_);
    vk_->destroy_buffer(output_norm_);
    for (auto& l : layers_) {
        vk_->destroy_buffer(l.attn_norm);
        vk_->destroy_buffer(l.ffn_norm);
        destroy_matrix(l.wq);
        destroy_matrix(l.wk);
        destroy_matrix(l.wv);
        destroy_matrix(l.wo);
        destroy_matrix(l.ffn_gate);
        destroy_matrix(l.ffn_up);
        destroy_matrix(l.ffn_down);
    }
    layers_.clear();
    for (int i = 0; i < 2; ++i) {
        vk_->destroy_buffer(kv_k_qs_[i]);
        vk_->destroy_buffer(kv_k_d_[i]);
        vk_->destroy_buffer(kv_v_qs_[i]);
        vk_->destroy_buffer(kv_v_d_[i]);
    }
    vk_->destroy_buffer(tok_ids_buf_);
    vk_->destroy_buffer(pos_buf_);
    vk_->destroy_buffer(slot_buf_);
    vk_->destroy_buffer(page_table_buf_);
    vk_->destroy_buffer(seq_meta_buf_);
    vk_->destroy_buffer(x_buf_);
    vk_->destroy_buffer(x_norm_buf_);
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
    vk_->destroy_buffer(argmax_pval_buf_);
    vk_->destroy_buffer(argmax_pidx_buf_);
    vk_->destroy_buffer(argmax_out_buf_);
    vk_->destroy_buffer(target_tap_buf_);
    capture_taps_ = false;
    vk_ = nullptr;
}

bool NanbeigeModel::init_pipelines_and_descriptors() {
    p_embed_ = vk_->get_or_create_pipeline("embed", 4, 16);
    p_rmsnorm_ = vk_->get_or_create_pipeline("rmsnorm", 5, 20);
    p_q4k_mv_1_ = vk_->get_or_create_pipeline("q4k_matvec", 4, 16, {1});
    p_q4k_mv_2_ = vk_->get_or_create_pipeline("q4k_matvec", 4, 16, {2});
    p_q4k_mv_4_ = vk_->get_or_create_pipeline("q4k_matvec", 4, 16, {4});
    p_q4k_mv_8_ = vk_->get_or_create_pipeline("q4k_matvec", 4, 16, {8});
    p_q4k_b2_r1_ = vk_->get_or_create_pipeline("q4k_matvec_b2", 4, 16, {1});
    p_q4k_b2_r2_ = vk_->get_or_create_pipeline("q4k_matvec_b2", 4, 16, {2});
    p_q4k_coop4_r1_ = vk_->get_or_create_pipeline("q4k_gemv_coop", 4, 16, {1, 4});
    p_q4k_coop4_r2_ = vk_->get_or_create_pipeline("q4k_gemv_coop", 4, 16, {2, 4});
    p_q4k_gemm_8_ = vk_->get_or_create_pipeline("q4k_gemm_bn8", 4, 16);
    p_q4k_gemm_16_ = vk_->get_or_create_pipeline("q4k_gemm_prefill", 4, 16, {16});
    p_q4k_gemm_32_ = vk_->get_or_create_pipeline("q4k_gemm_prefill", 4, 16, {32});
    p_q4k_gemm_64_ = vk_->get_or_create_pipeline("q4k_gemm_prefill", 4, 16, {64});
    p_q4k_gemm_128_64_ = vk_->get_or_create_pipeline("q4k_gemm_prefill_128", 4, 16);
    p_q4k_gateup_ = vk_->get_or_create_pipeline("q4k_gateup_swiglu", 6, 16, {2});
    p_q4k_gateup_b2_ = vk_->get_or_create_pipeline("q4k_gateup_b2", 6, 16, {1});
    p_q4k_gateup_coop4_ = vk_->get_or_create_pipeline("q4k_gateup_coop", 6, 16, {1, 4});
    p_q6k_mv_1_ = vk_->get_or_create_pipeline("q6k_matvec", 6, 16, {1});
    p_q6k_mv_2_ = vk_->get_or_create_pipeline("q6k_matvec", 6, 16, {2});
    p_q6k_mv_4_ = vk_->get_or_create_pipeline("q6k_matvec", 6, 16, {4});
    p_q6k_b2_r2_ = vk_->get_or_create_pipeline("q6k_matvec_b2", 6, 16, {2});
    p_q6k_coop2_r1_ = vk_->get_or_create_pipeline("q6k_gemv_coop", 6, 16, {1, 2});
    p_q6k_coop2_r2_ = vk_->get_or_create_pipeline("q6k_gemv_coop", 6, 16, {2, 2});
    p_q6k_gemm_8_ = vk_->get_or_create_pipeline("q6k_gemm_bn8", 6, 16);
    p_q6k_gemm_16_ = vk_->get_or_create_pipeline("q6k_gemm_prefill", 6, 16, {16});
    p_q6k_gemm_32_ = vk_->get_or_create_pipeline("q6k_gemm_prefill", 6, 16, {32});
    p_q6k_gemm_64_ = vk_->get_or_create_pipeline("q6k_gemm_prefill", 6, 16, {64});
    p_rope_kv_ = vk_->get_or_create_pipeline("rope_kv_write", 10, 36);
    p_flash_attn_ = vk_->get_or_create_pipeline("flash_attn", 9, 40);
    p_flash_attn_red_ = vk_->get_or_create_pipeline("flash_attn_reduce", 2, 16);
    p_swiglu_ = vk_->get_or_create_pipeline("swiglu", 3, 4);
    p_argmax_ = vk_->get_or_create_pipeline("argmax", 4, 16);
    p_copy_tap_ = vk_->get_or_create_pipeline("copy_tap", 2, 16);

    if (!p_embed_ || !p_rmsnorm_ || !p_q4k_mv_2_ || !p_q4k_mv_4_ || !p_q4k_b2_r1_ ||
        !p_q4k_b2_r2_ || !p_q4k_coop4_r1_ || !p_q4k_coop4_r2_ ||
        !p_q4k_gemm_8_ || !p_q4k_gemm_16_ || !p_q4k_gemm_32_ || !p_q4k_gemm_64_ ||
        !p_q4k_gemm_128_64_ || !p_q4k_gateup_ || !p_q4k_gateup_b2_ ||
        !p_q4k_gateup_coop4_ || !p_q6k_mv_2_ || !p_q6k_b2_r2_ || !p_q6k_coop2_r1_ ||
        !p_q6k_coop2_r2_ || !p_q6k_gemm_8_ || !p_q6k_gemm_16_ || !p_q6k_gemm_32_ ||
        !p_q6k_gemm_64_ || !p_rope_kv_ || !p_flash_attn_ || !p_flash_attn_red_ ||
        !p_swiglu_ || !p_argmax_ || !p_copy_tap_) {
        return false;
    }

    auto bind_matmul = [&](const GpuMatrix& m, const GpuBuffer& x, const GpuBuffer& dst) -> VkDescriptorSet {
        if (m.type == GgmlType::Q4_K) {
            VkDescriptorSet ds = vk_->alloc_descriptor_set(*p_q4k_mv_2_);
            vk_->update_descriptor_set(ds, 0, m.q4k_meta);
            vk_->update_descriptor_set(ds, 1, m.q4k_qs);
            vk_->update_descriptor_set(ds, 2, x);
            vk_->update_descriptor_set(ds, 3, dst);
            return ds;
        }
        VkDescriptorSet ds = vk_->alloc_descriptor_set(*p_q6k_mv_2_);
        vk_->update_descriptor_set(ds, 0, m.q6k_ql);
        vk_->update_descriptor_set(ds, 1, m.q6k_qh);
        vk_->update_descriptor_set(ds, 2, m.q6k_scales);
        vk_->update_descriptor_set(ds, 3, m.q6k_d);
        vk_->update_descriptor_set(ds, 4, x);
        vk_->update_descriptor_set(ds, 5, dst);
        return ds;
    };

    ds_embed_ = vk_->alloc_descriptor_set(*p_embed_);
    vk_->update_descriptor_set(ds_embed_, 0, tok_embd_.q4k_meta);
    vk_->update_descriptor_set(ds_embed_, 1, tok_embd_.q4k_qs);
    vk_->update_descriptor_set(ds_embed_, 2, tok_ids_buf_);
    vk_->update_descriptor_set(ds_embed_, 3, x_buf_);

    ds_loop_norm_ = vk_->alloc_descriptor_set(*p_rmsnorm_);
    vk_->update_descriptor_set(ds_loop_norm_, 0, x_buf_);
    vk_->update_descriptor_set(ds_loop_norm_, 1, ffn_act_buf_); // unused in mode=0
    vk_->update_descriptor_set(ds_loop_norm_, 2, output_norm_);
    vk_->update_descriptor_set(ds_loop_norm_, 3, x_buf_); // overwrite x_buf in place for loop 1 input
    vk_->update_descriptor_set(ds_loop_norm_, 4, sum32_buf_);

    ds_final_norm_ = vk_->alloc_descriptor_set(*p_rmsnorm_);
    vk_->update_descriptor_set(ds_final_norm_, 0, x_buf_);
    vk_->update_descriptor_set(ds_final_norm_, 1, ffn_act_buf_); // unused unless mode=1
    vk_->update_descriptor_set(ds_final_norm_, 2, output_norm_);
    vk_->update_descriptor_set(ds_final_norm_, 3, x_norm_buf_);
    vk_->update_descriptor_set(ds_final_norm_, 4, sum32_buf_);

    ds_lm_head_ = bind_matmul(lm_head_, x_norm_buf_, logits_buf_);

    ds_fa_reduce_ = vk_->alloc_descriptor_set(*p_flash_attn_red_);
    vk_->update_descriptor_set(ds_fa_reduce_, 0, fa_partial_buf_);
    vk_->update_descriptor_set(ds_fa_reduce_, 1, attn_out_buf_);

    ds_argmax_ = vk_->alloc_descriptor_set(*p_argmax_);
    vk_->update_descriptor_set(ds_argmax_, 0, logits_buf_);
    vk_->update_descriptor_set(ds_argmax_, 1, argmax_pval_buf_);
    vk_->update_descriptor_set(ds_argmax_, 2, argmax_pidx_buf_);
    vk_->update_descriptor_set(ds_argmax_, 3, argmax_out_buf_);

    for (uint32_t i = 0; i < cfg_.n_layer_phys; ++i) {
        auto& l = layers_[i];
        l.ds_attn_norm_init = vk_->alloc_descriptor_set(*p_rmsnorm_);
        vk_->update_descriptor_set(l.ds_attn_norm_init, 0, x_buf_);
        vk_->update_descriptor_set(l.ds_attn_norm_init, 1, x_buf_);
        vk_->update_descriptor_set(l.ds_attn_norm_init, 2, l.attn_norm);
        vk_->update_descriptor_set(l.ds_attn_norm_init, 3, x_norm_buf_);
        vk_->update_descriptor_set(l.ds_attn_norm_init, 4, sum32_buf_);

        l.ds_attn_norm_res = vk_->alloc_descriptor_set(*p_rmsnorm_);
        vk_->update_descriptor_set(l.ds_attn_norm_res, 0, x_buf_);
        vk_->update_descriptor_set(l.ds_attn_norm_res, 1, x_buf_); // unused when add_to_dst already wrote x_buf
        vk_->update_descriptor_set(l.ds_attn_norm_res, 2, l.attn_norm);
        vk_->update_descriptor_set(l.ds_attn_norm_res, 3, x_norm_buf_);
        vk_->update_descriptor_set(l.ds_attn_norm_res, 4, sum32_buf_);

        l.ds_ffn_norm_res = vk_->alloc_descriptor_set(*p_rmsnorm_);
        vk_->update_descriptor_set(l.ds_ffn_norm_res, 0, x_buf_);
        vk_->update_descriptor_set(l.ds_ffn_norm_res, 1, x_buf_);
        vk_->update_descriptor_set(l.ds_ffn_norm_res, 2, l.ffn_norm);
        vk_->update_descriptor_set(l.ds_ffn_norm_res, 3, x_norm_buf_);
        vk_->update_descriptor_set(l.ds_ffn_norm_res, 4, sum32_buf_);

        l.ds_wq = bind_matmul(l.wq, x_norm_buf_, q_buf_);
        l.ds_wk = bind_matmul(l.wk, x_norm_buf_, k_buf_);
        l.ds_wv = bind_matmul(l.wv, x_norm_buf_, v_buf_);
        l.ds_wo = bind_matmul(l.wo, attn_out_buf_, x_buf_);
        l.ds_gate = bind_matmul(l.ffn_gate, x_norm_buf_, ffn_gate_buf_);
        l.ds_up = bind_matmul(l.ffn_up, x_norm_buf_, ffn_up_buf_);
        l.ds_down = bind_matmul(l.ffn_down, ffn_act_buf_, x_buf_);

        l.ds_gateup_swiglu = vk_->alloc_descriptor_set(*p_q4k_gateup_);
        vk_->update_descriptor_set(l.ds_gateup_swiglu, 0, l.ffn_gate.q4k_meta);
        vk_->update_descriptor_set(l.ds_gateup_swiglu, 1, l.ffn_gate.q4k_qs);
        vk_->update_descriptor_set(l.ds_gateup_swiglu, 2, l.ffn_up.q4k_meta);
        vk_->update_descriptor_set(l.ds_gateup_swiglu, 3, l.ffn_up.q4k_qs);
        vk_->update_descriptor_set(l.ds_gateup_swiglu, 4, x_norm_buf_);
        vk_->update_descriptor_set(l.ds_gateup_swiglu, 5, ffn_act_buf_);

        l.ds_swiglu = vk_->alloc_descriptor_set(*p_swiglu_);
        vk_->update_descriptor_set(l.ds_swiglu, 0, ffn_gate_buf_);
        vk_->update_descriptor_set(l.ds_swiglu, 1, ffn_up_buf_);
        vk_->update_descriptor_set(l.ds_swiglu, 2, ffn_act_buf_);

        for (int loop = 0; loop < 2; ++loop) {
            l.ds_rope_kv[loop] = vk_->alloc_descriptor_set(*p_rope_kv_);
            vk_->update_descriptor_set(l.ds_rope_kv[loop], 0, q_buf_);
            vk_->update_descriptor_set(l.ds_rope_kv[loop], 1, k_buf_);
            vk_->update_descriptor_set(l.ds_rope_kv[loop], 2, v_buf_);
            vk_->update_descriptor_set(l.ds_rope_kv[loop], 3, q_rot_buf_);
            vk_->update_descriptor_set(l.ds_rope_kv[loop], 4, kv_k_qs_[loop]);
            vk_->update_descriptor_set(l.ds_rope_kv[loop], 5, kv_k_d_[loop]);
            vk_->update_descriptor_set(l.ds_rope_kv[loop], 6, kv_v_qs_[loop]);
            vk_->update_descriptor_set(l.ds_rope_kv[loop], 7, kv_v_d_[loop]);
            vk_->update_descriptor_set(l.ds_rope_kv[loop], 8, pos_buf_);
            vk_->update_descriptor_set(l.ds_rope_kv[loop], 9, slot_buf_);

            l.ds_flash_attn[loop] = vk_->alloc_descriptor_set(*p_flash_attn_);
            vk_->update_descriptor_set(l.ds_flash_attn[loop], 0, q_rot_buf_);
            vk_->update_descriptor_set(l.ds_flash_attn[loop], 1, kv_k_qs_[loop]);
            vk_->update_descriptor_set(l.ds_flash_attn[loop], 2, kv_k_d_[loop]);
            vk_->update_descriptor_set(l.ds_flash_attn[loop], 3, kv_v_qs_[loop]);
            vk_->update_descriptor_set(l.ds_flash_attn[loop], 4, kv_v_d_[loop]);
            vk_->update_descriptor_set(l.ds_flash_attn[loop], 5, page_table_buf_);
            vk_->update_descriptor_set(l.ds_flash_attn[loop], 6, seq_meta_buf_);
            vk_->update_descriptor_set(l.ds_flash_attn[loop], 7, attn_out_buf_);
            vk_->update_descriptor_set(l.ds_flash_attn[loop], 8, fa_partial_buf_);
        }
    }
    return true;
}

void NanbeigeModel::dispatch_matmul(const GpuMatrix& mat, VkDescriptorSet ds, uint32_t n_tokens, bool add_to_dst, const char* label) {
    struct { uint32_t M, K, n_tokens, add_to_dst; } pc{mat.rows, mat.cols, n_tokens, add_to_dst ? 1u : 0u};
    if (n_tokens == 1u) {
        uint32_t rows_per_wg = (mat.rows <= 1024u) ? 1u : ((mat.rows >= 65536u) ? 4u : 2u);
        const ComputePipeline* pipe = nullptr;
        if (mat.type == GgmlType::Q4_K) {
            pipe = (rows_per_wg == 1u) ? p_q4k_mv_1_ : ((rows_per_wg == 2u) ? p_q4k_mv_2_ : p_q4k_mv_4_);
        } else {
            pipe = (rows_per_wg == 1u) ? p_q6k_mv_1_ : ((rows_per_wg == 4u) ? p_q6k_mv_4_ : p_q6k_mv_2_);
        }
        uint32_t gx = (mat.rows + rows_per_wg - 1u) / rows_per_wg;
        vk_->cmd_bind_and_dispatch(*pipe, ds, &pc, sizeof(pc), gx, 1u, 1u, label);
        return;
    }

    if (n_tokens == 2u) {
        if (mat.type == GgmlType::Q4_K) {
            uint32_t rows_per_wg = (mat.rows <= 1024u) ? 1u : 2u;
            const ComputePipeline* pipe = (rows_per_wg == 1u) ? p_q4k_b2_r1_ : p_q4k_b2_r2_;
            uint32_t gx = (mat.rows + rows_per_wg - 1u) / rows_per_wg;
            vk_->cmd_bind_and_dispatch(*pipe, ds, &pc, sizeof(pc), gx, 1u, 1u, label);
        } else {
            uint32_t rows_per_wg = 2u;
            uint32_t gx = (mat.rows + rows_per_wg - 1u) / rows_per_wg;
            vk_->cmd_bind_and_dispatch(*p_q6k_b2_r2_, ds, &pc, sizeof(pc), gx, 1u, 1u, label);
        }
        return;
    }

    if (n_tokens <= 4u) {
        if (mat.type == GgmlType::Q4_K) {
            uint32_t rows_per_wg = (mat.rows <= 1024u) ? 1u : 2u;
            const ComputePipeline* pipe = (rows_per_wg == 1u) ? p_q4k_b2_r1_ : p_q4k_b2_r2_;
            uint32_t gx = (mat.rows + rows_per_wg - 1u) / rows_per_wg;
            uint32_t gy = (n_tokens + 1u) / 2u;
            vk_->cmd_bind_and_dispatch(*pipe, ds, &pc, sizeof(pc), gx, gy, 1u, label);
        } else {
            uint32_t rows_per_wg = 2u;
            uint32_t gx = (mat.rows + rows_per_wg - 1u) / rows_per_wg;
            uint32_t gy = (n_tokens + 1u) / 2u;
            vk_->cmd_bind_and_dispatch(*p_q6k_b2_r2_, ds, &pc, sizeof(pc), gx, gy, 1u, label);
        }
        return;
    }

    // 2D Register-Tiled GEMM for B >= 5
    if (mat.type == GgmlType::Q4_K && n_tokens > 32u) {
        uint32_t gx = (mat.rows + 127u) / 128u;
        uint32_t gy = (n_tokens + 63u) / 64u;
        vk_->cmd_bind_and_dispatch(*p_q4k_gemm_128_64_, ds, &pc, sizeof(pc), gx, gy, 1u, label);
        return;
    }
    uint32_t bn = 64u;
    const ComputePipeline* pipe = nullptr;
    if (n_tokens <= 8u) {
        bn = 8u;
        pipe = (mat.type == GgmlType::Q4_K) ? p_q4k_gemm_8_ : p_q6k_gemm_8_;
    } else if (n_tokens <= 16u) {
        bn = 16u;
        pipe = (mat.type == GgmlType::Q4_K) ? p_q4k_gemm_16_ : p_q6k_gemm_16_;
    } else if (n_tokens <= 32u) {
        bn = 32u;
        pipe = (mat.type == GgmlType::Q4_K) ? p_q4k_gemm_32_ : p_q6k_gemm_32_;
    } else {
        bn = 64u;
        pipe = p_q6k_gemm_64_;
    }
    uint32_t gx = (mat.rows + 63u) / 64u;
    uint32_t gy = (n_tokens + bn - 1u) / bn;
    vk_->cmd_bind_and_dispatch(*pipe, ds, &pc, sizeof(pc), gx, gy, 1u, label);
}

bool NanbeigeModel::forward_batch(
    const std::vector<BatchToken>& batch,
    const int32_t* page_tables_flat,
    uint32_t n_seqs,
    uint32_t max_pages_per_seq,
    std::vector<float>* out_logits,
    int32_t* out_argmax,
    bool all_logits) {
    const uint32_t B = static_cast<uint32_t>(batch.size());
    if (B == 0 || B > rcfg_.max_batch) return false;

    std::vector<int32_t> tok_ids(B), pos(B), slots(B), seq_meta(B * 4, 0);
    int32_t max_kv = 0;
    for (uint32_t i = 0; i < B; ++i) {
        tok_ids[i] = batch[i].token_id;
        pos[i] = batch[i].pos;
        slots[i] = batch[i].kv_slot;
        seq_meta[i * 4 + 0] = batch[i].kv_len;
        seq_meta[i * 4 + 1] = batch[i].pos;
        seq_meta[i * 4 + 2] = batch[i].seq_idx;
        if (batch[i].kv_len > max_kv) max_kv = batch[i].kv_len;
    }

    if (!vk_->upload_buffer(tok_ids_buf_, 0, tok_ids.data(), B * sizeof(int32_t)) ||
        !vk_->upload_buffer(pos_buf_, 0, pos.data(), B * sizeof(int32_t)) ||
        !vk_->upload_buffer(slot_buf_, 0, slots.data(), B * sizeof(int32_t)) ||
        !vk_->upload_buffer(seq_meta_buf_, 0, seq_meta.data(), seq_meta.size() * sizeof(int32_t)) ||
        !vk_->upload_buffer(page_table_buf_, 0, page_tables_flat, static_cast<size_t>(n_seqs) * max_pages_per_seq * sizeof(int32_t))) {
        return false;
    }

    uint32_t num_pages_max = (static_cast<uint32_t>(max_kv) + PAGE_TOKENS - 1u) / PAGE_TOKENS;
    uint32_t num_splits = 1u;
    if (B <= 16u && num_pages_max >= 2u) {
        uint32_t target_wgs = (num_pages_max >= 512u) ? 256u : ((num_pages_max >= 128u) ? 144u : 72u);
        uint32_t max_splits = std::max<uint32_t>(1u, target_wgs / (cfg_.n_head_kv * B));
        uint32_t cap_splits = std::min<uint32_t>(32u, (16u * 32u) / B);
        num_splits = std::min<uint32_t>({cap_splits, max_splits, num_pages_max});
    }

    vk_->begin_cmd();

    // 1. Token embeddings
    {
        struct { uint32_t n_tokens, n_embd, nb_per_row, pad; } pc{B, cfg_.n_embd, cfg_.n_embd / 256u, 0};
        vk_->cmd_bind_and_dispatch(*p_embed_, ds_embed_, &pc, sizeof(pc), cfg_.n_embd / 256u, B, 1, "embed");
        vk_->cmd_barrier_compute();
    }

    // 2. 2 x 22 looped transformer layers
    static constexpr uint32_t kTapLayers[5] = {2u, 11u, 23u, 33u, 41u};
    for (uint32_t loop = 0; loop < cfg_.n_loops; ++loop) {
        for (uint32_t il = 0; il < cfg_.n_layer_phys; ++il) {
            const auto& l = layers_[il];

            if (capture_taps_) {
                uint32_t logical_il = loop * cfg_.n_layer_phys + il;
                for (uint32_t t = 0; t < 5u; ++t) {
                    if (logical_il == kTapLayers[t]) {
                        struct { uint32_t n_tokens, src_v4, dst_v4, tap_off_v4; } cpc{
                            B, cfg_.n_embd >> 2u, (5u * cfg_.n_embd) >> 2u, t * (cfg_.n_embd >> 2u)};
                        vk_->cmd_bind_and_dispatch(*p_copy_tap_, ds_copy_tap_, &cpc, sizeof(cpc),
                                                   (B * (cfg_.n_embd >> 2u) + 255u) / 256u, 1u, 1u, "copy_tap");
                        vk_->cmd_barrier_compute();
                        break;
                    }
                }
            }

            // Attn RMSNorm (mode=0: x_norm = rmsnorm(x))
            {
                struct { uint32_t n_tokens, n_embd, mode, write_sum32; float eps; } pc{B, cfg_.n_embd, 0, 0, cfg_.rms_eps};
                vk_->cmd_bind_and_dispatch(*p_rmsnorm_, l.ds_attn_norm_init, &pc, sizeof(pc), B, 1, 1, "attn_norm");
                vk_->cmd_barrier_compute();
            }

            // Q, K, V projections
            dispatch_matmul(l.wq, l.ds_wq, B, false, "wq");
            dispatch_matmul(l.wk, l.ds_wk, B, false, "wk");
            dispatch_matmul(l.wv, l.ds_wv, B, false, "wv");
            vk_->cmd_barrier_compute();

            // RoPE + FWHT + q4_0 KV cache write
            {
                struct {
                    uint32_t n_tokens, n_head, n_head_kv, layer_kv;
                    uint32_t page_stride, layer_stride_qs, layer_stride_d, use_hadamard;
                    float rope_theta;
                } pc{B, cfg_.n_head, cfg_.n_head_kv, il,
                     cfg_.n_head_kv * PAGE_TOKENS * (cfg_.head_dim / 32u),
                     layer_stride_qs_, layer_stride_d_, rcfg_.use_hadamard ? 1u : 0u, cfg_.rope_theta};
                vk_->cmd_bind_and_dispatch(*p_rope_kv_, l.ds_rope_kv[loop], &pc, sizeof(pc),
                                           cfg_.n_head + cfg_.n_head_kv, B, 1, "rope_kv");
                vk_->cmd_barrier_compute();
            }

            // Paged 4-bit KV FlashAttention
            {
                struct {
                    uint32_t n_tokens, n_head, n_head_kv, layer_kv;
                    uint32_t layer_stride_qs, layer_stride_d, max_pages_per_seq, num_splits, use_hadamard;
                    float scale;
                } pc{B, cfg_.n_head, cfg_.n_head_kv, il,
                     layer_stride_qs_, layer_stride_d_, max_pages_per_seq, num_splits,
                     rcfg_.use_hadamard ? 1u : 0u, 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim))};
                vk_->cmd_bind_and_dispatch(*p_flash_attn_, l.ds_flash_attn[loop], &pc, sizeof(pc),
                                           cfg_.n_head_kv, B, num_splits, "flash_attn");
                vk_->cmd_barrier_compute();
                if (num_splits > 1u) {
                    struct { uint32_t n_tokens, n_head, num_splits, use_hadamard; } rpc{
                        B, cfg_.n_head, num_splits, rcfg_.use_hadamard ? 1u : 0u};
                    vk_->cmd_bind_and_dispatch(*p_flash_attn_red_, ds_fa_reduce_, &rpc, sizeof(rpc),
                                               cfg_.n_head, B, 1, "flash_attn_red");
                    vk_->cmd_barrier_compute();
                }
            }

            // Attn output projection += residual x_buf
            dispatch_matmul(l.wo, l.ds_wo, B, true, "wo");
            vk_->cmd_barrier_compute();

            // FFN RMSNorm (mode=0 on x_buf)
            {
                struct { uint32_t n_tokens, n_embd, mode, write_sum32; float eps; } pc{B, cfg_.n_embd, 0, 0, cfg_.rms_eps};
                vk_->cmd_bind_and_dispatch(*p_rmsnorm_, l.ds_ffn_norm_res, &pc, sizeof(pc), B, 1, 1, "ffn_norm");
                vk_->cmd_barrier_compute();
            }

            // FFN Gate + Up + SwiGLU -> Down += x_buf
            if (B <= 4u) {
                struct { uint32_t M, K, n_tokens, pad; } gpc{cfg_.n_ff, cfg_.n_embd, B, 0};
                if (B == 1u) {
                    uint32_t gx = (cfg_.n_ff + 1u) / 2u;
                    vk_->cmd_bind_and_dispatch(*p_q4k_gateup_, l.ds_gateup_swiglu, &gpc, sizeof(gpc), gx, 1u, 1u, "ffn_gateup");
                } else {
                    uint32_t gy = (B + 1u) / 2u;
                    vk_->cmd_bind_and_dispatch(*p_q4k_gateup_b2_, l.ds_gateup_swiglu, &gpc, sizeof(gpc), cfg_.n_ff, gy, 1u, "ffn_gateup");
                }
                vk_->cmd_barrier_compute();
            } else {
                dispatch_matmul(l.ffn_gate, l.ds_gate, B, false, "ffn_gate");
                dispatch_matmul(l.ffn_up, l.ds_up, B, false, "ffn_up");
                vk_->cmd_barrier_compute();
                struct { uint32_t n_vec4; } spc{B * (cfg_.n_ff >> 2u)};
                vk_->cmd_bind_and_dispatch(*p_swiglu_, l.ds_swiglu, &spc, sizeof(spc), (spc.n_vec4 + 255u) / 256u, 1u, 1u, "swiglu");
                vk_->cmd_barrier_compute();
            }
            dispatch_matmul(l.ffn_down, l.ds_down, B, true, "ffn_down");
            vk_->cmd_barrier_compute();

            // Keep every vkQueueSubmit well below the Linux amdgpu ~2s CS watchdog even on long prefills
            uint64_t work_est = static_cast<uint64_t>(B) * num_pages_max;
            uint32_t flush_every = (work_est >= 16384ull) ? 2u : ((work_est >= 4096ull) ? 6u : 0u);
            if (flush_every > 0u && ((il + 1u) % flush_every == 0u) && (il + 1u < cfg_.n_layer_phys)) {
                if (!vk_->submit_and_wait()) return false;
                vk_->begin_cmd();
            }
        }

        // Between Loop 0 and Loop 1: apply output_norm unless skip_loop_final_norm
        if (loop + 1u < cfg_.n_loops && !cfg_.skip_loop_final_norm) {
            struct { uint32_t n_tokens, n_embd, mode, write_sum32; float eps; } pc{B, cfg_.n_embd, 0, 0, cfg_.rms_eps};
            vk_->cmd_bind_and_dispatch(*p_rmsnorm_, ds_loop_norm_, &pc, sizeof(pc), B, 1, 1, "loop_norm");
            vk_->cmd_barrier_compute();
        }
        // Keep per-submit GPU duration safely < 1.0s for the Linux amdgpu CS watchdog
        if (B >= 256u && (loop + 1u < cfg_.n_loops)) {
            if (!vk_->submit_and_wait()) return false;
            vk_->begin_cmd();
        }
    }

    // 3. Final output_norm -> x_norm_buf
    {
        struct { uint32_t n_tokens, n_embd, mode, write_sum32; float eps; } pc{B, cfg_.n_embd, 0, 0, cfg_.rms_eps};
        vk_->cmd_bind_and_dispatch(*p_rmsnorm_, ds_final_norm_, &pc, sizeof(pc), B, 1, 1, "final_norm");
        vk_->cmd_barrier_compute();
    }

    // For single/last-token logits or all_logits (chunked into logits_cap_rows_ = 32 if needed)
    if (!all_logits) {
        // Compute logits only for requested tokens: if single-sequence prefill (only last token needs logits), slice to 1 row
        bool last_only = (B > 1u);
        for (uint32_t i = 0; i + 1u < B; ++i) {
            if (batch[i].need_logits) {
                last_only = false;
                break;
            }
        }
        uint32_t n_logit_rows = (!last_only && B <= logits_cap_rows_) ? B : 1u;
        if (n_logit_rows == 1u && B > 1u) {
            // Copy last token's x_norm row [B-1] to row 0
            vk_->cmd_copy_buffer(x_norm_buf_, static_cast<VkDeviceSize>(B - 1u) * cfg_.n_embd * 4ull,
                                 x_norm_buf_, 0, static_cast<VkDeviceSize>(cfg_.n_embd) * 4ull);
            vk_->cmd_barrier_transfer_to_compute();
        }
        dispatch_matmul(lm_head_, ds_lm_head_, n_logit_rows, false, "lm_head");
        if (out_argmax) {
            vk_->cmd_barrier_compute();
            uint32_t arg_chunks = (cfg_.n_vocab + 1023u) / 1024u;
            struct { uint32_t n_vocab, n_tokens, num_chunks, stage; } apc0{cfg_.n_vocab, n_logit_rows, arg_chunks, 0};
            vk_->cmd_bind_and_dispatch(*p_argmax_, ds_argmax_, &apc0, sizeof(apc0), arg_chunks, n_logit_rows, 1, "argmax0");
            vk_->cmd_barrier_compute();
            struct { uint32_t n_vocab, n_tokens, num_chunks, stage; } apc1{cfg_.n_vocab, n_logit_rows, arg_chunks, 1};
            vk_->cmd_bind_and_dispatch(*p_argmax_, ds_argmax_, &apc1, sizeof(apc1), 1, n_logit_rows, 1, "argmax1");
        }
        if (!vk_->submit_and_wait()) return false;

        if (out_argmax) {
            std::vector<int32_t> ids(n_logit_rows);
            if (!vk_->download_buffer(argmax_out_buf_, 0, ids.data(), n_logit_rows * sizeof(int32_t))) return false;
            for (uint32_t i = 0; i < n_logit_rows; ++i) out_argmax[i] = ids[i];
        }
        if (out_logits) {
            out_logits->resize(static_cast<size_t>(n_logit_rows) * cfg_.n_vocab);
            if (!vk_->download_buffer(logits_buf_, 0, out_logits->data(), out_logits->size() * sizeof(float))) return false;
        }
        return true;
    }

    // all_logits == true (used for perplexity on up to 512 tokens): submit body first, then slice lm_head on second half [B/2..B)
    if (!vk_->submit_and_wait()) return false;
    const uint32_t first_pred = B / 2u;
    const uint32_t pred_rows = B - first_pred;
    out_logits->resize(static_cast<size_t>(pred_rows) * cfg_.n_vocab);
    std::vector<float> x_all(static_cast<size_t>(pred_rows) * cfg_.n_embd);
    if (!vk_->download_buffer(x_norm_buf_, static_cast<VkDeviceSize>(first_pred) * cfg_.n_embd * 4ull,
                              x_all.data(), x_all.size() * sizeof(float))) {
        return false;
    }

    for (uint32_t off = 0; off < pred_rows; off += logits_cap_rows_) {
        uint32_t n_slice = std::min(logits_cap_rows_, pred_rows - off);
        if (!vk_->upload_buffer(x_norm_buf_, 0, x_all.data() + static_cast<size_t>(off) * cfg_.n_embd,
                                static_cast<size_t>(n_slice) * cfg_.n_embd * sizeof(float))) {
            return false;
        }
        vk_->begin_cmd();
        dispatch_matmul(lm_head_, ds_lm_head_, n_slice, false, "lm_head");
        if (!vk_->submit_and_wait()) return false;
        if (!vk_->download_buffer(logits_buf_, 0,
                                  out_logits->data() + static_cast<size_t>(off) * cfg_.n_vocab,
                                  static_cast<size_t>(n_slice) * cfg_.n_vocab * sizeof(float))) {
            return false;
        }
    }
    return true;
}

bool NanbeigeModel::eval_perplexity(const std::string& text_path, uint32_t ctx_len, uint32_t max_chunks) {
    std::ifstream ifs(text_path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open perplexity text: %s\n", text_path.c_str());
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    auto tokens = tok_.encode(text, true, false);
    const uint32_t total_chunks = static_cast<uint32_t>(tokens.size() / ctx_len);
    const uint32_t n_chunks = (max_chunks > 0) ? std::min(total_chunks, max_chunks) : total_chunks;
    std::printf("Evaluating WT24 PPL over %u chunks (ctx=%u, total_tokens=%zu, hadamard=%s)\n",
                n_chunks, ctx_len, tokens.size(), rcfg_.use_hadamard ? "on" : "off");

    const uint32_t pages_per_chunk = (ctx_len + PAGE_TOKENS - 1) / PAGE_TOKENS;
    std::vector<int32_t> pt(pages_per_chunk);
    std::iota(pt.begin(), pt.end(), 0);

    double nll_sum = 0.0;
    size_t count = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (uint32_t c = 0; c < n_chunks; ++c) {
        std::vector<BatchToken> batch(ctx_len);
        for (uint32_t t = 0; t < ctx_len; ++t) {
            batch[t].token_id = (t == 0) ? tok_.bos_id() : tokens[static_cast<size_t>(c) * ctx_len + t];
            batch[t].pos = static_cast<int32_t>(t);
            batch[t].seq_idx = 0;
            batch[t].kv_len = static_cast<int32_t>(t + 1);
            batch[t].kv_slot = static_cast<int32_t>(t);
            batch[t].need_logits = (t >= ctx_len / 2);
        }
        std::vector<float> logits;
        if (!forward_batch(batch, pt.data(), 1, pages_per_chunk, &logits, nullptr, true)) return false;

        // Match llama-perplexity: score second half of each chunk [ctx_len/2 .. ctx_len-2] predicting t+1
        const uint32_t first_pred = ctx_len / 2;
        const uint32_t pred_end = ctx_len - 1;
        const uint32_t n_pred = pred_end - first_pred;
        const uint32_t n_thr = 8u;
        std::vector<double> thr_nll(n_thr, 0.0);
        std::vector<std::thread> threads;
        for (uint32_t th = 0; th < n_thr; ++th) {
            threads.emplace_back([&, th]() {
                double local_nll = 0.0;
                uint32_t t_beg = first_pred + (n_pred * th) / n_thr;
                uint32_t t_end = first_pred + (n_pred * (th + 1u)) / n_thr;
                for (uint32_t t = t_beg; t < t_end; ++t) {
                    const float* row = logits.data() + static_cast<size_t>(t - first_pred) * cfg_.n_vocab;
                    int32_t target = tokens[static_cast<size_t>(c) * ctx_len + t + 1];
                    float mx = row[0];
                    for (uint32_t v = 1; v < cfg_.n_vocab; ++v) mx = std::max(mx, row[v]);
                    double sum_exp = 0.0;
                    for (uint32_t v = 0; v < cfg_.n_vocab; ++v) sum_exp += std::exp(static_cast<double>(row[v] - mx));
                    double log_p = static_cast<double>(row[target] - mx) - std::log(sum_exp);
                    local_nll -= log_p;
                }
                thr_nll[th] = local_nll;
            });
        }
        for (auto& th : threads) th.join();
        for (double v : thr_nll) nll_sum += v;
        count += n_pred;
        double cur_ppl = std::exp(nll_sum / static_cast<double>(count));
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[%3u/%3u] PPL = %.4f (%.1fs elapsed)\n", c + 1, n_chunks, cur_ppl, dt);
        std::fflush(stdout);
    }
    std::printf("Final WT24 PPL = %.4f\n", std::exp(nll_sum / static_cast<double>(count)));
    return true;
}

bool NanbeigeModel::run_generate(const std::string& prompt, uint32_t max_tokens, bool chat_mode) {
    std::string formatted = prompt;
    if (chat_mode) {
        JsonObject msg;
        msg["role"] = Json("user");
        msg["content"] = Json(prompt);
        JsonArray msgs = {Json(msg)};
        formatted = format_nanbeige_chat(msgs);
    }
    auto prompt_ids = tok_.encode(formatted, !chat_mode, true);
    std::printf("Prompt tokens: %zu\n", prompt_ids.size());

    const uint32_t max_pages = (static_cast<uint32_t>(prompt_ids.size()) + max_tokens + PAGE_TOKENS) / PAGE_TOKENS;
    std::vector<int32_t> pt(max_pages);
    std::iota(pt.begin(), pt.end(), 0);

    // Prefill
    auto t0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    const uint32_t chunk = rcfg_.max_batch;
    for (size_t off = 0; off < prompt_ids.size(); off += chunk) {
        size_t n = std::min<size_t>(chunk, prompt_ids.size() - off);
        std::vector<BatchToken> batch(n);
        for (size_t i = 0; i < n; ++i) {
            int32_t pos = static_cast<int32_t>(off + i);
            batch[i] = {prompt_ids[off + i], pos, 0, pos + 1, pos, (off + i + 1 == prompt_ids.size())};
        }
        bool last_chunk = (off + n == prompt_ids.size());
        if (!forward_batch(batch, pt.data(), 1, max_pages, nullptr, last_chunk ? &next_tok : nullptr, false)) {
            return false;
        }
    }
    double ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::vector<int32_t> gen;
    auto td0 = std::chrono::steady_clock::now();
    uint32_t cur_pos = static_cast<uint32_t>(prompt_ids.size());
    for (uint32_t step = 0; step < max_tokens; ++step) {
        gen.push_back(next_tok);
        if (next_tok == tok_.eos_id() || next_tok == tok_.im_end_id()) break;
        std::string piece = tok_.token_to_piece(next_tok, false);
        std::printf("%s", piece.c_str());
        std::fflush(stdout);

        if (step + 1 == max_tokens) break;
        BatchToken bt{next_tok, static_cast<int32_t>(cur_pos), 0, static_cast<int32_t>(cur_pos + 1),
                      static_cast<int32_t>(cur_pos), true};
        cur_pos++;
        if (!forward_batch({bt}, pt.data(), 1, max_pages, nullptr, &next_tok, false)) return false;
    }
    double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    std::printf("\n--- TTFT=%.1f ms | generated=%zu tokens in %.3fs (%.2f tok/s) ---\n",
                ttft_ms, gen.size(), dec_s, gen.size() / std::max(dec_s, 1e-6));
    return true;
}

bool NanbeigeModel::run_microbench(uint32_t pp_tokens, uint32_t tg_tokens, uint32_t batch_size) {
    const uint32_t max_pages = (pp_tokens + tg_tokens + PAGE_TOKENS) / PAGE_TOKENS + 4;
    std::vector<int32_t> pt(batch_size * max_pages);
    for (uint32_t s = 0; s < batch_size; ++s) {
        for (uint32_t p = 0; p < max_pages; ++p) {
            pt[s * max_pages + p] = static_cast<int32_t>(s * max_pages + p);
        }
    }

    // Warmup 2 steps
    std::vector<int32_t> dummy_out(batch_size, 0);
    {
        std::vector<BatchToken> wb(batch_size);
        for (uint32_t s = 0; s < batch_size; ++s) {
            wb[s] = {100 + static_cast<int32_t>(s), 0, static_cast<int32_t>(s), 1, static_cast<int32_t>(s * max_pages * PAGE_TOKENS), true};
        }
        forward_batch(wb, pt.data(), batch_size, max_pages, nullptr, dummy_out.data(), false);
        forward_batch(wb, pt.data(), batch_size, max_pages, nullptr, dummy_out.data(), false);
    }

    if (pp_tokens > 0 && batch_size == 1) {
        vk_->reset_profile_totals();
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t off = 0; off < pp_tokens; off += rcfg_.max_batch) {
            uint32_t n = std::min(rcfg_.max_batch, pp_tokens - off);
            std::vector<BatchToken> pb(n);
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t pos = off + i;
                pb[i] = {100 + static_cast<int32_t>(pos % 1000u), static_cast<int32_t>(pos), 0,
                         static_cast<int32_t>(pos + 1u), static_cast<int32_t>(pos), (pos + 1u == pp_tokens)};
            }
            bool last_chunk = (off + n == pp_tokens);
            if (!forward_batch(pb, pt.data(), 1, max_pages, nullptr, last_chunk ? dummy_out.data() : nullptr, false)) return false;
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[pp%u] %.2f ms (%.2f tok/s)\n", pp_tokens, dt * 1000.0, pp_tokens / dt);
        if (vk_->profiling()) {
            std::printf("Per-op GPU breakdown (pp%u total):\n", pp_tokens);
            double sum_us = 0.0;
            auto prof = vk_->profile_totals();
            for (const auto& p : prof) sum_us += p.total_us;
            for (const auto& p : prof) {
                std::printf("  %-16s %5ux  %8.2f ms (%5.1f%%)\n",
                            p.label.c_str(), p.count, p.total_us / 1000.0, 100.0 * p.total_us / std::max(sum_us, 1e-6));
            }
            std::printf("  TOTAL GPU        %8.2f ms\n", sum_us / 1000.0);
        }
    }

    if (tg_tokens > 0) {
        vk_->reset_profile_totals();
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t step = 0; step < tg_tokens; ++step) {
            std::vector<BatchToken> db(batch_size);
            uint32_t pos = pp_tokens + step;
            for (uint32_t s = 0; s < batch_size; ++s) {
                db[s] = {100 + static_cast<int32_t>(step), static_cast<int32_t>(pos), static_cast<int32_t>(s),
                         static_cast<int32_t>(pos + 1), static_cast<int32_t>(s * max_pages * PAGE_TOKENS + pos), true};
            }
            forward_batch(db, pt.data(), batch_size, max_pages, nullptr, dummy_out.data(), false);
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double agg = (static_cast<double>(tg_tokens) * batch_size) / dt;
        std::printf("[tg%u B=%u] wall=%.2f ms (%.2f ms/step) -> agg=%.2f tok/s (per_stream=%.2f tok/s)\n",
                    tg_tokens, batch_size, dt * 1000.0, dt * 1000.0 / tg_tokens, agg, agg / batch_size);
        if (vk_->profiling()) {
            std::printf("Per-op GPU breakdown (mean per step):\n");
            double sum_us = 0.0;
            auto prof = vk_->profile_totals();
            for (const auto& p : prof) sum_us += p.total_us / tg_tokens;
            for (const auto& p : prof) {
                double step_us = p.total_us / tg_tokens;
                std::printf("  %-16s %5ux  %8.2f us/step (%5.1f%%)\n",
                            p.label.c_str(), p.count / tg_tokens, step_us, 100.0 * step_us / std::max(sum_us, 1e-6));
            }
            std::printf("  TOTAL GPU        %8.2f us/step\n", sum_us);
        }
    }
    return true;
}

bool NanbeigeModel::enable_dflash_taps(bool enable) {
    if (!enable) {
        capture_taps_ = false;
        return true;
    }
    if (!target_tap_buf_.buffer) {
        target_tap_buf_ = vk_->create_buffer(
            static_cast<VkDeviceSize>(rcfg_.max_batch) * 5ull * cfg_.n_embd * 4ull,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            MemCategory::Scratch,
            "target_taps");
        if (!target_tap_buf_.buffer) return false;
        ds_copy_tap_ = vk_->alloc_descriptor_set(*p_copy_tap_);
        vk_->update_descriptor_set(ds_copy_tap_, 0, x_buf_);
        vk_->update_descriptor_set(ds_copy_tap_, 1, target_tap_buf_);
    }
    capture_taps_ = true;
    return true;
}

bool NanbeigeModel::run_ctx_bench(uint32_t filled_ctx, uint32_t tg_tokens) {
    if (filled_ctx + tg_tokens + 16u > rcfg_.max_ctx_total) {
        std::fprintf(stderr, "run_ctx_bench: filled_ctx=%u + tg=%u exceeds max_ctx_total=%u\n",
                     filled_ctx, tg_tokens, rcfg_.max_ctx_total);
        return false;
    }
    const uint32_t pre_pages = std::max<uint32_t>(1u, (filled_ctx + PAGE_TOKENS - 1u) / PAGE_TOKENS);
    const uint32_t total_pages_needed = pre_pages + (tg_tokens + PAGE_TOKENS - 1u) / PAGE_TOKENS + 2u;
    std::vector<int32_t> pt(total_pages_needed);
    std::iota(pt.begin(), pt.end(), 0);

    // Populate page 0 cleanly with 16 tokens
    std::vector<BatchToken> p0(PAGE_TOKENS);
    for (uint32_t i = 0; i < PAGE_TOKENS; ++i) {
        p0[i] = {100 + static_cast<int32_t>(i), static_cast<int32_t>(i), 0, static_cast<int32_t>(i + 1u),
                 static_cast<int32_t>(i), (i + 1u == PAGE_TOKENS)};
    }
    int32_t tmp_tok = 0;
    if (!forward_batch(p0, pt.data(), 1, total_pages_needed, nullptr, &tmp_tok, false)) return false;

    // Replicate valid page 0 KV entries across pages [1 .. pre_pages - 1]
    if (pre_pages > 1u) {
        const VkDeviceSize page_qs_bytes = static_cast<VkDeviceSize>(cfg_.n_head_kv) * PAGE_TOKENS * (cfg_.head_dim / 32u) * 16ull;
        const VkDeviceSize page_d_bytes = static_cast<VkDeviceSize>(cfg_.n_head_kv) * PAGE_TOKENS * (cfg_.head_dim / 64u) * 4ull;
        vk_->begin_cmd();
        for (int loop = 0; loop < 2; ++loop) {
            for (uint32_t il = 0; il < cfg_.n_layer_phys; ++il) {
                VkDeviceSize qs_layer_off = static_cast<VkDeviceSize>(il) * layer_stride_qs_ * 16ull;
                VkDeviceSize d_layer_off = static_cast<VkDeviceSize>(il) * layer_stride_d_ * 4ull;
                for (uint32_t p = 1u; p < pre_pages; ++p) {
                    vk_->cmd_copy_buffer(kv_k_qs_[loop], qs_layer_off, kv_k_qs_[loop], qs_layer_off + p * page_qs_bytes, page_qs_bytes);
                    vk_->cmd_copy_buffer(kv_k_d_[loop], d_layer_off, kv_k_d_[loop], d_layer_off + p * page_d_bytes, page_d_bytes);
                    vk_->cmd_copy_buffer(kv_v_qs_[loop], qs_layer_off, kv_v_qs_[loop], qs_layer_off + p * page_qs_bytes, page_qs_bytes);
                    vk_->cmd_copy_buffer(kv_v_d_[loop], d_layer_off, kv_v_d_[loop], d_layer_off + p * page_d_bytes, page_d_bytes);
                }
            }
        }
        if (!vk_->submit_and_wait()) return false;
    }

    // Warmup 2 decode steps at filled_ctx, then time tg_tokens
    for (uint32_t w = 0; w < 2u; ++w) {
        uint32_t pos = filled_ctx + w;
        BatchToken bt{100 + static_cast<int32_t>(w), static_cast<int32_t>(pos), 0, static_cast<int32_t>(pos + 1u),
                      static_cast<int32_t>(pos), true};
        if (!forward_batch({bt}, pt.data(), 1, total_pages_needed, nullptr, &tmp_tok, false)) return false;
    }

    vk_->reset_profile_totals();
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t step = 0; step < tg_tokens; ++step) {
        uint32_t pos = filled_ctx + 2u + step;
        BatchToken bt{100 + static_cast<int32_t>(step), static_cast<int32_t>(pos), 0, static_cast<int32_t>(pos + 1u),
                      static_cast<int32_t>(pos), true};
        if (!forward_batch({bt}, pt.data(), 1, total_pages_needed, nullptr, &tmp_tok, false)) return false;
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[ctx=%u tg%u] wall=%.2f ms (%.2f ms/step) -> %.2f tok/s\n",
                filled_ctx, tg_tokens, dt * 1000.0, dt * 1000.0 / tg_tokens, tg_tokens / dt);
    if (vk_->profiling()) {
        std::printf("Per-op GPU breakdown (ctx=%u mean per step):\n", filled_ctx);
        double sum_us = 0.0;
        auto prof = vk_->profile_totals();
        for (const auto& p : prof) sum_us += p.total_us / tg_tokens;
        for (const auto& p : prof) {
            double step_us = p.total_us / tg_tokens;
            std::printf("  %-16s %5ux  %8.2f us/step (%5.1f%%)\n",
                        p.label.c_str(), p.count / tg_tokens, step_us, 100.0 * step_us / std::max(sum_us, 1e-6));
        }
        std::printf("  TOTAL GPU        %8.2f us/step\n", sum_us);
    }
    return true;
}

} // namespace nbvk
