#import "dflash2.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace nb {

bool DFlash2Drafter::init(MetalContext& ctx,
                          const std::string& gguf_path,
                          uint32_t kv_fmt,
                          double draft_kv_budget_gb,
                          int32_t max_slots,
                          uint32_t vocab_size,
                          std::string* err)
{
    ctx_ = &ctx;
    kv_fmt_ = kv_fmt;
    vocab_size_ = vocab_size;
    weights_bytes_ = 0;

    GgufFile gf;
    if (!gf.open(gguf_path, err)) return false;
    meta_ = gf.meta();
    if (meta_.arch != "dflash" || meta_.dflash_target_layers.empty()) {
        if (err) *err = "GGUF is not a valid DFlash2 drafter: " + gguf_path;
        return false;
    }

    auto load_f32 = [&](const std::string& name, __strong id<MTLBuffer>& out) -> bool {
        const auto* ti = gf.find(name);
        if (!ti || ti->type != GgmlType::F32) {
            if (err) *err = "missing or non-F32 DFlash2 tensor: " + name;
            return false;
        }
        out = ctx_->alloc_shared(ti->nbytes);
        if (!out) return false;
        weights_bytes_ += ti->nbytes;
        return gf.read_tensor(*ti, out.contents, err);
    };

    auto load_raw_q80 = [&](const std::string& name, __strong id<MTLBuffer>& out) -> bool {
        const auto* ti = gf.find(name);
        if (!ti || ti->type != GgmlType::Q8_0) {
            if (err) *err = "missing or non-Q8_0 DFlash2 tensor: " + name;
            return false;
        }
        out = ctx_->alloc_shared(ti->nbytes);
        if (!out) return false;
        weights_bytes_ += ti->nbytes;
        return gf.read_tensor(*ti, out.contents, err);
    };

    if (!ctx_->load_repack_gguf(gf, "fc.weight", fc_, &weights_bytes_, err)) return false;
    if (!load_f32("enc.output_norm.weight", enc_output_norm_)) return false;
    if (!load_f32("output_norm.weight", output_norm_)) return false;
    if (!ctx_->load_repack_gguf(gf, "selector_hidden.weight", selector_hidden_, &weights_bytes_, err)) return false;
    if (!load_raw_q80("selector_predecessor.weight", sel_prev_raw_)) return false;
    if (!load_raw_q80("selector_successor.weight", sel_next_raw_)) return false;

    layers_.resize(meta_.n_phys_layers);
    for (uint32_t il = 0; il < meta_.n_phys_layers; ++il) {
        auto& lw = layers_[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        if (!load_f32(p + "attn_norm.weight", lw.attn_norm)) return false;
        if (!load_f32(p + "ffn_norm.weight", lw.ffn_norm)) return false;
        if (!load_f32(p + "attn_q_norm.weight", lw.q_norm)) return false;
        if (!load_f32(p + "attn_k_norm.weight", lw.k_norm)) return false;
        if (!load_f32(p + "attn_conv_base", lw.attn_conv_base)) return false;
        if (!load_f32(p + "ffn_conv_base", lw.ffn_conv_base)) return false;

        if (!ctx_->load_repack_gguf(gf, p + "attn_conv_proj.weight", lw.attn_conv_proj, &weights_bytes_, err)) return false;
        if (!ctx_->load_repack_gguf(gf, p + "ffn_conv_proj.weight", lw.ffn_conv_proj, &weights_bytes_, err)) return false;
        if (!ctx_->load_repack_gguf(gf, p + "attn_q.weight", lw.wq, &weights_bytes_, err)) return false;
        if (!ctx_->load_repack_gguf(gf, p + "attn_k.weight", lw.wk, &weights_bytes_, err)) return false;
        if (!ctx_->load_repack_gguf(gf, p + "attn_v.weight", lw.wv, &weights_bytes_, err)) return false;
        if (!ctx_->load_repack_gguf(gf, p + "attn_output.weight", lw.wo, &weights_bytes_, err)) return false;
        if (!ctx_->load_repack_gguf(gf, p + "ffn_gate.weight", lw.gate, &weights_bytes_, err)) return false;
        if (!ctx_->load_repack_gguf(gf, p + "ffn_up.weight", lw.up, &weights_bytes_, err)) return false;
        if (!ctx_->load_repack_gguf(gf, p + "ffn_down.weight", lw.down, &weights_bytes_, err)) return false;
    }
    gf.close();

    // Allocate compact paged KV cache for 5 draft layers (NVFP4/q4_0 -> ~5.625 KiB/tok)
    const size_t bytes_per_page_half = size_t(meta_.n_phys_layers) * meta_.n_kv_heads * NB_KV_SLICE_BYTES;
    const size_t bytes_per_page = bytes_per_page_half * 2;
    const size_t budget_bytes = static_cast<size_t>(draft_kv_budget_gb * 1e9);
    const uint32_t max_pages = static_cast<uint32_t>(std::max<size_t>(64, budget_bytes / bytes_per_page));
    kv_bytes_cap_ = size_t(max_pages) * bytes_per_page;
    kv_pool_.init(max_pages);
    kv_k_pool_ = ctx_->alloc_shared(size_t(max_pages) * bytes_per_page_half, false);
    kv_v_pool_ = ctx_->alloc_shared(size_t(max_pages) * bytes_per_page_half, false);
    if (!kv_k_pool_ || !kv_v_pool_) {
        if (err) *err = "failed to allocate DFlash2 KV pools";
        return false;
    }

    slots_.resize(static_cast<size_t>(max_slots));
    buf_dummy_ = ctx_->alloc_shared(256, true);
    buf_all_vis_mask_ = ctx_->alloc_shared(std::max<uint32_t>(meta_.dflash_block_size, 16u) * 4u, false);
    {
        auto* mp = static_cast<uint32_t*>(buf_all_vis_mask_.contents);
        const uint32_t full_mask = (meta_.dflash_block_size >= 32u) ? 0xFFFFFFFFu : ((1u << meta_.dflash_block_size) - 1u);
        for (uint32_t i = 0; i < std::max<uint32_t>(meta_.dflash_block_size, 16u); ++i) mp[i] = full_mask;
    }
    return ensure_scratch(512, 256, 4096);
}

bool DFlash2Drafter::ensure_scratch(uint32_t m_rows, uint32_t max_attn_splits, uint32_t total_pt_entries)
{
    if (m_rows > scratch_m_ || max_attn_splits > scratch_splits_) {
        scratch_m_ = std::max(scratch_m_, std::max<uint32_t>(64, (m_rows + 63) & ~63u));
        scratch_splits_ = std::max(scratch_splits_, max_attn_splits);

        const uint32_t D = meta_.hidden_size;      // 3072
        const uint32_t Q_DIM = meta_.n_heads * meta_.head_dim; // 6144
        const uint32_t KV_DIM = meta_.n_kv_heads * meta_.head_dim; // 1024
        const uint32_t INTER = meta_.intermediate_size; // 10752
        const uint32_t DYN = 2u * meta_.dflash_conv_kernel_size * (D / meta_.dflash_conv_group_size); // 768
        const uint32_t B = meta_.dflash_block_size; // 8
        const uint32_t max_pred = 4u * (B - 1u); // up to C=4 speculative batching (aligned to 32)
        const uint32_t pred_pad = std::max<uint32_t>(32u, max_pred);

        buf_tok_ids_ = ctx_->alloc_shared(scratch_m_ * 4);
        buf_positions_ = ctx_->alloc_shared(scratch_m_ * 4);
        buf_dst_slots_ = ctx_->alloc_shared(scratch_m_ * 4);
        buf_seq_descs_ = ctx_->alloc_shared(32 * sizeof(NbAttnSeqDesc));

        buf_x_ = ctx_->alloc_shared(size_t(scratch_m_) * D * 2);
        buf_norm_ = ctx_->alloc_shared(size_t(scratch_m_) * D * 2);
        buf_conv_dyn_ = ctx_->alloc_shared(size_t(scratch_m_) * DYN * 2);
        buf_conv_tmp_ = ctx_->alloc_shared(size_t(scratch_m_) * D * 2);
        buf_ffn_inp_ = ctx_->alloc_shared(size_t(scratch_m_) * D * 2);
        buf_q_ = ctx_->alloc_shared(size_t(scratch_m_) * Q_DIM * 2);
        buf_k_ = ctx_->alloc_shared(size_t(scratch_m_) * KV_DIM * 2);
        buf_v_ = ctx_->alloc_shared(size_t(scratch_m_) * KV_DIM * 2);
        buf_attn_out_ = ctx_->alloc_shared(size_t(scratch_m_) * Q_DIM * 2);
        buf_ffn_gate_ = ctx_->alloc_shared(size_t(scratch_m_) * INTER * 2);
        buf_ffn_act_ = ctx_->alloc_shared(size_t(scratch_m_) * INTER * 2);

        buf_pred_embd_ = ctx_->alloc_shared(size_t(pred_pad) * D * 2);
        buf_logits_ = ctx_->alloc_shared(size_t(pred_pad) * vocab_size_ * 2);
        buf_sel_gate_ = ctx_->alloc_shared(size_t(pred_pad) * meta_.dflash_selector_rank * 2);
        buf_shard_ids_ = ctx_->alloc_shared(size_t(pred_pad) * 64 * meta_.dflash_selector_top_k * 4);
        buf_shard_vals_ = ctx_->alloc_shared(size_t(pred_pad) * 64 * meta_.dflash_selector_top_k * 4);
        buf_cand_ids_ = ctx_->alloc_shared(size_t(pred_pad) * meta_.dflash_selector_top_k * 4);
        buf_unary_ = ctx_->alloc_shared(size_t(pred_pad) * meta_.dflash_selector_top_k * 4);
        buf_anchor_toks_ = ctx_->alloc_shared(32 * 4);
        buf_lattice_ = ctx_->alloc_shared(size_t(pred_pad) * meta_.dflash_selector_top_k * meta_.dflash_selector_top_k * 4);

        const uint32_t max_out_cols = std::max(vocab_size_, INTER);
        buf_gemm_part_ = ctx_->alloc_shared(size_t(2) * 32 * max_out_cols * 4);
        buf_gemm_cnt_ = ctx_->alloc_shared(size_t(std::max<uint32_t>(scratch_m_ / 16, 4)) * (max_out_cols / 32) * 4, true);
        buf_attn_part_ = ctx_->alloc_shared(size_t(scratch_splits_) * meta_.n_heads * meta_.head_dim * 4);
        buf_attn_stat_ = ctx_->alloc_shared(size_t(scratch_splits_) * meta_.n_heads * 8);
    }
    if (total_pt_entries > scratch_pt_) {
        scratch_pt_ = std::max<uint32_t>(4096, (total_pt_entries + 4095) & ~4095u);
        buf_page_tables_ = ctx_->alloc_shared(size_t(scratch_pt_) * 4);
    }
    return buf_logits_ && buf_attn_part_ && buf_page_tables_;
}

void DFlash2Drafter::reset_slot(int slot_id)
{
    if (slot_id < 0 || slot_id >= static_cast<int>(slots_.size())) return;
    auto& sl = slots_[slot_id];
    for (uint32_t pid : sl.pages) kv_pool_.release_page(pid);
    sl.pages.clear();
    sl.kv_len = 0;
    sl.ema_accept = 2.5;
    sl.cooldown = 0;
}

bool DFlash2Drafter::ensure_kv_capacity(int slot_id, uint32_t target_kv_len)
{
    if (slot_id < 0 || slot_id >= static_cast<int>(slots_.size())) return false;
    auto& sl = slots_[slot_id];
    const uint32_t need_pages = (target_kv_len + PagedKvPool::kPageTokens - 1) / PagedKvPool::kPageTokens;
    while (sl.pages.size() < need_pages) {
        const uint32_t pid = kv_pool_.alloc_page();
        if (pid == UINT32_MAX) return false;
        sl.pages.push_back(pid);
    }
    return true;
}

bool DFlash2Drafter::should_draft(int slot_id)
{
    if (slot_id < 0 || slot_id >= static_cast<int>(slots_.size())) return false;
    auto& sl = slots_[slot_id];
    if (sl.cooldown > 0) {
        --sl.cooldown;
        return false;
    }
    return true;
}

void DFlash2Drafter::record_acceptance(int slot_id, uint32_t n_accepted)
{
    if (slot_id < 0 || slot_id >= static_cast<int>(slots_.size())) return;
    auto& sl = slots_[slot_id];
    sl.ema_accept = 0.85 * sl.ema_accept + 0.15 * double(n_accepted);
    if (sl.ema_accept < 1.30 && sl.cooldown == 0) {
        sl.cooldown = 8; // brief cooldown on genuinely incompressible segments, then probe again
    }
}

bool DFlash2Drafter::inject_captured(int slot_id,
                                     uint32_t pos_start,
                                     uint32_t n_tokens,
                                     id<MTLBuffer> captured_buf,
                                     uint32_t cap_tok_offset,
                                     std::string* err)
{
    if (n_tokens == 0) return true;
    if (!ensure_kv_capacity(slot_id, pos_start + n_tokens + meta_.dflash_block_size)) {
        if (err) *err = "DFlash2 KV pool exhausted during inject";
        return false;
    }

    const uint32_t D = meta_.hidden_size; // 3072
    const uint32_t KV_DIM = meta_.n_kv_heads * meta_.head_dim; // 1024
    const uint32_t enc_dim = fc_.K; // 15360
    auto& sl = slots_[slot_id];

    const uint32_t chunk_sz = 512;
    for (uint32_t off = 0; off < n_tokens; off += chunk_sz) {
        const uint32_t m = std::min(chunk_sz, n_tokens - off);
        if (!ensure_scratch(m, 64, 1)) {
            if (err) *err = "DFlash2 scratch allocation failed";
            return false;
        }
        auto* posp = static_cast<int32_t*>(buf_positions_.contents);
        auto* dstp = static_cast<uint32_t*>(buf_dst_slots_.contents);
        for (uint32_t i = 0; i < m; ++i) {
            const uint32_t p = pos_start + off + i;
            posp[i] = static_cast<int32_t>(p);
            dstp[i] = (sl.pages[p / PagedKvPool::kPageTokens] << 5) | (p % PagedKvPool::kPageTokens);
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx_->queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 1. fc(captured[m, 15360]) -> buf_x_[m, 3072] + enc.output_norm -> buf_norm_
            const size_t cap_byte_off = size_t(cap_tok_offset + off) * enc_dim * 2;
            ctx_->encode_linear(enc, fc_, captured_buf, cap_byte_off, buf_x_, 0, nil, 0,
                                buf_gemm_part_, buf_gemm_cnt_, buf_dummy_, m, NB_EP_NONE, D, 0);
            NbRmsNormParams rp{m, D, meta_.rms_norm_eps, 0};
            [enc setComputePipelineState:ctx_->pipeline("nb_rms_norm")];
            [enc setBuffer:buf_x_ offset:0 atIndex:0];
            [enc setBuffer:buf_dummy_ offset:0 atIndex:1];
            [enc setBuffer:enc_output_norm_ offset:0 atIndex:2];
            [enc setBuffer:buf_norm_ offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 2. Inject K, V into each of the 5 DFlash2 layers
            for (uint32_t il = 0; il < meta_.n_phys_layers; ++il) {
                const auto& lw = layers_[il];
                ctx_->encode_linear(enc, lw.wk, buf_norm_, 0, buf_k_, 0, nil, 0,
                                    buf_gemm_part_, buf_gemm_cnt_, buf_dummy_, m, NB_EP_NONE, KV_DIM, 0);
                ctx_->encode_linear(enc, lw.wv, buf_norm_, 0, buf_v_, 0, nil, 0,
                                    buf_gemm_part_, buf_gemm_cnt_, buf_dummy_, m, NB_EP_NONE, KV_DIM, 0);

                NbRopeKvParams rkp{m, meta_.n_kv_heads, meta_.n_kv_heads, meta_.head_dim,
                                   meta_.rope_theta, kv_fmt_, il, meta_.n_phys_layers, KV_DIM, KV_DIM};
                [enc setComputePipelineState:ctx_->pipeline("nb_dflash2_head_norm_rope_neox")];
                [enc setBuffer:buf_k_ offset:0 atIndex:0];
                [enc setBuffer:lw.k_norm offset:0 atIndex:1];
                [enc setBuffer:buf_positions_ offset:0 atIndex:2];
                [enc setBytes:&rkp length:sizeof(rkp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(meta_.n_kv_heads, m, 1) threadsPerThreadgroup:MTLSizeMake(meta_.head_dim / 2, 1, 1)];

                [enc setComputePipelineState:ctx_->pipeline("nb_kv_store_only")];
                [enc setBuffer:buf_k_ offset:0 atIndex:0];
                [enc setBuffer:buf_v_ offset:0 atIndex:1];
                [enc setBuffer:buf_dst_slots_ offset:0 atIndex:2];
                [enc setBuffer:kv_k_pool_ offset:0 atIndex:3];
                [enc setBuffer:kv_v_pool_ offset:0 atIndex:4];
                [enc setBytes:&rkp length:sizeof(rkp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(meta_.n_kv_heads, m, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                if (err) *err = "DFlash2 inject CB failed";
                return false;
            }
        }
    }
    sl.kv_len = pos_start + n_tokens;
    return true;
}

bool DFlash2Drafter::draft_blocks(const std::vector<int>& slot_ids,
                                  const std::vector<int32_t>& anchor_tokens,
                                  const QuantMatrix& lm_head,
                                  id<MTLBuffer> tok_embd_raw,
                                  uint32_t tok_embd_row_bytes,
                                  std::vector<std::vector<int32_t>>& out_drafts,
                                  std::string* err)
{
    const uint32_t n_seqs = static_cast<uint32_t>(slot_ids.size());
    out_drafts.assign(n_seqs, {});
    if (n_seqs == 0) return true;

    const uint32_t B = meta_.dflash_block_size; // 8
    const uint32_t pred_n = B - 1;             // 7
    const uint32_t total_m = n_seqs * B;
    const uint32_t total_pred = n_seqs * pred_n;
    const uint32_t D = meta_.hidden_size;      // 3072
    const uint32_t Q_DIM = meta_.n_heads * meta_.head_dim; // 6144
    const uint32_t KV_DIM = meta_.n_kv_heads * meta_.head_dim; // 1024
    const uint32_t INTER = meta_.intermediate_size; // 10752
    const uint32_t K_CAP = meta_.dflash_selector_top_k; // 16
    const uint32_t RANK = meta_.dflash_selector_rank;   // 256

    uint32_t total_pt = 0;
    uint32_t max_pgs = 0;
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const int sid = slot_ids[s];
        const uint32_t pos0 = slots_[sid].kv_len;
        if (!ensure_kv_capacity(sid, pos0 + B)) {
            if (err) *err = "DFlash2 KV pool exhausted during draft";
            return false;
        }
        const uint32_t pgs = (pos0 + B + PagedKvPool::kPageTokens - 1) / PagedKvPool::kPageTokens;
        total_pt += pgs;
        max_pgs = std::max(max_pgs, pgs);
    }

    std::vector<uint32_t> seq_splits(n_seqs, 1);
    uint32_t total_attn_splits = 0;
    uint32_t max_sp = 1;
    if (max_pgs >= 64u) {
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const uint32_t pos0 = slots_[slot_ids[s]].kv_len;
            const uint32_t pgs = (pos0 + B + PagedKvPool::kPageTokens - 1) / PagedKvPool::kPageTokens;
            const uint32_t base_tgs = std::max(1u, meta_.n_kv_heads * n_seqs);
            const uint32_t want_sp = std::max(1u, (128u + base_tgs - 1u) / base_tgs);
            const uint32_t sp = (pgs >= 64u) ? std::min<uint32_t>({pgs, std::max(want_sp, pgs / 32u), 16u}) : 1u;
            seq_splits[s] = std::max(1u, sp);
            max_sp = std::max(max_sp, seq_splits[s]);
            total_attn_splits += B * seq_splits[s];
        }
    } else {
        total_attn_splits = n_seqs * B;
    }

    if (!ensure_scratch(total_m, std::max(64u, total_attn_splits), std::max(64u, total_pt))) {
        if (err) *err = "DFlash2 draft scratch allocation failed";
        return false;
    }

    auto* tok_p = static_cast<int32_t*>(buf_tok_ids_.contents);
    auto* pos_p = static_cast<int32_t*>(buf_positions_.contents);
    auto* dst_p = static_cast<uint32_t*>(buf_dst_slots_.contents);
    auto* pt_p = static_cast<uint32_t*>(buf_page_tables_.contents);
    auto* sd_p = static_cast<NbAttnSeqDesc*>(buf_seq_descs_.contents);
    auto* anch_p = static_cast<int32_t*>(buf_anchor_toks_.contents);

    uint32_t cur_pt = 0;
    uint32_t cur_split = 0;
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const int sid = slot_ids[s];
        const auto& sl = slots_[sid];
        const uint32_t pos0 = sl.kv_len;
        const uint32_t total_kv = pos0 + B;
        const uint32_t pgs = (total_kv + PagedKvPool::kPageTokens - 1) / PagedKvPool::kPageTokens;
        anch_p[s] = anchor_tokens[s];

        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t gi = s * B + b;
            tok_p[gi] = (b == 0) ? anchor_tokens[s] : static_cast<int32_t>(meta_.dflash_mask_token_id);
            pos_p[gi] = static_cast<int32_t>(pos0 + b);
            const uint32_t p = pos0 + b;
            dst_p[gi] = (sl.pages[p / PagedKvPool::kPageTokens] << 5) | (p % PagedKvPool::kPageTokens);
        }
        std::memcpy(pt_p + cur_pt, sl.pages.data(), pgs * sizeof(uint32_t));
        sd_p[s] = NbAttnSeqDesc{s * B, B, total_kv, pos0, cur_pt, seq_splits[s], cur_split, 0u};
        cur_pt += pgs;
        cur_split += B * seq_splits[s];
    }

    const float attn_scale = 1.0f / std::sqrt(float(meta_.head_dim));

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx_->queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Embed block tokens [anchor, mask, ..., mask] via shared target token_embd
        {
            NbEmbedParams ep{total_m, D, tok_embd_row_bytes, 0};
            [enc setComputePipelineState:ctx_->pipeline("nb_embed_gather_q4k")];
            [enc setBuffer:tok_embd_raw offset:0 atIndex:0];
            [enc setBuffer:buf_tok_ids_ offset:0 atIndex:1];
            [enc setBuffer:buf_x_ offset:0 atIndex:2];
            [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(D / 256, total_m, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        // 2. Run all 5 DFlash2 layers
        for (uint32_t il = 0; il < meta_.n_phys_layers; ++il) {
            const auto& lw = layers_[il];

            NbRmsNormParams rp{total_m, D, meta_.rms_norm_eps, 0};
            [enc setComputePipelineState:ctx_->pipeline("nb_rms_norm")];
            [enc setBuffer:buf_x_ offset:0 atIndex:0];
            [enc setBuffer:buf_dummy_ offset:0 atIndex:1];
            [enc setBuffer:lw.attn_norm offset:0 atIndex:2];
            [enc setBuffer:buf_norm_ offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(total_m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx_->encode_linear(enc, lw.attn_conv_proj, buf_norm_, 0, buf_conv_dyn_, 0, nil, 0,
                                buf_gemm_part_, buf_gemm_cnt_, buf_dummy_, total_m, NB_EP_NONE, lw.attn_conv_proj.N, 0);

            NbDflashConvParams cp0{n_seqs, B, D, meta_.dflash_conv_group_size, meta_.dflash_conv_kernel_size, 0, 0, 0};
            [enc setComputePipelineState:ctx_->pipeline("nb_dflash2_conv")];
            [enc setBuffer:buf_norm_ offset:0 atIndex:0];
            [enc setBuffer:buf_conv_dyn_ offset:0 atIndex:1];
            [enc setBuffer:lw.attn_conv_base offset:0 atIndex:2];
            [enc setBuffer:buf_dummy_ offset:0 atIndex:3];
            [enc setBuffer:buf_conv_tmp_ offset:0 atIndex:4];
            [enc setBytes:&cp0 length:sizeof(cp0) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(total_m, D / 256, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx_->encode_linear(enc, lw.wq, buf_conv_tmp_, 0, buf_q_, 0, nil, 0,
                                buf_gemm_part_, buf_gemm_cnt_, buf_dummy_, total_m, NB_EP_NONE, Q_DIM, 0);
            ctx_->encode_linear(enc, lw.wk, buf_conv_tmp_, 0, buf_k_, 0, nil, 0,
                                buf_gemm_part_, buf_gemm_cnt_, buf_dummy_, total_m, NB_EP_NONE, KV_DIM, 0);
            ctx_->encode_linear(enc, lw.wv, buf_conv_tmp_, 0, buf_v_, 0, nil, 0,
                                buf_gemm_part_, buf_gemm_cnt_, buf_dummy_, total_m, NB_EP_NONE, KV_DIM, 0);

            NbRopeKvParams qp{total_m, meta_.n_heads, meta_.n_kv_heads, meta_.head_dim,
                              meta_.rope_theta, kv_fmt_, il, meta_.n_phys_layers, Q_DIM, KV_DIM};
            [enc setComputePipelineState:ctx_->pipeline("nb_dflash2_head_norm_rope_neox")];
            [enc setBuffer:buf_q_ offset:0 atIndex:0];
            [enc setBuffer:lw.q_norm offset:0 atIndex:1];
            [enc setBuffer:buf_positions_ offset:0 atIndex:2];
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(meta_.n_heads, total_m, 1) threadsPerThreadgroup:MTLSizeMake(meta_.head_dim / 2, 1, 1)];

            NbRopeKvParams kp{total_m, meta_.n_kv_heads, meta_.n_kv_heads, meta_.head_dim,
                              meta_.rope_theta, kv_fmt_, il, meta_.n_phys_layers, KV_DIM, KV_DIM};
            [enc setComputePipelineState:ctx_->pipeline("nb_dflash2_head_norm_rope_neox")];
            [enc setBuffer:buf_k_ offset:0 atIndex:0];
            [enc setBuffer:lw.k_norm offset:0 atIndex:1];
            [enc setBuffer:buf_positions_ offset:0 atIndex:2];
            [enc setBytes:&kp length:sizeof(kp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(meta_.n_kv_heads, total_m, 1) threadsPerThreadgroup:MTLSizeMake(meta_.head_dim / 2, 1, 1)];

            [enc setComputePipelineState:ctx_->pipeline("nb_kv_store_only")];
            [enc setBuffer:buf_k_ offset:0 atIndex:0];
            [enc setBuffer:buf_v_ offset:0 atIndex:1];
            [enc setBuffer:buf_dst_slots_ offset:0 atIndex:2];
            [enc setBuffer:kv_k_pool_ offset:0 atIndex:3];
            [enc setBuffer:kv_v_pool_ offset:0 atIndex:4];
            [enc setBytes:&kp length:sizeof(kp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(meta_.n_kv_heads, total_m, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            // Non-causal attention via existing NAX Verify (tree_ancestors = all 0xFF)
            NbAttnDecodeParams adp{n_seqs, meta_.n_heads, meta_.n_kv_heads, meta_.head_dim,
                                   kv_fmt_, il, meta_.n_phys_layers, max_sp, attn_scale, Q_DIM};
            if (max_sp > 1u) {
                [enc setComputePipelineState:ctx_->pipeline("nb_attn_nax_verify_split")];
                [enc setBuffer:buf_q_ offset:0 atIndex:0];
                [enc setBuffer:kv_k_pool_ offset:0 atIndex:1];
                [enc setBuffer:kv_v_pool_ offset:0 atIndex:2];
                [enc setBuffer:buf_page_tables_ offset:0 atIndex:3];
                [enc setBuffer:buf_seq_descs_ offset:0 atIndex:4];
                [enc setBuffer:buf_all_vis_mask_ offset:0 atIndex:5];
                [enc setBuffer:buf_attn_part_ offset:0 atIndex:6];
                [enc setBuffer:buf_attn_stat_ offset:0 atIndex:7];
                [enc setBytes:&adp length:sizeof(adp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(meta_.n_kv_heads, max_sp, n_seqs) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:ctx_->pipeline("nb_attn_nax_verify_reduce")];
                [enc setBuffer:buf_attn_part_ offset:0 atIndex:0];
                [enc setBuffer:buf_attn_stat_ offset:0 atIndex:1];
                [enc setBuffer:buf_seq_descs_ offset:0 atIndex:2];
                [enc setBuffer:buf_attn_out_ offset:0 atIndex:3];
                [enc setBytes:&adp length:sizeof(adp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(meta_.n_heads, B, n_seqs) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:ctx_->pipeline("nb_attn_nax_prefill_verify")];
                [enc setBuffer:buf_q_ offset:0 atIndex:0];
                [enc setBuffer:kv_k_pool_ offset:0 atIndex:1];
                [enc setBuffer:kv_v_pool_ offset:0 atIndex:2];
                [enc setBuffer:buf_page_tables_ offset:0 atIndex:3];
                [enc setBuffer:buf_seq_descs_ offset:0 atIndex:4];
                [enc setBuffer:buf_all_vis_mask_ offset:0 atIndex:5];
                [enc setBuffer:buf_attn_out_ offset:0 atIndex:6];
                [enc setBytes:&adp length:sizeof(adp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(meta_.n_kv_heads, 1, n_seqs) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            ctx_->encode_linear(enc, lw.wo, buf_attn_out_, 0, buf_conv_tmp_, 0, nil, 0,
                                buf_gemm_part_, buf_gemm_cnt_, buf_dummy_, total_m, NB_EP_NONE, D, 0);

            NbDflashConvParams cp1{n_seqs, B, D, meta_.dflash_conv_group_size, meta_.dflash_conv_kernel_size, 1, 1, 0};
            [enc setComputePipelineState:ctx_->pipeline("nb_dflash2_conv")];
            [enc setBuffer:buf_conv_tmp_ offset:0 atIndex:0];
            [enc setBuffer:buf_conv_dyn_ offset:0 atIndex:1];
            [enc setBuffer:lw.attn_conv_base offset:0 atIndex:2];
            [enc setBuffer:buf_x_ offset:0 atIndex:3];
            [enc setBuffer:buf_ffn_inp_ offset:0 atIndex:4];
            [enc setBytes:&cp1 length:sizeof(cp1) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(total_m, D / 256, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx_->pipeline("nb_rms_norm")];
            [enc setBuffer:buf_ffn_inp_ offset:0 atIndex:0];
            [enc setBuffer:buf_dummy_ offset:0 atIndex:1];
            [enc setBuffer:lw.ffn_norm offset:0 atIndex:2];
            [enc setBuffer:buf_norm_ offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(total_m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx_->encode_linear(enc, lw.ffn_conv_proj, buf_norm_, 0, buf_conv_dyn_, 0, nil, 0,
                                buf_gemm_part_, buf_gemm_cnt_, buf_dummy_, total_m, NB_EP_NONE, lw.ffn_conv_proj.N, 0);

            [enc setComputePipelineState:ctx_->pipeline("nb_dflash2_conv")];
            [enc setBuffer:buf_norm_ offset:0 atIndex:0];
            [enc setBuffer:buf_conv_dyn_ offset:0 atIndex:1];
            [enc setBuffer:lw.ffn_conv_base offset:0 atIndex:2];
            [enc setBuffer:buf_dummy_ offset:0 atIndex:3];
            [enc setBuffer:buf_conv_tmp_ offset:0 atIndex:4];
            [enc setBytes:&cp0 length:sizeof(cp0) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(total_m, D / 256, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx_->encode_linear(enc, lw.gate, buf_conv_tmp_, 0, buf_ffn_gate_, 0, nil, 0,
                                buf_gemm_part_, buf_gemm_cnt_, buf_dummy_, total_m, NB_EP_NONE, INTER, 0);
            ctx_->encode_linear(enc, lw.up, buf_conv_tmp_, 0, buf_ffn_act_, 0, buf_ffn_gate_, 0,
                                buf_gemm_part_, buf_gemm_cnt_, buf_dummy_, total_m, NB_EP_SILU_MUL, INTER, 0);
            ctx_->encode_linear(enc, lw.down, buf_ffn_act_, 0, buf_conv_tmp_, 0, nil, 0,
                                buf_gemm_part_, buf_gemm_cnt_, buf_dummy_, total_m, NB_EP_NONE, D, 0);

            [enc setComputePipelineState:ctx_->pipeline("nb_dflash2_conv")];
            [enc setBuffer:buf_conv_tmp_ offset:0 atIndex:0];
            [enc setBuffer:buf_conv_dyn_ offset:0 atIndex:1];
            [enc setBuffer:lw.ffn_conv_base offset:0 atIndex:2];
            [enc setBuffer:buf_ffn_inp_ offset:0 atIndex:3];
            [enc setBuffer:buf_x_ offset:0 atIndex:4];
            [enc setBytes:&cp1 length:sizeof(cp1) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(total_m, D / 256, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 3. Final output_norm + pack block positions 1..7 + shared lm_head + top-16 + Markov selector lattice
        {
            NbRmsNormParams rp{total_m, D, meta_.rms_norm_eps, 0};
            [enc setComputePipelineState:ctx_->pipeline("nb_rms_norm")];
            [enc setBuffer:buf_x_ offset:0 atIndex:0];
            [enc setBuffer:buf_dummy_ offset:0 atIndex:1];
            [enc setBuffer:output_norm_ offset:0 atIndex:2];
            [enc setBuffer:buf_norm_ offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(total_m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            NbDflashConvParams pp{n_seqs, B, D, 16, 2, 0, 0, 0};
            [enc setComputePipelineState:ctx_->pipeline("nb_dflash2_pack_pred")];
            [enc setBuffer:buf_norm_ offset:0 atIndex:0];
            [enc setBuffer:buf_pred_embd_ offset:0 atIndex:1];
            [enc setBytes:&pp length:sizeof(pp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(D / 1024, total_pred, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx_->encode_linear(enc, lm_head, buf_pred_embd_, 0, buf_logits_, 0, nil, 0,
                                buf_gemm_part_, buf_gemm_cnt_, buf_dummy_, total_pred, NB_EP_NONE, vocab_size_, 0);

            NbDflashSelectorParams sp{n_seqs, pred_n, vocab_size_, RANK, K_CAP, 0, 0, 0};
            [enc setComputePipelineState:ctx_->pipeline("nb_dflash2_topk16_stage1")];
            [enc setBuffer:buf_logits_ offset:0 atIndex:0];
            [enc setBuffer:buf_shard_ids_ offset:0 atIndex:1];
            [enc setBuffer:buf_shard_vals_ offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(64, total_pred, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx_->pipeline("nb_dflash2_topk16_stage2")];
            [enc setBuffer:buf_shard_ids_ offset:0 atIndex:0];
            [enc setBuffer:buf_shard_vals_ offset:0 atIndex:1];
            [enc setBuffer:buf_cand_ids_ offset:0 atIndex:2];
            [enc setBuffer:buf_unary_ offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(total_pred, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx_->encode_linear(enc, selector_hidden_, buf_pred_embd_, 0, buf_sel_gate_, 0, nil, 0,
                                buf_gemm_part_, buf_gemm_cnt_, buf_dummy_, total_pred, NB_EP_NONE, RANK, 0);

            [enc setComputePipelineState:ctx_->pipeline("nb_dflash2_selector_lattice")];
            [enc setBuffer:buf_sel_gate_ offset:0 atIndex:0];
            [enc setBuffer:buf_anchor_toks_ offset:0 atIndex:1];
            [enc setBuffer:buf_cand_ids_ offset:0 atIndex:2];
            [enc setBuffer:buf_unary_ offset:0 atIndex:3];
            [enc setBuffer:sel_prev_raw_ offset:0 atIndex:4];
            [enc setBuffer:sel_next_raw_ offset:0 atIndex:5];
            [enc setBuffer:buf_lattice_ offset:0 atIndex:6];
            [enc setBytes:&sp length:sizeof(sp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(K_CAP, pred_n, n_seqs) threadsPerThreadgroup:MTLSizeMake(RANK, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            if (err) *err = "DFlash2 draft CB failed";
            return false;
        }
    }

    // 4. Greedy Markov selector walk (7.6 KB/seq, < 2 us on CPU, matches llama.cpp dflash2)
    const auto* cand_ptr = static_cast<const int32_t*>(buf_cand_ids_.contents);
    const auto* lat_ptr = static_cast<const float*>(buf_lattice_.contents);
    for (uint32_t s = 0; s < n_seqs; ++s) {
        auto& out = out_drafts[s];
        out.reserve(pred_n);
        uint32_t pred_idx = 0;
        for (uint32_t p = 0; p < pred_n; ++p) {
            const uint32_t row_idx = s * pred_n + p;
            const float* row_scores = lat_ptr + size_t(row_idx * K_CAP + pred_idx) * K_CAP;
            uint32_t best_k = 0;
            float best_sc = row_scores[0];
            for (uint32_t k = 1; k < K_CAP; ++k) {
                if (row_scores[k] > best_sc) {
                    best_sc = row_scores[k];
                    best_k = k;
                }
            }
            const int32_t chosen = cand_ptr[row_idx * K_CAP + best_k];
            out.push_back(chosen);
            pred_idx = best_k;
        }
    }
    return true;
}

} // namespace nb
