#import "engine.hpp"
#import "dflash2.hpp"
#import "lora.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace nb {

namespace {

static size_t align_up(size_t v, size_t a) {
    return ((v + a - 1) / a) * a;
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

} // namespace

Engine::Engine() = default;

Engine::~Engine() {
    slots_.clear();
}

bool Engine::init(const NbEngineConfig& cfg, std::string* err) {
    cfg_ = cfg;
    if (cfg_.max_slots <= 0) cfg_.max_slots = 32;
    if (cfg_.kv_budget_gb <= 0.0) cfg_.kv_budget_gb = 16.0;
    if (cfg_.kv_format && std::string(cfg_.kv_format) == "q4_0") {
        kv_fmt_ = NB_KV_FMT_Q4_0;
    } else {
        kv_fmt_ = NB_KV_FMT_NVFP4;
    }

    std::string cache_dir = cfg_.cache_dir ? cfg_.cache_dir : "";
    if (cache_dir.empty()) {
        if (const char* home = std::getenv("HOME")) {
            cache_dir = (std::filesystem::path(home) / ".cache" / "nanbeige-infer").string();
        }
    }

    const std::vector<std::string> metal_files = {
        "repack.metal",
        "linear_decode.metal",
        "linear_nax.metal",
        "norm_rope_kv.metal",
        "attention.metal",
        "dflash2.metal",
        "lora.metal",
    };
    if (!ctx_.init(cfg_.kernels_dir ? cfg_.kernels_dir : "", metal_files, cache_dir, err)) {
        return false;
    }

    // Pre-warm core pipelines
    const char* core_psos[] = {
        "nb_repack_gguf",
        "nb_embed_gather_q4k",
        "nb_gemv_m1",
        "nb_gemv_m2",
        "nb_gemv_gate_up_m1",
        "nb_gemv_gate_up_m2",
        "nb_argmax_stage1_bf16",
        "nb_argmax_stage2",
        "nb_gemm_nax_m16",
        "nb_gemm_nax_m32",
        "nb_gemm_nax_m64",
        "nb_gemm_nax_prefill_m64",
        "nb_gemm_nax_gate_up_m32",
        "nb_rms_norm",
        "nb_rope_q",
        "nb_rope_q_pack",
        "nb_rope_kv_store",
        "nb_attn_decode_nax",
        "nb_attn_decode_reduce",
        "nb_attn_nax_prefill_verify",
        "nb_attn_nax_prefill_v2_m64",
        "nb_attn_nax_verify_split",
        "nb_attn_nax_verify_reduce",
    };
    for (const char* name : core_psos) {
        if (!ctx_.pipeline(name, err)) return false;
    }
    if (cfg_.enable_dflash2) {
        const char* df_psos[] = {
            "nb_dflash2_capture_hidden",
            "nb_dflash2_pack_pred",
            "nb_dflash2_conv",
            "nb_dflash2_head_norm_rope_neox",
            "nb_kv_store_only",
            "nb_dflash2_topk16_stage1",
            "nb_dflash2_topk16_stage2",
            "nb_dflash2_selector_lattice",
        };
        for (const char* name : df_psos) {
            if (!ctx_.pipeline(name, err)) return false;
        }
    }
    for (const char* name : {"nb_lora_a", "nb_lora_b_add", "nb_swiglu_mul"}) {
        if (!ctx_.pipeline(name, err)) return false;
    }

    GgufFile gf;
    if (!gf.open(cfg_.model_gguf, err)) {
        return false;
    }
    meta_ = gf.meta();
    if (meta_.n_phys_layers == 0 || meta_.hidden_size == 0 || meta_.vocab_size == 0) {
        if (err) *err = "invalid Nanbeige GGUF metadata";
        return false;
    }

    if (!load_weights(gf, err)) {
        return false;
    }
    gf.close();

    // Allocate Paged KV Pool (44 logical layers x 8 kv_heads x NB_KV_SLICE_BYTES per page)
    const uint32_t n_logical = n_logical_layers();
    const size_t bytes_per_page_half = size_t(n_logical) * meta_.n_kv_heads * NB_KV_SLICE_BYTES;
    const size_t bytes_per_page = bytes_per_page_half * 2; // K + V
    const size_t budget_bytes = static_cast<size_t>(cfg_.kv_budget_gb * 1e9);
    const uint32_t max_pages = static_cast<uint32_t>(std::max<size_t>(64, budget_bytes / bytes_per_page));
    kv_bytes_cap_ = size_t(max_pages) * bytes_per_page;

    kv_pool_.init(max_pages);
    kv_k_pool_ = ctx_.alloc_shared(size_t(max_pages) * bytes_per_page_half, false);
    kv_v_pool_ = ctx_.alloc_shared(size_t(max_pages) * bytes_per_page_half, false);
    if (!kv_k_pool_ || !kv_v_pool_) {
        if (err) *err = "failed to allocate Metal KV pools";
        return false;
    }

    slots_.resize(static_cast<size_t>(cfg_.max_slots));
    buf_dummy_ = ctx_.alloc_shared(256, true);
    if (!alloc_scratch(512, 64)) {
        if (err) *err = "failed to allocate scratch buffers";
        return false;
    }

    if (cfg_.enable_dflash2 && cfg_.draft_gguf && cfg_.draft_gguf[0]) {
        dflash2_ = std::make_unique<DFlash2Drafter>();
        const double draft_kv_gb = std::max(0.25, cfg_.kv_budget_gb * (5.0 / double(std::max(1u, n_logical))));
        if (!dflash2_->init(ctx_, cfg_.draft_gguf, kv_fmt_, draft_kv_gb, cfg_.max_slots, meta_.vocab_size, err)) {
            return false;
        }
        use_dflash2_ = true;
        dflash2_max_batch_ = static_cast<uint32_t>(cfg_.dflash2_max_batch > 0 ? cfg_.dflash2_max_batch : 4);
    }
    lora_ = std::make_unique<LoraAdapter>();
    if (cfg_.lora_dir && cfg_.lora_dir[0]) {
        if (!set_lora(cfg_.lora_dir, err)) return false;
    }
    return true;
}

bool Engine::set_lora(const std::string& lora_dir, std::string* err) {
    if (!lora_) lora_ = std::make_unique<LoraAdapter>();
    if (lora_dir.empty()) {
        lora_->unload();
        return true;
    }
    return lora_->load(ctx_, lora_dir, n_logical_layers(), meta_.n_phys_layers, err);
}

bool Engine::load_weights(const GgufFile& gf, std::string* err) {
    weights_bytes_ = 0;

    auto load_f32 = [&](const std::string& name, __strong id<MTLBuffer>& out) -> bool {
        const auto* ti = gf.find(name);
        if (!ti || ti->type != GgmlType::F32) {
            if (err) *err = "missing or non-F32 tensor: " + name;
            return false;
        }
        out = ctx_.alloc_shared(ti->nbytes);
        weights_bytes_ += ti->nbytes;
        return gf.read_tensor(*ti, out.contents, err);
    };

    // 1. Embeddings (keep native Q4_K)
    {
        const auto* ti = gf.find("token_embd.weight");
        if (!ti || ti->type != GgmlType::Q4_K) {
            if (err) *err = "expected Q4_K token_embd.weight";
            return false;
        }
        tok_embd_raw_ = ctx_.alloc_shared(ti->nbytes);
        tok_embd_row_bytes_ = static_cast<uint32_t>(ti->nbytes / ti->dims[1]);
        weights_bytes_ += ti->nbytes;
        if (!gf.read_tensor(*ti, tok_embd_raw_.contents, err)) return false;
    }

    // 2. Output norm & lm_head
    if (!load_f32("output_norm.weight", output_norm_)) return false;
    if (!ctx_.load_repack_gguf(gf, "output.weight", lm_head_, &weights_bytes_, err)) return false;

    // 3. Physical layers (0..21)
    layers_.resize(meta_.n_phys_layers);
    for (uint32_t i = 0; i < meta_.n_phys_layers; ++i) {
        auto& lw = layers_[i];
        const std::string p = "blk." + std::to_string(i) + ".";
        if (!load_f32(p + "attn_norm.weight", lw.attn_norm)) return false;
        if (!load_f32(p + "ffn_norm.weight", lw.ffn_norm)) return false;

        const auto* tq = gf.find(p + "attn_q.weight");
        const auto* tk = gf.find(p + "attn_k.weight");
        const auto* tv = gf.find(p + "attn_v.weight");
        if (!tq || !tk || !tv) {
            if (err) *err = "missing q/k/v in layer " + std::to_string(i);
            return false;
        }
        if (tq->type == GgmlType::Q4_K && tk->type == GgmlType::Q4_K && tv->type == GgmlType::Q4_K) {
            lw.fused_qkv = true;
            const size_t tot_bytes = tq->nbytes + tk->nbytes + tv->nbytes;
            const uint32_t N_tot = static_cast<uint32_t>(tq->dims[1] + tk->dims[1] + tv->dims[1]);
            const uint32_t K = static_cast<uint32_t>(tq->dims[0]);
            id<MTLBuffer> tmp = ctx_.alloc_shared(tot_bytes);
            auto* dst = static_cast<uint8_t*>(tmp.contents);
            if (!gf.read_tensor(*tq, dst, err)) return false;
            if (!gf.read_tensor(*tk, dst + tq->nbytes, err)) return false;
            if (!gf.read_tensor(*tv, dst + tq->nbytes + tk->nbytes, err)) return false;
            if (!ctx_.repack_quant_buffer(tmp, NB_FMT_Q4K, N_tot, K, static_cast<uint32_t>(tot_bytes / N_tot), lw.qkv, &weights_bytes_)) {
                return false;
            }
        } else {
            lw.fused_qkv = false;
            const size_t tot_bytes = tq->nbytes + tk->nbytes;
            const uint32_t N_qk = static_cast<uint32_t>(tq->dims[1] + tk->dims[1]);
            const uint32_t K = static_cast<uint32_t>(tq->dims[0]);
            id<MTLBuffer> tmp = ctx_.alloc_shared(tot_bytes);
            auto* dst = static_cast<uint8_t*>(tmp.contents);
            if (!gf.read_tensor(*tq, dst, err)) return false;
            if (!gf.read_tensor(*tk, dst + tq->nbytes, err)) return false;
            if (!ctx_.repack_quant_buffer(tmp, NB_FMT_Q4K, N_qk, K, static_cast<uint32_t>(tot_bytes / N_qk), lw.qk, &weights_bytes_)) {
                return false;
            }
            if (!ctx_.load_repack_gguf(gf, p + "attn_v.weight", lw.v_only, &weights_bytes_, err)) return false;
        }

        if (!ctx_.load_repack_gguf(gf, p + "attn_output.weight", lw.o_proj, &weights_bytes_, err)) return false;
        if (!ctx_.load_repack_gguf(gf, p + "ffn_gate.weight", lw.gate, &weights_bytes_, err)) return false;
        if (!ctx_.load_repack_gguf(gf, p + "ffn_up.weight", lw.up, &weights_bytes_, err)) return false;
        if (!ctx_.load_repack_gguf(gf, p + "ffn_down.weight", lw.down, &weights_bytes_, err)) return false;
    }

    return true;
}

bool Engine::alloc_scratch(uint32_t max_m, uint32_t max_splits) {
    const uint32_t m_pad = static_cast<uint32_t>(align_up(max_m, 64));
    scratch_max_m_ = m_pad;
    scratch_max_splits_ = max_splits;
    scratch_max_pt_ = 16384;

    const uint32_t D = meta_.hidden_size;      // 3072
    const uint32_t Q_DIM = meta_.n_heads * meta_.head_dim; // 6144
    const uint32_t QKV_DIM = Q_DIM + 2 * meta_.n_kv_heads * meta_.head_dim; // 8192
    const uint32_t INTER = meta_.intermediate_size; // 10752
    const uint32_t VOCAB = meta_.vocab_size;   // 166144

    buf_tok_ids_ = ctx_.alloc_shared(m_pad * sizeof(int32_t));
    buf_positions_ = ctx_.alloc_shared(m_pad * sizeof(int32_t));
    buf_dst_slots_ = ctx_.alloc_shared(m_pad * sizeof(uint32_t));
    buf_page_tables_ = ctx_.alloc_shared(scratch_max_pt_ * sizeof(uint32_t));
    buf_seq_descs_ = ctx_.alloc_shared(64 * sizeof(NbAttnSeqDesc));

    buf_x_ = ctx_.alloc_shared(size_t(m_pad) * D * 2);
    buf_norm_ = ctx_.alloc_shared(size_t(m_pad) * D * 2);
    buf_qkv_ = ctx_.alloc_shared(size_t(m_pad) * QKV_DIM * 2);
    buf_q_packed_ = ctx_.alloc_shared(size_t(meta_.n_heads) * (m_pad + 32) * meta_.head_dim * 2, true);
    buf_attn_out_ = ctx_.alloc_shared(size_t(m_pad) * Q_DIM * 2);
    buf_ffn_gate_ = ctx_.alloc_shared(size_t(m_pad) * INTER * 2);
    buf_ffn_act_ = ctx_.alloc_shared(size_t(m_pad) * INTER * 2);
    buf_logits_ = ctx_.alloc_shared(size_t(m_pad) * VOCAB * 2);

    const uint32_t max_out_cols = std::max(VOCAB, INTER);
    buf_gemm_part_ = ctx_.alloc_shared(size_t(8) * std::min<uint32_t>(m_pad, 64) * max_out_cols * 4);
    buf_gemm_cnt_ = ctx_.alloc_shared(size_t(std::max<uint32_t>(m_pad / 16, 4)) * (max_out_cols / 32) * 4, true);

    const uint32_t tot_split_slots = std::max<uint32_t>(512, max_splits * 32);
    buf_attn_part_ = ctx_.alloc_shared(size_t(tot_split_slots) * meta_.n_heads * meta_.head_dim * 4);
    buf_attn_stat_ = ctx_.alloc_shared(size_t(tot_split_slots) * meta_.n_heads * 8);

    buf_argmax_vals_ = ctx_.alloc_shared(size_t(m_pad) * 256 * 4);
    buf_argmax_idxs_ = ctx_.alloc_shared(size_t(m_pad) * 256 * 4);
    buf_argmax_out_ = ctx_.alloc_shared(size_t(m_pad) * 4);

    return buf_logits_ && buf_gemm_part_ && buf_attn_part_;
}

void Engine::ensure_scratch(uint32_t m_rows, uint32_t total_attn_splits, uint32_t total_pt_entries) {
    if (m_rows > scratch_max_m_ || total_attn_splits > scratch_max_splits_ * 32) {
        const uint32_t new_m = std::max(m_rows, scratch_max_m_);
        const uint32_t new_sp = std::max(scratch_max_splits_, (total_attn_splits + 31) / 32);
        alloc_scratch(new_m, new_sp);
    }
    if (total_pt_entries > scratch_max_pt_) {
        scratch_max_pt_ = static_cast<uint32_t>(align_up(total_pt_entries, 4096));
        buf_page_tables_ = ctx_.alloc_shared(scratch_max_pt_ * sizeof(uint32_t));
    }
}

NbEngineStats Engine::get_stats() const {
    NbEngineStats s{};
    const MemStats ms = MetalContext::process_mem_stats();
    s.phys_footprint_gb = ms.phys_footprint_gb;
    s.resident_gb = ms.resident_gb;
    s.weights_gb = static_cast<double>(weights_bytes_ + (dflash2_ ? dflash2_->weights_bytes() : 0)) / 1e9;
    s.kv_cap_gb = static_cast<double>(kv_bytes_cap_ + (dflash2_ ? dflash2_->kv_bytes_cap() : 0)) / 1e9;
    const uint32_t total_pages = kv_pool_.max_pages();
    const uint32_t used_pages = kv_pool_.used_pages();
    s.kv_pages_total = total_pages;
    s.kv_pages_used = used_pages;
    s.kv_pages_cached = kv_pool_.cached_pages();
    s.kv_used_gb = total_pages ? static_cast<double>(kv_bytes_cap_) / 1e9 * (double(used_pages) / double(total_pages)) : 0.0;
    s.max_tokens_capacity = total_pages * PagedKvPool::kPageTokens;
    s.dflash2_enabled = use_dflash2_ ? 1 : 0;
    s.lora_enabled = (lora_ && lora_->active()) ? 1 : 0;
    std::snprintf(s.device_name, sizeof(s.device_name), "%s", ctx_.device_name().c_str());
    return s;
}

int Engine::alloc_slot() {
    for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
        if (!slots_[i].active) {
            slots_[i].active = true;
            slots_[i].tokens.clear();
            slots_[i].pages.clear();
            slots_[i].kv_len = 0;
            slots_[i].sealed_pages = 0;
            slots_[i].running_hash = 0;
            return i;
        }
    }
    return -1;
}

void Engine::free_slot(int slot_id) {
    if (slot_id < 0 || slot_id >= static_cast<int>(slots_.size())) return;
    auto& sl = slots_[slot_id];
    if (!sl.active) return;
    seal_completed_pages(slot_id);
    for (uint32_t pid : sl.pages) {
        kv_pool_.release_page(pid);
    }
    sl.pages.clear();
    sl.tokens.clear();
    sl.kv_len = 0;
    sl.sealed_pages = 0;
    sl.running_hash = 0;
    sl.active = false;
    if (dflash2_) dflash2_->reset_slot(slot_id);
}

bool Engine::ensure_kv_capacity(int slot_id, uint32_t target_kv_len) {
    auto& sl = slots_[slot_id];
    const uint32_t need_pages = (target_kv_len + PagedKvPool::kPageTokens - 1) / PagedKvPool::kPageTokens;
    while (sl.pages.size() < need_pages) {
        const uint32_t pid = kv_pool_.alloc_page();
        if (pid == UINT32_MAX) return false;
        sl.pages.push_back(pid);
    }
    return true;
}

uint32_t Engine::prepare_prompt(int slot_id, const int32_t* prompt_tokens, uint32_t n_prompt) {
    auto& sl = slots_[slot_id];
    sl.tokens.assign(prompt_tokens, prompt_tokens + n_prompt);
    sl.pages.clear();
    sl.kv_len = 0;
    sl.sealed_pages = 0;
    sl.running_hash = 0;

    if (use_dflash2_) return 0; // Draft KV starts empty until draft prefix cache is populated
    const uint32_t matched = kv_pool_.match_prefix(prompt_tokens, n_prompt, sl.pages);
    if (matched > 0) {
        const uint32_t n_blk = matched / PagedKvPool::kPageTokens;
        for (uint32_t b = 0; b < n_blk; ++b) {
            sl.running_hash = PagedKvPool::hash_block(sl.running_hash, prompt_tokens + b * PagedKvPool::kPageTokens);
        }
        sl.kv_len = matched;
        sl.sealed_pages = n_blk;
    }
    return matched;
}

void Engine::seal_completed_pages(int slot_id) {
    auto& sl = slots_[slot_id];
    const uint32_t full_pages = sl.kv_len / PagedKvPool::kPageTokens;
    while (sl.sealed_pages < full_pages && sl.sealed_pages < sl.pages.size() &&
           (sl.sealed_pages + 1) * PagedKvPool::kPageTokens <= sl.tokens.size()) {
        const uint32_t b = sl.sealed_pages;
        kv_pool_.seal_page(sl.pages[b], sl.running_hash, &sl.tokens[b * PagedKvPool::kPageTokens], sl.running_hash);
        ++sl.sealed_pages;
    }
}

bool Engine::prefill_slot_chunk(int slot_id, uint32_t max_chunk, bool is_final, int32_t* out_next_tok, std::string* err, float* out_logits_f32, bool capture_dflash) {
    auto& sl = slots_[slot_id];
    const uint32_t n_prompt = static_cast<uint32_t>(sl.tokens.size());
    if (sl.kv_len >= n_prompt) return true;
    const uint32_t pos = sl.kv_len;
    const uint32_t cnt = std::min(max_chunk, n_prompt - pos);
    if (!ensure_kv_capacity(slot_id, pos + cnt)) {
        if (err) *err = "KV pool exhausted";
        return false;
    }
    std::vector<uint32_t> dst_slots(cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
        const uint32_t p = pos + i;
        dst_slots[i] = (sl.pages[p / PagedKvPool::kPageTokens] << 5) | (p % PagedKvPool::kPageTokens);
    }
    sl.kv_len = pos + cnt;
    const uint32_t n_pages = (sl.kv_len + PagedKvPool::kPageTokens - 1) / PagedKvPool::kPageTokens;
    StepItem item{uint32_t(slot_id), sl.tokens.data() + pos, cnt, pos, sl.pages.data(), n_pages, sl.kv_len, dst_slots.data()};
    const bool at_end = is_final && (sl.kv_len == n_prompt);
    const bool need_tok = at_end && (out_logits_f32 == nullptr) && (out_next_tok != nullptr);
    float* logits_dst = at_end ? out_logits_f32 : nullptr;
    const bool do_cap = capture_dflash && use_dflash2_;
    if (!forward_batch({item}, false, need_tok ? out_next_tok : nullptr, logits_dst, nullptr, err, do_cap)) {
        return false;
    }
    if (do_cap) {
        if (!dflash2_->inject_captured(slot_id, pos, cnt, buf_dflash_cap_, 0, err)) {
            return false;
        }
    }
    seal_completed_pages(slot_id);
    return true;
}

bool Engine::decode_slots_step(
    const std::vector<int>& slot_ids,
    const std::vector<int32_t>& next_tokens,
    std::vector<int32_t>& out_tokens,
    StageProfile* prof,
    std::string* err,
    float* out_logits_f32,
    bool capture_dflash)
{
    const size_t C = slot_ids.size();
    out_tokens.resize(C);
    std::vector<uint32_t> dslots(C);
    std::vector<StepItem> items(C);
    for (size_t s = 0; s < C; ++s) {
        const int sid = slot_ids[s];
        auto& sl = slots_[sid];
        const uint32_t p = sl.kv_len;
        if (!ensure_kv_capacity(sid, p + 1)) {
            if (err) *err = "KV pool exhausted";
            return false;
        }
        sl.tokens.push_back(next_tokens[s]);
        sl.kv_len = p + 1;
        dslots[s] = (sl.pages[p / PagedKvPool::kPageTokens] << 5) | (p % PagedKvPool::kPageTokens);
        const uint32_t n_pages = (sl.kv_len + PagedKvPool::kPageTokens - 1) / PagedKvPool::kPageTokens;
        items[s] = StepItem{uint32_t(sid), &sl.tokens.back(), 1, p, sl.pages.data(), n_pages, sl.kv_len, &dslots[s]};
    }
    const bool do_cap = capture_dflash && use_dflash2_;
    if (!forward_batch(items, false, out_logits_f32 ? nullptr : out_tokens.data(), out_logits_f32, prof, err, do_cap)) {
        return false;
    }
    if (do_cap) {
        for (size_t s = 0; s < C; ++s) {
            const int sid = slot_ids[s];
            const uint32_t pos = slots_[sid].kv_len - 1;
            if (!dflash2_->inject_captured(sid, pos, 1, buf_dflash_cap_, uint32_t(s), err)) {
                return false;
            }
        }
    }
    for (int sid : slot_ids) seal_completed_pages(sid);
    return true;
}

bool Engine::decode_slots_dflash2_step(
    const std::vector<int>& slot_ids,
    const std::vector<int32_t>& anchor_tokens,
    std::vector<std::vector<int32_t>>& out_emitted_per_slot,
    StageProfile* prof,
    std::string* err)
{
    const size_t C = slot_ids.size();
    out_emitted_per_slot.assign(C, {});
    if (C == 0) return true;
    if (!use_dflash2_ || !dflash2_) {
        std::vector<int32_t> step_out;
        if (!decode_slots_step(slot_ids, anchor_tokens, step_out, prof, err)) return false;
        for (size_t s = 0; s < C; ++s) out_emitted_per_slot[s] = {step_out[s]};
        return true;
    }

    const uint32_t B = dflash2_->block_size();
    std::vector<std::vector<int32_t>> drafts;
    if (!dflash2_->draft_blocks(slot_ids, anchor_tokens, lm_head_, tok_embd_raw_, tok_embd_row_bytes_, drafts, err)) {
        return false;
    }

    std::vector<int32_t> vtoks(C * B);
    std::vector<uint32_t> vslots(C * B);
    std::vector<uint32_t> start_pos(C);
    std::vector<StepItem> items(C);

    for (size_t s = 0; s < C; ++s) {
        const int sid = slot_ids[s];
        auto& sl = slots_[sid];
        const uint32_t pos = sl.kv_len;
        start_pos[s] = pos;
        if (!ensure_kv_capacity(sid, pos + B)) {
            if (err) *err = "KV pool exhausted";
            return false;
        }
        vtoks[s * B + 0] = anchor_tokens[s];
        for (uint32_t i = 0; i + 1 < B; ++i) vtoks[s * B + 1 + i] = drafts[s][i];
        for (uint32_t i = 0; i < B; ++i) {
            const uint32_t p = pos + i;
            vslots[s * B + i] = (sl.pages[p / PagedKvPool::kPageTokens] << 5) | (p % PagedKvPool::kPageTokens);
        }
        sl.kv_len = pos + B;
        const uint32_t n_pages = (sl.kv_len + PagedKvPool::kPageTokens - 1) / PagedKvPool::kPageTokens;
        items[s] = StepItem{uint32_t(sid), &vtoks[s * B], B, pos, sl.pages.data(), n_pages, sl.kv_len, &vslots[s * B]};
    }

    std::vector<int32_t> vargmax(C * B);
    if (!forward_batch(items, true, vargmax.data(), nullptr, prof, err, true)) {
        return false;
    }

    for (size_t s = 0; s < C; ++s) {
        const int sid = slot_ids[s];
        auto& sl = slots_[sid];
        const uint32_t pos = start_pos[s];
        uint32_t n_match = 0;
        while (n_match < drafts[s].size() && drafts[s][n_match] == vargmax[s * B + n_match]) {
            ++n_match;
        }
        const uint32_t n_accept_kv = 1u + n_match;
        sl.kv_len = pos + n_accept_kv;
        for (uint32_t i = 0; i < n_accept_kv; ++i) sl.tokens.push_back(vtoks[s * B + i]);
        seal_completed_pages(sid);

        if (!dflash2_->inject_captured(sid, pos, n_accept_kv, buf_dflash_cap_, uint32_t(s * B), err)) {
            return false;
        }
        dflash2_->record_acceptance(sid, n_accept_kv);

        auto& em = out_emitted_per_slot[s];
        em.reserve(n_accept_kv);
        for (uint32_t k = 0; k < n_match; ++k) em.push_back(drafts[s][k]);
        em.push_back(vargmax[s * B + n_match]);
    }
    return true;
}

bool Engine::bench_batched(
    int concurrency,
    uint32_t prompt_len,
    uint32_t gen_len,
    double& out_pp_tok_s,
    double& out_agg_dec_tok_s,
    double& out_per_stream_tok_s,
    double& out_gpu_ms,
    double& out_phys_gb,
    std::string* err,
    double* out_mean_accept)
{
    if (out_mean_accept) *out_mean_accept = 1.0;
    std::vector<int> slots(concurrency);
    std::vector<int32_t> next_toks(concurrency);
    std::vector<int32_t> prompt(prompt_len);
    for (uint32_t i = 0; i < prompt_len; ++i) prompt[i] = 100 + int32_t(i % 30000);

    for (int s = 0; s < concurrency; ++s) {
        slots[s] = alloc_slot();
        if (slots[s] < 0) {
            for (int k = 0; k < s; ++k) free_slot(slots[k]);
            if (err) *err = "not enough sequence slots";
            return false;
        }
        prompt[0] = 50000 + s; // distinct prefix per stream
        prepare_prompt(slots[s], prompt.data(), prompt_len);
        const uint32_t b_pad = use_dflash2_ ? dflash2_->block_size() : 1u;
        if (!ensure_kv_capacity(slots[s], prompt_len + gen_len + b_pad)) {
            for (int k = 0; k <= s; ++k) free_slot(slots[k]);
            if (err) *err = "KV pool exhausted";
            return false;
        }
    }

    const double t_pp0 = now_s();
    for (int s = 0; s < concurrency; ++s) {
        while (slots_[slots[s]].kv_len < prompt_len) {
            if (!prefill_slot_chunk(slots[s], 1024, true, &next_toks[s], err)) {
                for (int sid : slots) free_slot(sid);
                return false;
            }
        }
    }
    const double pp_s = now_s() - t_pp0;
    out_pp_tok_s = double(size_t(concurrency) * prompt_len) / std::max(1e-6, pp_s);

    std::vector<int32_t> cur_toks = next_toks;
    StageProfile prof{};
    double gpu_sum = 0.0;
    uint64_t total_gen_toks = 0;
    uint64_t cycles = 0;
    const double t_dec0 = now_s();

    if (use_dflash2_ && uint32_t(concurrency) <= dflash2_max_batch_) {
        std::vector<uint32_t> gen_cnt(concurrency, 1); // anchor already counted as tok 0
        std::vector<std::vector<int32_t>> emitted;
        for (;;) {
            bool all_done = true;
            for (int s = 0; s < concurrency; ++s) {
                if (gen_cnt[s] < gen_len) { all_done = false; break; }
            }
            if (all_done) break;
            if (!decode_slots_dflash2_step(slots, cur_toks, emitted, &prof, err)) {
                for (int sid : slots) free_slot(sid);
                return false;
            }
            gpu_sum += prof.total_gpu_ms;
            ++cycles;
            for (int s = 0; s < concurrency; ++s) {
                if (gen_cnt[s] < gen_len) {
                    const uint32_t rem = gen_len - gen_cnt[s];
                    const uint32_t add = std::min<uint32_t>(rem, static_cast<uint32_t>(emitted[s].size()));
                    gen_cnt[s] += add;
                    total_gen_toks += add;
                }
                cur_toks[s] = emitted[s].back();
            }
        }
    } else {
        std::vector<int32_t> out_step;
        for (uint32_t step = 0; step + 1 < gen_len; ++step) {
            if (!decode_slots_step(slots, cur_toks, out_step, &prof, err)) {
                for (int sid : slots) free_slot(sid);
                return false;
            }
            gpu_sum += prof.total_gpu_ms;
            total_gen_toks += concurrency;
            ++cycles;
            cur_toks.swap(out_step);
        }
    }
    const double dec_s = now_s() - t_dec0;
    out_agg_dec_tok_s = double(total_gen_toks) / std::max(1e-6, dec_s);
    out_per_stream_tok_s = out_agg_dec_tok_s / double(concurrency);
    out_gpu_ms = cycles ? (gpu_sum / double(cycles)) : 0.0;
    if (out_mean_accept && cycles > 0) {
        *out_mean_accept = double(total_gen_toks) / double(size_t(concurrency) * cycles);
    }
    out_phys_gb = MetalContext::process_mem_stats().phys_footprint_gb;

    for (int sid : slots) free_slot(sid);
    return true;
}

bool Engine::forward_batch(
    const std::vector<StepItem>& items,
    bool compute_all_logits,
    int32_t* out_argmax,
    float* out_logits_f32,
    StageProfile* prof,
    std::string* err,
    bool capture_hidden,
    uint32_t* out_capture_stride)
{
    if (items.empty()) return true;

    const uint32_t n_seqs = static_cast<uint32_t>(items.size());
    uint32_t total_m = 0;
    bool all_single_tok = true;
    uint32_t total_pt = 0;
    uint32_t total_splits = 0;
    for (const auto& it : items) {
        total_m += it.n_tokens;
        if (it.n_tokens != 1) all_single_tok = false;
        total_pt += it.n_pages;
    }

    // Determine split counts for decode or small-M long-context verify items
    std::vector<uint32_t> seq_splits(n_seqs, 1);
    uint32_t max_n_q = 0;
    uint32_t max_kv_pgs = 0;
    for (const auto& it : items) {
        max_n_q = std::max(max_n_q, it.n_tokens);
        const uint32_t pgs = (it.kv_len + PagedKvPool::kPageTokens - 1) / PagedKvPool::kPageTokens;
        max_kv_pgs = std::max(max_kv_pgs, pgs);
    }
    if (all_single_tok) {
        const uint32_t target_tgs = 320u;
        const uint32_t cur_tgs = meta_.n_kv_heads * n_seqs;
        const uint32_t want_splits = std::max(1u, (target_tgs + cur_tgs - 1) / cur_tgs);
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const uint32_t pgs = (items[s].kv_len + PagedKvPool::kPageTokens - 1) / PagedKvPool::kPageTokens;
            uint32_t sp = 1;
            if (pgs > 1 && (want_splits > 1 || pgs >= 128u)) {
                sp = std::min<uint32_t>({pgs, std::max(want_splits, pgs / 64u), 32u});
                sp = std::max(1u, sp);
            }
            seq_splits[s] = sp;
            total_splits += sp;
        }
    } else if (n_seqs <= 4u && max_n_q <= 32u && max_kv_pgs >= 64u) {
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const uint32_t pgs = (items[s].kv_len + PagedKvPool::kPageTokens - 1) / PagedKvPool::kPageTokens;
            const uint32_t q_tiles = (items[s].n_tokens + 9u) / 10u;
            const uint32_t base_tgs = std::max(1u, meta_.n_kv_heads * q_tiles * n_seqs);
            const uint32_t want_sp = std::max(1u, (128u + base_tgs - 1u) / base_tgs);
            const uint32_t sp = (pgs >= 64u) ? std::min<uint32_t>({pgs, std::max(want_sp, pgs / 32u), 16u}) : 1u;
            seq_splits[s] = std::max(1u, sp);
            total_splits += items[s].n_tokens * seq_splits[s];
        }
    }

    ensure_scratch(total_m, std::max(1u, total_splits), std::max(1u, total_pt));

    // Populate metadata host->shared buffers
    auto* tok_p = static_cast<int32_t*>(buf_tok_ids_.contents);
    auto* pos_p = static_cast<int32_t*>(buf_positions_.contents);
    auto* dst_p = static_cast<uint32_t*>(buf_dst_slots_.contents);
    auto* pt_p = static_cast<uint32_t*>(buf_page_tables_.contents);
    auto* sd_p = static_cast<NbAttnSeqDesc*>(buf_seq_descs_.contents);

    uint32_t cur_m = 0;
    uint32_t cur_pt = 0;
    uint32_t cur_split = 0;
    uint32_t max_q_tiles = 1;
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto& it = items[s];
        for (uint32_t t = 0; t < it.n_tokens; ++t) {
            tok_p[cur_m + t] = it.tokens[t];
            pos_p[cur_m + t] = static_cast<int32_t>(it.pos_start + t);
            dst_p[cur_m + t] = it.dst_slots[t];
        }
        if (it.n_pages > 0) {
            std::memcpy(pt_p + cur_pt, it.page_table, it.n_pages * sizeof(uint32_t));
        }
        sd_p[s] = NbAttnSeqDesc{
            cur_m,
            it.n_tokens,
            it.kv_len,
            it.pos_start,
            cur_pt,
            seq_splits[s],
            cur_split,
            0xFFFFFFFFu
        };
        const uint32_t q_tiles = (it.n_tokens + 9u) / 10u;
        if (q_tiles > max_q_tiles) max_q_tiles = q_tiles;
        cur_m += it.n_tokens;
        cur_pt += it.n_pages;
        cur_split += (all_single_tok ? seq_splits[s] : (it.n_tokens * seq_splits[s]));
    }

    const uint32_t D = meta_.hidden_size;      // 3072
    const uint32_t Q_DIM = meta_.n_heads * meta_.head_dim; // 6144
    const uint32_t QKV_DIM = Q_DIM + 2 * meta_.n_kv_heads * meta_.head_dim; // 8192
    const uint32_t INTER = meta_.intermediate_size; // 10752
    const uint32_t n_logical = n_logical_layers();
    const float attn_scale = 1.0f / std::sqrt(float(meta_.head_dim));

    const bool do_capture = capture_hidden && dflash2_;
    const uint32_t n_cap_taps = do_capture ? static_cast<uint32_t>(dflash2_->target_layers().size()) : 0u;
    if (out_capture_stride) *out_capture_stride = n_cap_taps * D;
    if (do_capture && total_m > dflash_cap_max_m_) {
        dflash_cap_max_m_ = static_cast<uint32_t>(align_up(total_m, 64));
        buf_dflash_cap_ = ctx_.alloc_shared(size_t(dflash_cap_max_m_) * n_cap_taps * D * 2);
        if (!buf_dflash_cap_) {
            if (err) *err = "failed to allocate DFlash2 hidden capture buffer";
            return false;
        }
    }
    const bool use_lora = (lora_ && lora_->active());
    if (use_lora && total_m * lora_->max_rank() > lora_tmp_elems_) {
        lora_tmp_elems_ = static_cast<uint32_t>(align_up(size_t(total_m) * lora_->max_rank(), 256));
        buf_lora_tmp_ = ctx_.alloc_shared(size_t(lora_tmp_elems_) * 4);
    }

    @autoreleasepool {
        const double t_wall0 = now_s();
        id<MTLCommandBuffer> cb = [ctx_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        const bool do_stage_prof = (prof != nullptr) && profile_stages_;
        if (prof) *prof = StageProfile{};
        auto flush_stage = [&](double& accum) {
            if (!do_stage_prof) return;
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            accum += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            cb = [ctx_.queue() commandBuffer];
            enc = [cb computeCommandEncoder];
        };

        auto encode_linear = [&](const QuantMatrix& w, id<MTLBuffer> in_buf, size_t in_off,
                                 id<MTLBuffer> out_buf, size_t out_off,
                                 id<MTLBuffer> aux_buf, size_t aux_off,
                                 uint32_t m_rows, uint32_t epilogue,
                                 uint32_t out_stride, uint32_t out_col_off) {
            ctx_.encode_linear(enc, w, in_buf, in_off, out_buf, out_off, aux_buf, aux_off,
                               buf_gemm_part_, buf_gemm_cnt_, buf_dummy_, m_rows, epilogue, out_stride, out_col_off);
        };

        auto encode_rms = [&](id<MTLBuffer> x_buf, size_t x_off, id<MTLBuffer> w_buf, id<MTLBuffer> out_buf, size_t out_off, uint32_t rows) {
            NbRmsNormParams rp{rows, D, meta_.rms_norm_eps, 0};
            [enc setComputePipelineState:ctx_.pipeline("nb_rms_norm")];
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:buf_dummy_ offset:0 atIndex:1];
            [enc setBuffer:w_buf offset:0 atIndex:2];
            [enc setBuffer:out_buf offset:out_off atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };

        // 1. Token embedding lookup
        {
            NbEmbedParams ep{total_m, D, tok_embd_row_bytes_, 0};
            [enc setComputePipelineState:ctx_.pipeline("nb_embed_gather_q4k")];
            [enc setBuffer:tok_embd_raw_ offset:0 atIndex:0];
            [enc setBuffer:buf_tok_ids_ offset:0 atIndex:1];
            [enc setBuffer:buf_x_ offset:0 atIndex:2];
            [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(D / 256, total_m, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        if (do_stage_prof) flush_stage(prof->embed_ms);

        // 2. All 44 logical layers (22 physical x 2 loops)
        for (uint32_t loop_idx = 0; loop_idx < meta_.n_loops; ++loop_idx) {
            for (uint32_t phys = 0; phys < meta_.n_phys_layers; ++phys) {
                const uint32_t il = loop_idx * meta_.n_phys_layers + phys;
                const auto& lw = layers_[phys];

                if (do_capture) {
                    for (uint32_t ti = 0; ti < n_cap_taps; ++ti) {
                        if (dflash2_->target_layers()[ti] == il) {
                            NbDflashCaptureParams cp{total_m, D, ti, n_cap_taps};
                            [enc setComputePipelineState:ctx_.pipeline("nb_dflash2_capture_hidden")];
                            [enc setBuffer:buf_x_ offset:0 atIndex:0];
                            [enc setBuffer:buf_dflash_cap_ offset:0 atIndex:1];
                            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(D / 1024, total_m, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            break;
                        }
                    }
                }

                // 2a. Input RMSNorm
                encode_rms(buf_x_, 0, lw.attn_norm, buf_norm_, 0, total_m);
                if (do_stage_prof) flush_stage(prof->norm_ms);

                // 2b. QKV projection (into buf_qkv_ with row_stride=8192)
                if (lw.fused_qkv) {
                    encode_linear(lw.qkv, buf_norm_, 0, buf_qkv_, 0, nil, 0, total_m, NB_EP_NONE, QKV_DIM, 0);
                } else {
                    encode_linear(lw.qk, buf_norm_, 0, buf_qkv_, 0, nil, 0, total_m, NB_EP_NONE, QKV_DIM, 0);
                    encode_linear(lw.v_only, buf_norm_, 0, buf_qkv_, 0, nil, 0, total_m, NB_EP_NONE, QKV_DIM, Q_DIM + meta_.n_kv_heads * meta_.head_dim);
                }
                if (use_lora) {
                    lora_->encode_proj(ctx_, enc, il, phys, LORA_Q, buf_norm_, 0, buf_qkv_, 0, buf_lora_tmp_, total_m, QKV_DIM, 0);
                    lora_->encode_proj(ctx_, enc, il, phys, LORA_K, buf_norm_, 0, buf_qkv_, 0, buf_lora_tmp_, total_m, QKV_DIM, Q_DIM);
                    lora_->encode_proj(ctx_, enc, il, phys, LORA_V, buf_norm_, 0, buf_qkv_, 0, buf_lora_tmp_, total_m, QKV_DIM, Q_DIM + meta_.n_kv_heads * meta_.head_dim);
                }
                if (do_stage_prof) flush_stage(prof->qkv_ms);

                // 2c. NeoX RoPE on Q + RoPE & 4-bit KV store for K, V
                uint32_t max_sp = 1;
                for (uint32_t sp : seq_splits) max_sp = std::max(max_sp, sp);
                const bool use_prefill_v2 = (!all_single_tok && max_sp == 1u);
                const uint32_t q_packed_m = scratch_max_m_ + 32u;
                {
                    NbRopeKvParams rkp{
                        total_m, meta_.n_heads, meta_.n_kv_heads, meta_.head_dim,
                        meta_.rope_theta, kv_fmt_, il, n_logical, QKV_DIM,
                        use_prefill_v2 ? q_packed_m : QKV_DIM
                    };
                    if (use_prefill_v2) {
                        [enc setComputePipelineState:ctx_.pipeline("nb_rope_q_pack")];
                        [enc setBuffer:buf_qkv_ offset:0 atIndex:0];
                        [enc setBuffer:buf_positions_ offset:0 atIndex:1];
                        [enc setBuffer:buf_q_packed_ offset:0 atIndex:2];
                        [enc setBytes:&rkp length:sizeof(rkp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(meta_.n_heads, total_m, 1) threadsPerThreadgroup:MTLSizeMake(meta_.head_dim / 2, 1, 1)];
                    } else {
                        [enc setComputePipelineState:ctx_.pipeline("nb_rope_q")];
                        [enc setBuffer:buf_qkv_ offset:0 atIndex:0];
                        [enc setBuffer:buf_positions_ offset:0 atIndex:1];
                        [enc setBytes:&rkp length:sizeof(rkp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(meta_.n_heads, total_m, 1) threadsPerThreadgroup:MTLSizeMake(meta_.head_dim / 2, 1, 1)];
                    }

                    rkp.kv_row_stride = QKV_DIM;
                    [enc setComputePipelineState:ctx_.pipeline("nb_rope_kv_store")];
                    [enc setBuffer:buf_qkv_ offset:(size_t(Q_DIM) * 2) atIndex:0];
                    [enc setBuffer:buf_qkv_ offset:(size_t(Q_DIM + meta_.n_kv_heads * meta_.head_dim) * 2) atIndex:1];
                    [enc setBuffer:buf_positions_ offset:0 atIndex:2];
                    [enc setBuffer:buf_dst_slots_ offset:0 atIndex:3];
                    [enc setBuffer:kv_k_pool_ offset:0 atIndex:4];
                    [enc setBuffer:kv_v_pool_ offset:0 atIndex:5];
                    [enc setBytes:&rkp length:sizeof(rkp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(meta_.n_kv_heads, total_m, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                if (do_stage_prof) flush_stage(prof->rope_kv_ms);

                // 2d. Paged Attention
                {
                    NbAttnDecodeParams adp{
                        n_seqs, meta_.n_heads, meta_.n_kv_heads, meta_.head_dim,
                        kv_fmt_, il, n_logical, 32, attn_scale, QKV_DIM
                    };
                    if (all_single_tok) {
                        [enc setComputePipelineState:ctx_.pipeline("nb_attn_decode_nax")];
                        [enc setBuffer:buf_qkv_ offset:0 atIndex:0];
                        [enc setBuffer:kv_k_pool_ offset:0 atIndex:1];
                        [enc setBuffer:kv_v_pool_ offset:0 atIndex:2];
                        [enc setBuffer:buf_page_tables_ offset:0 atIndex:3];
                        [enc setBuffer:buf_seq_descs_ offset:0 atIndex:4];
                        [enc setBuffer:buf_attn_part_ offset:0 atIndex:5];
                        [enc setBuffer:buf_attn_stat_ offset:0 atIndex:6];
                        [enc setBuffer:buf_attn_out_ offset:0 atIndex:7];
                        [enc setBytes:&adp length:sizeof(adp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(meta_.n_kv_heads, max_sp, n_seqs) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        if (max_sp > 1) {
                            [enc setComputePipelineState:ctx_.pipeline("nb_attn_decode_reduce")];
                            [enc setBuffer:buf_attn_part_ offset:0 atIndex:0];
                            [enc setBuffer:buf_attn_stat_ offset:0 atIndex:1];
                            [enc setBuffer:buf_seq_descs_ offset:0 atIndex:2];
                            [enc setBuffer:buf_attn_out_ offset:0 atIndex:3];
                            [enc setBytes:&adp length:sizeof(adp) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(meta_.n_heads, n_seqs, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    } else if (max_sp > 1u) {
                        [enc setComputePipelineState:ctx_.pipeline("nb_attn_nax_verify_split")];
                        [enc setBuffer:buf_qkv_ offset:0 atIndex:0];
                        [enc setBuffer:kv_k_pool_ offset:0 atIndex:1];
                        [enc setBuffer:kv_v_pool_ offset:0 atIndex:2];
                        [enc setBuffer:buf_page_tables_ offset:0 atIndex:3];
                        [enc setBuffer:buf_seq_descs_ offset:0 atIndex:4];
                        [enc setBuffer:buf_dummy_ offset:0 atIndex:5];
                        [enc setBuffer:buf_attn_part_ offset:0 atIndex:6];
                        [enc setBuffer:buf_attn_stat_ offset:0 atIndex:7];
                        [enc setBytes:&adp length:sizeof(adp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(meta_.n_kv_heads * max_q_tiles, max_sp, n_seqs) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:ctx_.pipeline("nb_attn_nax_verify_reduce")];
                        [enc setBuffer:buf_attn_part_ offset:0 atIndex:0];
                        [enc setBuffer:buf_attn_stat_ offset:0 atIndex:1];
                        [enc setBuffer:buf_seq_descs_ offset:0 atIndex:2];
                        [enc setBuffer:buf_attn_out_ offset:0 atIndex:3];
                        [enc setBytes:&adp length:sizeof(adp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(meta_.n_heads, max_n_q, n_seqs) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (use_prefill_v2) {
                        const uint32_t q_tiles_v2 = (max_n_q + 9u) / 10u;
                        adp.q_row_stride = q_packed_m;
                        [enc setComputePipelineState:ctx_.pipeline("nb_attn_nax_prefill_v2_m64")];
                        [enc setBuffer:buf_q_packed_ offset:0 atIndex:0];
                        [enc setBuffer:kv_k_pool_ offset:0 atIndex:1];
                        [enc setBuffer:kv_v_pool_ offset:0 atIndex:2];
                        [enc setBuffer:buf_page_tables_ offset:0 atIndex:3];
                        [enc setBuffer:buf_seq_descs_ offset:0 atIndex:4];
                        [enc setBuffer:buf_dummy_ offset:0 atIndex:5];
                        [enc setBuffer:buf_attn_out_ offset:0 atIndex:6];
                        [enc setBytes:&adp length:sizeof(adp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(meta_.n_kv_heads, q_tiles_v2, n_seqs) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:ctx_.pipeline("nb_attn_nax_prefill_verify")];
                        [enc setBuffer:buf_qkv_ offset:0 atIndex:0];
                        [enc setBuffer:kv_k_pool_ offset:0 atIndex:1];
                        [enc setBuffer:kv_v_pool_ offset:0 atIndex:2];
                        [enc setBuffer:buf_page_tables_ offset:0 atIndex:3];
                        [enc setBuffer:buf_seq_descs_ offset:0 atIndex:4];
                        [enc setBuffer:buf_dummy_ offset:0 atIndex:5];
                        [enc setBuffer:buf_attn_out_ offset:0 atIndex:6];
                        [enc setBytes:&adp length:sizeof(adp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(meta_.n_kv_heads, max_q_tiles, n_seqs) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
                if (do_stage_prof) flush_stage(prof->attn_ms);

                // Last-layer prefill tail optimization: when n_seqs == 1 and only last-token logits needed,
                // run o_proj + FFN only for the final token row (total_m - 1).
                uint32_t tail_m = total_m;
                size_t x_off = 0, ao_off = 0;
                if (il == n_logical - 1 && !compute_all_logits && n_seqs == 1 && total_m > 1) {
                    tail_m = 1;
                    x_off = size_t(total_m - 1) * D * 2;
                    ao_off = size_t(total_m - 1) * Q_DIM * 2;
                }

                // 2e. O projection + residual add into x
                encode_linear(lw.o_proj, buf_attn_out_, ao_off, buf_x_, x_off, buf_x_, x_off, tail_m, NB_EP_RESIDUAL, D, 0);
                if (use_lora) {
                    lora_->encode_proj(ctx_, enc, il, phys, LORA_O, buf_attn_out_, ao_off, buf_x_, x_off, buf_lora_tmp_, tail_m, D, 0);
                }
                if (do_stage_prof) flush_stage(prof->o_proj_ms);

                // 2f. FFN RMSNorm
                encode_rms(buf_x_, x_off, lw.ffn_norm, buf_norm_, 0, tail_m);
                if (do_stage_prof) flush_stage(prof->norm_ms);

                // 2g. Gate + Up + SwiGLU
                if (use_lora && lora_->has_ffn_gate_or_up(il, phys)) {
                    encode_linear(lw.gate, buf_norm_, 0, buf_ffn_gate_, 0, nil, 0, tail_m, NB_EP_NONE, INTER, 0);
                    lora_->encode_proj(ctx_, enc, il, phys, LORA_GATE, buf_norm_, 0, buf_ffn_gate_, 0, buf_lora_tmp_, tail_m, INTER, 0);
                    encode_linear(lw.up, buf_norm_, 0, buf_ffn_act_, 0, nil, 0, tail_m, NB_EP_NONE, INTER, 0);
                    lora_->encode_proj(ctx_, enc, il, phys, LORA_UP, buf_norm_, 0, buf_ffn_act_, 0, buf_lora_tmp_, tail_m, INTER, 0);
                    const uint32_t cnt = tail_m * INTER;
                    [enc setComputePipelineState:ctx_.pipeline("nb_swiglu_mul")];
                    [enc setBuffer:buf_ffn_gate_ offset:0 atIndex:0];
                    [enc setBuffer:buf_ffn_act_ offset:0 atIndex:1];
                    [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((cnt + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (tail_m <= 2) {
                    const uint32_t splits = 1u;
                    NbGemvParams gp{lw.gate.fmt, INTER, D, splits, NB_EP_NONE, INTER, 0, tail_m};
                    [enc setComputePipelineState:ctx_.pipeline(tail_m == 1 ? "nb_gemv_gate_up_m1" : "nb_gemv_gate_up_m2")];
                    [enc setBuffer:buf_norm_ offset:0 atIndex:0];
                    [enc setBuffer:lw.gate.w0 offset:0 atIndex:1];
                    [enc setBuffer:lw.gate.w1 offset:0 atIndex:2];
                    [enc setBuffer:lw.gate.meta offset:0 atIndex:3];
                    [enc setBuffer:lw.up.w0 offset:0 atIndex:4];
                    [enc setBuffer:lw.up.w1 offset:0 atIndex:5];
                    [enc setBuffer:lw.up.meta offset:0 atIndex:6];
                    [enc setBuffer:buf_ffn_act_ offset:0 atIndex:7];
                    [enc setBuffer:buf_gemm_part_ offset:0 atIndex:8];
                    [enc setBuffer:buf_gemm_cnt_ offset:0 atIndex:9];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(INTER / 32, splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (tail_m > 16u && tail_m <= 32u && lw.gate.fmt == lw.up.fmt) {
                    const uint32_t row_tiles = 1u;
                    const uint32_t col_tiles = INTER / 32u;
                    NbGemmNaxParams np{lw.gate.fmt, INTER, D, tail_m, 1u, NB_EP_NONE, INTER, 0u, col_tiles, row_tiles};
                    [enc setComputePipelineState:ctx_.pipeline("nb_gemm_nax_gate_up_m32")];
                    [enc setBuffer:buf_norm_ offset:0 atIndex:0];
                    [enc setBuffer:lw.gate.w0 offset:0 atIndex:1];
                    [enc setBuffer:lw.gate.w1 offset:0 atIndex:2];
                    [enc setBuffer:lw.gate.meta offset:0 atIndex:3];
                    [enc setBuffer:lw.up.w0 offset:0 atIndex:4];
                    [enc setBuffer:lw.up.w1 offset:0 atIndex:5];
                    [enc setBuffer:lw.up.meta offset:0 atIndex:6];
                    [enc setBuffer:buf_ffn_act_ offset:0 atIndex:7];
                    [enc setBytes:&np length:sizeof(np) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(col_tiles, 1, row_tiles) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    encode_linear(lw.gate, buf_norm_, 0, buf_ffn_gate_, 0, nil, 0, tail_m, NB_EP_NONE, INTER, 0);
                    encode_linear(lw.up, buf_norm_, 0, buf_ffn_act_, 0, buf_ffn_gate_, 0, tail_m, NB_EP_SILU_MUL, INTER, 0);
                }

                // 2h. Down projection + residual add into x
                encode_linear(lw.down, buf_ffn_act_, 0, buf_x_, x_off, buf_x_, x_off, tail_m, NB_EP_RESIDUAL, D, 0);
                if (use_lora) {
                    lora_->encode_proj(ctx_, enc, il, phys, LORA_DOWN, buf_ffn_act_, 0, buf_x_, x_off, buf_lora_tmp_, tail_m, D, 0);
                }
                if (do_stage_prof) flush_stage(prof->ffn_ms);
            }

            // Inter-loop RMSNorm between Loop 0 and Loop 1
            if (loop_idx + 1 < meta_.n_loops && !meta_.skip_loop_final_norm) {
                encode_rms(buf_x_, 0, output_norm_, buf_x_, 0, total_m);
                if (do_stage_prof) flush_stage(prof->norm_ms);
            }
        }

        // 3. Final norm + LM head
        uint32_t lm_rows = total_m;
        size_t final_x_off = 0;
        if (!compute_all_logits && n_seqs == 1 && total_m > 1) {
            lm_rows = 1;
            final_x_off = size_t(total_m - 1) * D * 2;
        }
        encode_rms(buf_x_, final_x_off, output_norm_, buf_norm_, 0, lm_rows);
        if (do_stage_prof) flush_stage(prof->norm_ms);
        encode_linear(lm_head_, buf_norm_, 0, buf_logits_, 0, nil, 0, lm_rows, NB_EP_NONE, meta_.vocab_size, 0);
        if (do_stage_prof) flush_stage(prof->lm_head_ms);

        // 4. Optional GPU 2-stage Argmax
        if (out_argmax) {
            NbArgmaxParams ap{lm_rows, meta_.vocab_size, 0, 0};
            [enc setComputePipelineState:ctx_.pipeline("nb_argmax_stage1_bf16")];
            [enc setBuffer:buf_logits_ offset:0 atIndex:0];
            [enc setBuffer:buf_argmax_vals_ offset:0 atIndex:1];
            [enc setBuffer:buf_argmax_idxs_ offset:0 atIndex:2];
            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(256, lm_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx_.pipeline("nb_argmax_stage2")];
            [enc setBuffer:buf_argmax_vals_ offset:0 atIndex:0];
            [enc setBuffer:buf_argmax_idxs_ offset:0 atIndex:1];
            [enc setBuffer:buf_argmax_out_ offset:0 atIndex:2];
            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(lm_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (do_stage_prof) flush_stage(prof->argmax_ms);
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const double t_wall1 = now_s();

        if (cb.status != MTLCommandBufferStatusCompleted) {
            if (err) {
                *err = std::string("Metal command buffer failed: ") +
                       (cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            }
            return false;
        }

        if (prof) {
            prof->total_wall_ms = (t_wall1 - t_wall0) * 1000.0;
            if (do_stage_prof) {
                prof->total_gpu_ms = prof->embed_ms + prof->norm_ms + prof->qkv_ms + prof->rope_kv_ms +
                                     prof->attn_ms + prof->o_proj_ms + prof->ffn_ms + prof->lm_head_ms + prof->argmax_ms;
            } else {
                prof->total_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
        }

        if (out_argmax) {
            const auto* am = static_cast<const int32_t*>(buf_argmax_out_.contents);
            if (compute_all_logits) {
                for (uint32_t r = 0; r < total_m; ++r) {
                    out_argmax[r] = am[r];
                }
            } else {
                for (uint32_t s = 0; s < n_seqs; ++s) {
                    const uint32_t row = (n_seqs == 1) ? 0 : (sd_p[s].q_row_offset + items[s].n_tokens - 1);
                    out_argmax[s] = am[row];
                }
            }
        }

        if (out_logits_f32) {
            const auto* lp = static_cast<const uint16_t*>(buf_logits_.contents);
            const uint32_t V = meta_.vocab_size;
            if (compute_all_logits) {
                const size_t n_elems = size_t(total_m) * V;
                for (size_t i = 0; i < n_elems; ++i) out_logits_f32[i] = bf16_to_f32(lp[i]);
            } else {
                for (uint32_t s = 0; s < n_seqs; ++s) {
                    const uint32_t row = (n_seqs == 1) ? 0 : (sd_p[s].q_row_offset + items[s].n_tokens - 1);
                    const uint16_t* src = lp + size_t(row) * V;
                    float* dst = out_logits_f32 + size_t(s) * V;
                    for (uint32_t v = 0; v < V; ++v) dst[v] = bf16_to_f32(src[v]);
                }
            }
        }
    }
    return true;
}

bool Engine::generate_greedy(
    const int32_t* prompt_tokens,
    uint32_t n_prompt,
    uint32_t max_tokens,
    std::vector<int32_t>& out_tokens,
    double* out_prefill_s,
    double* out_decode_s,
    StageProfile* last_decode_prof,
    std::string* err,
    double* out_mean_accept)
{
    out_tokens.clear();
    if (out_mean_accept) *out_mean_accept = 1.0;
    const int slot = alloc_slot();
    if (slot < 0) {
        if (err) *err = "no free sequence slots";
        return false;
    }

    auto& sl = slots_[slot];
    const double t0 = now_s();
    const uint32_t matched = prepare_prompt(slot, prompt_tokens, n_prompt);
    const uint32_t b_pad = use_dflash2_ ? dflash2_->block_size() : 1u;
    if (!ensure_kv_capacity(slot, n_prompt + max_tokens + b_pad)) {
        free_slot(slot);
        if (err) *err = "KV pool exhausted";
        return false;
    }

    const uint32_t chunk_sz = 1024;
    int32_t next_tok = 0;
    std::vector<uint32_t> dst_slots;
    for (uint32_t pos = matched; pos < n_prompt; pos += chunk_sz) {
        const uint32_t cnt = std::min(chunk_sz, n_prompt - pos);
        dst_slots.resize(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t p = pos + i;
            dst_slots[i] = (sl.pages[p / PagedKvPool::kPageTokens] << 5) | (p % PagedKvPool::kPageTokens);
        }
        sl.kv_len = pos + cnt;
        const uint32_t n_pages = (sl.kv_len + PagedKvPool::kPageTokens - 1) / PagedKvPool::kPageTokens;
        StepItem item{uint32_t(slot), prompt_tokens + pos, cnt, pos, sl.pages.data(), n_pages, sl.kv_len, dst_slots.data()};
        const bool is_last_chunk = (pos + cnt == n_prompt);
        if (!forward_batch({item}, false, is_last_chunk ? &next_tok : nullptr, nullptr, nullptr, err, use_dflash2_)) {
            free_slot(slot);
            return false;
        }
        if (use_dflash2_) {
            if (!dflash2_->inject_captured(slot, pos, cnt, buf_dflash_cap_, 0, err)) {
                free_slot(slot);
                return false;
            }
        }
        seal_completed_pages(slot);
    }
    const double t_prefill_end = now_s();
    if (out_prefill_s) *out_prefill_s = t_prefill_end - t0;

    const double t_dec0 = now_s();
    uint64_t total_accepts = 0;
    uint64_t n_cycles = 0;
    const int32_t eos = static_cast<int32_t>(meta_.eos_token_id);

    if (!use_dflash2_) {
        for (uint32_t step = 0; step < max_tokens; ++step) {
            if (next_tok == eos) break;
            out_tokens.push_back(next_tok);
            if (step + 1 >= max_tokens) break;

            const uint32_t p = sl.kv_len;
            sl.tokens.push_back(next_tok);
            sl.kv_len = p + 1;
            const uint32_t dslot = (sl.pages[p / PagedKvPool::kPageTokens] << 5) | (p % PagedKvPool::kPageTokens);
            const uint32_t n_pages = (sl.kv_len + PagedKvPool::kPageTokens - 1) / PagedKvPool::kPageTokens;
            StepItem item{uint32_t(slot), &out_tokens.back(), 1, p, sl.pages.data(), n_pages, sl.kv_len, &dslot};
            if (!forward_batch({item}, false, &next_tok, nullptr, last_decode_prof, err)) {
                free_slot(slot);
                return false;
            }
            seal_completed_pages(slot);
            ++total_accepts;
            ++n_cycles;
        }
    } else {
        const uint32_t B = dflash2_->block_size();
        std::vector<std::vector<int32_t>> drafts;
        std::vector<int32_t> vtoks(B);
        std::vector<uint32_t> vslots(B);
        std::vector<int32_t> vargmax(B);
        while (out_tokens.size() < max_tokens) {
            if (next_tok == eos) break;
            out_tokens.push_back(next_tok);
            if (out_tokens.size() >= max_tokens) break;

            const uint32_t pos = sl.kv_len;
            if (!ensure_kv_capacity(slot, pos + B)) {
                free_slot(slot);
                if (err) *err = "KV pool exhausted";
                return false;
            }

            if (dflash2_->should_draft(slot)) {
                if (!dflash2_->draft_blocks({slot}, {next_tok}, lm_head_, tok_embd_raw_, tok_embd_row_bytes_, drafts, err)) {
                    free_slot(slot);
                    return false;
                }
                vtoks[0] = next_tok;
                for (uint32_t i = 0; i + 1 < B; ++i) vtoks[1 + i] = drafts[0][i];
                for (uint32_t i = 0; i < B; ++i) {
                    const uint32_t p = pos + i;
                    vslots[i] = (sl.pages[p / PagedKvPool::kPageTokens] << 5) | (p % PagedKvPool::kPageTokens);
                }
                sl.kv_len = pos + B;
                const uint32_t n_pages = (sl.kv_len + PagedKvPool::kPageTokens - 1) / PagedKvPool::kPageTokens;
                StepItem item{uint32_t(slot), vtoks.data(), B, pos, sl.pages.data(), n_pages, sl.kv_len, vslots.data()};
                if (!forward_batch({item}, true, vargmax.data(), nullptr, last_decode_prof, err, true)) {
                    free_slot(slot);
                    return false;
                }

                uint32_t n_match = 0;
                while (n_match < drafts[0].size() && drafts[0][n_match] == vargmax[n_match]) {
                    ++n_match;
                }
                const uint32_t n_accept_kv = 1u + n_match;
                sl.kv_len = pos + n_accept_kv;
                for (uint32_t i = 0; i < n_accept_kv; ++i) sl.tokens.push_back(vtoks[i]);
                seal_completed_pages(slot);
                if (!dflash2_->inject_captured(slot, pos, n_accept_kv, buf_dflash_cap_, 0, err)) {
                    free_slot(slot);
                    return false;
                }
                dflash2_->record_acceptance(slot, n_accept_kv);
                total_accepts += n_accept_kv;
                ++n_cycles;

                bool hit_eos = false;
                for (uint32_t k = 0; k < n_match; ++k) {
                    if (out_tokens.size() >= max_tokens) break;
                    if (drafts[0][k] == eos) { hit_eos = true; break; }
                    out_tokens.push_back(drafts[0][k]);
                }
                if (hit_eos || out_tokens.size() >= max_tokens) break;
                next_tok = vargmax[n_match];
            } else {
                sl.tokens.push_back(next_tok);
                sl.kv_len = pos + 1;
                const uint32_t dslot = (sl.pages[pos / PagedKvPool::kPageTokens] << 5) | (pos % PagedKvPool::kPageTokens);
                const uint32_t n_pages = (sl.kv_len + PagedKvPool::kPageTokens - 1) / PagedKvPool::kPageTokens;
                StepItem item{uint32_t(slot), &sl.tokens.back(), 1, pos, sl.pages.data(), n_pages, sl.kv_len, &dslot};
                if (!forward_batch({item}, false, &next_tok, nullptr, last_decode_prof, err, true)) {
                    free_slot(slot);
                    return false;
                }
                seal_completed_pages(slot);
                if (!dflash2_->inject_captured(slot, pos, 1, buf_dflash_cap_, 0, err)) {
                    free_slot(slot);
                    return false;
                }
                total_accepts += 1;
                ++n_cycles;
            }
        }
    }
    const double t_dec1 = now_s();
    if (out_decode_s) *out_decode_s = t_dec1 - t_dec0;
    if (out_mean_accept && n_cycles > 0) *out_mean_accept = double(total_accepts) / double(n_cycles);

    free_slot(slot);
    return true;
}

bool Engine::eval_ppl(
    const int32_t* tokens,
    size_t n_tokens,
    uint32_t ctx_len,
    double& out_ppl,
    double& out_tok_s,
    std::string* err)
{
    if (n_tokens < ctx_len) {
        if (err) *err = "not enough tokens for PPL evaluation";
        return false;
    }
    const uint32_t V = meta_.vocab_size;
    std::vector<float> logits(size_t(ctx_len) * V);
    std::vector<uint32_t> dst_slots(ctx_len);

    double total_nll = 0.0;
    size_t total_pred = 0;
    const size_t n_chunks = n_tokens / ctx_len;
    const double t0 = now_s();

    for (size_t c = 0; c < n_chunks; ++c) {
        const int slot = alloc_slot();
        if (slot < 0) { if (err) *err = "no slot"; return false; }
        auto& sl = slots_[slot];
        if (!ensure_kv_capacity(slot, ctx_len)) { free_slot(slot); if (err) *err = "no KV"; return false; }

        const int32_t* chunk = tokens + c * ctx_len;
        for (uint32_t i = 0; i < ctx_len; ++i) {
            dst_slots[i] = (sl.pages[i / PagedKvPool::kPageTokens] << 5) | (i % PagedKvPool::kPageTokens);
        }
        sl.kv_len = ctx_len;
        const uint32_t n_pages = (ctx_len + PagedKvPool::kPageTokens - 1) / PagedKvPool::kPageTokens;
        StepItem item{uint32_t(slot), chunk, ctx_len, 0, sl.pages.data(), n_pages, ctx_len, dst_slots.data()};
        if (!forward_batch({item}, true, nullptr, logits.data(), nullptr, err)) {
            free_slot(slot);
            return false;
        }
        free_slot(slot);

        // Compute exact log-softmax NLL over second half [ctx_len/2 .. ctx_len-1], matching llama-perplexity!
        const uint32_t start_pos = ctx_len / 2;
        for (uint32_t pos = start_pos; pos + 1 < ctx_len; ++pos) {
            const float* row = logits.data() + size_t(pos) * V;
            float mx = row[0];
            for (uint32_t v = 1; v < V; ++v) {
                if (row[v] > mx) mx = row[v];
            }
            double sum_exp = 0.0;
            for (uint32_t v = 0; v < V; ++v) {
                sum_exp += std::exp(double(row[v] - mx));
            }
            const int32_t target = chunk[pos + 1];
            const double log_prob = double(row[target] - mx) - std::log(sum_exp);
            total_nll -= log_prob;
            ++total_pred;
        }
    }
    const double dt = now_s() - t0;
    out_ppl = std::exp(total_nll / double(total_pred));
    out_tok_s = double(n_chunks * ctx_len) / std::max(1e-6, dt);
    return true;
}

} // namespace nb
