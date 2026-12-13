#import "engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static bool is_stop_tok(int32_t tid, uint32_t eos_id, const std::vector<int32_t>& extra_stops) {
    if (tid == static_cast<int32_t>(eos_id) || tid == 166102) return true;
    for (int32_t st : extra_stops) {
        if (tid == st) return true;
    }
    return false;
}

static int32_t sample_logits(
    const float* logits,
    uint32_t vocab_size,
    float temperature,
    float top_p,
    std::mt19937& rng)
{
    if (temperature <= 1e-5f) {
        uint32_t best = 0;
        float mx = logits[0];
        for (uint32_t v = 1; v < vocab_size; ++v) {
            if (logits[v] > mx) {
                mx = logits[v];
                best = v;
            }
        }
        return static_cast<int32_t>(best);
    }

    const float inv_t = 1.0f / temperature;
    float mx = logits[0];
    for (uint32_t v = 1; v < vocab_size; ++v) {
        if (logits[v] > mx) mx = logits[v];
    }

    // First pass: sum exp((l - mx) / temp) and retain significant candidates to avoid sorting 166K elements
    double sum_exp = 0.0;
    std::vector<std::pair<float, int32_t>> cands;
    cands.reserve(256);
    const float cutoff = mx - 16.0f * temperature; // exp(-16) ~ 1.1e-7
    for (uint32_t v = 0; v < vocab_size; ++v) {
        const float lv = logits[v];
        if (lv < cutoff) continue;
        const float p = std::exp((lv - mx) * inv_t);
        sum_exp += p;
        cands.emplace_back(p, static_cast<int32_t>(v));
    }
    if (cands.empty() || sum_exp <= 0.0) {
        return 0;
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    const double limit = std::clamp<double>(top_p, 1e-4, 1.0) * sum_exp;
    double cum = 0.0;
    size_t keep = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
        cum += cands[i].first;
        keep = i + 1;
        if (cum >= limit) break;
    }

    std::uniform_real_distribution<double> udist(0.0, cum);
    double r = udist(rng);
    for (size_t i = 0; i < keep; ++i) {
        r -= cands[i].first;
        if (r <= 0.0) return cands[i].second;
    }
    return cands[keep - 1].second;
}

struct GenRequest {
    std::vector<int32_t> prompt_tokens;
    int32_t max_tokens = 8192;
    float temperature = 0.0f;
    float top_p = 0.95f;
    int32_t thinking_budget = 0;
    std::vector<int32_t> stop_tokens;
    NbTokenCallback cb = nullptr;
    void* user_data = nullptr;

    int slot = -1;
    int32_t pending_tok = 0;
    int32_t n_gen = 0;
    bool prefill_done = false;
    bool dflash_synced = false;
    bool seen_end_think = false;
    double t_submit = 0.0;
    double t_prefill_end = 0.0;
    double t_dec0 = 0.0;

    int status = 0;
    std::string err;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
};

struct LoraCmd {
    std::string dir;
    bool ok = false;
    std::string err;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
};

} // namespace

struct NbEngineHandle {
    nb::Engine engine;
    std::mutex queue_mu;
    std::condition_variable queue_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::deque<std::shared_ptr<LoraCmd>> lora_cmds;
    bool stop = false;
    std::thread worker;

    void scheduler_loop();
};

void NbEngineHandle::scheduler_loop() {
    std::vector<std::shared_ptr<GenRequest>> active;
    std::mt19937 rng(0x5A17C0DEu);
    std::vector<float> logits_buf;
    const uint32_t V = engine.meta().vocab_size;
    const uint32_t eos_id = engine.meta().eos_token_id;
    constexpr int32_t kEndThinkTok = 166104; // </think>
    static const int32_t kCloseThinkSeq[5] = {152343, 13, 166104, 13, 13}; // \n</think>\n\n

    auto finish_req = [&](const std::shared_ptr<GenRequest>& req, int status, const std::string& err_msg) {
        if (req->slot >= 0) {
            engine.free_slot(req->slot);
            req->slot = -1;
        }
        const double prefill_s = (req->t_prefill_end > 0.0) ? (req->t_prefill_end - req->t_submit) : (now_s() - req->t_submit);
        const double decode_s = (req->t_dec0 > 0.0) ? (now_s() - req->t_dec0) : 0.0;
        if (req->cb) {
            req->cb(-1, 1, prefill_s, decode_s, static_cast<int32_t>(req->prompt_tokens.size()), req->n_gen, req->user_data);
        }
        {
            std::lock_guard<std::mutex> lk(req->mu);
            req->status = status;
            req->err = err_msg;
            req->done = true;
        }
        req->cv.notify_all();
    };

    auto accept_emitted_token = [&](const std::shared_ptr<GenRequest>& req, int32_t tid) -> bool {
        if (is_stop_tok(tid, eos_id, req->stop_tokens)) {
            finish_req(req, 0, "");
            return false;
        }
        if (tid == kEndThinkTok) {
            req->seen_end_think = true;
        }
        req->n_gen += 1;
        req->pending_tok = tid;
        const double now = now_s();
        if (req->t_dec0 <= 0.0) req->t_dec0 = req->t_prefill_end;
        const double prefill_s = req->t_prefill_end - req->t_submit;
        const double decode_s = std::max(0.0, now - req->t_dec0);
        if (req->cb) {
            req->cb(tid, 0, prefill_s, decode_s, static_cast<int32_t>(req->prompt_tokens.size()), req->n_gen, req->user_data);
        }
        if (req->n_gen >= req->max_tokens) {
            finish_req(req, 0, "");
            return false;
        }
        return true;
    };

    for (;;) {
        std::deque<std::shared_ptr<LoraCmd>> cur_lora;
        {
            std::unique_lock<std::mutex> lk(queue_mu);
            while (!stop && active.empty() && pending.empty() && lora_cmds.empty()) {
                queue_cv.wait(lk);
            }
            if (stop && active.empty() && pending.empty()) break;
            cur_lora.swap(lora_cmds);
            while (!pending.empty()) {
                const int slot = engine.alloc_slot();
                if (slot < 0) break;
                auto req = pending.front();
                pending.pop_front();
                req->slot = slot;
                req->dflash_synced = engine.use_dflash2();
                engine.prepare_prompt(slot, req->prompt_tokens.data(), static_cast<uint32_t>(req->prompt_tokens.size()));
                const uint32_t init_cap = static_cast<uint32_t>(req->prompt_tokens.size()) + 16u;
                if (!engine.ensure_kv_capacity(slot, init_cap)) {
                    finish_req(req, -2, "KV pool capacity exceeded");
                    continue;
                }
                active.push_back(std::move(req));
            }
        }

        // Process runtime LoRA hot-swap/unload safely between GPU steps
        while (!cur_lora.empty()) {
            auto cmd = cur_lora.front();
            cur_lora.pop_front();
            std::string err;
            const bool ok = engine.set_lora(cmd->dir, &err);
            {
                std::lock_guard<std::mutex> lk(cmd->mu);
                cmd->ok = ok;
                cmd->err = err;
                cmd->done = true;
            }
            cmd->cv.notify_all();
        }

        if (active.empty()) continue;

        // 1. Interleave 1 prefill chunk (up to 1024 tokens) so new prompts make rapid TTFT progress
        // without blocking streaming decode slots.
        for (size_t i = 0; i < active.size(); ++i) {
            auto& req = active[i];
            if (req->prefill_done) continue;
            const auto& sl = engine.slot(req->slot);
            const uint32_t n_prompt = static_cast<uint32_t>(req->prompt_tokens.size());
            const uint32_t remain = (sl.kv_len < n_prompt) ? (n_prompt - sl.kv_len) : 0u;
            std::string err;
            if (remain == 0u) {
                // Edge case: full prompt matched PrefixCache (when !use_dflash2_).
                req->prefill_done = true;
                req->t_prefill_end = now_s();
                const int32_t last_tok = req->prompt_tokens.back();
                const bool use_greedy = (req->temperature <= 1e-5f);
                if (!use_greedy) logits_buf.resize(V);
                const uint32_t p = n_prompt - 1u;
                const uint32_t dslot = (sl.pages[p / nb::PagedKvPool::kPageTokens] << 5) | (p % nb::PagedKvPool::kPageTokens);
                if (!engine.forward_batch(
                        {nb::StepItem{uint32_t(req->slot), &last_tok, 1, p, sl.pages.data(), uint32_t(sl.pages.size()), sl.kv_len, &dslot}},
                        false,
                        use_greedy ? &req->pending_tok : nullptr,
                        use_greedy ? nullptr : logits_buf.data(),
                        nullptr, &err, false)) {
                    finish_req(req, -1, err);
                    active.erase(active.begin() + i);
                    break;
                }
                if (!use_greedy) {
                    req->pending_tok = sample_logits(logits_buf.data(), V, req->temperature, req->top_p, rng);
                }
                req->t_dec0 = req->t_prefill_end;
                if (req->max_tokens <= 0) {
                    finish_req(req, 0, "");
                    active.erase(active.begin() + i);
                } else if (!accept_emitted_token(req, req->pending_tok)) {
                    active.erase(active.begin() + i);
                }
                break;
            }

            const bool is_last_chunk = (remain <= 1024u);
            const bool use_greedy = (req->temperature <= 1e-5f);
            if (is_last_chunk && !use_greedy) logits_buf.resize(V);
            int32_t first_tok = 0;
            if (!engine.prefill_slot_chunk(
                    req->slot,
                    1024u,
                    true,
                    (is_last_chunk && use_greedy) ? &first_tok : nullptr,
                    &err,
                    (is_last_chunk && !use_greedy) ? logits_buf.data() : nullptr,
                    req->dflash_synced)) {
                finish_req(req, -1, err);
                active.erase(active.begin() + i);
                break;
            }
            if (is_last_chunk) {
                req->prefill_done = true;
                req->t_prefill_end = now_s();
                req->t_dec0 = req->t_prefill_end;
                if (!use_greedy) {
                    first_tok = sample_logits(logits_buf.data(), V, req->temperature, req->top_p, rng);
                }
                if (req->max_tokens <= 0) {
                    finish_req(req, 0, "");
                    active.erase(active.begin() + i);
                } else if (!accept_emitted_token(req, first_tok)) {
                    active.erase(active.begin() + i);
                }
            }
            break; // 1 chunk per scheduler tick -> interleave with decode
        }

        // 2. Enforce thinking_budget close sequence if any decoding request hit budget before </think>
        for (size_t i = 0; i < active.size();) {
            auto& req = active[i];
            if (!req->prefill_done || req->thinking_budget <= 0 || req->seen_end_think || req->n_gen != req->thinking_budget) {
                ++i;
                continue;
            }
            std::vector<int32_t> seq;
            seq.reserve(6);
            seq.push_back(req->pending_tok);
            for (int32_t ct : kCloseThinkSeq) seq.push_back(ct);

            const uint32_t pos0 = engine.slot(req->slot).kv_len;
            if (!engine.ensure_kv_capacity(req->slot, pos0 + static_cast<uint32_t>(seq.size()) + 1u)) {
                finish_req(req, -2, "KV pool exhausted");
                active.erase(active.begin() + i);
                continue;
            }
            // Feed close sequence directly into target KV (disable dflash2 capture for clean sync simplicity)
            req->dflash_synced = false;
            std::string err;
            bool ok = true;
            const bool use_greedy = (req->temperature <= 1e-5f);
            if (!use_greedy) logits_buf.resize(V);
            int32_t next_after = 0;
            std::vector<int32_t> single_out;
            for (size_t k = 0; k < seq.size(); ++k) {
                const bool is_last = (k + 1 == seq.size());
                ok = engine.decode_slots_step(
                    {req->slot},
                    {seq[k]},
                    single_out,
                    nullptr,
                    &err,
                    (is_last && !use_greedy) ? logits_buf.data() : nullptr,
                    false);
                if (!ok) break;
                if (is_last) {
                    next_after = use_greedy ? single_out[0] : sample_logits(logits_buf.data(), V, req->temperature, req->top_p, rng);
                }
            }
            if (!ok) {
                finish_req(req, -1, err);
                active.erase(active.begin() + i);
                continue;
            }
            req->seen_end_think = true;
            bool alive = true;
            for (int32_t ct : kCloseThinkSeq) {
                if (!accept_emitted_token(req, ct)) {
                    alive = false;
                    break;
                }
            }
            if (alive) {
                alive = accept_emitted_token(req, next_after);
            }
            if (!alive) {
                active.erase(active.begin() + i);
            } else {
                ++i;
            }
        }

        // 3. Collect all prefill-complete requests for one batched decode step
        std::vector<size_t> dec_indices;
        dec_indices.reserve(active.size());
        bool all_greedy = true;
        bool all_dflash_synced = engine.use_dflash2();
        bool near_think_budget = false;
        for (size_t i = 0; i < active.size(); ++i) {
            auto& r = active[i];
            if (!r->prefill_done) continue;
            dec_indices.push_back(i);
            if (r->temperature > 1e-5f) all_greedy = false;
            if (!r->dflash_synced) all_dflash_synced = false;
            if (r->thinking_budget > 0 && !r->seen_end_think &&
                (r->thinking_budget - r->n_gen) < static_cast<int32_t>(engine.dflash2_max_batch() > 0 ? 8 : 8)) {
                near_think_budget = true;
            }
            if (r->max_tokens - r->n_gen < 8) near_think_budget = true;
        }
        if (dec_indices.empty()) continue;

        const size_t C = dec_indices.size();
        std::vector<int> dec_slots(C);
        std::vector<int32_t> anchors(C);
        for (size_t k = 0; k < C; ++k) {
            dec_slots[k] = active[dec_indices[k]]->slot;
            anchors[k] = active[dec_indices[k]]->pending_tok;
        }

        const bool run_dflash2 = engine.use_dflash2() &&
                                 (C <= engine.dflash2_max_batch()) &&
                                 all_greedy &&
                                 all_dflash_synced &&
                                 !near_think_budget;

        std::string err;
        std::vector<std::shared_ptr<GenRequest>> to_finish;
        if (run_dflash2) {
            std::vector<std::vector<int32_t>> emitted;
            if (!engine.decode_slots_dflash2_step(dec_slots, anchors, emitted, nullptr, &err)) {
                for (auto idx : dec_indices) finish_req(active[idx], -1, err);
                std::sort(dec_indices.rbegin(), dec_indices.rend());
                for (auto idx : dec_indices) active.erase(active.begin() + idx);
                continue;
            }
            std::vector<size_t> finished_active_pos;
            for (size_t k = 0; k < C; ++k) {
                auto& req = active[dec_indices[k]];
                for (int32_t tid : emitted[k]) {
                    if (!accept_emitted_token(req, tid)) {
                        finished_active_pos.push_back(dec_indices[k]);
                        break;
                    }
                    if (req->thinking_budget > 0 && !req->seen_end_think && req->n_gen == req->thinking_budget) {
                        break;
                    }
                }
            }
            std::sort(finished_active_pos.rbegin(), finished_active_pos.rend());
            for (size_t idx : finished_active_pos) active.erase(active.begin() + idx);
        } else {
            const bool do_cap = all_dflash_synced && (C <= engine.dflash2_max_batch());
            if (!do_cap) {
                for (size_t idx : dec_indices) active[idx]->dflash_synced = false;
            }
            std::vector<int32_t> step_out;
            if (!all_greedy) logits_buf.resize(C * V);
            if (!engine.decode_slots_step(
                    dec_slots,
                    anchors,
                    step_out,
                    nullptr,
                    &err,
                    all_greedy ? nullptr : logits_buf.data(),
                    do_cap)) {
                for (auto idx : dec_indices) finish_req(active[idx], -1, err);
                std::sort(dec_indices.rbegin(), dec_indices.rend());
                for (auto idx : dec_indices) active.erase(active.begin() + idx);
                continue;
            }
            std::vector<size_t> finished_active_pos;
            for (size_t k = 0; k < C; ++k) {
                auto& req = active[dec_indices[k]];
                const int32_t tok = all_greedy
                    ? step_out[k]
                    : sample_logits(logits_buf.data() + k * V, V, req->temperature, req->top_p, rng);
                if (!accept_emitted_token(req, tok)) {
                    finished_active_pos.push_back(dec_indices[k]);
                }
            }
            std::sort(finished_active_pos.rbegin(), finished_active_pos.rend());
            for (size_t idx : finished_active_pos) active.erase(active.begin() + idx);
        }
    }
}

extern "C" {

NbEngineHandle* nb_engine_create(const NbEngineConfig* cfg, char* err_buf, size_t err_buf_len) {
    if (!cfg || !cfg->model_gguf) {
        if (err_buf && err_buf_len > 0) std::snprintf(err_buf, err_buf_len, "invalid NbEngineConfig");
        return nullptr;
    }
    auto* h = new NbEngineHandle();
    std::string err;
    if (!h->engine.init(*cfg, &err)) {
        if (err_buf && err_buf_len > 0) std::snprintf(err_buf, err_buf_len, "%s", err.c_str());
        delete h;
        return nullptr;
    }
    h->worker = std::thread([h]() { h->scheduler_loop(); });
    return h;
}

void nb_engine_destroy(NbEngineHandle* eng) {
    if (!eng) return;
    {
        std::lock_guard<std::mutex> lk(eng->queue_mu);
        eng->stop = true;
    }
    eng->queue_cv.notify_all();
    if (eng->worker.joinable()) eng->worker.join();
    delete eng;
}

void nb_engine_get_stats(NbEngineHandle* eng, NbEngineStats* out) {
    if (!eng || !out) return;
    *out = eng->engine.get_stats();
}

int nb_engine_generate(
    NbEngineHandle* eng,
    const int32_t* prompt_tokens,
    int32_t n_prompt,
    int32_t max_tokens,
    float temperature,
    float top_p,
    int32_t thinking_budget,
    const int32_t* stop_tokens,
    int32_t n_stop_tokens,
    NbTokenCallback cb,
    void* user_data)
{
    if (!eng || !prompt_tokens || n_prompt <= 0) return -1;
    auto req = std::make_shared<GenRequest>();
    req->prompt_tokens.assign(prompt_tokens, prompt_tokens + n_prompt);
    req->max_tokens = max_tokens > 0 ? max_tokens : 8192;
    req->temperature = temperature;
    req->top_p = top_p;
    req->thinking_budget = thinking_budget;
    if (stop_tokens && n_stop_tokens > 0) {
        req->stop_tokens.assign(stop_tokens, stop_tokens + n_stop_tokens);
    }
    req->cb = cb;
    req->user_data = user_data;
    req->t_submit = now_s();

    {
        std::lock_guard<std::mutex> lk(eng->queue_mu);
        if (eng->stop) return -1;
        eng->pending.push_back(req);
    }
    eng->queue_cv.notify_all();

    std::unique_lock<std::mutex> lk(req->mu);
    req->cv.wait(lk, [&]() { return req->done; });
    return req->status;
}

int nb_engine_set_lora(NbEngineHandle* eng, const char* lora_dir, char* err_buf, size_t err_buf_len) {
    if (!eng) return -1;
    auto cmd = std::make_shared<LoraCmd>();
    cmd->dir = lora_dir ? lora_dir : "";
    {
        std::lock_guard<std::mutex> lk(eng->queue_mu);
        if (eng->stop) {
            if (err_buf && err_buf_len > 0) std::snprintf(err_buf, err_buf_len, "engine stopped");
            return -1;
        }
        eng->lora_cmds.push_back(cmd);
    }
    eng->queue_cv.notify_all();

    std::unique_lock<std::mutex> lk(cmd->mu);
    cmd->cv.wait(lk, [&]() { return cmd->done; });
    if (!cmd->ok && err_buf && err_buf_len > 0) {
        std::snprintf(err_buf, err_buf_len, "%s", cmd->err.c_str());
    }
    return cmd->ok ? 0 : -1;
}

} // extern "C"
