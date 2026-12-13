#include "server.h"
#include "json_mini.h"

#include <algorithm>
#include <arpa/inet.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <random>
#include <sys/socket.h>
#include <unistd.h>

namespace nbvk {

namespace {

bool send_all(int fd, const void* data, size_t len) {
    const char* p = static_cast<const char*>(data);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::string make_tool_calls_json(const std::vector<ParsedToolCall>& tcs, bool for_delta) {
    JsonArray arr;
    for (size_t i = 0; i < tcs.size(); ++i) {
        JsonObject fn;
        fn["name"] = Json(tcs[i].name);
        fn["arguments"] = Json(tcs[i].arguments_json);
        JsonObject obj;
        if (for_delta) obj["index"] = Json(static_cast<int64_t>(i));
        obj["id"] = Json(tcs[i].id);
        obj["type"] = Json("function");
        obj["function"] = Json(fn);
        arr.push_back(Json(obj));
    }
    return Json(arr).dump();
}

} // namespace

OpenAIServer::OpenAIServer(NanbeigeModel& model, DFlash2Drafter* drafter, const ServerConfig& cfg)
    : model_(model), drafter_(drafter), cfg_(cfg) {}

OpenAIServer::~OpenAIServer() {
    stop();
}

void OpenAIServer::stop() {
    bool expected = true;
    if (running_.compare_exchange_strong(expected, false)) {
        if (listen_fd_ >= 0) {
            ::shutdown(listen_fd_, SHUT_RDWR);
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        queue_cv_.notify_all();
        if (sched_thread_.joinable()) {
            sched_thread_.join();
        }
    }
}

uint64_t OpenAIServer::hash_page(uint64_t prev_hash, const int32_t* toks) const {
    uint64_t h = splitmix64(prev_hash ^ 0x517cc1b727220a95ULL);
    for (uint32_t i = 0; i < NanbeigeModel::PAGE_TOKENS; ++i) {
        h = splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(toks[i])) + i * 0x9e3779b97f4a7c15ULL));
    }
    return h ? h : 1ULL;
}

int32_t OpenAIServer::alloc_page() {
    if (!free_pages_.empty()) {
        int32_t pid = free_pages_.back();
        free_pages_.pop_back();
        page_dflash_valid_[pid] = false;
        return pid;
    }
    // Evict LRU ref_count == 0 page from prefix_cache_
    auto best_it = prefix_cache_.end();
    uint64_t best_lu = UINT64_MAX;
    for (auto it = prefix_cache_.begin(); it != prefix_cache_.end(); ++it) {
        if (it->second.ref_count == 0 && it->second.last_used < best_lu) {
            best_lu = it->second.last_used;
            best_it = it;
        }
    }
    if (best_it == prefix_cache_.end()) return -1;
    int32_t pid = best_it->second.page_id;
    prefix_cache_.erase(best_it);
    page_dflash_valid_[pid] = false;
    return pid;
}

void OpenAIServer::free_unreferenced_page(int32_t page_id) {
    if (page_id < 0) return;
    page_dflash_valid_[page_id] = false;
    free_pages_.push_back(page_id);
}

void OpenAIServer::release_slot_pages(SeqSlot& s, uint32_t /*max_seq_ctx*/) {
    const uint32_t full_pages = s.kv_len / NanbeigeModel::PAGE_TOKENS;
    for (size_t p = 0; p < s.page_table.size(); ++p) {
        int32_t pid = s.page_table[p];
        if (pid < 0) continue;
        uint64_t h = (p < s.page_hashes.size()) ? s.page_hashes[p] : 0ULL;
        if (cfg_.enable_prefix_cache && p < full_pages && h != 0ULL) {
            auto it = prefix_cache_.find(h);
            if (it != prefix_cache_.end()) {
                if (it->second.ref_count > 0) it->second.ref_count--;
                it->second.last_used = ++lru_clock_;
                if (s.dflash_synced) page_dflash_valid_[pid] = true;
                continue;
            }
            // Insert full prompt/kv page into prefix cache
            if (p * NanbeigeModel::PAGE_TOKENS < s.req->prompt_tokens.size()) {
                CachedPage cp{pid, h, 0, ++lru_clock_};
                prefix_cache_[h] = cp;
                if (s.dflash_synced) page_dflash_valid_[pid] = true;
                continue;
            }
        }
        free_unreferenced_page(pid);
    }
    s.page_table.clear();
    s.page_hashes.clear();
}

int32_t OpenAIServer::sample_token(const float* logits, float temp, float top_p) {
    const uint32_t V = model_.config().n_vocab;
    if (temp <= 0.0f) {
        int32_t best = 0;
        float mx = logits[0];
        for (uint32_t i = 1; i < V; ++i) {
            if (logits[i] > mx) { mx = logits[i]; best = static_cast<int32_t>(i); }
        }
        return best;
    }
    float mx = logits[0];
    for (uint32_t i = 1; i < V; ++i) if (logits[i] > mx) mx = logits[i];
    std::vector<std::pair<float, int32_t>> probs;
    probs.reserve(256);
    double sum = 0.0;
    const float inv_t = 1.0f / temp;
    for (uint32_t i = 0; i < V; ++i) {
        float diff = (logits[i] - mx) * inv_t;
        if (diff > -20.0f) {
            float p = std::exp(diff);
            probs.push_back({p, static_cast<int32_t>(i)});
            sum += p;
        }
    }
    if (probs.empty()) return 0;
    if (top_p < 0.9999f) {
        std::sort(probs.begin(), probs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < probs.size(); ++keep) {
            cum += probs[keep].first / sum;
            if (cum >= top_p) { ++keep; break; }
        }
        probs.resize(std::max<size_t>(1, keep));
        sum = 0.0;
        for (const auto& pr : probs) sum += pr.first;
    }
    thread_local std::mt19937 rng{std::random_device{}()};
    std::uniform_real_distribution<double> dist(0.0, sum);
    double r = dist(rng);
    for (const auto& pr : probs) {
        r -= pr.first;
        if (r <= 0.0) return pr.second;
    }
    return probs.back().second;
}

void OpenAIServer::emit_tokens_to_req(SeqSlot& s, const std::vector<int32_t>& toks) {
    const auto& tok = model_.tokenizer();
    StreamDelta agg_delta;
    bool eos_hit = false;

    for (int32_t id : toks) {
        if (id == tok.eos_id() || id == tok.im_end_id()) {
            eos_hit = true;
            break;
        }
        s.generated_ids.push_back(id);
        s.full_history.push_back(id);
        std::string piece = tok.token_to_piece(id, false);
        s.req->raw_output += piece;
        if (s.req->stream) {
            auto d = s.parser.feed(piece);
            agg_delta.reasoning_content += d.reasoning_content;
            agg_delta.content += d.content;
            for (auto& tc : d.completed_tool_calls) agg_delta.tool_calls.push_back(std::move(tc));
        }
    }
    s.hit_eos = eos_hit;

    if (s.req->stream && (!agg_delta.reasoning_content.empty() || !agg_delta.content.empty() || !agg_delta.tool_calls.empty())) {
        std::lock_guard<std::mutex> lk(s.req->mu);
        s.req->deltas.push_back(std::move(agg_delta));
        s.req->completion_tokens = static_cast<uint32_t>(s.generated_ids.size());
        s.req->cv.notify_one();
    } else {
        std::lock_guard<std::mutex> lk(s.req->mu);
        s.req->completion_tokens = static_cast<uint32_t>(s.generated_ids.size());
    }
}

void OpenAIServer::finish_slot(SeqSlot& s, const std::string& reason, uint32_t max_seq_ctx) {
    if (s.req->stream) {
        auto d = s.parser.finish();
        if (!d.reasoning_content.empty() || !d.content.empty() || !d.completed_tool_calls.empty()) {
            StreamDelta sd{d.reasoning_content, d.content, d.completed_tool_calls};
            std::lock_guard<std::mutex> lk(s.req->mu);
            s.req->deltas.push_back(std::move(sd));
        }
    }
    release_slot_pages(s, max_seq_ctx);
    {
        std::lock_guard<std::mutex> lk(s.req->mu);
        s.req->completion_tokens = static_cast<uint32_t>(s.generated_ids.size());
        s.req->finish_reason = reason;
        s.req->finished = true;
        s.req->cv.notify_all();
    }
    s = SeqSlot{};
    s.parser = NanbeigeStreamParser(true);
}

void OpenAIServer::scheduler_loop() {
    const auto& rcfg = model_.runtime_config();
    const uint32_t max_seqs = rcfg.max_seqs;
    const uint32_t total_pages = model_.total_pages();
    const uint32_t max_seq_ctx = (max_seqs > 0) ? (rcfg.max_ctx_total / max_seqs) : rcfg.max_ctx_total;
    const uint32_t max_pages_per_seq = (max_seq_ctx + NanbeigeModel::PAGE_TOKENS - 1u) / NanbeigeModel::PAGE_TOKENS + 2u;

    free_pages_.resize(total_pages);
    for (uint32_t i = 0; i < total_pages; ++i) free_pages_[i] = static_cast<int32_t>(total_pages - 1u - i);
    page_dflash_valid_.assign(total_pages, false);

    std::vector<SeqSlot> slots(max_seqs);
    std::vector<int32_t> pt_flat(static_cast<size_t>(max_seqs) * max_pages_per_seq, 0);

    while (running_) {
        // 1. Reap cancelled clients and check completed generation limits
        for (uint32_t s = 0; s < max_seqs; ++s) {
            if (!slots[s].active) continue;
            if (slots[s].req->cancelled.load()) {
                finish_slot(slots[s], "stop", max_seq_ctx);
            } else if (slots[s].decoding) {
                if (slots[s].hit_eos) {
                    finish_slot(slots[s], "stop", max_seq_ctx);
                } else if (slots[s].generated_ids.size() >= slots[s].req->max_tokens ||
                           slots[s].kv_len >= max_seq_ctx) {
                    finish_slot(slots[s], "length", max_seq_ctx);
                }
            }
        }

        // 2. Admit queued requests into free slots
        {
            std::unique_lock<std::mutex> lk(queue_mu_);
            bool any_active = false;
            for (const auto& sl : slots) if (sl.active) { any_active = true; break; }
            if (!any_active && pending_.empty()) {
                queue_cv_.wait_for(lk, std::chrono::milliseconds(5), [&]() {
                    return !running_ || !pending_.empty();
                });
                if (!running_) break;
            }
            for (uint32_t s = 0; s < max_seqs && !pending_.empty(); ++s) {
                if (slots[s].active) continue;
                auto req = pending_.front();
                const uint32_t plen = static_cast<uint32_t>(req->prompt_tokens.size());
                if (plen >= max_seq_ctx) {
                    pending_.pop_front();
                    std::lock_guard<std::mutex> rlk(req->mu);
                    req->failed = true;
                    req->error_msg = "Prompt exceeds per-slot context limit";
                    req->finished = true;
                    req->cv.notify_all();
                    continue;
                }

                // Match prefix KV cache on 16-token full page boundaries (always leave >= 1 token to prefill)
                auto& sl = slots[s];
                sl = SeqSlot{};
                sl.parser = NanbeigeStreamParser(req->enable_thinking);
                uint32_t matched_pages = 0;
                uint64_t running_hash = 0;
                std::vector<uint64_t> page_hashes;
                const uint32_t full_prompt_pages = (plen > 1u) ? ((plen - 1u) / NanbeigeModel::PAGE_TOKENS) : 0u;
                for (uint32_t p = 0; p < full_prompt_pages; ++p) {
                    running_hash = hash_page(running_hash, req->prompt_tokens.data() + p * NanbeigeModel::PAGE_TOKENS);
                    page_hashes.push_back(running_hash);
                }

                if (cfg_.enable_prefix_cache) {
                    for (uint32_t p = 0; p < full_prompt_pages; ++p) {
                        auto it = prefix_cache_.find(page_hashes[p]);
                        if (it == prefix_cache_.end()) break;
                        it->second.ref_count++;
                        it->second.last_used = ++lru_clock_;
                        sl.page_table.push_back(it->second.page_id);
                        matched_pages++;
                    }
                }

                uint32_t needed_new_pages = ((plen + NanbeigeModel::PAGE_TOKENS - 1u) / NanbeigeModel::PAGE_TOKENS) - matched_pages + 1u;
                if (free_pages_.size() + prefix_cache_.size() < needed_new_pages) {
                    // Revert matched prefix refs and wait for slots to free
                    for (uint32_t p = 0; p < matched_pages; ++p) {
                        auto it = prefix_cache_.find(page_hashes[p]);
                        if (it != prefix_cache_.end() && it->second.ref_count > 0) it->second.ref_count--;
                    }
                    sl = SeqSlot{};
                    break;
                }

                pending_.pop_front();
                sl.active = true;
                sl.decoding = false;
                sl.req = req;
                sl.page_hashes = std::move(page_hashes);
                sl.prefill_pos = matched_pages * NanbeigeModel::PAGE_TOKENS;
                sl.kv_len = sl.prefill_pos;
                sl.full_history = req->prompt_tokens;
                sl.dflash_synced = (drafter_ != nullptr && drafter_->is_loaded());
                for (uint32_t p = 0; p < matched_pages; ++p) {
                    if (!page_dflash_valid_[sl.page_table[p]]) sl.dflash_synced = false;
                }
                req->prompt_cached_tokens = sl.prefill_pos;
            }
        }

        auto ensure_slot_pages = [&](SeqSlot& sl, uint32_t end_pos) -> bool {
            uint32_t req_pages = (end_pos + NanbeigeModel::PAGE_TOKENS - 1u) / NanbeigeModel::PAGE_TOKENS;
            while (sl.page_table.size() < req_pages) {
                int32_t pid = alloc_page();
                if (pid < 0) return false;
                sl.page_table.push_back(pid);
            }
            return true;
        };

        auto sync_page_table = [&](uint32_t slot_idx) {
            const auto& pt = slots[slot_idx].page_table;
            for (size_t p = 0; p < pt.size() && p < max_pages_per_seq; ++p) {
                pt_flat[slot_idx * max_pages_per_seq + p] = pt[p];
            }
        };

        // 3. Collect prefill work (batched across ready slots up to prefill_chunk = 512)
        std::vector<BatchToken> prefill_batch;
        struct PrefillSlice { uint32_t slot_idx; uint32_t start_pos; uint32_t count; bool finishes_prompt; uint32_t tap_off; };
        std::vector<PrefillSlice> prefill_slices;
        uint32_t tap_cursor = 0;

        for (uint32_t s = 0; s < max_seqs; ++s) {
            auto& sl = slots[s];
            if (!sl.active || sl.decoding) continue;
            uint32_t rem = static_cast<uint32_t>(sl.req->prompt_tokens.size()) - sl.prefill_pos;
            uint32_t budget = cfg_.prefill_chunk - static_cast<uint32_t>(prefill_batch.size());
            if (budget == 0) break;
            uint32_t n = std::min(rem, budget);
            if (!ensure_slot_pages(sl, sl.prefill_pos + n)) {
                finish_slot(sl, "length", max_seq_ctx);
                continue;
            }
            sync_page_table(s);
            bool finishes = (sl.prefill_pos + n == sl.req->prompt_tokens.size());
            prefill_slices.push_back({s, sl.prefill_pos, n, finishes, tap_cursor});
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t pos = sl.prefill_pos + i;
                int32_t pid = sl.page_table[pos / NanbeigeModel::PAGE_TOKENS];
                int32_t slot_phys = pid * static_cast<int32_t>(NanbeigeModel::PAGE_TOKENS) + static_cast<int32_t>(pos % NanbeigeModel::PAGE_TOKENS);
                prefill_batch.push_back({
                    sl.req->prompt_tokens[pos],
                    static_cast<int32_t>(pos),
                    static_cast<int32_t>(s),
                    static_cast<int32_t>(pos + 1u),
                    slot_phys,
                    finishes && (i + 1u == n)
                });
            }
            tap_cursor += n;
        }

        if (!prefill_batch.empty()) {
            // Note: forward_batch returns logits for all rows if B<=logits_cap and multiple slots needed logits;
            // to handle multi-slot prefill logits uniformly, pass &logits_buf when finishes>1 or sampling needed!
            bool multi_fin = false;
            bool need_probs = false;
            uint32_t fin_count = 0;
            for (const auto& ps : prefill_slices) {
                if (ps.finishes_prompt) {
                    fin_count++;
                    if (slots[ps.slot_idx].req->temperature > 0.0f) need_probs = true;
                }
            }
            if (fin_count > 1u || (fin_count == 1u && !prefill_slices.back().finishes_prompt)) multi_fin = true;

            std::vector<float> logits;
            int32_t argmax0 = 0;
            bool get_all_rows = multi_fin || need_probs;
            // If >64 total tokens finish multiple slots simultaneously, hold the last token of each slot
            // for one small batched final pass so all prompt bodies still run through BM=128 prefill GEMM.
            if (multi_fin && prefill_batch.size() > 64u) {
                prefill_batch.clear();
                prefill_slices.clear();
                tap_cursor = 0;
                uint32_t active_prefills = 0;
                uint32_t one_left = 0;
                for (uint32_t s = 0; s < max_seqs; ++s) {
                    if (slots[s].active && !slots[s].decoding) {
                        active_prefills++;
                        if (slots[s].req->prompt_tokens.size() - slots[s].prefill_pos == 1u) one_left++;
                    }
                }
                for (uint32_t s = 0; s < max_seqs; ++s) {
                    auto& sl = slots[s];
                    if (!sl.active || sl.decoding) continue;
                    uint32_t rem = static_cast<uint32_t>(sl.req->prompt_tokens.size()) - sl.prefill_pos;
                    if (one_left < active_prefills && rem == 1u) continue;
                    uint32_t budget = cfg_.prefill_chunk - static_cast<uint32_t>(prefill_batch.size());
                    if (budget == 0) break;
                    uint32_t cap = (one_left == active_prefills) ? rem : (rem - 1u);
                    uint32_t n = std::min(cap, budget);
                    if (n == 0) continue;
                    ensure_slot_pages(sl, sl.prefill_pos + n);
                    sync_page_table(s);
                    bool finishes = (sl.prefill_pos + n == sl.req->prompt_tokens.size());
                    prefill_slices.push_back({s, sl.prefill_pos, n, finishes, tap_cursor});
                    for (uint32_t i = 0; i < n; ++i) {
                        uint32_t pos = sl.prefill_pos + i;
                        int32_t pid = sl.page_table[pos / NanbeigeModel::PAGE_TOKENS];
                        prefill_batch.push_back({sl.req->prompt_tokens[pos], static_cast<int32_t>(pos), static_cast<int32_t>(s),
                                                 static_cast<int32_t>(pos + 1u), pid * 16 + static_cast<int32_t>(pos % 16u),
                                                 finishes && (i + 1u == n)});
                    }
                    tap_cursor += n;
                }
                multi_fin = (one_left == active_prefills && prefill_slices.size() > 1u);
                get_all_rows = multi_fin || need_probs;
            }

            if (drafter_ && drafter_->is_loaded()) {
                bool any_df = false;
                for (const auto& ps : prefill_slices) if (slots[ps.slot_idx].dflash_synced) any_df = true;
                model_.enable_dflash_taps(any_df);
            }

            if (!model_.forward_batch(prefill_batch, pt_flat.data(), max_seqs, max_pages_per_seq,
                                      get_all_rows ? &logits : nullptr,
                                      get_all_rows ? nullptr : &argmax0, false)) {
                for (const auto& ps : prefill_slices) finish_slot(slots[ps.slot_idx], "stop", max_seq_ctx);
                continue;
            }

            for (const auto& ps : prefill_slices) {
                auto& sl = slots[ps.slot_idx];
                if (drafter_ && drafter_->is_loaded() && sl.dflash_synced) {
                    std::vector<int32_t> inj_pos(ps.count), inj_slots(ps.count);
                    for (uint32_t i = 0; i < ps.count; ++i) {
                        uint32_t pos = ps.start_pos + i;
                        int32_t pid = sl.page_table[pos / NanbeigeModel::PAGE_TOKENS];
                        inj_pos[i] = static_cast<int32_t>(pos);
                        inj_slots[i] = pid * static_cast<int32_t>(NanbeigeModel::PAGE_TOKENS) + static_cast<int32_t>(pos % NanbeigeModel::PAGE_TOKENS);
                    }
                    drafter_->inject_context(ps.tap_off, ps.count, inj_pos.data(), inj_slots.data());
                }
                sl.prefill_pos += ps.count;
                sl.kv_len = sl.prefill_pos;
                if (ps.finishes_prompt) {
                    int32_t tok0 = 0;
                    if (get_all_rows) {
                        uint32_t row_idx = (logits.size() / model_.config().n_vocab > 1u) ? (ps.tap_off + ps.count - 1u) : 0u;
                        tok0 = sample_token(logits.data() + static_cast<size_t>(row_idx) * model_.config().n_vocab,
                                            sl.req->temperature, sl.req->top_p);
                    } else {
                        tok0 = argmax0;
                    }
                    sl.pending_tok = tok0;
                    sl.decoding = true;
                    emit_tokens_to_req(sl, {tok0});
                }
            }
        }

        // 4. Collect decoding slots
        std::vector<uint32_t> dec_slots;
        for (uint32_t s = 0; s < max_seqs; ++s) {
            if (slots[s].active && slots[s].decoding && !slots[s].hit_eos &&
                slots[s].generated_ids.size() < slots[s].req->max_tokens &&
                slots[s].kv_len < max_seq_ctx) {
                dec_slots.push_back(s);
            }
        }
        if (dec_slots.empty()) continue;

        // 5a. Single-stream speculative decoding (DFlash2 or zero-VRAM n-gram)
        if (dec_slots.size() == 1u) {
            auto& sl = slots[dec_slots[0]];
            uint32_t s_idx = dec_slots[0];

            // DFlash2 speculative block
            if (drafter_ && drafter_->is_loaded() && sl.dflash_synced && sl.dflash_cooldown == 0 &&
                sl.req->temperature <= 0.0f && sl.kv_len + drafter_->block_size() < max_seq_ctx) {
                uint32_t bsz = drafter_->block_size(); // 8
                if (!ensure_slot_pages(sl, sl.kv_len + bsz)) {
                    finish_slot(sl, "length", max_seq_ctx);
                    continue;
                }
                sync_page_table(s_idx);

                std::vector<int32_t> draft_slots(bsz);
                for (uint32_t i = 0; i < bsz; ++i) {
                    uint32_t pos = sl.kv_len + i;
                    int32_t pid = sl.page_table[pos / NanbeigeModel::PAGE_TOKENS];
                    draft_slots[i] = pid * static_cast<int32_t>(NanbeigeModel::PAGE_TOKENS) + static_cast<int32_t>(pos % NanbeigeModel::PAGE_TOKENS);
                }

                std::vector<int32_t> draft_toks;
                if (drafter_->draft_block(sl.pending_tok, static_cast<int32_t>(sl.kv_len),
                                          static_cast<int32_t>(s_idx), pt_flat.data(), max_seqs, max_pages_per_seq,
                                          draft_slots.data(), draft_toks, sl.req->temperature) && !draft_toks.empty()) {
                    std::vector<BatchToken> vb(1u + draft_toks.size());
                    vb[0] = {sl.pending_tok, static_cast<int32_t>(sl.kv_len), static_cast<int32_t>(s_idx),
                             static_cast<int32_t>(sl.kv_len + 1u), draft_slots[0], true};
                    for (size_t i = 0; i < draft_toks.size(); ++i) {
                        uint32_t pos = sl.kv_len + 1u + static_cast<uint32_t>(i);
                        vb[1u + i] = {draft_toks[i], static_cast<int32_t>(pos), static_cast<int32_t>(s_idx),
                                      static_cast<int32_t>(pos + 1u), draft_slots[1u + i], true};
                    }

                    std::vector<int32_t> verified_argmax(vb.size(), 0);
                    model_.enable_dflash_taps(true);
                    if (!model_.forward_batch(vb, pt_flat.data(), max_seqs, max_pages_per_seq, nullptr, verified_argmax.data(), false)) {
                        finish_slot(sl, "stop", max_seq_ctx);
                        continue;
                    }

                    uint32_t n_acc = 1u; // anchor_tok at vb[0] was verified; verified_argmax[0] predicts draft_toks[0]
                    std::vector<int32_t> newly_emitted;
                    for (size_t i = 0; i < draft_toks.size(); ++i) {
                        int32_t tgt_next = verified_argmax[i];
                        if (sl.generated_ids.size() + newly_emitted.size() >= sl.req->max_tokens) break;
                        newly_emitted.push_back(tgt_next);
                        if (tgt_next == model_.tokenizer().eos_id() || tgt_next == model_.tokenizer().im_end_id() ||
                            tgt_next != draft_toks[i]) {
                            break;
                        }
                        n_acc++;
                    }
                    if (n_acc == 1u + draft_toks.size() &&
                        sl.generated_ids.size() + newly_emitted.size() < sl.req->max_tokens) {
                        newly_emitted.push_back(verified_argmax.back());
                    }

                    // Inject accepted tokens' target hidden taps into draft KV
                    std::vector<int32_t> inj_pos(n_acc), inj_slots(n_acc);
                    for (uint32_t i = 0; i < n_acc; ++i) {
                        inj_pos[i] = static_cast<int32_t>(sl.kv_len + i);
                        inj_slots[i] = draft_slots[i];
                    }
                    drafter_->inject_context(0, n_acc, inj_pos.data(), inj_slots.data());

                    sl.kv_len += n_acc;
                    if (!newly_emitted.empty()) sl.pending_tok = newly_emitted.back();
                    emit_tokens_to_req(sl, newly_emitted);
                    sl.dflash_acc_ema = 0.85 * sl.dflash_acc_ema + 0.15 * static_cast<double>(newly_emitted.size());
                    if (sl.dflash_acc_ema < 2.2) sl.dflash_cooldown = 8;
                    continue;
                }
            }
            if (sl.dflash_cooldown > 0) sl.dflash_cooldown--;

            // Zero-VRAM n-gram speculative drafting if enabled and DFlash2 inactive
            if (cfg_.enable_ngram && sl.req->temperature <= 0.0f && sl.kv_len + 5u < max_seq_ctx) {
                auto ngram_toks = NgramDrafter::propose(sl.full_history, 4);
                if (ngram_toks.size() >= 2u) {
                    if (!ensure_slot_pages(sl, sl.kv_len + 1u + static_cast<uint32_t>(ngram_toks.size()))) {
                        finish_slot(sl, "length", max_seq_ctx);
                        continue;
                    }
                    sync_page_table(s_idx);
                    std::vector<BatchToken> vb(1u + ngram_toks.size());
                    for (size_t i = 0; i < vb.size(); ++i) {
                        uint32_t pos = sl.kv_len + static_cast<uint32_t>(i);
                        int32_t pid = sl.page_table[pos / NanbeigeModel::PAGE_TOKENS];
                        int32_t phys = pid * 16 + static_cast<int32_t>(pos % 16u);
                        int32_t tid_tok = (i == 0) ? sl.pending_tok : ngram_toks[i - 1];
                        vb[i] = {tid_tok, static_cast<int32_t>(pos), static_cast<int32_t>(s_idx), static_cast<int32_t>(pos + 1u), phys, true};
                    }
                    std::vector<int32_t> argm(vb.size(), 0);
                    model_.enable_dflash_taps(false);
                    if (!model_.forward_batch(vb, pt_flat.data(), max_seqs, max_pages_per_seq, nullptr, argm.data(), false)) {
                        finish_slot(sl, "stop", max_seq_ctx);
                        continue;
                    }
                    uint32_t n_acc = 1u;
                    std::vector<int32_t> newly_emitted;
                    for (size_t i = 0; i < ngram_toks.size(); ++i) {
                        int32_t tn = argm[i];
                        if (sl.generated_ids.size() + newly_emitted.size() >= sl.req->max_tokens) break;
                        newly_emitted.push_back(tn);
                        if (tn == model_.tokenizer().eos_id() || tn == model_.tokenizer().im_end_id() || tn != ngram_toks[i]) break;
                        n_acc++;
                    }
                    if (n_acc == vb.size() && sl.generated_ids.size() + newly_emitted.size() < sl.req->max_tokens) {
                        newly_emitted.push_back(argm.back());
                    }
                    sl.kv_len += n_acc;
                    if (!newly_emitted.empty()) sl.pending_tok = newly_emitted.back();
                    emit_tokens_to_req(sl, newly_emitted);
                    continue;
                }
            }
        }

        // 5b. Continuous batched decode step across all dec_slots
        std::vector<BatchToken> dec_batch;
        std::vector<uint32_t> valid_slots;
        bool any_sampling = false;
        for (uint32_t s_idx : dec_slots) {
            auto& sl = slots[s_idx];
            if (!ensure_slot_pages(sl, sl.kv_len + 1u)) {
                finish_slot(sl, "length", max_seq_ctx);
                continue;
            }
            sync_page_table(s_idx);
            uint32_t pos = sl.kv_len;
            int32_t pid = sl.page_table[pos / NanbeigeModel::PAGE_TOKENS];
            int32_t phys = pid * static_cast<int32_t>(NanbeigeModel::PAGE_TOKENS) + static_cast<int32_t>(pos % NanbeigeModel::PAGE_TOKENS);
            dec_batch.push_back({sl.pending_tok, static_cast<int32_t>(pos), static_cast<int32_t>(s_idx),
                                 static_cast<int32_t>(pos + 1u), phys, true});
            valid_slots.push_back(s_idx);
            if (sl.req->temperature > 0.0f) any_sampling = true;
        }
        if (dec_batch.empty()) continue;

        bool capture_for_df = (valid_slots.size() == 1u && drafter_ && drafter_->is_loaded() && slots[valid_slots[0]].dflash_synced);
        model_.enable_dflash_taps(capture_for_df);

        std::vector<float> dec_logits;
        std::vector<int32_t> dec_argmax(dec_batch.size(), 0);
        if (!model_.forward_batch(dec_batch, pt_flat.data(), max_seqs, max_pages_per_seq,
                                  any_sampling ? &dec_logits : nullptr,
                                  any_sampling ? nullptr : dec_argmax.data(), false)) {
            for (uint32_t s_idx : valid_slots) finish_slot(slots[s_idx], "stop", max_seq_ctx);
            continue;
        }

        for (size_t i = 0; i < valid_slots.size(); ++i) {
            auto& sl = slots[valid_slots[i]];
            if (capture_for_df) {
                int32_t p = static_cast<int32_t>(sl.kv_len);
                int32_t ph = dec_batch[i].kv_slot;
                drafter_->inject_context(0, 1, &p, &ph);
            } else {
                sl.dflash_synced = false;
            }
            sl.kv_len++;
            int32_t next_tok = any_sampling
                ? sample_token(dec_logits.data() + i * model_.config().n_vocab, sl.req->temperature, sl.req->top_p)
                : dec_argmax[i];
            sl.pending_tok = next_tok;
            emit_tokens_to_req(sl, {next_tok});
        }
    }
}

void OpenAIServer::handle_client(int client_fd) {
    int nodelay = 1;
    setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

    std::string raw;
    char buf[4096];
    size_t hdr_end = std::string::npos;
    while ((hdr_end = raw.find("\r\n\r\n")) == std::string::npos) {
        ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
        if (n <= 0) { ::close(client_fd); return; }
        raw.append(buf, static_cast<size_t>(n));
        if (raw.size() > (16u << 20)) { ::close(client_fd); return; }
    }

    std::string hdrs = raw.substr(0, hdr_end);
    std::string body = raw.substr(hdr_end + 4u);
    size_t content_len = 0;
    {
        std::string low = to_lower_ascii(hdrs);
        size_t pos = low.find("content-length:");
        if (pos != std::string::npos) {
            content_len = static_cast<size_t>(std::strtoull(low.c_str() + pos + 15u, nullptr, 10));
        }
    }
    while (body.size() < content_len) {
        ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
        if (n <= 0) { ::close(client_fd); return; }
        body.append(buf, static_cast<size_t>(n));
    }
    if (body.size() > content_len && content_len > 0) body.resize(content_len);

    size_t sp1 = hdrs.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? hdrs.find(' ', sp1 + 1) : std::string::npos;
    std::string method = (sp1 != std::string::npos) ? hdrs.substr(0, sp1) : "";
    std::string path = (sp2 != std::string::npos) ? hdrs.substr(sp1 + 1, sp2 - sp1 - 1) : "/";
    size_t qpos = path.find('?');
    if (qpos != std::string::npos) path.resize(qpos);

    auto send_json = [&](int code, const char* status, const std::string& json_body) {
        std::string resp = "HTTP/1.1 " + std::to_string(code) + " " + status + "\r\n"
                           "Content-Type: application/json\r\n"
                           "Access-Control-Allow-Origin: *\r\n"
                           "Content-Length: " + std::to_string(json_body.size()) + "\r\n"
                           "Connection: close\r\n\r\n" + json_body;
        send_all(client_fd, resp.data(), resp.size());
    };

    if (method == "OPTIONS") {
        const char* opts = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
                           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                           "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                           "Connection: close\r\n\r\n";
        send_all(client_fd, opts, std::strlen(opts));
        ::close(client_fd);
        return;
    }

    if (method == "GET" && path == "/health") {
        JsonObject obj;
        obj["status"] = Json("ok");
        obj["model"] = Json(cfg_.model_alias);
        send_json(200, "OK", Json(obj).dump());
        ::close(client_fd);
        return;
    }

    if (method == "GET" && path == "/v1/models") {
        JsonObject m;
        m["id"] = Json(cfg_.model_alias);
        m["object"] = Json("model");
        m["created"] = Json(static_cast<int64_t>(std::time(nullptr)));
        m["owned_by"] = Json("nanbeige-vk");
        JsonObject root;
        root["object"] = Json("list");
        root["data"] = JsonArray{Json(m)};
        send_json(200, "OK", Json(root).dump());
        ::close(client_fd);
        return;
    }

    if (method == "POST" && path == "/v1/chat/completions") {
        Json root;
        if (!Json::parse(body, root) || !root.is_object()) {
            send_json(400, "Bad Request", "{\"error\":\"Invalid JSON\"}");
            ::close(client_fd);
            return;
        }
        const Json* j_msgs = root.get("messages");
        if (!j_msgs || !j_msgs->is_array()) {
            send_json(400, "Bad Request", "{\"error\":\"Missing messages array\"}");
            ::close(client_fd);
            return;
        }
        const Json* j_tools = root.get("tools");
        const JsonArray* tools_ptr = (j_tools && j_tools->is_array()) ? &j_tools->as_array() : nullptr;

        bool enable_thinking = true;
        if (const Json* et = root.get("enable_thinking")) enable_thinking = et->as_bool(true);
        if (const Json* ctk = root.get("chat_template_kwargs")) {
            if (const Json* et = ctk->get("enable_thinking")) enable_thinking = et->as_bool(enable_thinking);
        }

        bool stream = root.get("stream") ? root.get("stream")->as_bool(false) : false;
        float temp = root.get("temperature") ? static_cast<float>(root.get("temperature")->as_double(0.0)) : 0.0f;
        float top_p = root.get("top_p") ? static_cast<float>(root.get("top_p")->as_double(1.0)) : 1.0f;
        uint32_t max_toks = cfg_.default_max_tokens;
        if (const Json* mt = root.get("max_tokens")) {
            if (!mt->is_null() && mt->as_int(0) > 0) max_toks = static_cast<uint32_t>(mt->as_int());
        } else if (const Json* mct = root.get("max_completion_tokens")) {
            if (!mct->is_null() && mct->as_int(0) > 0) max_toks = static_cast<uint32_t>(mct->as_int());
        }

        std::string prompt = format_nanbeige_chat(j_msgs->as_array(), tools_ptr, true, enable_thinking, true);
        auto prompt_ids = model_.tokenizer().encode(prompt, false, true);

        auto req = std::make_shared<InferenceRequest>();
        req->id = next_req_id_.fetch_add(1);
        req->prompt_tokens = std::move(prompt_ids);
        req->max_tokens = max_toks;
        req->temperature = temp;
        req->top_p = top_p;
        req->stream = stream;
        req->enable_thinking = enable_thinking;

        std::string cmpl_id = "chatcmpl-nbvk-" + std::to_string(req->id);
        int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            pending_.push_back(req);
        }
        queue_cv_.notify_one();

        if (!stream) {
            std::unique_lock<std::mutex> lk(req->mu);
            req->cv.wait(lk, [&]() { return req->finished; });
            if (req->failed) {
                send_json(400, "Bad Request", "{\"error\":" + Json::escape_str(req->error_msg) + "}");
                ::close(client_fd);
                return;
            }
            auto parsed = parse_nanbeige_output(req->raw_output, enable_thinking);
            std::string fin_reason = parsed.tool_calls.empty() ? req->finish_reason : "tool_calls";

            std::string msg_json = "{\"role\":\"assistant\",\"content\":" + Json::escape_str(parsed.content);
            if (!parsed.reasoning_content.empty()) {
                msg_json += ",\"reasoning_content\":" + Json::escape_str(parsed.reasoning_content);
            }
            if (!parsed.tool_calls.empty()) {
                msg_json += ",\"tool_calls\":" + make_tool_calls_json(parsed.tool_calls, false);
            }
            msg_json += "}";

            uint32_t pt = static_cast<uint32_t>(req->prompt_tokens.size());
            uint32_t ct = req->completion_tokens;
            std::string out = "{\"id\":" + Json::escape_str(cmpl_id) +
                ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created_ts) +
                ",\"model\":" + Json::escape_str(cfg_.model_alias) +
                ",\"choices\":[{\"index\":0,\"message\":" + msg_json +
                ",\"finish_reason\":" + Json::escape_str(fin_reason) + "}]" +
                ",\"usage\":{\"prompt_tokens\":" + std::to_string(pt) +
                ",\"completion_tokens\":" + std::to_string(ct) +
                ",\"total_tokens\":" + std::to_string(pt + ct) +
                ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(req->prompt_cached_tokens) + "}}}";
            send_json(200, "OK", out);
            ::close(client_fd);
            return;
        }

        // SSE streaming response
        const char* sse_hdr = "HTTP/1.1 200 OK\r\n"
                              "Content-Type: text/event-stream\r\n"
                              "Cache-Control: no-cache\r\n"
                              "Access-Control-Allow-Origin: *\r\n"
                              "Connection: close\r\n\r\n";
        if (!send_all(client_fd, sse_hdr, std::strlen(sse_hdr))) {
            req->cancelled = true;
            ::close(client_fd);
            return;
        }

        bool saw_tool_call = false;
        bool sent_role = false;
        while (true) {
            std::deque<StreamDelta> local_q;
            bool is_done = false;
            bool is_fail = false;
            std::string fin_reason;
            uint32_t comp_toks = 0;
            uint32_t cached_toks = 0;
            {
                std::unique_lock<std::mutex> lk(req->mu);
                req->cv.wait(lk, [&]() { return !req->deltas.empty() || req->finished; });
                local_q.swap(req->deltas);
                is_done = req->finished;
                is_fail = req->failed;
                fin_reason = req->finish_reason;
                comp_toks = req->completion_tokens;
                cached_toks = req->prompt_cached_tokens;
            }
            if (is_fail) break;

            for (const auto& d : local_q) {
                std::string dj = "{";
                bool has_f = false;
                if (!sent_role) {
                    dj += "\"role\":\"assistant\"";
                    sent_role = true;
                    has_f = true;
                }
                if (!d.reasoning_content.empty()) {
                    if (has_f) dj += ",";
                    dj += "\"reasoning_content\":" + Json::escape_str(d.reasoning_content);
                    has_f = true;
                }
                if (!d.content.empty()) {
                    if (has_f) dj += ",";
                    dj += "\"content\":" + Json::escape_str(d.content);
                    has_f = true;
                }
                if (!d.tool_calls.empty()) {
                    if (has_f) dj += ",";
                    dj += "\"tool_calls\":" + make_tool_calls_json(d.tool_calls, true);
                    saw_tool_call = true;
                }
                dj += "}";

                std::string chunk = "data: {\"id\":" + Json::escape_str(cmpl_id) +
                    ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created_ts) +
                    ",\"model\":" + Json::escape_str(cfg_.model_alias) +
                    ",\"choices\":[{\"index\":0,\"delta\":" + dj + ",\"finish_reason\":null}]}\n\n";
                if (!send_all(client_fd, chunk.data(), chunk.size())) {
                    req->cancelled = true;
                    ::close(client_fd);
                    return;
                }
            }

            if (is_done) {
                if (saw_tool_call) fin_reason = "tool_calls";
                uint32_t pt = static_cast<uint32_t>(req->prompt_tokens.size());
                std::string fin_chunk = "data: {\"id\":" + Json::escape_str(cmpl_id) +
                    ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created_ts) +
                    ",\"model\":" + Json::escape_str(cfg_.model_alias) +
                    ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":" + Json::escape_str(fin_reason) + "}]" +
                    ",\"usage\":{\"prompt_tokens\":" + std::to_string(pt) +
                    ",\"completion_tokens\":" + std::to_string(comp_toks) +
                    ",\"total_tokens\":" + std::to_string(pt + comp_toks) +
                    ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_toks) + "}}}\n\ndata: [DONE]\n\n";
                send_all(client_fd, fin_chunk.data(), fin_chunk.size());
                break;
            }
        }
        ::close(client_fd);
        return;
    }

    send_json(404, "Not Found", "{\"error\":\"Not found\"}");
    ::close(client_fd);
}

bool OpenAIServer::run() {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        std::perror("socket");
        return false;
    }
    int opt = 1;
    setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg_.port);
    if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) <= 0) {
        addr.sin_addr.s_addr = INADDR_ANY;
    }
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }
    if (::listen(listen_fd_, 128) < 0) {
        std::perror("listen");
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    running_ = true;
    sched_thread_ = std::thread(&OpenAIServer::scheduler_loop, this);
    std::printf("nanbeige-vk HTTP/SSE server listening on http://%s:%u (alias=%s, prefix_cache=%s, ngram=%s, dflash2=%s)\n",
                cfg_.host.c_str(), cfg_.port, cfg_.model_alias.c_str(),
                cfg_.enable_prefix_cache ? "on" : "off",
                cfg_.enable_ngram ? "on" : "off",
                (drafter_ && drafter_->is_loaded()) ? "on" : "off");
    std::fflush(stdout);

    while (running_) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) {
            if (!running_) break;
            continue;
        }
        std::thread([this, cfd]() { this->handle_client(cfd); }).detach();
    }
    return true;
}

} // namespace nbvk
