#pragma once
#include "chat_template.h"
#include "dflash2.h"
#include "model.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace nbvk {

struct ServerConfig {
    std::string host = "0.0.0.0";
    uint16_t port = 8080;
    std::string model_alias = "nanbeige4.3-3b-arete-qad-q4";
    bool enable_prefix_cache = true;
    bool enable_ngram = false;
    uint32_t prefill_chunk = 512;
    uint32_t default_max_tokens = 8192;
};

struct StreamDelta {
    std::string reasoning_content;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
};

struct InferenceRequest {
    uint64_t id = 0;
    std::vector<int32_t> prompt_tokens;
    uint32_t max_tokens = 8192;
    float temperature = 0.0f;
    float top_p = 1.0f;
    bool stream = false;
    bool enable_thinking = true;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<StreamDelta> deltas;
    std::string raw_output;
    uint32_t prompt_cached_tokens = 0;
    uint32_t completion_tokens = 0;
    std::string finish_reason = "stop";
    bool finished = false;
    bool failed = false;
    std::string error_msg;
    std::atomic<bool> cancelled{false};
};

class OpenAIServer {
public:
    OpenAIServer(NanbeigeModel& model, DFlash2Drafter* drafter, const ServerConfig& cfg);
    ~OpenAIServer();

    bool run(); // Blocks until SIGINT/SIGTERM or stop()
    void stop();

private:
    NanbeigeModel& model_;
    DFlash2Drafter* drafter_ = nullptr;
    ServerConfig cfg_;

    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::atomic<uint64_t> next_req_id_{1};

    // Scheduler queue
    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<InferenceRequest>> pending_;
    std::thread sched_thread_;

    // Paged KV & prefix cache state (owned exclusively by scheduler thread)
    struct CachedPage {
        int32_t page_id = -1;
        uint64_t hash = 0;
        uint32_t ref_count = 0;
        uint64_t last_used = 0;
    };
    struct SeqSlot {
        bool active = false;
        bool decoding = false;
        std::shared_ptr<InferenceRequest> req;
        std::vector<int32_t> page_table; // mapped page IDs
        std::vector<uint64_t> page_hashes;
        uint32_t prefill_pos = 0;
        uint32_t kv_len = 0;
        int32_t pending_tok = 0;
        bool dflash_synced = false;
        double dflash_acc_ema = 4.0;
        uint32_t dflash_cooldown = 0;
        NanbeigeStreamParser parser{true};
        std::vector<int32_t> full_history;
        std::vector<int32_t> generated_ids;
        bool hit_eos = false;
    };

    std::vector<int32_t> free_pages_;
    std::unordered_map<uint64_t, CachedPage> prefix_cache_;
    std::vector<bool> page_dflash_valid_;
    uint64_t lru_clock_ = 1;

    int32_t alloc_page();
    void free_unreferenced_page(int32_t page_id);
    void release_slot_pages(SeqSlot& s, uint32_t max_seq_ctx);
    uint64_t hash_page(uint64_t prev_hash, const int32_t* toks) const;

    void scheduler_loop();
    void handle_client(int client_fd);
    int32_t sample_token(const float* logits, float temp, float top_p);
    void emit_tokens_to_req(SeqSlot& s, const std::vector<int32_t>& toks);
    void finish_slot(SeqSlot& s, const std::string& reason, uint32_t max_seq_ctx);
};

} // namespace nbvk
