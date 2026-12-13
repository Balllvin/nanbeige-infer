#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NbEngineHandle NbEngineHandle;

typedef struct NbEngineConfig {
    const char* model_gguf;
    const char* draft_gguf;     // NULL or empty if disabled
    const char* lora_dir;       // NULL or empty if none
    const char* kernels_dir;
    const char* cache_dir;      // NULL or empty for ~/.cache/nanbeige-infer
    const char* kv_format;      // "q4_0" or "nvfp4"
    double kv_budget_gb;        // default 16.0 (fits 1x256K / 8x32K cleanly <= 22 GB total)
    int32_t max_slots;          // default 32
    int32_t enable_dflash2;     // 0 or 1
    int32_t dflash2_max_batch;  // default 4
} NbEngineConfig;

typedef struct NbEngineStats {
    double phys_footprint_gb;
    double resident_gb;
    double weights_gb;
    double kv_cap_gb;
    double kv_used_gb;
    uint32_t kv_pages_total;
    uint32_t kv_pages_used;
    uint32_t kv_pages_cached;
    uint32_t max_tokens_capacity;
    int32_t dflash2_enabled;
    int32_t lora_enabled;
    char device_name[128];
} NbEngineStats;

typedef void (*NbTokenCallback)(int32_t token_id, int32_t is_finished,
                                double prefill_s, double decode_s,
                                int32_t n_prompt, int32_t n_gen,
                                void* user_data);

NbEngineHandle* nb_engine_create(const NbEngineConfig* cfg, char* err_buf, size_t err_buf_len);
void nb_engine_destroy(NbEngineHandle* eng);
void nb_engine_get_stats(NbEngineHandle* eng, NbEngineStats* out);

// Synchronous streaming generation for HTTP/worker threads (thread-safe via continuous batching scheduler)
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
    void* user_data);

// Runtime LoRA hot-reload (NULL or "" unloads LoRA)
int nb_engine_set_lora(NbEngineHandle* eng, const char* lora_dir, char* err_buf, size_t err_buf_len);

#ifdef __cplusplus
}
#endif
