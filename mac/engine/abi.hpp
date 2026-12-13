#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#define NB_CONST constant constexpr
#else
#include <stdint.h>
#define NB_CONST inline constexpr
#endif

// Quantized weight format IDs (MDGG0001 64-row interleaved plane layout)
#define NB_FMT_Q4K 0u
#define NB_FMT_Q6K 1u
#define NB_FMT_Q80 2u
#define NB_FMT_COUNT 3u

#define NB_QUANT_TILE_ROWS 64u
#define NB_KV_PAGE_TOKENS 32u

// KV cache formats (both exactly 49.5 KiB/token across 44 logical layers)
#define NB_KV_FMT_Q4_0 0u
#define NB_KV_FMT_NVFP4 1u

// Epilogue modes for GEMV / GEMM kernels
#define NB_EP_NONE 0u
#define NB_EP_RESIDUAL 1u
#define NB_EP_SILU_MUL 2u

// Paged KV cache geometry for a single page (32 tokens, 1 KV head, head_dim=128):
//   codes:  [32][64] bytes = 2048 bytes (2x uint4 per token)
//   scales: [32][8]  bytes =  256 bytes (fp16[4] for q4_0, fp8_e4m3[8] for nvfp4)
// Total per (page, logical_layer, kv_head) = 2304 bytes (for K) + 2304 bytes (for V).
// Note: K and V are stored in separate contiguous arrays per page so K-only reads
// in attention skip V's cache lines completely.
#define NB_KV_CODES_BYTES_PER_TOK 64u
#define NB_KV_SCALES_BYTES_PER_TOK 8u
#define NB_KV_SLICE_BYTES (NB_KV_PAGE_TOKENS * (NB_KV_CODES_BYTES_PER_TOK + NB_KV_SCALES_BYTES_PER_TOK))

struct NbRepackParams {
    uint32_t fmt;
    uint32_t rows;      // N (multiple of 64)
    uint32_t cols;      // K (multiple of 256)
    uint32_t row_bytes; // native bytes per row
};

struct NbGemvParams {
    uint32_t fmt;
    uint32_t rows;       // N
    uint32_t cols;       // K
    uint32_t splits;     // K partitions (grid.y)
    uint32_t epilogue;   // NB_EP_*
    uint32_t out_stride; // output row stride in elements (for fused slices)
    uint32_t out_offset; // column offset in output
    uint32_t m_rows;     // batch rows (1 or 2)
};

struct NbGemmNaxParams {
    uint32_t fmt;
    uint32_t rows;       // N
    uint32_t cols;       // K
    uint32_t m_rows;     // actual M
    uint32_t splits;     // K partitions (grid.y)
    uint32_t epilogue;   // NB_EP_*
    uint32_t out_stride;
    uint32_t out_offset;
    uint32_t col_tiles;  // N / 32
    uint32_t row_tiles;  // ceil(M / (16 * Fragments))
};

struct NbRmsNormParams {
    uint32_t rows;
    uint32_t dim;
    float    eps;
    uint32_t has_residual;
};

struct NbRopeKvParams {
    uint32_t n_tokens;
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    float    rope_theta;
    uint32_t kv_fmt;       // NB_KV_FMT_*
    uint32_t layer_idx;    // logical layer 0..43
    uint32_t n_layers;     // 44
    uint32_t q_row_stride; // elements between query token rows (e.g. 6144 or 8192)
    uint32_t kv_row_stride;// elements between K/V token rows (e.g. 1024 or 8192)
};

struct NbAttnDecodeParams {
    uint32_t n_seqs;
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t kv_fmt;
    uint32_t layer_idx;
    uint32_t n_layers;
    uint32_t max_splits;
    float    scale;
    uint32_t q_row_stride; // elements between query token rows
};

struct NbAttnSeqDesc {
    uint32_t q_row_offset;   // first query token index in Q buffer
    uint32_t n_q_tokens;     // 1 for plain decode, T for verify/prefill
    uint32_t kv_len;         // total visible KV tokens (including current tokens)
    uint32_t q_pos_start;    // position of q_row_offset (for causal mask)
    uint32_t page_table_off; // offset into flat page_ids array
    uint32_t n_splits;       // split-K count for this sequence
    uint32_t split_base;     // base slot in partials/stats
    uint32_t tree_mask_off;  // 0xFFFFFFFF if causal, else offset into tree_ancestors[n_q_tokens]
};

struct NbEmbedParams {
    uint32_t n_tokens;
    uint32_t dim;
    uint32_t row_bytes;
    uint32_t _pad0;
};

struct NbArgmaxParams {
    uint32_t n_tokens;
    uint32_t vocab_size;
    uint32_t _pad0;
    uint32_t _pad1;
};

struct NbLoraParams {
    uint32_t m_rows;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t rank;
    float    scale;
    uint32_t out_stride;
    uint32_t out_offset;
    uint32_t _pad0;
};

struct NbDflashCaptureParams {
    uint32_t m_rows;
    uint32_t hidden_size;
    uint32_t tap_idx;
    uint32_t n_taps;
};

struct NbDflashConvParams {
    uint32_t n_blocks;
    uint32_t block_size;
    uint32_t hidden_size;
    uint32_t group_size;
    uint32_t kernel_size;
    uint32_t side; // 0 = pre, 1 = post
    uint32_t add_residual;
    uint32_t _pad1;
};

struct NbDflashSelectorParams {
    uint32_t n_seqs;
    uint32_t n_block_pred; // block_size - 1 (7)
    uint32_t vocab_size;
    uint32_t rank;
    uint32_t top_k;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
