#pragma once

#include "abi.hpp"
#include "metal_context.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace nb {

enum LoraProjKind : int {
    LORA_Q = 0,
    LORA_K = 1,
    LORA_V = 2,
    LORA_O = 3,
    LORA_GATE = 4,
    LORA_UP = 5,
    LORA_DOWN = 6,
    LORA_PROJ_COUNT = 7,
};

struct LoraPair {
    bool present = false;
    uint32_t rank = 0;
    uint32_t in_dim = 0;
    uint32_t out_dim = 0;
    float scale = 0.0f;
#ifdef __OBJC__
    id<MTLBuffer> A = nil; // BF16 [rank, in_dim]
    id<MTLBuffer> B = nil; // BF16 [out_dim, rank]
#else
    void* A = nullptr;
    void* B = nullptr;
#endif
};

class LoraAdapter {
public:
    bool load(MetalContext& ctx, const std::string& dir, uint32_t n_logical_layers, uint32_t n_phys_layers, std::string* err = nullptr);
    void unload();

    bool active() const { return active_; }
    uint32_t max_rank() const { return max_rank_; }
    const LoraPair& pair(uint32_t logical_layer, uint32_t phys_layer, LoraProjKind proj) const;
    bool has_ffn_gate_or_up(uint32_t logical_layer, uint32_t phys_layer) const;

#ifdef __OBJC__
    void encode_proj(MetalContext& ctx,
                     id<MTLComputeCommandEncoder> enc,
                     uint32_t logical_layer,
                     uint32_t phys_layer,
                     LoraProjKind proj,
                     id<MTLBuffer> x_buf, size_t x_off,
                     id<MTLBuffer> out_buf, size_t out_off,
                     id<MTLBuffer> tmp_buf,
                     uint32_t m_rows,
                     uint32_t out_stride,
                     uint32_t out_col_off) const;
#endif

private:
    bool active_ = false;
    bool expanded_layers_ = false;
    uint32_t max_rank_ = 0;
    uint32_t n_layers_alloc_ = 0;
    std::vector<LoraPair> pairs_; // [n_layers_alloc_ * LORA_PROJ_COUNT]
    static const LoraPair kEmpty;
};

} // namespace nb
