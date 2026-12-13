#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace nb {

enum class GgmlType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    BF16 = 30,
};

struct GgufTensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1}; // GGUF order: dims[0] is innermost (K), dims[1] is N
    GgmlType type = GgmlType::F32;
    uint64_t data_offset = 0; // absolute file byte offset
    uint64_t nbytes = 0;
};

struct GgufModelMeta {
    std::string arch;
    uint32_t n_phys_layers = 0;
    uint32_t n_loops = 1;
    bool skip_loop_final_norm = false;
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 128;
    uint32_t vocab_size = 0;
    uint32_t bos_token_id = 166100;
    uint32_t eos_token_id = 166101;
    float rope_theta = 120000000.0f;
    float rms_norm_eps = 1e-5f;

    // DFlash2 metadata (populated if arch == "dflash")
    uint32_t dflash_block_size = 0;
    uint32_t dflash_conv_kernel_size = 0;
    uint32_t dflash_conv_group_size = 0;
    uint32_t dflash_selector_rank = 0;
    uint32_t dflash_selector_top_k = 0;
    uint32_t dflash_mask_token_id = 166143;
    std::vector<uint32_t> dflash_target_layers;
};

class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile();

    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    bool open(const std::string& path, std::string* err = nullptr);
    void close();

    const GgufModelMeta& meta() const { return meta_; }
    const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }
    const GgufTensorInfo* find(const std::string& name) const;

    // Reads tensor payload directly into dst (pread, F_NOCACHE)
    bool read_tensor(const GgufTensorInfo& info, void* dst, std::string* err = nullptr) const;
    bool read_range(uint64_t file_offset, size_t nbytes, void* dst, std::string* err = nullptr) const;

    static size_t ggml_type_block_elems(GgmlType t);
    static size_t ggml_type_block_bytes(GgmlType t);
    static size_t tensor_nbytes(GgmlType t, const uint64_t dims[4], uint32_t n_dims);

private:
    int fd_ = -1;
    uint64_t data_base_offset_ = 0;
    GgufModelMeta meta_;
    std::vector<GgufTensorInfo> tensors_;
    std::unordered_map<std::string, size_t> name_to_idx_;
};

} // namespace nb
