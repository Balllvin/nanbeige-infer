#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace nbvk {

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
    BF16 = 30,
};

#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};
struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
#pragma pack(pop)
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 size");
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K size");
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K size");

float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);

void dequant_row_q4_k(const void* src, float* dst, int64_t k);
void dequant_row_q6_k(const void* src, float* dst, int64_t k);
void dequant_row_q4_0(const void* src, float* dst, int64_t k);
bool run_dequant_self_test();

using GgufValue = std::variant<
    uint8_t, int8_t, uint16_t, int16_t,
    uint32_t, int32_t, float, bool,
    std::string, uint64_t, int64_t, double,
    std::vector<std::string>,
    std::vector<int32_t>,
    std::vector<uint32_t>,
    std::vector<float>
>;

struct GgufTensor {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    GgmlType type = GgmlType::F32;
    uint64_t offset = 0;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;

    int64_t ne0() const { return static_cast<int64_t>(dims[0]); }
    int64_t ne1() const { return static_cast<int64_t>(dims[1]); }
    int64_t ne2() const { return static_cast<int64_t>(dims[2]); }
    int64_t ne3() const { return static_cast<int64_t>(dims[3]); }
    int64_t n_elements() const {
        int64_t n = 1;
        for (uint32_t i = 0; i < n_dims; ++i) n *= static_cast<int64_t>(dims[i]);
        return n;
    }
};

class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile();

    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    bool open(const std::string& path);
    void close();

    const GgufTensor* find_tensor(const std::string& name) const;
    const GgufValue* find_kv(const std::string& key) const;

    std::string get_str(const std::string& key, const std::string& def = "") const;
    uint32_t get_u32(const std::string& key, uint32_t def = 0) const;
    int32_t get_i32(const std::string& key, int32_t def = 0) const;
    float get_f32(const std::string& key, float def = 0.0f) const;
    bool get_bool(const std::string& key, bool def = false) const;

    const std::vector<GgufTensor>& tensors() const { return tensors_; }
    const std::unordered_map<std::string, GgufValue>& kvs() const { return kvs_; }

private:
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t file_size_ = 0;
    std::vector<GgufTensor> tensors_;
    std::unordered_map<std::string, size_t> tensor_map_;
    std::unordered_map<std::string, GgufValue> kvs_;
};

// Lossless SoA repacking for Polaris10 wavefront-64 coalescing:
// Q4_K: 144 B/block -> meta plane (16 B/block: {u32 dm, u32 scales[3]}) + qs plane (128 B/block)
// Q6_K: 210 B/block -> ql (128 B/block), qh (64 B/block), scales (16 B/block), d (2 B/block fp16)
struct RepackedQ4K {
    std::vector<uint8_t> meta; // nb * 16 bytes
    std::vector<uint8_t> qs;   // nb * 128 bytes
};

struct RepackedQ6K {
    std::vector<uint8_t> ql;     // nb * 128 bytes
    std::vector<uint8_t> qh;     // nb * 64 bytes
    std::vector<uint8_t> scales; // nb * 16 bytes
    std::vector<uint16_t> d;     // nb * 2 bytes
};

void repack_q4_k(const void* src, size_t n_blocks, RepackedQ4K& out);
void repack_q6_k(const void* src, size_t n_blocks, RepackedQ6K& out);

} // namespace nbvk
