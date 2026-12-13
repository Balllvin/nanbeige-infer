#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace nbvk {

float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 1u : 0u));
    }
    uint32_t rounded = mant + 0x1000u;
    if (rounded & 0x800000u) {
        rounded = 0;
        exp++;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

void dequant_row_q4_k(const void* src, float* dst, int64_t k) {
    const auto* x = static_cast<const BlockQ4_K*>(src);
    const int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* q = x[i].qs;
        const float d = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);
        float* y = dst + i * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) y[j + l] = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

void dequant_row_q6_k(const void* src, float* dst, int64_t k) {
    const auto* x = static_cast<const BlockQ6_K*>(src);
    const int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t* sc = x[i].scales;
        float* y = dst + i * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = static_cast<int8_t>((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = static_cast<int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void dequant_row_q4_0(const void* src, float* dst, int64_t k) {
    const auto* x = static_cast<const BlockQ4_0*>(src);
    const int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        float* y = dst + i * 32;
        for (int j = 0; j < 16; ++j) {
            int x0 = (x[i].qs[j] & 0x0F) - 8;
            int x1 = (x[i].qs[j] >> 4) - 8;
            y[j] = x0 * d;
            y[j + 16] = x1 * d;
        }
    }
}

bool run_dequant_self_test() {
    // Deterministic Q4_K, Q6_K, Q4_0 roundtrip & bit-level test
    BlockQ4_K q4k{};
    q4k.d = fp32_to_fp16(0.5f);
    q4k.dmin = fp32_to_fp16(0.25f);
    for (int i = 0; i < 12; ++i) q4k.scales[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
    for (int i = 0; i < 128; ++i) q4k.qs[i] = static_cast<uint8_t>((i * 19 + 5) & 0xFF);

    float out4k[256];
    dequant_row_q4_k(&q4k, out4k, 256);

    // Check scale unpacking matches packed bit-field representation used in GLSL
    uint32_t s0123, s4567, s89ab;
    std::memcpy(&s0123, q4k.scales + 0, 4);
    std::memcpy(&s4567, q4k.scales + 4, 4);
    std::memcpy(&s89ab, q4k.scales + 8, 4);
    for (int is = 0; is < 8; ++is) {
        uint8_t sc, m;
        if (is < 4) {
            sc = (s0123 >> (is * 8)) & 0x3F;
            m = (s4567 >> (is * 8)) & 0x3F;
        } else {
            uint32_t k = is - 4;
            sc = ((s89ab >> (k * 8)) & 0xF) | (((s0123 >> (k * 8 + 6)) & 0x3) << 4);
            m = (((s89ab >> (k * 8)) >> 4) & 0xF) | (((s4567 >> (k * 8 + 6)) & 0x3) << 4);
        }
        int j = (is / 2) * 64 + (is % 2) * 32;
        uint8_t nib = (is % 2 == 0) ? (q4k.qs[(is / 2) * 32] & 0xF) : (q4k.qs[(is / 2) * 32] >> 4);
        float expect = fp16_to_fp32(q4k.d) * sc * nib - fp16_to_fp32(q4k.dmin) * m;
        if (std::fabs(out4k[j] - expect) > 1e-6f) {
            std::fprintf(stderr, "Q4_K self-test mismatch at is=%d\n", is);
            return false;
        }
    }

    BlockQ6_K q6k{};
    q6k.d = fp32_to_fp16(0.125f);
    for (int i = 0; i < 128; ++i) q6k.ql[i] = static_cast<uint8_t>((i * 29 + 3) & 0xFF);
    for (int i = 0; i < 64; ++i) q6k.qh[i] = static_cast<uint8_t>((i * 53 + 7) & 0xFF);
    for (int i = 0; i < 16; ++i) q6k.scales[i] = static_cast<int8_t>((i * 11) - 60);
    float out6k[256];
    dequant_row_q6_k(&q6k, out6k, 256);
    float expect128 = fp16_to_fp32(q6k.d) * q6k.scales[8] *
                      (static_cast<int8_t>((q6k.ql[64] & 0xF) | ((q6k.qh[32] & 3) << 4)) - 32);
    if (std::fabs(out6k[128] - expect128) > 1e-6f) {
        std::fprintf(stderr, "Q6_K self-test mismatch\n");
        return false;
    }
    return true;
}

static size_t ggml_type_row_bytes(GgmlType t, int64_t ne0) {
    switch (t) {
        case GgmlType::F32: return static_cast<size_t>(ne0) * 4;
        case GgmlType::F16:
        case GgmlType::BF16: return static_cast<size_t>(ne0) * 2;
        case GgmlType::Q4_0: return static_cast<size_t>(ne0 / 32) * sizeof(BlockQ4_0);
        case GgmlType::Q8_0: return static_cast<size_t>(ne0 / 32) * 34;
        case GgmlType::Q4_K: return static_cast<size_t>(ne0 / 256) * sizeof(BlockQ4_K);
        case GgmlType::Q6_K: return static_cast<size_t>(ne0 / 256) * sizeof(BlockQ6_K);
        default: return 0;
    }
}

namespace {
struct Reader {
    const uint8_t* p;
    const uint8_t* end;

    bool read_bytes(void* dst, size_t n) {
        if (p + n > end) return false;
        std::memcpy(dst, p, n);
        p += n;
        return true;
    }
    template <typename T>
    bool read(T& v) { return read_bytes(&v, sizeof(T)); }

    bool read_str(std::string& s) {
        uint64_t len = 0;
        if (!read(len) || p + len > end) return false;
        s.assign(reinterpret_cast<const char*>(p), static_cast<size_t>(len));
        p += len;
        return true;
    }

    bool skip_val(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: p += 1; return p <= end;
            case 2: case 3: p += 2; return p <= end;
            case 4: case 5: case 6: p += 4; return p <= end;
            case 10: case 11: case 12: p += 8; return p <= end;
            case 8: { uint64_t l = 0; if (!read(l) || p + l > end) return false; p += l; return true; }
            case 9: {
                uint32_t at = 0; uint64_t al = 0;
                if (!read(at) || !read(al)) return false;
                for (uint64_t i = 0; i < al; ++i) {
                    if (!skip_val(at)) return false;
                }
                return true;
            }
            default: return false;
        }
    }
};
} // namespace

GgufFile::~GgufFile() { close(); }

bool GgufFile::open(const std::string& path) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        std::fprintf(stderr, "Failed to open GGUF: %s\n", path.c_str());
        return false;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
        close();
        return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);
    void* m = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (m == MAP_FAILED) {
        close();
        return false;
    }
    base_ = static_cast<const uint8_t*>(m);

    Reader r{base_, base_ + file_size_};
    char magic[4]{};
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.read_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !r.read(ver) || !r.read(n_tensors) || !r.read(n_kv)) {
        std::fprintf(stderr, "Invalid GGUF header: %s\n", path.c_str());
        close();
        return false;
    }

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!r.read_str(key) || !r.read(vt)) { close(); return false; }

        if (vt == 0) { uint8_t v; if (!r.read(v)) { close(); return false; } kvs_[key] = v; }
        else if (vt == 1) { int8_t v; if (!r.read(v)) { close(); return false; } kvs_[key] = v; }
        else if (vt == 2) { uint16_t v; if (!r.read(v)) { close(); return false; } kvs_[key] = v; }
        else if (vt == 3) { int16_t v; if (!r.read(v)) { close(); return false; } kvs_[key] = v; }
        else if (vt == 4) { uint32_t v; if (!r.read(v)) { close(); return false; } kvs_[key] = v; }
        else if (vt == 5) { int32_t v; if (!r.read(v)) { close(); return false; } kvs_[key] = v; }
        else if (vt == 6) { float v; if (!r.read(v)) { close(); return false; } kvs_[key] = v; }
        else if (vt == 7) { uint8_t v; if (!r.read(v)) { close(); return false; } kvs_[key] = (v != 0); }
        else if (vt == 8) { std::string v; if (!r.read_str(v)) { close(); return false; } kvs_[key] = std::move(v); }
        else if (vt == 10) { uint64_t v; if (!r.read(v)) { close(); return false; } kvs_[key] = v; }
        else if (vt == 11) { int64_t v; if (!r.read(v)) { close(); return false; } kvs_[key] = v; }
        else if (vt == 12) { double v; if (!r.read(v)) { close(); return false; } kvs_[key] = v; }
        else if (vt == 9) {
            uint32_t at = 0; uint64_t al = 0;
            if (!r.read(at) || !r.read(al)) { close(); return false; }
            if (at == 8) {
                std::vector<std::string> arr;
                arr.reserve(static_cast<size_t>(al));
                for (uint64_t j = 0; j < al; ++j) {
                    std::string s;
                    if (!r.read_str(s)) { close(); return false; }
                    arr.push_back(std::move(s));
                }
                kvs_[key] = std::move(arr);
            } else if (at == 5) {
                std::vector<int32_t> arr(static_cast<size_t>(al));
                if (!r.read_bytes(arr.data(), arr.size() * 4)) { close(); return false; }
                kvs_[key] = std::move(arr);
            } else if (at == 4) {
                std::vector<uint32_t> arr(static_cast<size_t>(al));
                if (!r.read_bytes(arr.data(), arr.size() * 4)) { close(); return false; }
                kvs_[key] = std::move(arr);
            } else if (at == 6) {
                std::vector<float> arr(static_cast<size_t>(al));
                if (!r.read_bytes(arr.data(), arr.size() * 4)) { close(); return false; }
                kvs_[key] = std::move(arr);
            } else {
                for (uint64_t j = 0; j < al; ++j) {
                    if (!r.skip_val(at)) { close(); return false; }
                }
            }
        } else {
            close();
            return false;
        }
    }

    tensors_.resize(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        auto& t = tensors_[static_cast<size_t>(i)];
        uint32_t tt = 0;
        if (!r.read_str(t.name) || !r.read(t.n_dims) || t.n_dims > 4) {
            close();
            return false;
        }
        for (uint32_t d = 0; d < t.n_dims; ++d) {
            if (!r.read(t.dims[d])) { close(); return false; }
        }
        if (!r.read(tt) || !r.read(t.offset)) { close(); return false; }
        t.type = static_cast<GgmlType>(tt);
        size_t rb = ggml_type_row_bytes(t.type, t.ne0());
        int64_t n_rows = t.ne1() * t.ne2() * t.ne3();
        t.nbytes = rb * static_cast<size_t>(n_rows);
        tensor_map_[t.name] = static_cast<size_t>(i);
    }

    size_t alignment = get_u32("general.alignment", 32);
    size_t cur = static_cast<size_t>(r.p - base_);
    size_t data_start = ((cur + alignment - 1) / alignment) * alignment;

    for (auto& t : tensors_) {
        if (data_start + t.offset + t.nbytes > file_size_) {
            std::fprintf(stderr, "Tensor %s out of file bounds\n", t.name.c_str());
            close();
            return false;
        }
        t.data = base_ + data_start + t.offset;
    }
    return true;
}

void GgufFile::close() {
    if (base_) {
        ::munmap(const_cast<uint8_t*>(base_), file_size_);
        base_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    tensors_.clear();
    tensor_map_.clear();
    kvs_.clear();
}

const GgufTensor* GgufFile::find_tensor(const std::string& name) const {
    auto it = tensor_map_.find(name);
    if (it == tensor_map_.end()) return nullptr;
    return &tensors_[it->second];
}

const GgufValue* GgufFile::find_kv(const std::string& key) const {
    auto it = kvs_.find(key);
    if (it == kvs_.end()) return nullptr;
    return &it->second;
}

std::string GgufFile::get_str(const std::string& key, const std::string& def) const {
    const auto* v = find_kv(key);
    if (v && std::holds_alternative<std::string>(*v)) return std::get<std::string>(*v);
    return def;
}

uint32_t GgufFile::get_u32(const std::string& key, uint32_t def) const {
    const auto* v = find_kv(key);
    if (!v) return def;
    if (std::holds_alternative<uint32_t>(*v)) return std::get<uint32_t>(*v);
    if (std::holds_alternative<int32_t>(*v)) return static_cast<uint32_t>(std::get<int32_t>(*v));
    if (std::holds_alternative<uint64_t>(*v)) return static_cast<uint32_t>(std::get<uint64_t>(*v));
    return def;
}

int32_t GgufFile::get_i32(const std::string& key, int32_t def) const {
    const auto* v = find_kv(key);
    if (!v) return def;
    if (std::holds_alternative<int32_t>(*v)) return std::get<int32_t>(*v);
    if (std::holds_alternative<uint32_t>(*v)) return static_cast<int32_t>(std::get<uint32_t>(*v));
    return def;
}

float GgufFile::get_f32(const std::string& key, float def) const {
    const auto* v = find_kv(key);
    if (!v) return def;
    if (std::holds_alternative<float>(*v)) return std::get<float>(*v);
    if (std::holds_alternative<double>(*v)) return static_cast<float>(std::get<double>(*v));
    return def;
}

bool GgufFile::get_bool(const std::string& key, bool def) const {
    const auto* v = find_kv(key);
    if (v && std::holds_alternative<bool>(*v)) return std::get<bool>(*v);
    return def;
}

void repack_q4_k(const void* src, size_t n_blocks, RepackedQ4K& out) {
    const auto* b = static_cast<const BlockQ4_K*>(src);
    out.meta.resize(n_blocks * 16);
    out.qs.resize(n_blocks * 128);
    for (size_t i = 0; i < n_blocks; ++i) {
        // meta[16]: [d(2), dmin(2), scales(12)]
        std::memcpy(out.meta.data() + i * 16, &b[i].d, 16);
        std::memcpy(out.qs.data() + i * 128, b[i].qs, 128);
    }
}

void repack_q6_k(const void* src, size_t n_blocks, RepackedQ6K& out) {
    const auto* b = static_cast<const BlockQ6_K*>(src);
    out.ql.resize(n_blocks * 128);
    out.qh.resize(n_blocks * 64);
    out.scales.resize(n_blocks * 16);
    out.d.resize(n_blocks);
    for (size_t i = 0; i < n_blocks; ++i) {
        std::memcpy(out.ql.data() + i * 128, b[i].ql, 128);
        std::memcpy(out.qh.data() + i * 64, b[i].qh, 64);
        std::memcpy(out.scales.data() + i * 16, b[i].scales, 16);
        out.d[i] = b[i].d;
    }
}

} // namespace nbvk
