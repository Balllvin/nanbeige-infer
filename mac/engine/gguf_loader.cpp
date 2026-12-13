#include "gguf_loader.hpp"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace nb {

namespace {

enum GgufValType : uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12,
};

class BufferedFdReader {
public:
    explicit BufferedFdReader(int fd) : fd_(fd), buf_(1 << 20), pos_(0), len_(0), file_off_(0) {}

    bool read_bytes(void* dst, size_t n) {
        auto* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            if (pos_ == len_) {
                if (!refill()) return false;
            }
            const size_t avail = len_ - pos_;
            const size_t take = n < avail ? n : avail;
            std::memcpy(out, buf_.data() + pos_, take);
            pos_ += take;
            out += take;
            n -= take;
        }
        return true;
    }

    template <typename T>
    bool read_pod(T& v) {
        return read_bytes(&v, sizeof(T));
    }

    bool read_string(std::string& s) {
        uint64_t n = 0;
        if (!read_pod(n)) return false;
        if (n > (64ULL << 20)) return false;
        s.resize(n);
        if (n == 0) return true;
        return read_bytes(s.data(), n);
    }

    bool skip(size_t n) {
        while (n > 0) {
            if (pos_ == len_) {
                const uint64_t cur = offset();
                file_off_ = cur + n;
                pos_ = 0;
                len_ = 0;
                return true;
            }
            const size_t avail = len_ - pos_;
            const size_t take = n < avail ? n : avail;
            pos_ += take;
            n -= take;
        }
        return true;
    }

    uint64_t offset() const { return file_off_ - len_ + pos_; }

private:
    bool refill() {
        ssize_t r = ::pread(fd_, buf_.data(), buf_.size(), static_cast<off_t>(file_off_));
        if (r <= 0) return false;
        file_off_ += static_cast<uint64_t>(r);
        pos_ = 0;
        len_ = static_cast<size_t>(r);
        return true;
    }

    int fd_;
    std::vector<uint8_t> buf_;
    size_t pos_;
    size_t len_;
    uint64_t file_off_;
};

static size_t scalar_size(uint32_t t) {
    switch (t) {
        case UINT8:
        case INT8:
        case BOOL: return 1;
        case UINT16:
        case INT16: return 2;
        case UINT32:
        case INT32:
        case FLOAT32: return 4;
        case UINT64:
        case INT64:
        case FLOAT64: return 8;
        default: return 0;
    }
}

static bool skip_gguf_val(BufferedFdReader& r, uint32_t t) {
    if (const size_t sz = scalar_size(t)) {
        return r.skip(sz);
    }
    if (t == STRING) {
        uint64_t n = 0;
        if (!r.read_pod(n)) return false;
        return r.skip(n);
    }
    if (t == ARRAY) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!r.read_pod(et) || !r.read_pod(cnt)) return false;
        if (const size_t sz = scalar_size(et)) {
            return r.skip(sz * cnt);
        }
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!skip_gguf_val(r, et)) return false;
        }
        return true;
    }
    return false;
}

static bool read_u32_val(BufferedFdReader& r, uint32_t t, uint32_t& out) {
    if (t == UINT32) { return r.read_pod(out); }
    if (t == INT32) { int32_t v = 0; if (!r.read_pod(v)) return false; out = static_cast<uint32_t>(v); return true; }
    if (t == UINT64) { uint64_t v = 0; if (!r.read_pod(v)) return false; out = static_cast<uint32_t>(v); return true; }
    if (t == INT64) { int64_t v = 0; if (!r.read_pod(v)) return false; out = static_cast<uint32_t>(v); return true; }
    return skip_gguf_val(r, t);
}

static bool read_f32_val(BufferedFdReader& r, uint32_t t, float& out) {
    if (t == FLOAT32) { return r.read_pod(out); }
    if (t == FLOAT64) { double v = 0; if (!r.read_pod(v)) return false; out = static_cast<float>(v); return true; }
    return skip_gguf_val(r, t);
}

static bool read_bool_val(BufferedFdReader& r, uint32_t t, bool& out) {
    if (t == BOOL || t == UINT8) { uint8_t v = 0; if (!r.read_pod(v)) return false; out = (v != 0); return true; }
    return skip_gguf_val(r, t);
}

} // namespace

GgufFile::~GgufFile() {
    close();
}

void GgufFile::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    tensors_.clear();
    name_to_idx_.clear();
}

size_t GgufFile::ggml_type_block_elems(GgmlType t) {
    switch (t) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16: return 1;
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::Q8_1: return 32;
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::Q8_K: return 256;
    }
    return 0;
}

size_t GgufFile::ggml_type_block_bytes(GgmlType t) {
    switch (t) {
        case GgmlType::F32: return 4;
        case GgmlType::F16:
        case GgmlType::BF16: return 2;
        case GgmlType::Q4_0: return 18;
        case GgmlType::Q4_1: return 20;
        case GgmlType::Q5_0: return 22;
        case GgmlType::Q5_1: return 24;
        case GgmlType::Q8_0: return 34;
        case GgmlType::Q8_1: return 36;
        case GgmlType::Q2_K: return 84;
        case GgmlType::Q3_K: return 110;
        case GgmlType::Q4_K: return 144;
        case GgmlType::Q5_K: return 176;
        case GgmlType::Q6_K: return 210;
        case GgmlType::Q8_K: return 292;
    }
    return 0;
}

size_t GgufFile::tensor_nbytes(GgmlType t, const uint64_t dims[4], uint32_t n_dims) {
    if (n_dims == 0) return 0;
    const size_t be = ggml_type_block_elems(t);
    const size_t bb = ggml_type_block_bytes(t);
    if (be == 0 || bb == 0) return 0;
    uint64_t rows = 1;
    for (uint32_t d = 1; d < n_dims; ++d) rows *= dims[d];
    return static_cast<size_t>((dims[0] / be) * bb * rows);
}

bool GgufFile::open(const std::string& path, std::string* err) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        if (err) *err = "failed to open " + path + ": " + std::strerror(errno);
        return false;
    }
#ifdef F_NOCACHE
    ::fcntl(fd_, F_NOCACHE, 1);
#endif

    BufferedFdReader r(fd_);
    char magic[4] = {};
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!r.read_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !r.read_pod(version) || version < 2 || version > 3 ||
        !r.read_pod(n_tensors) || !r.read_pod(n_kv)) {
        if (err) *err = "invalid GGUF header in " + path;
        close();
        return false;
    }

    uint32_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!r.read_string(key) || !r.read_pod(vt)) {
            if (err) *err = "corrupt GGUF KV entry";
            close();
            return false;
        }
        if (key == "general.alignment") {
            read_u32_val(r, vt, alignment);
        } else if (key == "general.architecture" && vt == STRING) {
            r.read_string(meta_.arch);
        } else if (key == "tokenizer.ggml.bos_token_id") {
            read_u32_val(r, vt, meta_.bos_token_id);
        } else if (key == "tokenizer.ggml.eos_token_id") {
            read_u32_val(r, vt, meta_.eos_token_id);
        } else if (key == "tokenizer.ggml.mask_token_id") {
            read_u32_val(r, vt, meta_.dflash_mask_token_id);
        } else if (key.size() > 12 && key.find(".block_count") == key.size() - 12) {
            read_u32_val(r, vt, meta_.n_phys_layers);
        } else if (key.size() > 17 && key.find(".embedding_length") == key.size() - 17) {
            read_u32_val(r, vt, meta_.hidden_size);
        } else if (key.size() > 20 && key.find(".feed_forward_length") == key.size() - 20) {
            read_u32_val(r, vt, meta_.intermediate_size);
        } else if (key.size() > 21 && key.find(".attention.head_count") == key.size() - 21) {
            read_u32_val(r, vt, meta_.n_heads);
        } else if (key.size() > 24 && key.find(".attention.head_count_kv") == key.size() - 24) {
            read_u32_val(r, vt, meta_.n_kv_heads);
        } else if (key.size() > 21 && key.find(".attention.key_length") == key.size() - 21) {
            read_u32_val(r, vt, meta_.head_dim);
        } else if (key.size() > 15 && key.find(".rope.freq_base") == key.size() - 15) {
            read_f32_val(r, vt, meta_.rope_theta);
        } else if (key.size() > 33 && key.find(".attention.layer_norm_rms_epsilon") == key.size() - 33) {
            read_f32_val(r, vt, meta_.rms_norm_eps);
        } else if (key.size() > 11 && key.find(".vocab_size") == key.size() - 11) {
            read_u32_val(r, vt, meta_.vocab_size);
        } else if (key == "nanbeige.num_loops") {
            read_u32_val(r, vt, meta_.n_loops);
        } else if (key == "nanbeige.skip_loop_final_norm") {
            read_bool_val(r, vt, meta_.skip_loop_final_norm);
        } else if (key == "dflash.block_size") {
            read_u32_val(r, vt, meta_.dflash_block_size);
        } else if (key == "dflash.conv_kernel_size") {
            read_u32_val(r, vt, meta_.dflash_conv_kernel_size);
        } else if (key == "dflash.conv_group_size") {
            read_u32_val(r, vt, meta_.dflash_conv_group_size);
        } else if (key == "dflash.selector_rank") {
            read_u32_val(r, vt, meta_.dflash_selector_rank);
        } else if (key == "dflash.selector_top_k") {
            read_u32_val(r, vt, meta_.dflash_selector_top_k);
        } else if (key == "dflash.target_layers" && vt == ARRAY) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!r.read_pod(et) || !r.read_pod(cnt)) { close(); return false; }
            meta_.dflash_target_layers.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) {
                uint32_t v = 0;
                if (!read_u32_val(r, et, v)) { close(); return false; }
                meta_.dflash_target_layers[j] = v;
            }
        } else {
            if (!skip_gguf_val(r, vt)) {
                if (err) *err = "failed skipping GGUF KV key=" + key;
                close();
                return false;
            }
        }
    }

    tensors_.resize(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        auto& ti = tensors_[i];
        if (!r.read_string(ti.name) || !r.read_pod(ti.n_dims) || ti.n_dims > 4) {
            if (err) *err = "corrupt GGUF tensor info";
            close();
            return false;
        }
        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            if (!r.read_pod(ti.dims[d])) { close(); return false; }
        }
        uint32_t tt = 0;
        uint64_t rel_off = 0;
        if (!r.read_pod(tt) || !r.read_pod(rel_off)) { close(); return false; }
        ti.type = static_cast<GgmlType>(tt);
        ti.data_offset = rel_off;
        ti.nbytes = tensor_nbytes(ti.type, ti.dims, ti.n_dims);
        name_to_idx_[ti.name] = static_cast<size_t>(i);
    }

    const uint64_t hdr_end = r.offset();
    const uint64_t align_u64 = alignment ? alignment : 32;
    data_base_offset_ = ((hdr_end + align_u64 - 1) / align_u64) * align_u64;
    for (auto& ti : tensors_) {
        ti.data_offset += data_base_offset_;
    }

    if (meta_.vocab_size == 0) {
        if (const auto* tok = find("token_embd.weight")) {
            meta_.vocab_size = static_cast<uint32_t>(tok->dims[1]);
        } else if (const auto* out = find("output.weight")) {
            meta_.vocab_size = static_cast<uint32_t>(out->dims[1]);
        }
    }
    return true;
}

const GgufTensorInfo* GgufFile::find(const std::string& name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return nullptr;
    return &tensors_[it->second];
}

bool GgufFile::read_range(uint64_t file_offset, size_t nbytes, void* dst, std::string* err) const {
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd_, out + done, nbytes - done, static_cast<off_t>(file_offset + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            if (err) *err = "pread failed: " + std::string(std::strerror(errno));
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

bool GgufFile::read_tensor(const GgufTensorInfo& info, void* dst, std::string* err) const {
    return read_range(info.data_offset, info.nbytes, dst, err);
}

} // namespace nb
