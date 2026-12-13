#import "lora.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace nb {

const LoraPair LoraAdapter::kEmpty{};

namespace {

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static uint16_t f16_to_bf16(uint16_t h) {
    __fp16 fp;
    std::memcpy(&fp, &h, 2);
    return f32_to_bf16(static_cast<float>(fp));
}

static bool read_file_str(const std::string& p, std::string& out) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

static bool extract_json_number(const std::string& json, const std::string& key, double& out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
    char* endp = nullptr;
    out = std::strtod(json.c_str() + pos, &endp);
    return endp != json.c_str() + pos;
}

struct SafeTensorEntry {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
};

static bool parse_safetensors_header(const std::string& hdr, std::unordered_map<std::string, SafeTensorEntry>& out) {
    size_t i = 0;
    auto skip_ws = [&]() {
        while (i < hdr.size() && std::isspace(static_cast<unsigned char>(hdr[i]))) ++i;
    };
    auto parse_str = [&](std::string& s) -> bool {
        skip_ws();
        if (i >= hdr.size() || hdr[i] != '"') return false;
        ++i;
        s.clear();
        while (i < hdr.size() && hdr[i] != '"') {
            if (hdr[i] == '\\' && i + 1 < hdr.size()) ++i;
            s.push_back(hdr[i++]);
        }
        if (i >= hdr.size() || hdr[i] != '"') return false;
        ++i;
        return true;
    };
    auto parse_u64 = [&](uint64_t& v) -> bool {
        skip_ws();
        char* ep = nullptr;
        v = std::strtoull(hdr.c_str() + i, &ep, 10);
        if (ep == hdr.c_str() + i) return false;
        i = static_cast<size_t>(ep - hdr.c_str());
        return true;
    };
    auto skip_val = [&](auto& self) -> void {
        skip_ws();
        if (i >= hdr.size()) return;
        if (hdr[i] == '"') { std::string tmp; parse_str(tmp); return; }
        if (hdr[i] == '{') {
            ++i; skip_ws();
            while (i < hdr.size() && hdr[i] != '}') {
                std::string k; parse_str(k); skip_ws();
                if (i < hdr.size() && hdr[i] == ':') ++i;
                self(self); skip_ws();
                if (i < hdr.size() && hdr[i] == ',') ++i;
                skip_ws();
            }
            if (i < hdr.size()) ++i;
            return;
        }
        if (hdr[i] == '[') {
            ++i; skip_ws();
            while (i < hdr.size() && hdr[i] != ']') {
                self(self); skip_ws();
                if (i < hdr.size() && hdr[i] == ',') ++i;
                skip_ws();
            }
            if (i < hdr.size()) ++i;
            return;
        }
        while (i < hdr.size() && hdr[i] != ',' && hdr[i] != '}' && hdr[i] != ']') ++i;
    };

    skip_ws();
    if (i >= hdr.size() || hdr[i] != '{') return false;
    ++i;
    while (i < hdr.size()) {
        skip_ws();
        if (hdr[i] == '}') break;
        std::string key;
        if (!parse_str(key)) return false;
        skip_ws();
        if (i >= hdr.size() || hdr[i] != ':') return false;
        ++i;
        skip_ws();
        if (key == "__metadata__" || hdr[i] != '{') {
            skip_val(skip_val);
        } else {
            SafeTensorEntry ent;
            ++i;
            while (i < hdr.size()) {
                skip_ws();
                if (hdr[i] == '}') { ++i; break; }
                std::string f;
                if (!parse_str(f)) return false;
                skip_ws();
                if (i < hdr.size() && hdr[i] == ':') ++i;
                skip_ws();
                if (f == "dtype") {
                    parse_str(ent.dtype);
                } else if (f == "shape" && hdr[i] == '[') {
                    ++i; skip_ws();
                    while (i < hdr.size() && hdr[i] != ']') {
                        uint64_t dim = 0; parse_u64(dim);
                        ent.shape.push_back(dim); skip_ws();
                        if (i < hdr.size() && hdr[i] == ',') ++i;
                        skip_ws();
                    }
                    if (i < hdr.size()) ++i;
                } else if (f == "data_offsets" && hdr[i] == '[') {
                    ++i;
                    parse_u64(ent.off_begin); skip_ws();
                    if (i < hdr.size() && hdr[i] == ',') ++i;
                    parse_u64(ent.off_end); skip_ws();
                    if (i < hdr.size() && hdr[i] != ']') ++i;
                    if (i < hdr.size() && hdr[i] == ']') ++i;
                } else {
                    skip_val(skip_val);
                }
                skip_ws();
                if (i < hdr.size() && hdr[i] == ',') ++i;
            }
            out[key] = std::move(ent);
        }
        skip_ws();
        if (i < hdr.size() && hdr[i] == ',') ++i;
    }
    return true;
}

static bool map_peft_key(const std::string& name, uint32_t& out_layer, LoraProjKind& out_proj, bool& out_is_a) {
    const size_t lpos = name.find("layers.");
    if (lpos == std::string::npos) return false;
    char* ep = nullptr;
    unsigned long lidx = std::strtoul(name.c_str() + lpos + 7, &ep, 10);
    if (ep == name.c_str() + lpos + 7) return false;
    out_layer = static_cast<uint32_t>(lidx);

    if (name.find(".lora_A.") != std::string::npos) out_is_a = true;
    else if (name.find(".lora_B.") != std::string::npos) out_is_a = false;
    else return false;

    if (name.find(".q_proj.") != std::string::npos) out_proj = LORA_Q;
    else if (name.find(".k_proj.") != std::string::npos) out_proj = LORA_K;
    else if (name.find(".v_proj.") != std::string::npos) out_proj = LORA_V;
    else if (name.find(".o_proj.") != std::string::npos) out_proj = LORA_O;
    else if (name.find(".gate_proj.") != std::string::npos) out_proj = LORA_GATE;
    else if (name.find(".up_proj.") != std::string::npos) out_proj = LORA_UP;
    else if (name.find(".down_proj.") != std::string::npos) out_proj = LORA_DOWN;
    else return false;
    return true;
}

} // namespace

void LoraAdapter::unload() {
    pairs_.clear();
    active_ = false;
    expanded_layers_ = false;
    max_rank_ = 0;
    n_layers_alloc_ = 0;
}

bool LoraAdapter::load(MetalContext& ctx, const std::string& dir, uint32_t n_logical_layers, uint32_t n_phys_layers, std::string* err) {
    unload();
    if (dir.empty()) return true;

    const std::filesystem::path root(dir);
    std::string cfg_str;
    if (!read_file_str((root / "adapter_config.json").string(), cfg_str)) {
        if (err) *err = "missing adapter_config.json in " + dir;
        return false;
    }
    double r_val = 0.0, alpha_val = 0.0;
    if (!extract_json_number(cfg_str, "r", r_val) || r_val <= 0) {
        if (err) *err = "invalid rank r in adapter_config.json";
        return false;
    }
    if (!extract_json_number(cfg_str, "lora_alpha", alpha_val)) {
        alpha_val = r_val;
    }
    const float scale = static_cast<float>(alpha_val / r_val);

    const std::string st_path = (root / "adapter_model.safetensors").string();
    std::ifstream ifs(st_path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "missing adapter_model.safetensors in " + dir;
        return false;
    }
    uint64_t hdr_len = 0;
    ifs.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!ifs || hdr_len == 0 || hdr_len > (64ull << 20)) {
        if (err) *err = "invalid safetensors header length";
        return false;
    }
    std::string hdr(hdr_len, '\0');
    ifs.read(hdr.data(), hdr_len);
    const uint64_t data_base = 8ull + hdr_len;

    std::unordered_map<std::string, SafeTensorEntry> entries;
    if (!parse_safetensors_header(hdr, entries)) {
        if (err) *err = "failed to parse safetensors JSON header";
        return false;
    }

    uint32_t max_seen_layer = 0;
    for (const auto& kv : entries) {
        uint32_t lidx = 0;
        LoraProjKind pk = LORA_Q;
        bool is_a = false;
        if (map_peft_key(kv.first, lidx, pk, is_a)) {
            if (lidx > max_seen_layer) max_seen_layer = lidx;
        }
    }
    expanded_layers_ = (max_seen_layer >= n_phys_layers);
    n_layers_alloc_ = expanded_layers_ ? n_logical_layers : n_phys_layers;
    pairs_.resize(size_t(n_layers_alloc_) * LORA_PROJ_COUNT);

    std::vector<uint8_t> raw;
    for (const auto& kv : entries) {
        uint32_t lidx = 0;
        LoraProjKind pk = LORA_Q;
        bool is_a = false;
        if (!map_peft_key(kv.first, lidx, pk, is_a)) continue;
        if (lidx >= n_layers_alloc_) continue;

        const auto& ent = kv.second;
        if (ent.shape.size() != 2) continue;
        const uint64_t n_elems = ent.shape[0] * ent.shape[1];
        const size_t nbytes = static_cast<size_t>(ent.off_end - ent.off_begin);
        raw.resize(nbytes);
        ifs.seekg(static_cast<std::streamoff>(data_base + ent.off_begin));
        ifs.read(reinterpret_cast<char*>(raw.data()), nbytes);

        id<MTLBuffer> buf = ctx.alloc_shared(size_t(n_elems) * 2);
        if (!buf) {
            if (err) *err = "alloc_shared failed for LoRA tensor";
            unload();
            return false;
        }
        auto* dst = static_cast<uint16_t*>(buf.contents);
        if (ent.dtype == "BF16") {
            std::memcpy(dst, raw.data(), size_t(n_elems) * 2);
        } else if (ent.dtype == "F16") {
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t k = 0; k < n_elems; ++k) dst[k] = f16_to_bf16(src[k]);
        } else if (ent.dtype == "F32") {
            const auto* src = reinterpret_cast<const float*>(raw.data());
            for (uint64_t k = 0; k < n_elems; ++k) dst[k] = f32_to_bf16(src[k]);
        } else {
            if (err) *err = "unsupported LoRA dtype: " + ent.dtype;
            unload();
            return false;
        }

        auto& lp = pairs_[size_t(lidx) * LORA_PROJ_COUNT + pk];
        if (is_a) {
            lp.rank = static_cast<uint32_t>(ent.shape[0]);
            lp.in_dim = static_cast<uint32_t>(ent.shape[1]);
            lp.A = buf;
        } else {
            lp.out_dim = static_cast<uint32_t>(ent.shape[0]);
            lp.rank = static_cast<uint32_t>(ent.shape[1]);
            lp.B = buf;
        }
        lp.scale = scale;
        if (lp.A && lp.B) {
            lp.present = true;
            max_rank_ = std::max(max_rank_, lp.rank);
        }
    }

    active_ = (max_rank_ > 0);
    return true;
}

const LoraPair& LoraAdapter::pair(uint32_t logical_layer, uint32_t phys_layer, LoraProjKind proj) const {
    if (!active_) return kEmpty;
    const uint32_t lidx = expanded_layers_ ? logical_layer : phys_layer;
    if (lidx >= n_layers_alloc_) return kEmpty;
    return pairs_[size_t(lidx) * LORA_PROJ_COUNT + proj];
}

bool LoraAdapter::has_ffn_gate_or_up(uint32_t logical_layer, uint32_t phys_layer) const {
    return pair(logical_layer, phys_layer, LORA_GATE).present ||
           pair(logical_layer, phys_layer, LORA_UP).present;
}

void LoraAdapter::encode_proj(MetalContext& ctx,
                              id<MTLComputeCommandEncoder> enc,
                              uint32_t logical_layer,
                              uint32_t phys_layer,
                              LoraProjKind proj,
                              id<MTLBuffer> x_buf, size_t x_off,
                              id<MTLBuffer> out_buf, size_t out_off,
                              id<MTLBuffer> tmp_buf,
                              uint32_t m_rows,
                              uint32_t out_stride,
                              uint32_t out_col_off) const {
    const auto& lp = pair(logical_layer, phys_layer, proj);
    if (!lp.present || m_rows == 0) return;

    NbLoraParams params{m_rows, lp.in_dim, lp.out_dim, lp.rank, lp.scale, out_stride, out_col_off, 0};
    [enc setComputePipelineState:ctx.pipeline("nb_lora_a")];
    [enc setBuffer:x_buf offset:x_off atIndex:0];
    [enc setBuffer:lp.A offset:0 atIndex:1];
    [enc setBuffer:tmp_buf offset:0 atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(lp.rank, m_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:ctx.pipeline("nb_lora_b_add")];
    [enc setBuffer:tmp_buf offset:0 atIndex:0];
    [enc setBuffer:lp.B offset:0 atIndex:1];
    [enc setBuffer:out_buf offset:out_off atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((lp.out_dim + 63u) / 64u, m_rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

} // namespace nb
