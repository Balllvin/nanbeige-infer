#pragma once
#include "gguf.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace nbvk {

class Tokenizer {
public:
    bool load(const GgufFile& gguf);

    std::vector<int32_t> encode(const std::string& text, bool add_special = true, bool parse_special = true) const;
    std::string decode(const std::vector<int32_t>& tokens, bool skip_special = false) const;
    std::string token_to_piece(int32_t token, bool special = false) const;

    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t unk_id() const { return unk_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t think_start_id() const { return think_start_id_; }
    int32_t think_end_id() const { return think_end_id_; }
    int32_t tool_call_start_id() const { return tool_call_start_id_; }
    int32_t tool_call_end_id() const { return tool_call_end_id_; }
    uint32_t vocab_size() const { return static_cast<uint32_t>(tokens_.size()); }

private:
    struct SpecialTok {
        int32_t id;
        std::string text;
        int32_t type;
    };

    std::vector<std::string> tokens_;
    std::vector<float> scores_;
    std::vector<int32_t> types_;
    std::unordered_map<std::string, int32_t> text_to_id_;
    std::vector<SpecialTok> special_tokens_;
    int32_t byte_tokens_[256]{};

    int32_t bos_id_ = 166100;
    int32_t eos_id_ = 166101;
    int32_t unk_id_ = 0;
    int32_t im_start_id_ = 166100;
    int32_t im_end_id_ = 166101;
    int32_t think_start_id_ = 166103;
    int32_t think_end_id_ = 166104;
    int32_t tool_call_start_id_ = 166105;
    int32_t tool_call_end_id_ = 166106;

    bool add_bos_ = true;
    bool add_eos_ = false;
    bool add_space_prefix_ = true;
    bool prepend_first_ = true;

    void spm_encode_segment(const std::string& text, std::vector<int32_t>& out) const;
};

} // namespace nbvk
