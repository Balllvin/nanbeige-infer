#include "tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <list>
#include <queue>
#include <unordered_map>

namespace nbvk {

static size_t utf8_char_len(uint8_t c) {
    if ((c & 0x80u) == 0) return 1;
    if ((c & 0xE0u) == 0xC0u) return 2;
    if ((c & 0xF0u) == 0xE0u) return 3;
    if ((c & 0xF8u) == 0xF0u) return 4;
    return 1;
}

static std::string replace_all_spaces(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 32);
    for (char c : s) {
        if (c == ' ') {
            out.append("\xe2\x96\x81");
        } else {
            out.push_back(c);
        }
    }
    return out;
}

bool Tokenizer::load(const GgufFile& gguf) {
    const auto* kv_toks = gguf.find_kv("tokenizer.ggml.tokens");
    const auto* kv_scores = gguf.find_kv("tokenizer.ggml.scores");
    const auto* kv_types = gguf.find_kv("tokenizer.ggml.token_type");
    if (!kv_toks || !std::holds_alternative<std::vector<std::string>>(*kv_toks)) {
        std::fprintf(stderr, "Missing tokenizer.ggml.tokens in GGUF\n");
        return false;
    }
    tokens_ = std::get<std::vector<std::string>>(*kv_toks);
    if (kv_scores && std::holds_alternative<std::vector<float>>(*kv_scores)) {
        scores_ = std::get<std::vector<float>>(*kv_scores);
    } else {
        scores_.assign(tokens_.size(), 0.0f);
    }
    if (kv_types && std::holds_alternative<std::vector<int32_t>>(*kv_types)) {
        types_ = std::get<std::vector<int32_t>>(*kv_types);
    } else {
        types_.assign(tokens_.size(), 1);
    }

    text_to_id_.clear();
    text_to_id_.reserve(tokens_.size() * 2);
    special_tokens_.clear();
    std::fill(std::begin(byte_tokens_), std::end(byte_tokens_), unk_id_);

    for (size_t i = 0; i < tokens_.size(); ++i) {
        int32_t id = static_cast<int32_t>(i);
        const std::string& t = tokens_[i];
        text_to_id_.emplace(t, id);
        int32_t tp = (i < types_.size()) ? types_[i] : 1;
        if (tp == 3 || tp == 4) { // CONTROL or USER_DEFINED
            if (!t.empty()) {
                special_tokens_.push_back({id, t, tp});
            }
        } else if (tp == 6 && t.size() == 6 && t[0] == '<' && t[1] == '0' && t[2] == 'x' && t[5] == '>') {
            unsigned int b = 0;
            if (std::sscanf(t.c_str(), "<0x%02X>", &b) == 1 && b < 256) {
                byte_tokens_[b] = id;
            }
        }
    }

    // Match llama.cpp cache_special_tokens order: longest first, then ascending id
    std::sort(special_tokens_.begin(), special_tokens_.end(), [](const SpecialTok& a, const SpecialTok& b) {
        if (a.text.size() != b.text.size()) return a.text.size() > b.text.size();
        return a.id < b.id;
    });

    bos_id_ = static_cast<int32_t>(gguf.get_u32("tokenizer.ggml.bos_token_id", 166100));
    eos_id_ = static_cast<int32_t>(gguf.get_u32("tokenizer.ggml.eos_token_id", 166101));
    unk_id_ = static_cast<int32_t>(gguf.get_u32("tokenizer.ggml.unknown_token_id", 0));
    add_bos_ = gguf.get_bool("tokenizer.ggml.add_bos_token", true);
    add_eos_ = gguf.get_bool("tokenizer.ggml.add_eos_token", false);
    add_space_prefix_ = gguf.get_bool("tokenizer.ggml.add_space_prefix", true);
    std::string scheme = gguf.get_str("tokenizer.ggml.metaspace.prepend_scheme", "first");
    prepend_first_ = (scheme == "first");

    auto find_or = [&](const char* name, int32_t def) -> int32_t {
        auto it = text_to_id_.find(name);
        return (it != text_to_id_.end()) ? it->second : def;
    };
    im_start_id_ = find_or("<|im_start|>", bos_id_);
    im_end_id_ = find_or("<|im_end|>", eos_id_);
    think_start_id_ = find_or("<think>", 166103);
    think_end_id_ = find_or("</think>", 166104);
    tool_call_start_id_ = find_or("<tool_call>", 166105);
    tool_call_end_id_ = find_or("</tool_call>", 166106);

    return true;
}

void Tokenizer::spm_encode_segment(const std::string& text, std::vector<int32_t>& out) const {
    if (text.empty()) return;

    struct Sym {
        const char* ptr;
        size_t n;
        int prev;
        int next;
    };
    struct Bigram {
        int left;
        int right;
        float score;
        size_t size;
        bool operator<(const Bigram& o) const {
            if (score != o.score) return score < o.score;
            return left > o.left;
        }
    };

    std::vector<Sym> syms;
    syms.reserve(text.size());
    size_t off = 0;
    int idx = 0;
    while (off < text.size()) {
        size_t clen = utf8_char_len(static_cast<uint8_t>(text[off]));
        clen = std::min(clen, text.size() - off);
        syms.push_back({text.data() + off, clen, idx - 1, (off + clen == text.size()) ? -1 : (idx + 1)});
        off += clen;
        idx++;
    }

    std::priority_queue<Bigram> pq;
    std::unordered_map<std::string, std::pair<int, int>> rev_merge;

    auto try_add = [&](int l, int r) {
        if (l < 0 || r < 0) return;
        std::string merged(syms[l].ptr, syms[l].n + syms[r].n);
        auto it = text_to_id_.find(merged);
        if (it == text_to_id_.end()) return;
        int32_t id = it->second;
        if (id < 0 || static_cast<size_t>(id) >= tokens_.size()) return;
        pq.push({l, r, scores_[id], merged.size()});
        rev_merge[merged] = {l, r};
    };

    for (int i = 1; i < static_cast<int>(syms.size()); ++i) {
        try_add(i - 1, i);
    }

    while (!pq.empty()) {
        Bigram b = pq.top();
        pq.pop();
        Sym& ls = syms[b.left];
        Sym& rs = syms[b.right];
        if (ls.n == 0 || rs.n == 0 || ls.n + rs.n != b.size) continue;
        ls.n += rs.n;
        rs.n = 0;
        ls.next = rs.next;
        if (rs.next >= 0) syms[rs.next].prev = b.left;
        try_add(ls.prev, b.left);
        try_add(b.left, ls.next);
    }

    for (int i = 0; i != -1; i = syms[i].next) {
        std::vector<const Sym*> stack = {&syms[i]};
        while (!stack.empty()) {
            const Sym* cur = stack.back();
            stack.pop_back();
            std::string piece(cur->ptr, cur->n);
            auto it = text_to_id_.find(piece);
            if (it != text_to_id_.end()) {
                out.push_back(it->second);
                continue;
            }
            auto rm = rev_merge.find(piece);
            if (rm == rev_merge.end()) {
                for (size_t j = 0; j < cur->n; ++j) {
                    out.push_back(byte_tokens_[static_cast<uint8_t>(cur->ptr[j])]);
                }
                continue;
            }
            stack.push_back(&syms[rm->second.second]);
            stack.push_back(&syms[rm->second.first]);
        }
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& raw_text, bool add_special, bool parse_special) const {
    struct Frag {
        bool is_tok;
        int32_t tok;
        size_t off;
        size_t len;
    };

    std::list<Frag> frags;
    if (!raw_text.empty()) {
        frags.push_back({false, 0, 0, raw_text.size()});
        for (const auto& sp : special_tokens_) {
            if (!parse_special && (sp.type == 3 || sp.type == 2)) continue;
            for (auto it = frags.begin(); it != frags.end(); ++it) {
                if (it->is_tok) continue;
                size_t base_off = it->off;
                size_t base_len = it->len;
                std::string_view sv(raw_text.data() + base_off, base_len);
                size_t pos = sv.find(sp.text);
                if (pos == std::string_view::npos) continue;

                auto cur = it;
                if (pos > 0) {
                    cur->len = pos;
                    cur = frags.insert(std::next(cur), {true, sp.id, 0, 0});
                } else {
                    cur->is_tok = true;
                    cur->tok = sp.id;
                    cur->off = 0;
                    cur->len = 0;
                }
                size_t rem_off = base_off + pos + sp.text.size();
                size_t rem_len = (base_off + base_len) - rem_off;
                if (rem_len > 0) {
                    frags.insert(std::next(cur), {false, 0, rem_off, rem_len});
                }
                it = cur;
            }
        }
    }

    std::vector<int32_t> out;
    if (add_special && add_bos_) {
        out.push_back(bos_id_);
    }

    bool prepend_space = add_space_prefix_;
    for (const auto& f : frags) {
        if (!f.is_tok) {
            std::string seg = replace_all_spaces(raw_text.substr(f.off, f.len));
            if (prepend_space && (!prepend_first_ || seg.rfind("\xe2\x96\x81", 0) != 0)) {
                seg.insert(0, "\xe2\x96\x81");
            }
            spm_encode_segment(seg, out);
            prepend_space = false;
        } else {
            out.push_back(f.tok);
            prepend_space = add_space_prefix_ && !prepend_first_;
        }
    }

    if (add_special && add_eos_) {
        out.push_back(eos_id_);
    }
    return out;
}

std::string Tokenizer::token_to_piece(int32_t token, bool special) const {
    if (token < 0 || static_cast<size_t>(token) >= tokens_.size()) return "";
    int32_t tp = types_[token];
    if (tp == 3 && !special) return ""; // CONTROL token hidden unless special=true
    const std::string& t = tokens_[token];
    if (tp == 6 && t.size() == 6 && t[0] == '<' && t[1] == '0' && t[2] == 'x' && t[5] == '>') {
        unsigned int b = 0;
        if (std::sscanf(t.c_str(), "<0x%02X>", &b) == 1) {
            return std::string(1, static_cast<char>(b));
        }
    }
    // Replace U+2581 (▁) with ASCII space
    std::string out;
    out.reserve(t.size());
    for (size_t i = 0; i < t.size();) {
        if (i + 3 <= t.size() &&
            static_cast<uint8_t>(t[i]) == 0xE2 &&
            static_cast<uint8_t>(t[i + 1]) == 0x96 &&
            static_cast<uint8_t>(t[i + 2]) == 0x81) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(t[i]);
            i += 1;
        }
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& tokens, bool skip_special) const {
    std::string out;
    for (int32_t id : tokens) {
        out += token_to_piece(id, !skip_special);
    }
    return out;
}

} // namespace nbvk
