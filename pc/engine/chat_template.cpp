#include "chat_template.h"

#include <algorithm>
#include <cctype>
#include <cstdio>

namespace nbvk {

static std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

static std::string trim_newlines(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && s[a] == '\n') ++a;
    size_t b = s.size();
    while (b > a && s[b - 1] == '\n') --b;
    return s.substr(a, b - a);
}

static std::string visible_text(const Json& content) {
    if (content.is_string()) return content.as_str();
    if (content.is_array()) {
        std::string out;
        for (const auto& item : content.as_array()) {
            if (item.is_string()) {
                out += item.as_str();
            } else if (item.is_object()) {
                const auto* tp = item.get("type");
                std::string t = tp ? tp->as_str() : "";
                if (t == "text") {
                    const auto* tx = item.get("text");
                    if (tx) out += tx->as_str();
                } else if (t == "image" || t == "image_url" || t == "video" ||
                           t == "video_url" || t == "audio" || t == "audio_url" || t == "input_audio") {
                    out += "<reminder>You are unable to process this media because you don't have multi-modal input ability. Try different methods.</reminder>";
                }
            }
        }
        return out;
    }
    return "";
}

std::string format_nanbeige_chat(
    const JsonArray& messages,
    const JsonArray* tools,
    bool add_generation_prompt,
    bool enable_thinking,
    bool preserve_thinking) {
    std::string out;
    const bool has_tools = tools && !tools->empty();
    std::string first_role;
    if (!messages.empty()) {
        if (const auto* r = messages[0].get("role")) first_role = r->as_str();
    }

    if (has_tools) {
        out += "<|im_start|>system\n";
        if (first_role == "system") {
            const auto* c = messages[0].get("content");
            out += visible_text(c ? *c : Json("")) + "\n\n";
        } else {
            out += "你是一位工具函数调用专家，你会得到一个问题和一组可能的工具函数。根据问题，你需要进行一个或多个函数/工具调用以实现目的，请尽量尝试探索通过工具解决问题。\n"
                   "如果没有一个函数可以使用，请直接使用自然语言回复用户。\n"
                   "如果给定的问题缺少函数所需的参数，请使用自然语言进行提问，向用户询问必要信息。\n"
                   "如果调用结果已经足够回答用户问题，请对历史结果进行总结，使用自然语言回复用户。";
        }
        out += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
        for (const auto& t : *tools) {
            out += "\n" + t.dump();
        }
        out += "\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n";
        out += "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
               "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
               "</function>\n</tool_call><|im_end|>\n";
    } else {
        if (first_role == "system") {
            const auto* c = messages[0].get("content");
            out += "<|im_start|>system\n" + visible_text(c ? *c : Json("")) + "<|im_end|>\n";
        } else {
            out += "<|im_start|>system\n你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。<|im_end|>\n";
        }
    }

    int last_query_index = static_cast<int>(messages.size()) - 1;
    for (int i = static_cast<int>(messages.size()) - 1; i >= 0; --i) {
        const auto* r = messages[i].get("role");
        std::string role = r ? r->as_str() : "";
        const auto* c = messages[i].get("content");
        std::string txt = c ? visible_text(*c) : "";
        bool is_tool_resp = (txt.rfind("<tool_response>", 0) == 0 &&
                             txt.size() >= 16 &&
                             txt.compare(txt.size() - 16, 16, "</tool_response>") == 0);
        if (role == "user" && !is_tool_resp) {
            last_query_index = i;
            break;
        }
    }

    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& m = messages[i];
        std::string role = m.get("role") ? m.get("role")->as_str() : "";
        std::string content = m.get("content") ? visible_text(*m.get("content")) : "";

        if (role == "system") {
            continue;
        } else if (role == "assistant") {
            std::string reasoning;
            if (const auto* rc = m.get("reasoning_content"); rc && rc->is_string()) {
                reasoning = rc->as_str();
            } else {
                auto p_end = content.find("</think>");
                if (p_end != std::string::npos) {
                    std::string before = content.substr(0, p_end);
                    auto p_beg = before.rfind("<think>");
                    if (p_beg != std::string::npos) before = before.substr(p_beg + 7);
                    reasoning = trim_newlines(before);
                    content = trim_newlines(content.substr(p_end + 8));
                }
            }
            content = trim_ws(content);
            reasoning = trim_ws(reasoning);

            if (!preserve_thinking && static_cast<int>(i) < last_query_index) {
                out += "<|im_start|>assistant\n<think>\n\n</think>\n\n" + content;
            } else {
                out += "<|im_start|>assistant\n<think>\n" + reasoning + "\n</think>\n\n" + content;
            }

            if (const auto* tcs = m.get("tool_calls"); tcs && tcs->is_array()) {
                const auto& arr = tcs->as_array();
                for (size_t ti = 0; ti < arr.size(); ++ti) {
                    const Json* fn = arr[ti].get("function");
                    const Json& tc = fn ? *fn : arr[ti];
                    std::string name = tc.get("name") ? tc.get("name")->as_str() : "";
                    if (ti == 0 && !content.empty()) {
                        out += "\n\n<tool_call>\n<function=" + name + ">\n";
                    } else if (ti == 0) {
                        out += "<tool_call>\n<function=" + name + ">\n";
                    } else {
                        out += "\n<tool_call>\n<function=" + name + ">\n";
                    }
                    if (const auto* args = tc.get("arguments")) {
                        Json args_obj;
                        if (args->is_object()) {
                            args_obj = *args;
                        } else if (args->is_string()) {
                            Json::parse(args->as_str(), args_obj);
                        }
                        if (args_obj.is_object()) {
                            for (const auto& [ak, av] : args_obj.as_object()) {
                                out += "<parameter=" + ak + ">\n";
                                out += av.is_string() ? av.as_str() : av.dump();
                                out += "\n</parameter>\n";
                            }
                        }
                    }
                    out += "</function>\n</tool_call>";
                }
            }
            out += "<|im_end|>\n";
        } else if (role == "tool") {
            std::string prev_role = (i > 0 && messages[i - 1].get("role")) ? messages[i - 1].get("role")->as_str() : "";
            std::string next_role = (i + 1 < messages.size() && messages[i + 1].get("role")) ? messages[i + 1].get("role")->as_str() : "";
            if (i > 0 && prev_role != "tool") out += "<|im_start|>user";
            out += "\n<tool_response>\n" + content + "\n</tool_response>";
            if (i + 1 == messages.size() || next_role != "tool") out += "<|im_end|>\n";
        } else if (!role.empty()) {
            out += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
        }
    }

    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
        if (!enable_thinking) {
            out += "<think>\n\n</think>\n\n";
        } else {
            out += "<think>\n";
        }
    }
    return out;
}

static bool parse_single_tool_call(const std::string& block, int idx, ParsedToolCall& out) {
    char id_buf[32];
    std::snprintf(id_buf, sizeof(id_buf), "call_nb_%d", idx);
    out.id = id_buf;

    std::string b = trim_ws(block);
    // XML form: <function=NAME> ... <parameter=K>V</parameter> ... </function>
    size_t fpos = b.find("<function=");
    if (fpos != std::string::npos) {
        size_t fgt = b.find('>', fpos + 10);
        if (fgt == std::string::npos) return false;
        out.name = trim_ws(b.substr(fpos + 10, fgt - (fpos + 10)));
        JsonObject args;
        size_t p = fgt + 1;
        while (true) {
            size_t ppos = b.find("<parameter=", p);
            if (ppos == std::string::npos) break;
            size_t pgt = b.find('>', ppos + 11);
            if (pgt == std::string::npos) break;
            std::string pname = trim_ws(b.substr(ppos + 11, pgt - (ppos + 11)));
            size_t pend = b.find("</parameter>", pgt + 1);
            if (pend == std::string::npos) break;
            std::string pval = trim_newlines(b.substr(pgt + 1, pend - (pgt + 1)));
            // Preserve JSON types if valid number/bool/object/array, else string
            Json parsed_v;
            if (!pval.empty() && (pval[0] == '{' || pval[0] == '[' || pval == "true" || pval == "false" || pval == "null") &&
                Json::parse(pval, parsed_v)) {
                args[pname] = std::move(parsed_v);
            } else {
                args[pname] = Json(pval);
            }
            p = pend + 12;
        }
        out.arguments_json = Json(std::move(args)).dump();
        return !out.name.empty();
    }

    // JSON fallback: {"name": "...", "arguments": {...}}
    Json j;
    if (Json::parse(b, j) && j.is_object()) {
        if (const auto* n = j.get("name")) out.name = n->as_str();
        if (const auto* a = j.get("arguments")) {
            out.arguments_json = a->is_string() ? a->as_str() : a->dump();
        } else {
            out.arguments_json = "{}";
        }
        return !out.name.empty();
    }
    return false;
}

ParsedAssistantOutput parse_nanbeige_output(const std::string& raw, bool starts_in_think) {
    ParsedAssistantOutput out;
    std::string rest = raw;

    if (starts_in_think) {
        size_t end_t = rest.find("</think>");
        if (end_t != std::string::npos) {
            out.reasoning_content = trim_ws(rest.substr(0, end_t));
            rest = rest.substr(end_t + 8);
        } else {
            out.reasoning_content = trim_ws(rest);
            return out;
        }
    } else {
        size_t beg_t = rest.find("<think>");
        size_t end_t = rest.find("</think>");
        if (beg_t != std::string::npos && end_t != std::string::npos && end_t > beg_t) {
            out.reasoning_content = trim_ws(rest.substr(beg_t + 7, end_t - (beg_t + 7)));
            rest = rest.substr(0, beg_t) + rest.substr(end_t + 8);
        }
    }

    // Extract <tool_call>...</tool_call>
    std::string content_clean;
    size_t pos = 0;
    int tc_idx = 0;
    while (pos < rest.size()) {
        size_t tc_beg = rest.find("<tool_call>", pos);
        if (tc_beg == std::string::npos) {
            content_clean += rest.substr(pos);
            break;
        }
        content_clean += rest.substr(pos, tc_beg - pos);
        size_t tc_end = rest.find("</tool_call>", tc_beg + 11);
        if (tc_end == std::string::npos) {
            content_clean += rest.substr(tc_beg);
            break;
        }
        ParsedToolCall tc;
        if (parse_single_tool_call(rest.substr(tc_beg + 11, tc_end - (tc_beg + 11)), tc_idx++, tc)) {
            out.tool_calls.push_back(std::move(tc));
        }
        pos = tc_end + 12;
    }
    out.content = trim_ws(content_clean);
    return out;
}

NanbeigeStreamParser::NanbeigeStreamParser(bool starts_in_think)
    : state_(starts_in_think ? State::InThink : State::InContent) {}

static size_t suffix_prefix_len(const std::string& text, const std::string& tag) {
    size_t max_k = std::min(text.size(), tag.size() - 1);
    for (size_t k = max_k; k > 0; --k) {
        if (text.compare(text.size() - k, k, tag, 0, k) == 0) return k;
    }
    return 0;
}

NanbeigeStreamParser::Delta NanbeigeStreamParser::feed(const std::string& piece) {
    Delta d;
    buf_ += piece;
    while (!buf_.empty()) {
        if (state_ == State::InThink) {
            size_t pos = buf_.find("</think>");
            if (pos != std::string::npos) {
                d.reasoning_content += buf_.substr(0, pos);
                buf_.erase(0, pos + 8);
                // Strip leading newlines right after </think>
                while (!buf_.empty() && buf_[0] == '\n') buf_.erase(0, 1);
                state_ = State::InContent;
                continue;
            }
            size_t hold = suffix_prefix_len(buf_, "</think>");
            if (buf_.size() > hold) {
                d.reasoning_content += buf_.substr(0, buf_.size() - hold);
                buf_.erase(0, buf_.size() - hold);
            }
            break;
        } else if (state_ == State::InContent) {
            size_t pos = buf_.find("<tool_call>");
            if (pos != std::string::npos) {
                d.content += buf_.substr(0, pos);
                buf_.erase(0, pos + 11);
                state_ = State::InToolCall;
                continue;
            }
            size_t hold = suffix_prefix_len(buf_, "<tool_call>");
            if (buf_.size() > hold) {
                d.content += buf_.substr(0, buf_.size() - hold);
                buf_.erase(0, buf_.size() - hold);
            }
            break;
        } else { // State::InToolCall
            size_t pos = buf_.find("</tool_call>");
            if (pos != std::string::npos) {
                ParsedToolCall tc;
                if (parse_single_tool_call(buf_.substr(0, pos), tool_call_idx_++, tc)) {
                    d.completed_tool_calls.push_back(std::move(tc));
                }
                buf_.erase(0, pos + 12);
                state_ = State::InContent;
                continue;
            }
            break;
        }
    }
    return d;
}

NanbeigeStreamParser::Delta NanbeigeStreamParser::finish() {
    Delta d;
    if (!buf_.empty()) {
        if (state_ == State::InThink) d.reasoning_content += buf_;
        else d.content += buf_;
        buf_.clear();
    }
    return d;
}

} // namespace nbvk
