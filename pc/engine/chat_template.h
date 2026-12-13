#pragma once
#include "json_mini.h"
#include <string>
#include <vector>

namespace nbvk {

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ParsedAssistantOutput {
    std::string reasoning_content;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
};

std::string format_nanbeige_chat(
    const JsonArray& messages,
    const JsonArray* tools = nullptr,
    bool add_generation_prompt = true,
    bool enable_thinking = true,
    bool preserve_thinking = true);

ParsedAssistantOutput parse_nanbeige_output(const std::string& raw, bool starts_in_think = true);

// Streaming parser tracking <think>...</think> and <tool_call>...</tool_call>
class NanbeigeStreamParser {
public:
    explicit NanbeigeStreamParser(bool starts_in_think = true);

    struct Delta {
        std::string reasoning_content;
        std::string content;
        std::vector<ParsedToolCall> completed_tool_calls;
    };

    Delta feed(const std::string& piece);
    Delta finish();

private:
    enum class State {
        InThink,
        InContent,
        InToolCall,
    };
    State state_;
    std::string buf_;
    int tool_call_idx_ = 0;
};

} // namespace nbvk
