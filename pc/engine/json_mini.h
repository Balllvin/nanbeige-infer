#pragma once
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <map>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

namespace nbvk {

struct Json;
using JsonArray = std::vector<Json>;
using JsonObject = std::map<std::string, Json>;

struct Json {
    using Variant = std::variant<std::nullptr_t, bool, int64_t, double, std::string, JsonArray, JsonObject>;
    Variant v{nullptr};

    Json() = default;
    Json(std::nullptr_t) : v(nullptr) {}
    Json(bool b) : v(b) {}
    Json(int i) : v(static_cast<int64_t>(i)) {}
    Json(int64_t i) : v(i) {}
    Json(double d) : v(d) {}
    Json(const char* s) : v(std::string(s ? s : "")) {}
    Json(std::string s) : v(std::move(s)) {}
    Json(JsonArray a) : v(std::move(a)) {}
    Json(JsonObject o) : v(std::move(o)) {}

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(v); }
    bool is_bool() const { return std::holds_alternative<bool>(v); }
    bool is_int() const { return std::holds_alternative<int64_t>(v); }
    bool is_double() const { return std::holds_alternative<double>(v); }
    bool is_number() const { return is_int() || is_double(); }
    bool is_string() const { return std::holds_alternative<std::string>(v); }
    bool is_array() const { return std::holds_alternative<JsonArray>(v); }
    bool is_object() const { return std::holds_alternative<JsonObject>(v); }

    std::string as_str(const std::string& def = "") const {
        return is_string() ? std::get<std::string>(v) : def;
    }
    int64_t as_int(int64_t def = 0) const {
        if (is_int()) return std::get<int64_t>(v);
        if (is_double()) return static_cast<int64_t>(std::get<double>(v));
        return def;
    }
    double as_double(double def = 0.0) const {
        if (is_double()) return std::get<double>(v);
        if (is_int()) return static_cast<double>(std::get<int64_t>(v));
        return def;
    }
    bool as_bool(bool def = false) const {
        return is_bool() ? std::get<bool>(v) : def;
    }
    const JsonArray& as_array() const {
        static const JsonArray empty;
        return is_array() ? std::get<JsonArray>(v) : empty;
    }
    const JsonObject& as_object() const {
        static const JsonObject empty;
        return is_object() ? std::get<JsonObject>(v) : empty;
    }
    const Json* get(const std::string& key) const {
        if (!is_object()) return nullptr;
        const auto& obj = std::get<JsonObject>(v);
        auto it = obj.find(key);
        return (it == obj.end()) ? nullptr : &it->second;
    }

    static std::string escape_str(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 8);
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        out.push_back('"');
        return out;
    }

    std::string dump() const {
        if (is_null()) return "null";
        if (is_bool()) return std::get<bool>(v) ? "true" : "false";
        if (is_int()) return std::to_string(std::get<int64_t>(v));
        if (is_double()) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.10g", std::get<double>(v));
            return buf;
        }
        if (is_string()) return escape_str(std::get<std::string>(v));
        if (is_array()) {
            std::string s = "[";
            const auto& arr = std::get<JsonArray>(v);
            for (size_t i = 0; i < arr.size(); ++i) {
                if (i) s += ",";
                s += arr[i].dump();
            }
            s += "]";
            return s;
        }
        std::string s = "{";
        const auto& obj = std::get<JsonObject>(v);
        bool first = true;
        for (const auto& [k, val] : obj) {
            if (!first) s += ",";
            first = false;
            s += escape_str(k) + ":" + val.dump();
        }
        s += "}";
        return s;
    }

    static bool parse(const std::string& text, Json& out) {
        size_t pos = 0;
        if (!parse_val(text, pos, out)) return false;
        skip_ws(text, pos);
        return pos == text.size();
    }

private:
    static void skip_ws(const std::string& s, size_t& p) {
        while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    }
    static bool parse_str(const std::string& s, size_t& p, std::string& out) {
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= s.size()) return false;
                char e = s[p++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p + 4 > s.size()) return false;
                        unsigned int cp = 0;
                        if (std::sscanf(s.substr(p, 4).c_str(), "%x", &cp) != 1) return false;
                        p += 4;
                        if (cp <= 0x7F) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp <= 0x7FF) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    static bool parse_val(const std::string& s, size_t& p, Json& out) {
        skip_ws(s, p);
        if (p >= s.size()) return false;
        char c = s[p];
        if (c == '"') {
            std::string str;
            if (!parse_str(s, p, str)) return false;
            out = Json(std::move(str));
            return true;
        }
        if (c == '{') {
            ++p;
            JsonObject obj;
            skip_ws(s, p);
            if (p < s.size() && s[p] == '}') { ++p; out = Json(std::move(obj)); return true; }
            while (p < s.size()) {
                skip_ws(s, p);
                std::string k;
                if (!parse_str(s, p, k)) return false;
                skip_ws(s, p);
                if (p >= s.size() || s[p] != ':') return false;
                ++p;
                Json val;
                if (!parse_val(s, p, val)) return false;
                obj.emplace(std::move(k), std::move(val));
                skip_ws(s, p);
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == '}') { ++p; out = Json(std::move(obj)); return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p;
            JsonArray arr;
            skip_ws(s, p);
            if (p < s.size() && s[p] == ']') { ++p; out = Json(std::move(arr)); return true; }
            while (p < s.size()) {
                Json val;
                if (!parse_val(s, p, val)) return false;
                arr.push_back(std::move(val));
                skip_ws(s, p);
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == ']') { ++p; out = Json(std::move(arr)); return true; }
                return false;
            }
            return false;
        }
        if (s.compare(p, 4, "true") == 0) { p += 4; out = Json(true); return true; }
        if (s.compare(p, 5, "false") == 0) { p += 5; out = Json(false); return true; }
        if (s.compare(p, 4, "null") == 0) { p += 4; out = Json(nullptr); return true; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            size_t start = p;
            if (s[p] == '-') ++p;
            bool is_float = false;
            while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) ++p;
            if (p < s.size() && s[p] == '.') {
                is_float = true;
                ++p;
                while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) ++p;
            }
            if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
                is_float = true;
                ++p;
                if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
                while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) ++p;
            }
            std::string num = s.substr(start, p - start);
            if (is_float) {
                out = Json(std::stod(num));
            } else {
                out = Json(static_cast<int64_t>(std::stoll(num)));
            }
            return true;
        }
        return false;
    }
};

} // namespace nbvk
