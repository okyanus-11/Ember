#pragma once

// Small, bounds-checked JSON reader for the local API.

#include <cctype>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace ember::json {

struct Value;
using Array = std::vector<Value>;
using Object = std::map<std::string, Value>;

struct Value {
    std::variant<std::nullptr_t, bool, double, std::string,
        std::shared_ptr<Array>, std::shared_ptr<Object>> data{nullptr};

    [[nodiscard]] const Value* find(const std::string& key) const {
        const auto* object = std::get_if<std::shared_ptr<Object>>(&data);
        if (object == nullptr) return nullptr;
        const auto found = (*object)->find(key);
        return found == (*object)->end() ? nullptr : &found->second;
    }
};

[[nodiscard]] inline std::string quote(const std::string_view text) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out = "\"";
    for (const char raw : text) {
        const auto ch = static_cast<unsigned char>(raw);
        if (ch == '"' || ch == '\\') { out += '\\'; out += raw; }
        else if (ch == '\n') out += "\\n";
        else if (ch < 0x20U) { out += "\\u00"; out += hex[ch >> 4U]; out += hex[ch & 15U]; }
        else out += raw;
    }
    return out + "\"";
}

class Parser {
public:
    explicit Parser(const std::string_view text) : text_(text) {}

    [[nodiscard]] Value parse() {
        Value value = read(0);
        space();
        if (at_ != text_.size()) fail();
        return value;
    }

private:
    [[noreturn]] static void fail() { throw std::invalid_argument("invalid JSON"); }
    void space() {
        while (at_ < text_.size() && std::string_view(" \t\r\n").find(text_[at_]) != std::string_view::npos) ++at_;
    }
    bool eat(const char ch) {
        space();
        if (at_ >= text_.size() || text_[at_] != ch) return false;
        ++at_;
        return true;
    }
    bool word(const std::string_view expected) {
        if (text_.substr(at_, expected.size()) != expected) return false;
        at_ += expected.size();
        return true;
    }
    unsigned hex4() {
        if (at_ + 4 > text_.size()) fail();
        unsigned value = 0;
        for (int i = 0; i < 4; ++i) {
            const char ch = text_[at_++];
            value <<= 4U;
            if (ch >= '0' && ch <= '9') value += static_cast<unsigned>(ch - '0');
            else if (ch >= 'a' && ch <= 'f') value += static_cast<unsigned>(ch - 'a' + 10);
            else if (ch >= 'A' && ch <= 'F') value += static_cast<unsigned>(ch - 'A' + 10);
            else fail();
        }
        return value;
    }
    static void utf8(std::string& out, const unsigned code) {
        const auto put = [&out](const unsigned byte) { out += static_cast<char>(byte); };
        if (code < 0x80U) put(code);
        else if (code < 0x800U) { put(0xC0U | (code >> 6U)); put(0x80U | (code & 63U)); }
        else if (code < 0x10000U) {
            put(0xE0U | (code >> 12U)); put(0x80U | ((code >> 6U) & 63U)); put(0x80U | (code & 63U));
        } else {
            put(0xF0U | (code >> 18U)); put(0x80U | ((code >> 12U) & 63U));
            put(0x80U | ((code >> 6U) & 63U)); put(0x80U | (code & 63U));
        }
    }
    std::string string() {
        if (!eat('"')) fail();
        std::string out;
        while (at_ < text_.size()) {
            const char ch = text_[at_++];
            if (ch == '"') return out;
            if (static_cast<unsigned char>(ch) < 0x20U) fail();
            if (ch != '\\') { out += ch; continue; }
            if (at_ >= text_.size()) fail();
            const char escape = text_[at_++];
            if (escape == 'n') out += '\n';
            else if (escape == 't') out += '\t';
            else if (escape == 'r') out += '\r';
            else if (escape == 'b') out += '\b';
            else if (escape == 'f') out += '\f';
            else if (escape == '"' || escape == '\\' || escape == '/') out += escape;
            else if (escape == 'u') {
                unsigned code = hex4();
                if (code >= 0xD800U && code <= 0xDBFFU) {
                    if (!word("\\u")) fail();
                    const unsigned low = hex4();
                    if (low < 0xDC00U || low > 0xDFFFU) fail();
                    code = 0x10000U + ((code - 0xD800U) << 10U) + (low - 0xDC00U);
                } else if (code >= 0xDC00U && code <= 0xDFFFU) fail();
                utf8(out, code);
            } else fail();
        }
        fail();
    }
    Value read(const int depth) {
        if (depth > 32) fail();
        space();
        if (at_ >= text_.size()) fail();
        if (text_[at_] == '"') return {string()};
        if (eat('{')) {
            auto object = std::make_shared<Object>();
            if (!eat('}')) {
                do {
                    space();
                    std::string key = string();
                    if (!eat(':')) fail();
                    (*object)[std::move(key)] = read(depth + 1);
                } while (eat(','));
                if (!eat('}')) fail();
            }
            return {object};
        }
        if (eat('[')) {
            auto array = std::make_shared<Array>();
            if (!eat(']')) {
                do array->push_back(read(depth + 1));
                while (eat(','));
                if (!eat(']')) fail();
            }
            return {array};
        }
        if (word("true")) return {true};
        if (word("false")) return {false};
        if (word("null")) return {nullptr};
        const std::size_t start = at_;
        while (at_ < text_.size() && (std::isdigit(static_cast<unsigned char>(text_[at_]))
                || std::string_view("+-.eE").find(text_[at_]) != std::string_view::npos)) ++at_;
        const std::string number(text_.substr(start, at_ - start));
        char* end = nullptr;
        const double value = std::strtod(number.c_str(), &end);
        if (number.empty() || *end != '\0') fail();
        return {value};
    }

    std::string_view text_;
    std::size_t at_{0};
};

}  // namespace ember::json
