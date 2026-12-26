#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>

namespace ember::chat {

struct Message final {
    std::string role;
    std::string content;
};

/// Format a conversation with the ChatML layout used by Qwen2.5-Instruct, ending
/// with an open assistant turn. This is not a general Jinja template engine.
[[nodiscard]] std::string format_chatml(std::span<const Message> messages);

/// Length of the prefix that does not end inside a UTF-8 sequence, for streaming.
[[nodiscard]] std::size_t complete_utf8_prefix(std::string_view text) noexcept;

/// Replace bytes that do not form valid UTF-8 with U+FFFD.
[[nodiscard]] std::string sanitize_utf8(std::string_view text);

}  // namespace ember::chat
