#include "ember/chat/chatml.hpp"

namespace ember::chat {

std::string format_chatml(const std::span<const Message> messages) {
    std::string prompt;
    for (const auto& message : messages) {
        prompt += "<|im_start|>" + message.role + "\n" + message.content + "<|im_end|>\n";
    }
    prompt += "<|im_start|>assistant\n";
    return prompt;
}

std::size_t complete_utf8_prefix(const std::string_view text) noexcept {
    for (std::size_t back = 1; back <= 3 && back <= text.size(); ++back) {
        const auto byte = static_cast<unsigned char>(text[text.size() - back]);
        if ((byte & 0xC0U) == 0x80U) continue;  // continuation byte
        const std::size_t width = byte >= 0xF0U ? 4 : byte >= 0xE0U ? 3 : byte >= 0xC0U ? 2 : 1;
        return width > back ? text.size() - back : text.size();
    }
    return text.size();
}

std::string sanitize_utf8(const std::string_view text) {
    std::string output;
    std::size_t index = 0;
    while (index < text.size()) {
        const auto lead = static_cast<unsigned char>(text[index]);
        std::size_t width = lead < 0x80U ? 1
            : lead >= 0xC2U && lead <= 0xDFU ? 2
            : lead >= 0xE0U && lead <= 0xEFU ? 3
            : lead >= 0xF0U && lead <= 0xF4U ? 4 : 0;
        bool valid = width != 0 && index + width <= text.size();
        for (std::size_t next = 1; valid && next < width; ++next) {
            const auto byte = static_cast<unsigned char>(text[index + next]);
            // The second byte excludes overlong forms, surrogates and values past U+10FFFF.
            const unsigned char low = next == 1 && lead == 0xE0U ? 0xA0U
                : next == 1 && lead == 0xF0U ? 0x90U : 0x80U;
            const unsigned char high = next == 1 && lead == 0xEDU ? 0x9FU
                : next == 1 && lead == 0xF4U ? 0x8FU : 0xBFU;
            valid = byte >= low && byte <= high;
        }
        if (valid) {
            output.append(text.substr(index, width));
            index += width;
        } else {
            output += "\xEF\xBF\xBD";
            ++index;
        }
    }
    return output;
}

}  // namespace ember::chat
