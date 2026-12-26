#include "ember/chat/chatml.hpp"
#include "ember/formats/gguf.hpp"
#include "ember/sampling/sampler.hpp"

#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(const bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void sampler_filters_and_repeats() {
    using namespace ember::sampling;
    const ember::Tensor logits(ember::Shape{4}, std::vector<float>{0.0F, 3.0F, 2.0F, -1.0F});
    Sampler greedy({});
    check(greedy.sample(logits) == 1, "temperature 0 must be greedy");
    Sampler top_one({1.0F, 1, 1.0F, 7});
    Sampler narrow({1.0F, 0, 0.1F, 7});
    Sampler top_two({5.0F, 2, 1.0F, 7});
    Sampler first({1.0F, 0, 1.0F, 42});
    Sampler second({1.0F, 0, 1.0F, 42});
    for (int i = 0; i < 100; ++i) {
        check(top_one.sample(logits) == 1, "top-k 1");
        check(narrow.sample(logits) == 1, "small top-p");
        const auto id = top_two.sample(logits);
        check(id == 1 || id == 2, "top-k 2");
        check(first.sample(logits) == second.sample(logits), "seed determinism");
    }
    try {
        Sampler invalid({-1.0F, 0, 1.0F, 0});
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("negative temperature accepted");
}

void chat_format_and_utf8_streaming() {
    const std::array<ember::chat::Message, 1> messages{{{"user", "hi"}}};
    check(ember::chat::format_chatml(messages)
            == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", "ChatML layout");
    const std::string text = "a\xC5\x9F";  // "aş"
    check(ember::chat::complete_utf8_prefix(text) == 3, "complete text");
    check(ember::chat::complete_utf8_prefix(text.substr(0, 2)) == 1, "split character");
    check(ember::chat::complete_utf8_prefix("") == 0, "empty text");
    check(ember::chat::sanitize_utf8(text) == text, "valid text is unchanged");
    check(ember::chat::sanitize_utf8(text.substr(0, 2)) == "a\xEF\xBF\xBD", "truncated");
    check(ember::chat::sanitize_utf8("\xED\xA0\x80").size() == 9, "surrogate rejected");
}

void q8_0_decodes_signed_bytes() {
    std::vector<std::byte> bytes;
    const auto put = [&bytes](const auto value) {
        const auto* raw = reinterpret_cast<const std::byte*>(&value);
        bytes.insert(bytes.end(), raw, raw + sizeof(value));
    };
    put(std::uint32_t{0x46554747});  // "GGUF" (test assumes a little-endian host)
    put(std::uint32_t{3});
    put(std::uint64_t{1});  // tensors
    put(std::uint64_t{0});  // metadata
    put(std::uint64_t{1});
    bytes.push_back(std::byte{'q'});
    put(std::uint32_t{1});   // rank
    put(std::uint64_t{32});  // elements
    put(std::uint32_t{8});   // Q8_0
    put(std::uint64_t{0});   // offset
    while (bytes.size() % 32 != 0) bytes.push_back(std::byte{0});
    put(std::uint16_t{0x3800});  // scale 0.5
    for (int i = 0; i < 32; ++i) put(static_cast<std::int8_t>(i - 16));

    const auto file = ember::formats::GgufParser::parse(bytes);
    const auto tensor = file.load_f32_tensor(bytes, "q");
    for (std::size_t i = 0; i < 32; ++i) {
        check(tensor.at(i) == 0.5F * (static_cast<float>(i) - 16.0F), "Q8_0 value");
    }
}

}  // namespace

int main() {
    try {
        sampler_filters_and_repeats();
        chat_format_and_utf8_streaming();
        q8_0_decodes_signed_bytes();
        std::cout << "3/3 runtime tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] runtime: " << error.what() << '\n';
        return 1;
    }
}
