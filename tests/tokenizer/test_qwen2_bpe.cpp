#include "ember/formats/gguf.hpp"
#include "ember/tokenizer/qwen2_bpe.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

struct TestCase {
    std::string_view name;
    void (*run)();
};

void check(const bool condition, const std::string_view expression, const int line) {
    if (!condition) {
        throw std::runtime_error(
            "line " + std::to_string(line) + ": check failed: " + std::string(expression));
    }
}

#define CHECK(expression) check(static_cast<bool>(expression), #expression, __LINE__)

template <typename Exception, typename Callable>
void expect_throws(Callable&& callable) {
    try {
        std::forward<Callable>(callable)();
    } catch (const Exception&) {
        return;
    } catch (const std::exception& error) {
        throw std::runtime_error("unexpected exception type: " + std::string(error.what()));
    }
    throw std::runtime_error("expected exception was not thrown");
}

[[nodiscard]] ember::formats::GgufFile make_qwen2_fixture(
    const bool include_unknown_id = true,
    const bool include_token_types = true) {
    using namespace ember::formats;

    GgufFile file;
    file.metadata.emplace("tokenizer.ggml.model", std::string("gpt2"));
    file.metadata.emplace("tokenizer.ggml.pre", std::string("qwen2"));

    const std::vector<std::string> tokens{
        "h", "e", "l", "o", "he", "hel", "hell", "hello",
        "Ġ", "Ġh", "i", "Ã", "©", "Ã©", "<0x21>",
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<unk>", "Ċ"
    };
    std::vector<GgufMetadataAtom> token_values;
    token_values.reserve(tokens.size());
    for (const auto& token : tokens) token_values.emplace_back(token);
    file.metadata.emplace("tokenizer.ggml.tokens",
        GgufMetadataArray{GgufMetadataType::String, std::move(token_values)});

    const std::vector<std::string> merges{
        "h e", "he l", "hel l", "hell o", "Ġ h", "Ã ©"
    };
    std::vector<GgufMetadataAtom> merge_values;
    merge_values.reserve(merges.size());
    for (const auto& merge : merges) merge_values.emplace_back(merge);
    file.metadata.emplace("tokenizer.ggml.merges",
        GgufMetadataArray{GgufMetadataType::String, std::move(merge_values)});

    if (include_token_types) {
        std::vector<GgufMetadataAtom> type_values;
        type_values.reserve(tokens.size());
        for (std::size_t index = 0; index < tokens.size(); ++index) {
            std::int32_t type = 1;
            if (index == 14) type = 6;
            if (index >= 15 && index <= 17) type = 3;
            if (index == 18) type = 2;
            type_values.emplace_back(type);
        }
        file.metadata.emplace("tokenizer.ggml.token_type",
            GgufMetadataArray{GgufMetadataType::Int32, std::move(type_values)});
    }

    file.metadata.emplace("tokenizer.ggml.bos_token_id", std::uint32_t{17});
    file.metadata.emplace("tokenizer.ggml.eos_token_id", std::uint32_t{16});
    if (include_unknown_id) {
        file.metadata.emplace("tokenizer.ggml.unknown_token_id", std::uint32_t{18});
    }
    return file;
}

void loads_supported_tokenizer_metadata() {
    const auto tokenizer = ember::tokenizer::Qwen2BpeTokenizer::from_gguf(make_qwen2_fixture());
    CHECK(tokenizer.model_name() == "gpt2");
    CHECK(tokenizer.vocabulary_size() == 20);
}

void encodes_ranked_bpe_merges() {
    const auto tokenizer = ember::tokenizer::Qwen2BpeTokenizer::from_gguf(make_qwen2_fixture());
    const auto ids = tokenizer.encode("hello");
    CHECK(ids == std::vector<std::uint32_t>{7});
}

void pretokenizes_and_preserves_whitespace() {
    const auto tokenizer = ember::tokenizer::Qwen2BpeTokenizer::from_gguf(make_qwen2_fixture());
    const auto ids = tokenizer.encode(" hi\n");
    CHECK(ids == (std::vector<std::uint32_t>{9, 10, 19}));
    CHECK(tokenizer.decode(ids) == " hi\n");
}

void does_not_normalize_unicode_before_byte_bpe() {
    // Reference byte-level BPE tokenizers (HF GPT-2/Qwen2, llama.cpp) encode
    // the input bytes as given: composed and decomposed forms differ.
    const auto tokenizer = ember::tokenizer::Qwen2BpeTokenizer::from_gguf(make_qwen2_fixture());
    const auto composed = tokenizer.encode("\xC3\xA9");
    CHECK(composed == std::vector<std::uint32_t>{13});
    CHECK(tokenizer.decode(composed) == "\xC3\xA9");
    // Decomposed "e" + combining acute (bytes 65 CC 81): no NFC folding.
    // "e" is token 1; the combining-mark bytes have no glyph token in this
    // fixture and fall back to the unknown token (18), once per byte.
    const auto decomposed = tokenizer.encode("e\xCC\x81");
    CHECK(decomposed == (std::vector<std::uint32_t>{1, 18, 18}));
}

void recognizes_special_tokens_inside_normal_text() {
    const auto tokenizer = ember::tokenizer::Qwen2BpeTokenizer::from_gguf(make_qwen2_fixture());
    const auto ids = tokenizer.encode("hello<|im_start|>hello");
    CHECK(ids == (std::vector<std::uint32_t>{7, 15, 7}));
}

void optionally_adds_bos_and_eos_ids() {
    const auto tokenizer = ember::tokenizer::Qwen2BpeTokenizer::from_gguf(make_qwen2_fixture());
    const auto ids = tokenizer.encode("hello", ember::tokenizer::EncodeOptions{true, true});
    CHECK(ids == (std::vector<std::uint32_t>{17, 7, 16}));
}

void bos_is_added_only_when_gguf_requests_it() {
    auto fixture = make_qwen2_fixture();
    CHECK(!ember::tokenizer::Qwen2BpeTokenizer::from_gguf(fixture).adds_bos());
    fixture.metadata.emplace("tokenizer.ggml.add_bos_token", true);
    CHECK(ember::tokenizer::Qwen2BpeTokenizer::from_gguf(fixture).adds_bos());
}

void rejects_requested_missing_bos_or_eos_ids() {
    auto fixture = make_qwen2_fixture();
    fixture.metadata.erase("tokenizer.ggml.bos_token_id");
    const auto tokenizer = ember::tokenizer::Qwen2BpeTokenizer::from_gguf(fixture);
    expect_throws<ember::tokenizer::TokenizerError>([&] {
        (void)tokenizer.encode("hello", ember::tokenizer::EncodeOptions{true, false});
    });
}

void decodes_ordinary_and_special_tokens() {
    const auto tokenizer = ember::tokenizer::Qwen2BpeTokenizer::from_gguf(make_qwen2_fixture());
    const std::array<std::uint32_t, 3> ids{17, 7, 16};
    CHECK(tokenizer.decode(ids) == "<|endoftext|>hello<|im_end|>");
    CHECK(tokenizer.decode(ids, true) == "hello");
}

void uses_byte_fallback_for_unrepresented_bytes() {
    const auto tokenizer = ember::tokenizer::Qwen2BpeTokenizer::from_gguf(make_qwen2_fixture());
    const auto ids = tokenizer.encode("!");
    CHECK(ids == std::vector<std::uint32_t>{14});
    CHECK(tokenizer.decode(ids) == "!");
}

void uses_unknown_id_when_byte_fallback_is_unavailable() {
    const auto tokenizer = ember::tokenizer::Qwen2BpeTokenizer::from_gguf(make_qwen2_fixture());
    const auto ids = tokenizer.encode("x");
    CHECK(ids == std::vector<std::uint32_t>{18});
    CHECK(tokenizer.decode(ids) == "<unk>");
}

void rejects_unrepresented_bytes_without_unknown_or_byte_fallback() {
    const auto tokenizer = ember::tokenizer::Qwen2BpeTokenizer::from_gguf(make_qwen2_fixture(false));
    expect_throws<ember::tokenizer::TokenizerError>([&] {
        (void)tokenizer.encode("x");
    });
}

void rejects_invalid_utf8_and_out_of_range_token_ids() {
    const auto tokenizer = ember::tokenizer::Qwen2BpeTokenizer::from_gguf(make_qwen2_fixture());
    const std::string invalid_utf8(1, static_cast<char>(0xff));
    expect_throws<ember::tokenizer::TokenizerError>([&] { (void)tokenizer.encode(invalid_utf8); });
    const std::array<std::uint32_t, 1> invalid_id{999};
    expect_throws<ember::tokenizer::TokenizerError>([&] { (void)tokenizer.decode(invalid_id); });
}

void rejects_unsupported_or_malformed_tokenizer_metadata() {
    auto unsupported_model = make_qwen2_fixture();
    unsupported_model.metadata["tokenizer.ggml.model"] = std::string("llama");
    expect_throws<ember::tokenizer::TokenizerError>([&] {
        (void)ember::tokenizer::Qwen2BpeTokenizer::from_gguf(unsupported_model);
    });

    auto unsupported_pre = make_qwen2_fixture();
    unsupported_pre.metadata["tokenizer.ggml.pre"] = std::string("llama-bpe");
    expect_throws<ember::tokenizer::TokenizerError>([&] {
        (void)ember::tokenizer::Qwen2BpeTokenizer::from_gguf(unsupported_pre);
    });

    auto malformed_merge = make_qwen2_fixture();
    malformed_merge.metadata["tokenizer.ggml.merges"] = ember::formats::GgufMetadataArray{
        ember::formats::GgufMetadataType::String, {std::string("missing-separator")}};
    expect_throws<ember::tokenizer::TokenizerError>([&] {
        (void)ember::tokenizer::Qwen2BpeTokenizer::from_gguf(malformed_merge);
    });

    auto bad_type_length = make_qwen2_fixture();
    bad_type_length.metadata["tokenizer.ggml.token_type"] = ember::formats::GgufMetadataArray{
        ember::formats::GgufMetadataType::Int32, {std::int32_t{1}}};
    expect_throws<ember::tokenizer::TokenizerError>([&] {
        (void)ember::tokenizer::Qwen2BpeTokenizer::from_gguf(bad_type_length);
    });

    auto bad_special_id = make_qwen2_fixture();
    bad_special_id.metadata["tokenizer.ggml.eos_token_id"] = std::uint32_t{999};
    expect_throws<ember::tokenizer::TokenizerError>([&] {
        (void)ember::tokenizer::Qwen2BpeTokenizer::from_gguf(bad_special_id);
    });
}

}  // namespace

int main() {
    const std::array<TestCase, 14> tests{{
        {"loads supported tokenizer metadata", loads_supported_tokenizer_metadata},
        {"encodes ranked BPE merges", encodes_ranked_bpe_merges},
        {"pre-tokenizes and preserves whitespace", pretokenizes_and_preserves_whitespace},
        {"does not normalize Unicode to NFC", does_not_normalize_unicode_before_byte_bpe},
        {"recognizes special tokens", recognizes_special_tokens_inside_normal_text},
        {"adds optional BOS and EOS", optionally_adds_bos_and_eos_ids},
        {"adds BOS only when requested", bos_is_added_only_when_gguf_requests_it},
        {"rejects missing requested special IDs", rejects_requested_missing_bos_or_eos_ids},
        {"decodes normal and special tokens", decodes_ordinary_and_special_tokens},
        {"uses byte fallback", uses_byte_fallback_for_unrepresented_bytes},
        {"uses unknown token fallback", uses_unknown_id_when_byte_fallback_is_unavailable},
        {"rejects missing fallback", rejects_unrepresented_bytes_without_unknown_or_byte_fallback},
        {"rejects invalid UTF-8 and token IDs", rejects_invalid_utf8_and_out_of_range_token_ids},
        {"rejects malformed tokenizer metadata", rejects_unsupported_or_malformed_tokenizer_metadata},
    }};

    std::size_t failures = 0;
    for (const TestCase& test : tests) {
        try {
            test.run();
            std::cout << "[PASS] " << test.name << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "[FAIL] " << test.name << ": " << error.what() << '\n';
        }
    }
    std::cout << tests.size() - failures << '/' << tests.size() << " tokenizer tests passed\n";
    return failures == 0 ? 0 : 1;
}
