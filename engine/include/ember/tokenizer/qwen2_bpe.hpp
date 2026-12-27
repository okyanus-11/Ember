#pragma once

#include "ember/formats/gguf.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ember::tokenizer {

class TokenizerError final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct EncodeOptions final {
    bool add_bos{false};
    bool add_eos{false};
};

/// Ember-owned byte-level BPE tokenizer for GGUF gpt2 vocabularies using the
/// Qwen2 Unicode-aware pre-tokenizer. PCRE2 provides the Unicode regex
/// primitive; vocabulary lookup, byte mapping, BPE merging, and
/// encode/decode are Ember code. Like the reference tokenizers, input bytes
/// are encoded as given, with no Unicode normalization.
class Qwen2BpeTokenizer final {
public:
    [[nodiscard]] static Qwen2BpeTokenizer from_gguf(const formats::GgufFile& file);

    [[nodiscard]] std::vector<std::uint32_t> encode(
        std::string_view text, EncodeOptions options = {}) const;

    /// Decode token IDs into their original byte stream.
    /// Special tokens are rendered literally unless skip_special_tokens is true.
    [[nodiscard]] std::string decode(
        std::span<const std::uint32_t> token_ids,
        bool skip_special_tokens = false) const;

    [[nodiscard]] std::size_t vocabulary_size() const noexcept;
    [[nodiscard]] const std::string& model_name() const noexcept;
    [[nodiscard]] std::optional<std::uint32_t> bos_token_id() const noexcept;
    [[nodiscard]] std::optional<std::uint32_t> eos_token_id() const noexcept;
    /// True only when GGUF sets tokenizer.ggml.add_bos_token. A file may define
    /// a BOS ID without wanting it prepended (Qwen2 does).
    [[nodiscard]] bool adds_bos() const noexcept;

private:
    struct SpecialToken final {
        std::string text;
        std::uint32_t id;
    };

    struct BpeSymbol final {
        std::string text;
        std::optional<std::uint32_t> fixed_id;
    };

    void encode_normal_segment(std::string_view text, std::vector<std::uint32_t>& output) const;
    void encode_piece(std::string_view piece, std::vector<std::uint32_t>& output) const;

    std::string model_name_;
    std::vector<std::string> tokens_;
    std::vector<std::int32_t> token_types_;
    std::unordered_map<std::string, std::uint32_t> token_to_id_;
    std::unordered_map<std::string, std::size_t> merge_ranks_;
    std::unordered_set<std::uint32_t> special_ids_;
    std::vector<SpecialToken> special_tokens_;
    std::optional<std::uint32_t> bos_id_;
    bool add_bos_{false};
    std::optional<std::uint32_t> eos_id_;
    std::optional<std::uint32_t> unknown_id_;
    std::array<std::string, 256> byte_alphabet_{};
    std::unordered_map<std::uint32_t, std::uint8_t> reverse_byte_alphabet_;
    std::array<std::int64_t, 256> byte_fallback_ids_{};
    std::shared_ptr<void> pretokenizer_regex_;
};

}  // namespace ember::tokenizer
