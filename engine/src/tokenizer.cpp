#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include "ember/tokenizer/qwen2_bpe.hpp"

#include <unicode/unorm2.h>
#include <unicode/ustring.h>

#include <algorithm>
#include <type_traits>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ember::tokenizer {
namespace {

constexpr std::string_view kQwen2Pattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

[[nodiscard]] std::string metadata_string(
    const formats::GgufFile& file, const std::string_view key, const bool required = true) {
    const auto found = file.metadata.find(std::string(key));
    if (found == file.metadata.end()) {
        if (required) throw TokenizerError("missing GGUF tokenizer metadata: " + std::string(key));
        return {};
    }
    const auto* value = std::get_if<std::string>(&found->second);
    if (value == nullptr) throw TokenizerError("GGUF tokenizer metadata has the wrong type: " + std::string(key));
    return *value;
}

[[nodiscard]] const formats::GgufMetadataArray& metadata_array(
    const formats::GgufFile& file, const std::string_view key, const bool required = true) {
    const auto found = file.metadata.find(std::string(key));
    if (found == file.metadata.end()) {
        if (required) throw TokenizerError("missing GGUF tokenizer metadata: " + std::string(key));
        static const formats::GgufMetadataArray empty{formats::GgufMetadataType::String, {}};
        return empty;
    }
    const auto* value = std::get_if<formats::GgufMetadataArray>(&found->second);
    if (value == nullptr) throw TokenizerError("GGUF tokenizer metadata is not an array: " + std::string(key));
    return *value;
}

[[nodiscard]] std::vector<std::string> string_array(
    const formats::GgufFile& file, const std::string_view key, const bool required = true) {
    const auto& array = metadata_array(file, key, required);
    if (array.element_type != formats::GgufMetadataType::String) {
        throw TokenizerError("GGUF tokenizer array must contain strings: " + std::string(key));
    }
    std::vector<std::string> result;
    result.reserve(array.values.size());
    for (const auto& item : array.values) {
        const auto* value = std::get_if<std::string>(&item);
        if (value == nullptr) throw TokenizerError("GGUF tokenizer string array contains a non-string value");
        result.push_back(*value);
    }
    return result;
}

[[nodiscard]] std::optional<std::uint32_t> metadata_id(
    const formats::GgufFile& file, const std::string_view key) {
    const auto found = file.metadata.find(std::string(key));
    if (found == file.metadata.end()) return std::nullopt;
    std::optional<std::uint64_t> wide;
    std::visit([&wide, key](const auto& value) {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, std::uint32_t>) {
            wide = value;
        } else if constexpr (std::is_same_v<T, std::uint64_t>) {
            wide = value;
        } else if constexpr (std::is_same_v<T, std::int32_t>) {
            if (value < 0) throw TokenizerError("tokenizer special-token ID cannot be negative");
            wide = static_cast<std::uint64_t>(value);
        } else if constexpr (std::is_same_v<T, std::int64_t>) {
            if (value < 0) throw TokenizerError("tokenizer special-token ID cannot be negative");
            wide = static_cast<std::uint64_t>(value);
        } else {
            throw TokenizerError("tokenizer special-token ID must be an integer: " + std::string(key));
        }
    }, found->second);
    if (!wide || *wide > std::numeric_limits<std::uint32_t>::max()) {
        throw TokenizerError("tokenizer special-token ID exceeds uint32 range: " + std::string(key));
    }
    return static_cast<std::uint32_t>(*wide);
}

[[nodiscard]] std::vector<std::int32_t> token_type_array(
    const formats::GgufFile& file, const std::size_t token_count) {
    const auto found = file.metadata.find("tokenizer.ggml.token_type");
    if (found == file.metadata.end()) return std::vector<std::int32_t>(token_count, 1);
    const auto* array = std::get_if<formats::GgufMetadataArray>(&found->second);
    if (array == nullptr || (array->element_type != formats::GgufMetadataType::Int32
        && array->element_type != formats::GgufMetadataType::UInt32)) {
        throw TokenizerError("tokenizer.ggml.token_type must be an int32 or uint32 array");
    }
    if (array->values.size() != token_count) {
        throw TokenizerError("tokenizer.ggml.token_type length must match the vocabulary");
    }
    std::vector<std::int32_t> result;
    result.reserve(token_count);
    for (const auto& value : array->values) {
        if (const auto* signed_value = std::get_if<std::int32_t>(&value)) {
            result.push_back(*signed_value);
        } else if (const auto* unsigned_value = std::get_if<std::uint32_t>(&value)) {
            if (*unsigned_value > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
                throw TokenizerError("token type value exceeds int32 range");
            }
            result.push_back(static_cast<std::int32_t>(*unsigned_value));
        } else {
            throw TokenizerError("token type array contains a value of the wrong type");
        }
    }
    return result;
}

[[nodiscard]] std::string utf8_from_codepoint(const std::uint32_t cp) {
    std::string result;
    if (cp <= 0x7fU) {
        result.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ffU) {
        result.push_back(static_cast<char>(0xc0U | (cp >> 6U)));
        result.push_back(static_cast<char>(0x80U | (cp & 0x3fU)));
    } else if (cp <= 0xffffU && !(cp >= 0xd800U && cp <= 0xdfffU)) {
        result.push_back(static_cast<char>(0xe0U | (cp >> 12U)));
        result.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3fU)));
        result.push_back(static_cast<char>(0x80U | (cp & 0x3fU)));
    } else if (cp <= 0x10ffffU) {
        result.push_back(static_cast<char>(0xf0U | (cp >> 18U)));
        result.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3fU)));
        result.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3fU)));
        result.push_back(static_cast<char>(0x80U | (cp & 0x3fU)));
    } else {
        throw TokenizerError("invalid Unicode code point in tokenizer vocabulary");
    }
    return result;
}

[[nodiscard]] std::uint32_t codepoint_for_utf8(
    const std::string_view text, const std::size_t offset, std::size_t& width) {
    if (offset >= text.size()) throw TokenizerError("unexpected end of UTF-8 token");
    const auto first = static_cast<std::uint8_t>(text[offset]);
    if (first <= 0x7fU) {
        width = 1;
        return first;
    }

    std::uint32_t cp = 0;
    if (first >= 0xc2U && first <= 0xdfU) {
        width = 2;
        cp = first & 0x1fU;
    } else if (first >= 0xe0U && first <= 0xefU) {
        width = 3;
        cp = first & 0x0fU;
    } else if (first >= 0xf0U && first <= 0xf4U) {
        width = 4;
        cp = first & 0x07U;
    } else {
        throw TokenizerError("invalid UTF-8 in tokenizer vocabulary");
    }
    if (width > text.size() - offset) throw TokenizerError("truncated UTF-8 in tokenizer vocabulary");
    for (std::size_t i = 1; i < width; ++i) {
        const auto next = static_cast<std::uint8_t>(text[offset + i]);
        if ((next & 0xc0U) != 0x80U) throw TokenizerError("invalid UTF-8 continuation byte");
        cp = (cp << 6U) | (next & 0x3fU);
    }
    if ((width == 2 && cp < 0x80U) || (width == 3 && cp < 0x800U)
        || (width == 4 && cp < 0x10000U) || cp > 0x10ffffU
        || (cp >= 0xd800U && cp <= 0xdfffU)) {
        throw TokenizerError("non-canonical UTF-8 in tokenizer vocabulary");
    }
    return cp;
}

[[nodiscard]] std::string merge_key(const std::string_view left, const std::string_view right) {
    std::string key;
    key.reserve(left.size() + 1 + right.size());
    key.append(left);
    key.push_back(' ');
    key.append(right);
    return key;
}

[[nodiscard]] std::pair<std::string, std::string> parse_merge(const std::string& merge) {
    const auto separator = merge.find(' ');
    if (separator == std::string::npos || separator == 0 || separator + 1 >= merge.size()) {
        throw TokenizerError("malformed BPE merge rule: " + merge);
    }
    return {merge.substr(0, separator), merge.substr(separator + 1)};
}

struct RegexDeleter {
    void operator()(void* pointer) const noexcept {
        if (pointer != nullptr) pcre2_code_free(static_cast<pcre2_code*>(pointer));
    }
};

}  // namespace

Qwen2BpeTokenizer Qwen2BpeTokenizer::from_gguf(const formats::GgufFile& file) {
    Qwen2BpeTokenizer tokenizer;
    tokenizer.model_name_ = metadata_string(file, "tokenizer.ggml.model");
    if (tokenizer.model_name_ != "gpt2") {
        throw TokenizerError("only tokenizer.ggml.model=gpt2 is currently supported");
    }
    const std::string pretokenizer = metadata_string(file, "tokenizer.ggml.pre", false);
    if (pretokenizer != "qwen2") {
        throw TokenizerError("only tokenizer.ggml.pre=qwen2 is currently supported");
    }

    tokenizer.tokens_ = string_array(file, "tokenizer.ggml.tokens");
    if (tokenizer.tokens_.empty()
        || tokenizer.tokens_.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw TokenizerError("tokenizer vocabulary is empty or exceeds uint32 token IDs");
    }
    tokenizer.token_types_ = token_type_array(file, tokenizer.tokens_.size());

    tokenizer.token_to_id_.reserve(tokenizer.tokens_.size());
    for (std::size_t index = 0; index < tokenizer.tokens_.size(); ++index) {
        if (!tokenizer.token_to_id_.emplace(tokenizer.tokens_[index], static_cast<std::uint32_t>(index)).second) {
            throw TokenizerError("duplicate token string in GGUF vocabulary");
        }
    }

    const auto merges = string_array(file, "tokenizer.ggml.merges", false);
    tokenizer.merge_ranks_.reserve(merges.size());
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const auto [left, right] = parse_merge(merges[rank]);
        if (!tokenizer.merge_ranks_.emplace(merge_key(left, right), rank).second) {
            throw TokenizerError("duplicate BPE merge rule");
        }
    }

    tokenizer.bos_id_ = metadata_id(file, "tokenizer.ggml.bos_token_id");
    tokenizer.eos_id_ = metadata_id(file, "tokenizer.ggml.eos_token_id");
    tokenizer.unknown_id_ = metadata_id(file, "tokenizer.ggml.unknown_token_id");
    const auto eot_id = metadata_id(file, "tokenizer.ggml.eot_token_id");
    for (const auto id : {tokenizer.bos_id_, tokenizer.eos_id_, tokenizer.unknown_id_, eot_id}) {
        if (id && *id >= tokenizer.tokens_.size()) {
            throw TokenizerError("GGUF tokenizer special-token ID is outside vocabulary");
        }
        if (id) tokenizer.special_ids_.insert(*id);
    }

    tokenizer.byte_fallback_ids_.fill(-1);
    std::vector<std::uint32_t> visible_bytes;
    for (std::uint32_t byte = 33; byte <= 126; ++byte) visible_bytes.push_back(byte);
    for (std::uint32_t byte = 161; byte <= 172; ++byte) visible_bytes.push_back(byte);
    for (std::uint32_t byte = 174; byte <= 255; ++byte) visible_bytes.push_back(byte);
    std::unordered_set<std::uint32_t> visible(visible_bytes.begin(), visible_bytes.end());
    std::uint32_t extra = 0;
    for (std::uint32_t byte = 0; byte < 256; ++byte) {
        const std::uint32_t codepoint = visible.contains(byte) ? byte : 256U + extra++;
        tokenizer.byte_alphabet_[byte] = utf8_from_codepoint(codepoint);
        tokenizer.reverse_byte_alphabet_.emplace(codepoint, static_cast<std::uint8_t>(byte));
    }

    for (std::size_t index = 0; index < tokenizer.tokens_.size(); ++index) {
        const std::string& token = tokenizer.tokens_[index];
        if (tokenizer.token_types_[index] == 6 && token.size() == 6
            && token.starts_with("<0x") && token.ends_with(">")) {
            unsigned int value = 0;
            bool valid = true;
            for (std::size_t i = 3; i < 5; ++i) {
                const unsigned char ch = static_cast<unsigned char>(token[i]);
                value <<= 4U;
                if (ch >= '0' && ch <= '9') value += ch - '0';
                else if (ch >= 'a' && ch <= 'f') value += ch - 'a' + 10U;
                else if (ch >= 'A' && ch <= 'F') value += ch - 'A' + 10U;
                else valid = false;
            }
            if (valid) tokenizer.byte_fallback_ids_[value] = static_cast<std::int64_t>(index);
        }
        if (tokenizer.token_types_[index] == 3 || tokenizer.token_types_[index] == 4) {
            tokenizer.special_ids_.insert(static_cast<std::uint32_t>(index));
        }
    }

    for (const std::uint32_t id : tokenizer.special_ids_) {
        tokenizer.special_tokens_.push_back({tokenizer.tokens_[id], id});
    }
    std::sort(tokenizer.special_tokens_.begin(), tokenizer.special_tokens_.end(),
        [](const SpecialToken& left, const SpecialToken& right) {
            return left.text.size() > right.text.size();
        });

    int error_code = 0;
    PCRE2_SIZE error_offset = 0;
    pcre2_code* code = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(kQwen2Pattern.data()),
        static_cast<PCRE2_SIZE>(kQwen2Pattern.size()),
        PCRE2_UTF | PCRE2_UCP,
        &error_code,
        &error_offset,
        nullptr);
    if (code == nullptr) {
        throw TokenizerError("failed to compile Qwen2 pre-tokenizer regex at byte "
            + std::to_string(error_offset) + " (PCRE2 error " + std::to_string(error_code) + ")");
    }
    if (const auto found = file.metadata.find("tokenizer.ggml.add_bos_token");
        found != file.metadata.end()) {
        const auto* flag = std::get_if<bool>(&found->second);
        if (flag == nullptr) throw TokenizerError("tokenizer.ggml.add_bos_token must be a boolean");
        tokenizer.add_bos_ = *flag;
    }
    tokenizer.pretokenizer_regex_ = std::shared_ptr<void>(code, RegexDeleter{});
    return tokenizer;
}

std::string Qwen2BpeTokenizer::normalize_nfc(const std::string_view text) const {
    if (text.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw TokenizerError("input is too large for ICU normalization");
    }
    UErrorCode status = U_ZERO_ERROR;
    const UNormalizer2* normalizer = unorm2_getNFCInstance(&status);
    if (U_FAILURE(status) || normalizer == nullptr) throw TokenizerError("ICU NFC normalizer is unavailable");

    const auto input_length = static_cast<std::int32_t>(text.size());
    std::int32_t utf16_length = 0;
    status = U_ZERO_ERROR;
    u_strFromUTF8(nullptr, 0, &utf16_length, text.data(), input_length, &status);
    if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
        throw TokenizerError("tokenizer input is not valid UTF-8");
    }
    status = U_ZERO_ERROR;
    std::vector<UChar> utf16(static_cast<std::size_t>(utf16_length) + 1);
    u_strFromUTF8(utf16.data(), static_cast<std::int32_t>(utf16.size()), &utf16_length,
        text.data(), input_length, &status);
    if (U_FAILURE(status)) throw TokenizerError("tokenizer input is not valid UTF-8");

    status = U_ZERO_ERROR;
    const std::int32_t normalized_length = unorm2_normalize(
        normalizer, utf16.data(), utf16_length, nullptr, 0, &status);
    if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
        throw TokenizerError("ICU NFC normalization failed");
    }
    status = U_ZERO_ERROR;
    std::vector<UChar> normalized(static_cast<std::size_t>(normalized_length) + 1);
    const std::int32_t actual_normalized_length = unorm2_normalize(
        normalizer, utf16.data(), utf16_length, normalized.data(),
        static_cast<std::int32_t>(normalized.size()), &status);
    if (U_FAILURE(status)) throw TokenizerError("ICU NFC normalization failed");

    status = U_ZERO_ERROR;
    std::int32_t utf8_length = 0;
    u_strToUTF8(nullptr, 0, &utf8_length, normalized.data(), actual_normalized_length, &status);
    if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
        throw TokenizerError("ICU UTF-8 conversion failed");
    }
    status = U_ZERO_ERROR;
    std::string result(static_cast<std::size_t>(utf8_length), '\0');
    u_strToUTF8(result.data(), utf8_length, &utf8_length,
        normalized.data(), actual_normalized_length, &status);
    if (U_FAILURE(status)) throw TokenizerError("ICU UTF-8 conversion failed");
    return result;
}

void Qwen2BpeTokenizer::encode_piece(
    const std::string_view piece, std::vector<std::uint32_t>& output) const {
    std::vector<BpeSymbol> symbols;
    symbols.reserve(piece.size());
    for (const unsigned char byte : piece) {
        const std::string& glyph = byte_alphabet_[byte];
        if (token_to_id_.contains(glyph)) {
            symbols.push_back({glyph, std::nullopt});
        } else if (byte_fallback_ids_[byte] >= 0) {
            symbols.push_back({{}, static_cast<std::uint32_t>(byte_fallback_ids_[byte])});
        } else if (unknown_id_) {
            symbols.push_back({{}, unknown_id_});
        } else {
            throw TokenizerError("vocabulary has no token or byte fallback for input byte "
                + std::to_string(static_cast<unsigned int>(byte)));
        }
    }

    for (;;) {
        std::size_t best_position = symbols.size();
        std::size_t best_rank = std::numeric_limits<std::size_t>::max();
        for (std::size_t index = 0; index + 1 < symbols.size(); ++index) {
            if (symbols[index].fixed_id || symbols[index + 1].fixed_id) continue;
            const auto found = merge_ranks_.find(merge_key(symbols[index].text, symbols[index + 1].text));
            if (found != merge_ranks_.end() && found->second < best_rank) {
                best_rank = found->second;
                best_position = index;
            }
        }
        if (best_position == symbols.size()) break;
        symbols[best_position].text += symbols[best_position + 1].text;
        symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_position + 1));
    }

    for (const auto& symbol : symbols) {
        if (symbol.fixed_id) {
            output.push_back(*symbol.fixed_id);
            continue;
        }
        const auto found = token_to_id_.find(symbol.text);
        if (found != token_to_id_.end()) output.push_back(found->second);
        else if (unknown_id_) output.push_back(*unknown_id_);
        else throw TokenizerError("BPE merge result is absent from the vocabulary");
    }
}

void Qwen2BpeTokenizer::encode_normal_segment(
    const std::string_view text, std::vector<std::uint32_t>& output) const {
    if (text.empty()) return;
    const std::string normalized = normalize_nfc(text);
    if (normalized.empty()) return;

    auto* code = static_cast<pcre2_code*>(pretokenizer_regex_.get());
    using MatchData = std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)>;
    MatchData match_data(pcre2_match_data_create_from_pattern(code, nullptr), &pcre2_match_data_free);
    if (!match_data) throw TokenizerError("unable to allocate Qwen2 regex match data");

    PCRE2_SIZE offset = 0;
    const auto length = static_cast<PCRE2_SIZE>(normalized.size());
    while (offset < length) {
        const int result = pcre2_match(
            code,
            reinterpret_cast<PCRE2_SPTR>(normalized.data()),
            length,
            offset,
            0,
            match_data.get(),
            nullptr);
        if (result < 0) {
            throw TokenizerError("Qwen2 pre-tokenizer failed to cover input at byte "
                + std::to_string(offset));
        }
        const PCRE2_SIZE* vector = pcre2_get_ovector_pointer(match_data.get());
        if (vector[0] != offset || vector[1] <= vector[0] || vector[1] > length) {
            throw TokenizerError("Qwen2 pre-tokenizer produced a gap or empty match");
        }
        encode_piece(std::string_view(normalized).substr(
            static_cast<std::size_t>(vector[0]),
            static_cast<std::size_t>(vector[1] - vector[0])), output);
        offset = vector[1];
    }
}

std::vector<std::uint32_t> Qwen2BpeTokenizer::encode(
    const std::string_view text, const EncodeOptions options) const {
    std::vector<std::uint32_t> output;
    if (options.add_bos) {
        if (!bos_id_) throw TokenizerError("BOS token was requested but GGUF has no bos_token_id");
        output.push_back(*bos_id_);
    }

    std::size_t offset = 0;
    while (offset < text.size()) {
        std::size_t next_position = std::string_view::npos;
        const SpecialToken* next_special = nullptr;
        for (const auto& special : special_tokens_) {
            const std::size_t found = text.find(special.text, offset);
            if (found != std::string_view::npos && (next_position == std::string_view::npos
                || found < next_position || (found == next_position
                    && special.text.size() > next_special->text.size()))) {
                next_position = found;
                next_special = &special;
            }
        }
        if (next_special == nullptr) {
            encode_normal_segment(text.substr(offset), output);
            offset = text.size();
        } else {
            if (next_position > offset) {
                encode_normal_segment(text.substr(offset, next_position - offset), output);
            }
            output.push_back(next_special->id);
            offset = next_position + next_special->text.size();
        }
    }

    if (options.add_eos) {
        if (!eos_id_) throw TokenizerError("EOS token was requested but GGUF has no eos_token_id");
        output.push_back(*eos_id_);
    }
    return output;
}

std::string Qwen2BpeTokenizer::decode(
    const std::span<const std::uint32_t> token_ids, const bool skip_special_tokens) const {
    std::string output;
    for (const std::uint32_t id : token_ids) {
        if (id >= tokens_.size()) throw TokenizerError("token ID is outside the vocabulary");
        if (special_ids_.contains(id)) {
            if (!skip_special_tokens) output += tokens_[id];
            continue;
        }
        if (token_types_[id] == 6) {
            const std::string& token = tokens_[id];
            if (token.size() == 6 && token.starts_with("<0x") && token.ends_with(">")) {
                unsigned int value = 0;
                for (std::size_t index = 3; index < 5; ++index) {
                    const unsigned char ch = static_cast<unsigned char>(token[index]);
                    value <<= 4U;
                    if (ch >= '0' && ch <= '9') value += ch - '0';
                    else if (ch >= 'a' && ch <= 'f') value += ch - 'a' + 10U;
                    else if (ch >= 'A' && ch <= 'F') value += ch - 'A' + 10U;
                    else throw TokenizerError("malformed byte fallback token in vocabulary");
                }
                output.push_back(static_cast<char>(value));
                continue;
            }
        }

        const std::string& token = tokens_[id];
        std::size_t offset = 0;
        while (offset < token.size()) {
            std::size_t width = 0;
            const std::uint32_t codepoint = codepoint_for_utf8(token, offset, width);
            const auto byte = reverse_byte_alphabet_.find(codepoint);
            if (byte == reverse_byte_alphabet_.end()) output.append(token, offset, width);
            else output.push_back(static_cast<char>(byte->second));
            offset += width;
        }
    }
    return output;
}

std::size_t Qwen2BpeTokenizer::vocabulary_size() const noexcept {
    return tokens_.size();
}

const std::string& Qwen2BpeTokenizer::model_name() const noexcept {
    return model_name_;
}


std::optional<std::uint32_t> Qwen2BpeTokenizer::bos_token_id() const noexcept {
    return bos_id_;
}

std::optional<std::uint32_t> Qwen2BpeTokenizer::eos_token_id() const noexcept {
    return eos_id_;
}

bool Qwen2BpeTokenizer::adds_bos() const noexcept {
    return add_bos_;
}

}  // namespace ember::tokenizer
