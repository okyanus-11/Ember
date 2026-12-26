#pragma once

#include "ember/architectures/qwen2/model.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ember::architectures::qwen2 {

struct LoadedCheckpoint;

/// Generate up to max_new_tokens using Ember's incremental CPU path and greedy
/// sampling. The returned vector contains only newly generated token IDs; an
/// EOS token, when configured, terminates generation and is not included.
[[nodiscard]] std::vector<std::uint32_t> generate_greedy(
    std::span<const std::uint32_t> prompt,
    const ModelConfig& config,
    const ModelWeights& weights,
    std::size_t max_new_tokens,
    std::optional<std::uint32_t> eos_token_id = std::nullopt);

/// Tokenize a UTF-8 prompt, generate greedily, and decode only newly generated text.
[[nodiscard]] std::string generate_greedy_text(
    std::string_view prompt,
    const LoadedCheckpoint& checkpoint,
    std::size_t max_new_tokens,
    std::optional<std::uint32_t> eos_token_id = std::nullopt);

}  // namespace ember::architectures::qwen2
