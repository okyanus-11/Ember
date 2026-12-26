#include "ember/architectures/qwen2/generation.hpp"

#include "ember/sampling/greedy.hpp"

#include <stdexcept>

namespace ember::architectures::qwen2 {

std::vector<std::uint32_t> generate_greedy(
    const std::span<const std::uint32_t> prompt,
    const ModelConfig& config,
    const ModelWeights& weights,
    const std::size_t max_new_tokens,
    const std::optional<std::uint32_t> eos_token_id) {
    if (prompt.empty()) {
        throw std::invalid_argument("Qwen2 generation requires a nonempty prompt");
    }

    KvCache cache;
    Tensor logits(Shape{1, weights.token_embeddings.shape().empty()
        ? 0U : weights.token_embeddings.shape()[0]});
    for (const std::uint32_t token_id : prompt) {
        logits = forward_token_logits(token_id, config, weights, cache);
    }

    std::vector<std::uint32_t> generated;
    generated.reserve(max_new_tokens);
    for (std::size_t index = 0; index < max_new_tokens; ++index) {
        const std::uint32_t next_token = sampling::greedy_sample(logits);
        if (eos_token_id.has_value() && next_token == *eos_token_id) break;
        generated.push_back(next_token);
        logits = forward_token_logits(next_token, config, weights, cache);
    }
    return generated;
}

}  // namespace ember::architectures::qwen2
