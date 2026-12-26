#include "ember/architectures/qwen2/generation.hpp"

#include "ember/architectures/qwen2/checkpoint.hpp"

#include "ember/sampling/greedy.hpp"

#include <stdexcept>

namespace ember::architectures::qwen2 {

std::vector<std::uint32_t> generate(
    const std::span<const std::uint32_t> prompt,
    const ModelConfig& config,
    const ModelWeights& weights,
    const std::size_t max_new_tokens,
    const std::optional<std::uint32_t> eos_token_id,
    const sampling::SamplingOptions& options,
    const TokenCallback& on_token) {
    if (prompt.empty()) {
        throw std::invalid_argument("Qwen2 generation requires a nonempty prompt");
    }
    sampling::Sampler sampler(options);

    KvCache cache;
    Tensor logits = forward_token_logits(prompt.front(), config, weights, cache);
    for (std::size_t index = 1; index < prompt.size(); ++index) {
        logits = forward_token_logits(prompt[index], config, weights, cache);
    }

    std::vector<std::uint32_t> generated;
    generated.reserve(max_new_tokens);
    for (std::size_t index = 0; index < max_new_tokens; ++index) {
        const std::uint32_t next_token = sampler.sample(logits);
        if (eos_token_id.has_value() && next_token == *eos_token_id) break;
        generated.push_back(next_token);
        if (on_token && !on_token(next_token)) break;
        if (index + 1 < max_new_tokens) {
            logits = forward_token_logits(next_token, config, weights, cache);
        }
    }
    return generated;
}

std::vector<std::uint32_t> generate_greedy(
    const std::span<const std::uint32_t> prompt,
    const ModelConfig& config,
    const ModelWeights& weights,
    const std::size_t max_new_tokens,
    const std::optional<std::uint32_t> eos_token_id) {
    return generate(prompt, config, weights, max_new_tokens, eos_token_id, {});
}

std::string generate_greedy_text(
    const std::string_view prompt,
    const LoadedCheckpoint& checkpoint,
    const std::size_t max_new_tokens,
    const std::optional<std::uint32_t> eos_token_id) {
    const std::vector<std::uint32_t> prompt_ids = checkpoint.tokenizer.encode(
        prompt, tokenizer::EncodeOptions{checkpoint.tokenizer.adds_bos(), false});
    if (prompt_ids.empty()) {
        throw std::invalid_argument("Qwen2 text generation prompt produced no tokens");
    }
    const std::vector<std::uint32_t> generated = generate_greedy(
        prompt_ids, checkpoint.model.config, checkpoint.model.weights,
        max_new_tokens, eos_token_id);
    return checkpoint.tokenizer.decode(generated, true);
}
}  // namespace ember::architectures::qwen2
