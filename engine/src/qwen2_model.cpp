#include "ember/architectures/qwen2/model.hpp"

#include "ember/architectures/qwen2/lm_head.hpp"
#include "ember/ops/embedding.hpp"

#include <stdexcept>

namespace ember::architectures::qwen2 {

Tensor forward_logits(
    const std::span<const std::uint32_t> token_ids,
    const ModelConfig& config,
    const ModelWeights& weights) {
    if (config.layer_count == 0 || weights.decoder_layers.size() != config.layer_count) {
        throw std::invalid_argument("Qwen2 model layer count does not match its weights");
    }
    if (weights.token_embeddings.rank() != 2
        || weights.token_embeddings.shape()[0] == 0
        || weights.token_embeddings.shape()[1] == 0) {
        throw std::invalid_argument("Qwen2 token embeddings must be a nonempty rank-2 matrix");
    }

    const std::size_t vocabulary_size = weights.token_embeddings.shape()[0];
    const std::size_t hidden_size = weights.token_embeddings.shape()[1];
    if (config.decoder_layer.hidden_size != hidden_size) {
        throw std::invalid_argument("Qwen2 model hidden size does not match token embeddings");
    }
    if (weights.final_norm_weight.rank() != 1 || weights.final_norm_weight.size() != hidden_size) {
        throw std::invalid_argument("Qwen2 final RMSNorm weight shape is invalid");
    }

    const Tensor& output_head = weights.lm_head_weight.has_value()
        ? *weights.lm_head_weight
        : weights.token_embeddings;
    if (output_head.rank() != 2 || output_head.shape()[0] != vocabulary_size
        || output_head.shape()[1] != hidden_size) {
        throw std::invalid_argument("Qwen2 LM head shape must match [vocabulary_size, hidden_size]");
    }

    // Validate every block before doing the embedding gather or any model math.
    for (const DecoderLayerWeights& layer_weights : weights.decoder_layers) {
        validate_decoder_layer(config.decoder_layer, layer_weights);
    }

    Tensor hidden_states = ops::embedding_lookup(weights.token_embeddings, token_ids);
    for (const DecoderLayerWeights& layer_weights : weights.decoder_layers) {
        hidden_states = decoder_layer(hidden_states, config.decoder_layer, layer_weights);
    }
    return project_logits(
        hidden_states,
        weights.final_norm_weight,
        output_head,
        config.decoder_layer.rms_norm_epsilon);
}

}  // namespace ember::architectures::qwen2
