#pragma once

#include "ember/architectures/qwen2/decoder_layer.hpp"
#include "ember/tensor/tensor.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ember::architectures::qwen2 {

struct ModelConfig final {
    DecoderLayerConfig decoder_layer;
    std::size_t layer_count{};
};

struct ModelWeights final {
    Tensor token_embeddings;
    std::vector<DecoderLayerWeights> decoder_layers;
    Tensor final_norm_weight;
    /// When absent, token_embeddings are reused as the tied output matrix.
    std::optional<Tensor> lm_head_weight;
};

/// Run a complete prefill-only Qwen2 stack and return raw F32 vocabulary logits.
/// Token IDs are mapped through token_embeddings, each decoder layer is run in
/// order, then final RMSNorm and the LM head are applied. This is not a
/// persistent model session: all prompt tokens are processed together and no
/// KV cache, sampler, or generation loop is maintained.
[[nodiscard]] Tensor forward_logits(
    std::span<const std::uint32_t> token_ids,
    const ModelConfig& config,
    const ModelWeights& weights);

/// Persistent per-layer key/value state for one autoregressive sequence.
/// A cache is tied to the model configuration/weights that created it.
struct KvCache final {
    std::vector<LayerKvCache> layers;
    std::size_t next_position{0};

    void clear() noexcept {
        layers.clear();
        next_position = 0;
    }
};

/// Consume one token and return [1, vocabulary_size] logits for the next token.
/// Cache updates are committed only after every decoder layer and the logits
/// projection complete successfully.
[[nodiscard]] Tensor forward_token_logits(
    std::uint32_t token_id,
    const ModelConfig& config,
    const ModelWeights& weights,
    KvCache& cache,
    bool compute_logits = true);

}  // namespace ember::architectures::qwen2
