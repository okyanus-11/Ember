#pragma once

#include "ember/architectures/qwen2/mlp.hpp"
#include "ember/tensor/tensor.hpp"

#include <cstddef>
#include <optional>

namespace ember::architectures::qwen2 {

struct DecoderLayerConfig final {
    std::size_t hidden_size{};
    std::size_t attention_heads{};
    std::size_t key_value_heads{};
    double rope_theta{1000000.0};
    float rms_norm_epsilon{1.0e-6F};
};

/// A linear projection using [output_features, input_features] weights.
struct ProjectionWeights final {
    Tensor weight;
    std::optional<Tensor> bias;
};

struct DecoderLayerWeights final {
    Tensor input_layer_norm_weight;
    ProjectionWeights query_projection;
    ProjectionWeights key_projection;
    ProjectionWeights value_projection;
    ProjectionWeights output_projection;
    Tensor post_attention_layer_norm_weight;
    MlpWeights mlp;
};

/// Run one Qwen2 decoder block over a complete prefill sequence.
/// Input/output layout is [sequence, hidden_size]. The function applies
/// pre-attention RMSNorm, Q/K/V projections, RoPE, causal GQA, attention
/// output projection and residual, post-attention RMSNorm, gated MLP and
/// residual. It does not implement a persistent KV cache or decode sessions.
/// Validate the configuration and all projection, normalization, and MLP weights
/// without running a forward pass. Used by the model wrapper for preflight checks.
void validate_decoder_layer(
    const DecoderLayerConfig& config,
    const DecoderLayerWeights& weights);

[[nodiscard]] Tensor decoder_layer(
    const Tensor& hidden_states,
    const DecoderLayerConfig& config,
    const DecoderLayerWeights& weights);

}  // namespace ember::architectures::qwen2
