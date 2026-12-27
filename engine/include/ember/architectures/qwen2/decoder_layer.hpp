#pragma once

#include "ember/architectures/qwen2/mlp.hpp"
#include "ember/tensor/tensor.hpp"

#include <cstddef>
#include <optional>
#include <utility>

namespace ember::architectures::qwen2 {

struct DecoderLayerConfig final {
    std::size_t hidden_size{};
    std::size_t attention_heads{};
    std::size_t key_value_heads{};
    double rope_theta{1000000.0};
    float rms_norm_epsilon{1.0e-6F};
    /// Per-head dimension. Zero derives hidden_size / attention_heads, which
    /// is what GGUF files without qwen2.attention.head_dim metadata use.
    /// Checkpoints may carry an explicit head dimension that differs from
    /// that quotient; the Q/K/V and output projections then have feature
    /// sizes based on attention_heads * head_dimension, not hidden_size.
    std::size_t head_dimension{};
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

/// Per-layer cache for autoregressive decoding. Keys and values are stored
/// as [cached_sequence, key_value_heads, head_dimension] tensors.
struct LayerKvCache final {
    std::optional<Tensor> keys;
    std::optional<Tensor> values;
};

/// Process exactly one token at absolute position `position`, attending over
/// the existing prefix plus the new token. Returns the new hidden state and a
/// new cache; the input cache is never mutated on failure.
[[nodiscard]] std::pair<Tensor, LayerKvCache> decoder_layer_step(
    const Tensor& hidden_state,
    const DecoderLayerConfig& config,
    const DecoderLayerWeights& weights,
    const LayerKvCache& cache,
    std::size_t position);

}  // namespace ember::architectures::qwen2
