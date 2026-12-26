#pragma once

#include "ember/tensor/tensor.hpp"

#include <optional>

namespace ember::architectures::qwen2 {

/// Weights for a Qwen2-style gated MLP. Projection matrices use
/// [output_features, input_features] layout. Biases are optional.
struct MlpWeights final {
    Tensor gate_projection;
    Tensor up_projection;
    Tensor down_projection;
    std::optional<Tensor> gate_bias;
    std::optional<Tensor> up_bias;
    std::optional<Tensor> down_bias;
};

/// Apply the Qwen2 feed-forward mapping to rank-2 hidden states:
/// down_proj(SiLU(gate_proj(x)) * up_proj(x)).
/// Normalization and the residual connection are owned by the surrounding
/// decoder block and are intentionally not applied here.
[[nodiscard]] Tensor mlp(const Tensor& hidden_states, const MlpWeights& weights);

}  // namespace ember::architectures::qwen2
