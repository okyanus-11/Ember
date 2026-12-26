#include "ember/architectures/qwen2/mlp.hpp"

#include "ember/ops/activation.hpp"
#include "ember/ops/linear.hpp"

#include <stdexcept>
#include <string>

namespace ember::architectures::qwen2 {
namespace {

void validate_projection_bias(
    const std::optional<Tensor>& bias,
    const std::size_t output_features,
    const char* projection_name) {
    if (bias.has_value() && (bias->rank() != 1 || bias->size() != output_features)) {
        throw std::invalid_argument(
            std::string("Qwen2 MLP ") + projection_name + " bias shape is invalid");
    }
}

[[nodiscard]] Tensor project(
    const Tensor& input,
    const Tensor& weight,
    const std::optional<Tensor>& bias) {
    return bias.has_value() ? ops::linear(input, weight, *bias) : ops::linear(input, weight);
}

}  // namespace

Tensor mlp(const Tensor& hidden_states, const MlpWeights& weights) {
    if (hidden_states.rank() != 2 || hidden_states.shape()[1] == 0) {
        throw std::invalid_argument("Qwen2 MLP input must be a rank-2 tensor with nonzero hidden size");
    }
    if (weights.gate_projection.rank() != 2 || weights.up_projection.rank() != 2
        || weights.down_projection.rank() != 2) {
        throw std::invalid_argument("Qwen2 MLP projection weights must be rank-2 matrices");
    }
    if (weights.gate_projection.shape() != weights.up_projection.shape()) {
        throw std::invalid_argument("Qwen2 MLP gate and up projection shapes must match");
    }

    const std::size_t hidden_size = hidden_states.shape()[1];
    const std::size_t intermediate_size = weights.gate_projection.shape()[0];
    if (intermediate_size == 0 || weights.gate_projection.shape()[1] != hidden_size) {
        throw std::invalid_argument("Qwen2 MLP gate/up weights have incompatible dimensions");
    }
    if (weights.down_projection.shape()[0] != hidden_size
        || weights.down_projection.shape()[1] != intermediate_size) {
        throw std::invalid_argument("Qwen2 MLP down projection has incompatible dimensions");
    }
    validate_projection_bias(weights.gate_bias, intermediate_size, "gate");
    validate_projection_bias(weights.up_bias, intermediate_size, "up");
    validate_projection_bias(weights.down_bias, hidden_size, "down");

    const Tensor gate = project(hidden_states, weights.gate_projection, weights.gate_bias);
    const Tensor up = project(hidden_states, weights.up_projection, weights.up_bias);
    const Tensor gated = ops::swiglu(gate, up);
    return project(gated, weights.down_projection, weights.down_bias);
}

}  // namespace ember::architectures::qwen2
