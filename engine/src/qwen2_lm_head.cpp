#include "ember/architectures/qwen2/lm_head.hpp"

#include "ember/ops/linear.hpp"
#include "ember/ops/normalization.hpp"

#include <cmath>
#include <stdexcept>

namespace ember::architectures::qwen2 {

Tensor project_logits(
    const Tensor& hidden_states,
    const Tensor& norm_weight,
    const Tensor& lm_head_weight,
    const float rms_norm_epsilon) {
    if (hidden_states.rank() != 2 || hidden_states.shape()[1] == 0) {
        throw std::invalid_argument("Qwen2 LM head input must be [sequence, nonzero hidden_size]");
    }
    const std::size_t hidden_size = hidden_states.shape()[1];
    if (norm_weight.rank() != 1 || norm_weight.size() != hidden_size) {
        throw std::invalid_argument("Qwen2 final RMSNorm weight shape is invalid");
    }
    if (lm_head_weight.rank() != 2 || lm_head_weight.shape()[0] == 0
        || lm_head_weight.shape()[1] != hidden_size) {
        throw std::invalid_argument("Qwen2 LM head weight must be [vocabulary_size, hidden_size]");
    }
    if (!std::isfinite(rms_norm_epsilon) || rms_norm_epsilon <= 0.0F) {
        throw std::invalid_argument("Qwen2 final RMSNorm epsilon must be finite and positive");
    }

    const Tensor normalized = ops::rms_norm_last_dim(
        hidden_states, norm_weight, rms_norm_epsilon);
    return ops::linear(normalized, lm_head_weight);
}

}  // namespace ember::architectures::qwen2
