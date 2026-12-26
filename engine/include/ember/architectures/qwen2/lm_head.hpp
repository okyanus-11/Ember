#pragma once

#include "ember/tensor/tensor.hpp"

namespace ember::architectures::qwen2 {

/// Apply the final learned RMSNorm and vocabulary projection.
/// Hidden states are [sequence, hidden_size], norm_weight is [hidden_size],
/// and the output-by-input LM head matrix is [vocabulary_size, hidden_size].
/// Pass the token embedding matrix as lm_head_weight to use tied embeddings.
[[nodiscard]] Tensor project_logits(
    const Tensor& hidden_states,
    const Tensor& norm_weight,
    const Tensor& lm_head_weight,
    float rms_norm_epsilon);

}  // namespace ember::architectures::qwen2
