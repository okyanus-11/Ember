#pragma once

#include "ember/tensor/tensor.hpp"

#include <cstddef>

namespace ember::ops {

/// Apply Qwen2-compatible split-half rotary position embeddings to a tensor
/// shaped [sequence, heads, head_dimension]. The position offset is the
/// absolute position of the first sequence element; theta must be finite
/// and positive. The input is not modified.
[[nodiscard]] Tensor apply_rope(
    const Tensor& input,
    double theta,
    std::size_t position_offset = 0);

}  // namespace ember::ops
