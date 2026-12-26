#pragma once

#include "ember/tensor/tensor.hpp"

namespace ember::ops {

/// Apply a dense projection to rank-2 sequence activations.
/// Input is [rows, input_features], weight is [output_features, input_features],
/// and the result is [rows, output_features]. The optional bias is a vector
/// with one value per output feature. Accumulation uses double precision.
[[nodiscard]] Tensor linear(const Tensor& input, const Tensor& weight);
[[nodiscard]] Tensor linear(const Tensor& input, const Tensor& weight, const Tensor& bias);

}  // namespace ember::ops
