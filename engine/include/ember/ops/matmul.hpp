#pragma once

#include "ember/tensor/tensor.hpp"

namespace ember::ops {

/// Multiply two rank-2 row-major F32 tensors: [M,K] x [K,N] -> [M,N].
/// Throws std::invalid_argument unless both inputs are matrices with matching inner dimensions.
/// A zero-sized inner dimension produces a zero-filled output.
[[nodiscard]] Tensor matmul(const Tensor& left, const Tensor& right);

}  // namespace ember::ops
