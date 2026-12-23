#pragma once

#include "ember/tensor/tensor.hpp"

namespace ember::ops {

/// Add two tensors element by element. Broadcasting is not supported.
/// Throws std::invalid_argument when the input shapes differ.
[[nodiscard]] Tensor add(const Tensor& left, const Tensor& right);

}  // namespace ember::ops
