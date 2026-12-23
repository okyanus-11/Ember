#pragma once

#include "ember/tensor/tensor.hpp"

namespace ember::ops {

/// Sum every element in a tensor. The empty tensor reduces to the additive identity, 0.
[[nodiscard]] float reduce_sum(const Tensor& input) noexcept;

}  // namespace ember::ops
