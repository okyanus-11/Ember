#pragma once

#include "ember/tensor/tensor.hpp"

namespace ember::ops {

/// Compute numerically stable softmax for a rank-1 F32 tensor.
/// Empty input returns an empty tensor. NaN and all-negative-infinity inputs throw
/// std::domain_error. Positive infinities share probability uniformly; negative
/// infinities receive zero probability when at least one finite or positive-infinite
/// logit is present. Non-vector inputs throw std::invalid_argument.
[[nodiscard]] Tensor softmax(const Tensor& input);

}  // namespace ember::ops
