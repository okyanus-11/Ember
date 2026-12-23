#pragma once

#include "ember/tensor/tensor.hpp"

namespace ember::ops {

/// Normalize a rank-1 vector by its root-mean-square, without affine weights.
/// Epsilon must be finite and strictly positive; empty input returns empty output.
[[nodiscard]] Tensor rms_norm(const Tensor& input, float epsilon);

/// RMSNorm with an elementwise learned scale vector matching the input shape.
[[nodiscard]] Tensor rms_norm(const Tensor& input, const Tensor& weight, float epsilon);

}  // namespace ember::ops
