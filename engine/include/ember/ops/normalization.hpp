#pragma once

#include "ember/tensor/tensor.hpp"

namespace ember::ops {

/// Normalize a rank-1 vector by its root-mean-square, without affine weights.
/// Epsilon must be finite and strictly positive; empty input returns empty output.
[[nodiscard]] Tensor rms_norm(const Tensor& input, float epsilon);

/// RMSNorm with an elementwise learned scale vector matching the input shape.
[[nodiscard]] Tensor rms_norm(const Tensor& input, const Tensor& weight, float epsilon);

/// Normalize each contiguous innermost row of a rank-1-or-higher tensor.
/// A rank-1 learned weight vector, when supplied, is shared across all rows.
[[nodiscard]] Tensor rms_norm_last_dim(const Tensor& input, float epsilon);
[[nodiscard]] Tensor rms_norm_last_dim(const Tensor& input, const Tensor& weight, float epsilon);

}  // namespace ember::ops
