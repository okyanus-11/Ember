#pragma once

#include "ember/tensor/tensor.hpp"

namespace ember::ops {

/// Apply ReLU elementwise while preserving the input shape.
[[nodiscard]] Tensor relu(const Tensor& input);

/// Apply SiLU(x) = x / (1 + exp(-x)) elementwise using overflow-safe branches.
[[nodiscard]] Tensor silu(const Tensor& input);

/// Apply exact GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2))) elementwise.
[[nodiscard]] Tensor gelu(const Tensor& input);

/// Apply the Qwen-style SwiGLU gate: SiLU(gate) multiplied elementwise by up.
/// Both inputs must have identical shapes.
[[nodiscard]] Tensor swiglu(const Tensor& gate, const Tensor& up);

}  // namespace ember::ops
