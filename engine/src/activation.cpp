#include "ember/ops/activation.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace ember::ops {
namespace {

[[nodiscard]] float relu_value(const float value) noexcept {
    if (std::isnan(value)) {
        return value;
    }
    return value > 0.0F ? value : 0.0F;
}

[[nodiscard]] float silu_value(const float value) noexcept {
    if (std::isnan(value)) {
        return value;
    }
    if (value == -std::numeric_limits<float>::infinity()) {
        return 0.0F;
    }
    if (value >= 0.0F) {
        const double x = static_cast<double>(value);
        return static_cast<float>(x / (1.0 + std::exp(-x)));
    }
    const double x = static_cast<double>(value);
    const double exponential = std::exp(x);
    return static_cast<float>(x * exponential / (1.0 + exponential));
}

[[nodiscard]] float gelu_value(const float value) noexcept {
    if (std::isnan(value)) {
        return value;
    }
    if (value == -std::numeric_limits<float>::infinity()) {
        return 0.0F;
    }
    constexpr double inverse_sqrt_two = 0.70710678118654752440;
    const double x = static_cast<double>(value);
    return static_cast<float>(0.5 * x * (1.0 + std::erf(x * inverse_sqrt_two)));
}

template <typename Function>
[[nodiscard]] Tensor apply_elementwise(const Tensor& input, Function&& function) {
    Tensor result(input.shape());
    const auto input_values = input.values();
    auto output_values = result.values();
    for (std::size_t index = 0; index < input_values.size(); ++index) {
        output_values[index] = function(input_values[index]);
    }
    return result;
}

}  // namespace

Tensor relu(const Tensor& input) {
    return apply_elementwise(input, relu_value);
}

Tensor silu(const Tensor& input) {
    return apply_elementwise(input, silu_value);
}

Tensor gelu(const Tensor& input) {
    return apply_elementwise(input, gelu_value);
}

Tensor swiglu(const Tensor& gate, const Tensor& up) {
    if (gate.shape() != up.shape()) {
        throw std::invalid_argument("SwiGLU gate and up tensors must have identical shapes");
    }
    Tensor result(gate.shape());
    const auto gate_values = gate.values();
    const auto up_values = up.values();
    auto output_values = result.values();
    for (std::size_t index = 0; index < gate_values.size(); ++index) {
        output_values[index] = silu_value(gate_values[index]) * up_values[index];
    }
    return result;
}

}  // namespace ember::ops
