#include "ember/ops/linear.hpp"

#include "dot.hpp"

#include <stdexcept>

namespace ember::ops {
namespace {

Tensor linear_impl(const Tensor& input, const Tensor& weight, const Tensor* bias) {
    if (input.rank() != 2 || weight.rank() != 2) {
        throw std::invalid_argument("linear requires rank-2 input and weight tensors");
    }
    const std::size_t rows = input.shape()[0];
    const std::size_t input_features = input.shape()[1];
    const std::size_t output_features = weight.shape()[0];
    if (weight.shape()[1] != input_features) {
        throw std::invalid_argument("linear input and weight feature dimensions do not match");
    }
    if (bias != nullptr && (bias->rank() != 1 || bias->size() != output_features)) {
        throw std::invalid_argument("linear bias must be a vector matching the output feature count");
    }

    Tensor output(Shape{rows, output_features});
    const auto input_values = input.values();
    const auto weight_values = weight.values();
    const auto bias_values = bias == nullptr ? std::span<const float>{} : bias->values();
    auto output_values = output.values();

    const bool parallel = rows * output_features * input_features > 100'000;
    for (std::size_t row = 0; row < rows; ++row) {
        const float* source = input_values.data() + row * input_features;
#pragma omp parallel for schedule(dynamic, 32) if (parallel)
        for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(output_features); ++index) {
            const auto feature = static_cast<std::size_t>(index);
            const float offset = bias == nullptr ? 0.0F : bias_values[feature];
            output_values[row * output_features + feature] = offset
                + dot(source, weight_values.data() + feature * input_features, input_features);
        }
        (void)parallel;
    }
    return output;
}

}  // namespace

Tensor linear(const Tensor& input, const Tensor& weight) {
    return linear_impl(input, weight, nullptr);
}

Tensor linear(const Tensor& input, const Tensor& weight, const Tensor& bias) {
    return linear_impl(input, weight, &bias);
}

}  // namespace ember::ops
