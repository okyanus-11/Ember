#include "ember/ops/linear.hpp"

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

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t output_feature = 0; output_feature < output_features; ++output_feature) {
            double accumulated = bias == nullptr ? 0.0 : static_cast<double>(bias_values[output_feature]);
            const std::size_t input_offset = row * input_features;
            const std::size_t weight_offset = output_feature * input_features;
            for (std::size_t input_feature = 0; input_feature < input_features; ++input_feature) {
                accumulated += static_cast<double>(input_values[input_offset + input_feature])
                    * static_cast<double>(weight_values[weight_offset + input_feature]);
            }
            output_values[row * output_features + output_feature] = static_cast<float>(accumulated);
        }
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
