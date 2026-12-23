#include "ember/ops/softmax.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace ember::ops {

Tensor softmax(const Tensor& input) {
    if (input.rank() != 1) {
        throw std::invalid_argument("softmax requires a rank-1 tensor");
    }
    if (input.empty()) {
        return Tensor(input.shape());
    }

    const auto input_values = input.values();
    std::size_t positive_infinity_count = 0;
    float maximum = -std::numeric_limits<float>::infinity();

    for (const float value : input_values) {
        if (std::isnan(value)) {
            throw std::domain_error("softmax input must not contain NaN");
        }
        if (value == std::numeric_limits<float>::infinity()) {
            ++positive_infinity_count;
        }
        if (value > maximum) {
            maximum = value;
        }
    }

    Tensor result(input.shape());
    auto output_values = result.values();

    if (positive_infinity_count > 0) {
        const float probability = 1.0F / static_cast<float>(positive_infinity_count);
        for (std::size_t index = 0; index < input_values.size(); ++index) {
            output_values[index] = input_values[index] == std::numeric_limits<float>::infinity()
                ? probability
                : 0.0F;
        }
        return result;
    }

    if (maximum == -std::numeric_limits<float>::infinity()) {
        throw std::domain_error("softmax is undefined when every logit is negative infinity");
    }

    double denominator = 0.0;
    for (std::size_t index = 0; index < input_values.size(); ++index) {
        const double shifted = static_cast<double>(input_values[index]) - static_cast<double>(maximum);
        const double exponential = std::exp(shifted);
        output_values[index] = static_cast<float>(exponential);
        denominator += exponential;
    }

    for (float& value : output_values) {
        value = static_cast<float>(static_cast<double>(value) / denominator);
    }
    return result;
}

}  // namespace ember::ops
