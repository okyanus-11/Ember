#include "ember/ops/normalization.hpp"

#include <cmath>
#include <stdexcept>

namespace ember::ops {
namespace {

void validate_epsilon(const float epsilon) {
    if (!std::isfinite(epsilon) || epsilon <= 0.0F) {
        throw std::invalid_argument("RMSNorm epsilon must be finite and greater than zero");
    }
}

void validate_vector(const Tensor& input) {
    if (input.rank() != 1) {
        throw std::invalid_argument("RMSNorm requires a rank-1 tensor");
    }
}

[[nodiscard]] Tensor rms_norm_impl(
    const Tensor& input,
    const std::span<const float> weights,
    const bool use_weights,
    const float epsilon) {
    validate_vector(input);
    validate_epsilon(epsilon);

    if (use_weights && weights.size() != input.size()) {
        throw std::invalid_argument("RMSNorm weight shape must match the input shape");
    }
    if (input.empty()) {
        return Tensor(input.shape());
    }

    double square_sum = 0.0;
    const auto input_values = input.values();
    for (const float value : input_values) {
        if (!std::isfinite(value)) {
            throw std::domain_error("RMSNorm input values must be finite");
        }
        const double wide_value = static_cast<double>(value);
        square_sum += wide_value * wide_value;
    }
    if (use_weights) {
        for (const float weight : weights) {
            if (!std::isfinite(weight)) {
                throw std::domain_error("RMSNorm weight values must be finite");
            }
        }
    }

    const double mean_square = square_sum / static_cast<double>(input_values.size());
    const double inverse_rms = 1.0 / std::sqrt(mean_square + static_cast<double>(epsilon));

    Tensor result(input.shape());
    auto output_values = result.values();
    for (std::size_t index = 0; index < input_values.size(); ++index) {
        double normalized = static_cast<double>(input_values[index]) * inverse_rms;
        if (use_weights) {
            normalized *= static_cast<double>(weights[index]);
        }
        output_values[index] = static_cast<float>(normalized);
    }
    return result;
}


Tensor rms_norm_last_dim_impl(
    const Tensor& input,
    const std::span<const float> weights,
    const bool use_weights,
    const float epsilon) {
    if (input.rank() == 0) {
        throw std::invalid_argument("last-dimension RMSNorm requires rank-1-or-higher input");
    }
    validate_epsilon(epsilon);

    const std::size_t feature_count = input.shape().back();
    if (use_weights && weights.size() != feature_count) {
        throw std::invalid_argument("last-dimension RMSNorm weight must match the final input dimension");
    }
    if (input.empty()) {
        return Tensor(input.shape());
    }

    if (use_weights) {
        for (const float weight : weights) {
            if (!std::isfinite(weight)) {
                throw std::domain_error("RMSNorm weight values must be finite");
            }
        }
    }

    const auto input_values = input.values();
    for (const float value : input_values) {
        if (!std::isfinite(value)) {
            throw std::domain_error("RMSNorm input values must be finite");
        }
    }

    const std::size_t row_count = input.size() / feature_count;
    Tensor result(input.shape());
    auto output_values = result.values();

    for (std::size_t row = 0; row < row_count; ++row) {
        const std::size_t offset = row * feature_count;
        double square_sum = 0.0;
        for (std::size_t column = 0; column < feature_count; ++column) {
            const double value = static_cast<double>(input_values[offset + column]);
            square_sum += value * value;
        }
        const double mean_square = square_sum / static_cast<double>(feature_count);
        const double inverse_rms = 1.0 / std::sqrt(mean_square + static_cast<double>(epsilon));

        for (std::size_t column = 0; column < feature_count; ++column) {
            double normalized = static_cast<double>(input_values[offset + column]) * inverse_rms;
            if (use_weights) {
                normalized *= static_cast<double>(weights[column]);
            }
            output_values[offset + column] = static_cast<float>(normalized);
        }
    }
    return result;
}

}  // namespace

Tensor rms_norm(const Tensor& input, const float epsilon) {
    return rms_norm_impl(input, {}, false, epsilon);
}

Tensor rms_norm(const Tensor& input, const Tensor& weight, const float epsilon) {
    validate_vector(weight);
    if (weight.shape() != input.shape()) {
        throw std::invalid_argument("RMSNorm weight shape must match the input shape");
    }
    return rms_norm_impl(input, weight.values(), true, epsilon);
}


Tensor rms_norm_last_dim(const Tensor& input, const float epsilon) {
    return rms_norm_last_dim_impl(input, {}, false, epsilon);
}

Tensor rms_norm_last_dim(const Tensor& input, const Tensor& weight, const float epsilon) {
    if (input.rank() == 0) {
        throw std::invalid_argument("last-dimension RMSNorm requires rank-1-or-higher input");
    }
    if (weight.rank() != 1 || weight.size() != input.shape().back()) {
        throw std::invalid_argument("last-dimension RMSNorm weight must be a vector matching the final input dimension");
    }
    return rms_norm_last_dim_impl(input, weight.values(), true, epsilon);
}

}  // namespace ember::ops
