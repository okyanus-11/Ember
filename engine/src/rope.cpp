#include "ember/ops/rope.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ember::ops {

Tensor apply_rope(const Tensor& input, const double theta, const std::size_t position_offset) {
    if (input.rank() != 3) {
        throw std::invalid_argument("RoPE expects [sequence, heads, head_dimension] input");
    }
    if (!std::isfinite(theta) || theta <= 0.0) {
        throw std::invalid_argument("RoPE theta must be finite and positive");
    }

    const std::size_t sequence_length = input.shape()[0];
    const std::size_t head_count = input.shape()[1];
    const std::size_t head_dimension = input.shape()[2];
    if (head_dimension == 0 || head_dimension % 2 != 0) {
        throw std::invalid_argument("RoPE head dimension must be nonzero and even");
    }
    if (sequence_length > 0
        && position_offset > std::numeric_limits<std::size_t>::max() - (sequence_length - 1)) {
        throw std::overflow_error("RoPE absolute position range overflows size_t");
    }

    Tensor output(input.shape());
    if (sequence_length == 0 || head_count == 0) return output;

    const std::size_t half_dimension = head_dimension / 2;
    std::vector<double> inverse_frequencies(half_dimension);
    for (std::size_t pair = 0; pair < half_dimension; ++pair) {
        const double exponent = static_cast<double>(2 * pair) / static_cast<double>(head_dimension);
        inverse_frequencies[pair] = 1.0 / std::pow(theta, exponent);
    }

    if (sequence_length > std::numeric_limits<std::size_t>::max() / half_dimension) {
        throw std::length_error("RoPE position table size overflows size_t");
    }
    const std::size_t table_size = sequence_length * half_dimension;
    std::vector<double> cosines(table_size);
    std::vector<double> sines(table_size);
    for (std::size_t position_index = 0; position_index < sequence_length; ++position_index) {
        const double position = static_cast<double>(position_offset + position_index);
        const std::size_t row_offset = position_index * half_dimension;
        for (std::size_t pair = 0; pair < half_dimension; ++pair) {
            const double angle = position * inverse_frequencies[pair];
            cosines[row_offset + pair] = std::cos(angle);
            sines[row_offset + pair] = std::sin(angle);
        }
    }

    const auto input_values = input.values();
    auto output_values = output.values();
    for (std::size_t position_index = 0; position_index < sequence_length; ++position_index) {
        const std::size_t table_offset = position_index * half_dimension;
        for (std::size_t head = 0; head < head_count; ++head) {
            const std::size_t head_offset = (position_index * head_count + head) * head_dimension;
            for (std::size_t pair = 0; pair < half_dimension; ++pair) {
                const double cosine = cosines[table_offset + pair];
                const double sine = sines[table_offset + pair];
                const double first = static_cast<double>(input_values[head_offset + pair]);
                const double second = static_cast<double>(
                    input_values[head_offset + pair + half_dimension]);
                output_values[head_offset + pair] =
                    static_cast<float>(first * cosine - second * sine);
                output_values[head_offset + pair + half_dimension] =
                    static_cast<float>(second * cosine + first * sine);
            }
        }
    }
    return output;
}

}  // namespace ember::ops
