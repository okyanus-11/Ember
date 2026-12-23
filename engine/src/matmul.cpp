#include "ember/ops/matmul.hpp"

#include <stdexcept>

namespace ember::ops {

Tensor matmul(const Tensor& left, const Tensor& right) {
    if (left.rank() != 2 || right.rank() != 2) {
        throw std::invalid_argument("matrix multiplication requires rank-2 tensors");
    }

    const std::size_t rows = left.shape()[0];
    const std::size_t inner = left.shape()[1];
    const std::size_t right_inner = right.shape()[0];
    const std::size_t columns = right.shape()[1];
    if (inner != right_inner) {
        throw std::invalid_argument("matrix multiplication inner dimensions do not match");
    }

    Tensor result(Shape{rows, columns});
    const auto lhs = left.values();
    const auto rhs = right.values();
    auto output = result.values();

    // i-k-j ordering reuses each left-hand value while traversing contiguous rows of rhs/output.
    for (std::size_t i = 0; i < rows; ++i) {
        const std::size_t lhs_row = i * inner;
        const std::size_t output_row = i * columns;
        for (std::size_t k = 0; k < inner; ++k) {
            const float lhs_value = lhs[lhs_row + k];
            const std::size_t rhs_row = k * columns;
            for (std::size_t j = 0; j < columns; ++j) {
                output[output_row + j] += lhs_value * rhs[rhs_row + j];
            }
        }
    }
    return result;
}

}  // namespace ember::ops
