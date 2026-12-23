#include "ember/ops/elementwise.hpp"

#include <stdexcept>

namespace ember::ops {

Tensor add(const Tensor& left, const Tensor& right) {
    if (left.shape() != right.shape()) {
        throw std::invalid_argument("tensor addition requires identical shapes");
    }

    Tensor result(left.shape());
    const auto left_values = left.values();
    const auto right_values = right.values();
    auto result_values = result.values();

    for (std::size_t index = 0; index < left_values.size(); ++index) {
        result_values[index] = left_values[index] + right_values[index];
    }

    return result;
}

}  // namespace ember::ops
