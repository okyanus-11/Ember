#include "ember/ops/reduction.hpp"

namespace ember::ops {

float reduce_sum(const Tensor& input) noexcept {
    // Accumulate in double to reduce avoidable rounding error in the F32 reference path.
    double total = 0.0;
    for (const float value : input.values()) {
        total += static_cast<double>(value);
    }
    return static_cast<float>(total);
}

}  // namespace ember::ops
