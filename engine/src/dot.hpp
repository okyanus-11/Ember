#pragma once

#include <cstddef>

namespace ember::ops {

// Eight independent lanes let the compiler vectorize without -ffast-math.
[[nodiscard]] inline float dot(const float* a, const float* b, const std::size_t count) noexcept {
    float lanes[8] = {};
    std::size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        for (std::size_t lane = 0; lane < 8; ++lane) lanes[lane] += a[index + lane] * b[index + lane];
    }
    float sum = 0.0F;
    for (const float lane : lanes) sum += lane;
    for (; index < count; ++index) sum += a[index] * b[index];
    return sum;
}

}  // namespace ember::ops
