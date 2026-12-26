#include "ember/sampling/greedy.hpp"

#include <cmath>
#include <stdexcept>

namespace ember::sampling {

std::uint32_t greedy_sample(const Tensor& logits) {
    if (logits.empty()) throw std::invalid_argument("greedy sampling requires nonempty logits");
    if (logits.rank() == 2) {
        if (logits.shape()[0] != 1) {
            throw std::invalid_argument("greedy sampling rank-2 logits must have batch size one");
        }
    } else if (logits.rank() != 1) {
        throw std::invalid_argument("greedy sampling expects [vocabulary] or [1, vocabulary] logits");
    }
    if (logits.size() > static_cast<std::size_t>(UINT32_MAX) + 1ULL) {
        throw std::length_error("greedy sampling vocabulary exceeds uint32 token IDs");
    }

    std::uint32_t best_id = 0;
    float best_value = logits.at(0);
    if (!std::isfinite(best_value)) {
        throw std::domain_error("greedy sampling logits must all be finite");
    }
    for (std::size_t index = 1; index < logits.size(); ++index) {
        const float value = logits.at(index);
        if (!std::isfinite(value)) {
            throw std::domain_error("greedy sampling logits must all be finite");
        }
        if (value > best_value) {
            best_value = value;
            best_id = static_cast<std::uint32_t>(index);
        }
    }
    return best_id;
}

}  // namespace ember::sampling
