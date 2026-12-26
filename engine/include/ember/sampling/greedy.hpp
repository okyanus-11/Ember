#pragma once

#include "ember/tensor/tensor.hpp"

#include <cstdint>

namespace ember::sampling {

/// Select the largest logit from a nonempty [vocabulary] or [1, vocabulary]
/// tensor. Ties resolve to the lowest token ID; non-finite logits are rejected.
[[nodiscard]] std::uint32_t greedy_sample(const Tensor& logits);

}  // namespace ember::sampling
