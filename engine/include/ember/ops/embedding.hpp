#pragma once

#include "ember/tensor/tensor.hpp"

#include <cstdint>
#include <span>

namespace ember::ops {

/// Gather token embeddings from a [vocabulary_size, hidden_size] matrix.
/// IDs are checked before result allocation; empty token sequences are valid.
[[nodiscard]] Tensor embedding_lookup(
    const Tensor& embeddings,
    std::span<const std::uint32_t> token_ids);

}  // namespace ember::ops
