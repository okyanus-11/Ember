#pragma once

#include "ember/tensor/tensor.hpp"

#include <cstddef>

namespace ember::ops {

/// Compute scaled causal grouped-query attention over sequence-first tensors:
/// queries [query_sequence, query_heads, head_dimension],
/// keys/values [key_sequence, key_value_heads, head_dimension].
///
/// Query heads are assigned to contiguous groups sharing one key/value head.
/// query_position_offset is the absolute position of the first query token;
/// keys and values are assumed to begin at absolute position zero and must
/// include every query position. Future keys are masked. No K/V copies are made.
[[nodiscard]] Tensor causal_attention(
    const Tensor& queries,
    const Tensor& keys,
    const Tensor& values,
    std::size_t query_position_offset = 0);

}  // namespace ember::ops
