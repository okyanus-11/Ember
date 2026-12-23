# ADR 0002: Initial F32 tensor storage and shape semantics

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

The first tensor implementation must be small, deterministic, portable, and
suitable as a correctness reference for later optimized CPU and GPU kernels.

## Decision

The initial ember::Tensor owns a contiguous row-major std::vector<float>.
Its shape is a vector of non-negative extents represented by std::size_t.
The element count is checked for std::size_t overflow before allocating.

- A rank-zero shape ({}) is a scalar containing one element.
- Any shape containing a zero extent is empty.
- Construction with explicit values requires an exact element-count match.
- Indexed access through at() is bounds checked.
- Mutable and const std::span views expose the contiguous values without
  transferring ownership.
- The initial elementwise addition operation requires identical shapes;
  broadcasting is intentionally unsupported.

## Consequences

This defines a straightforward F32 CPU reference representation. Strides,
views, additional data types, broadcasting, device storage, and allocator
abstractions can be introduced in later, separately tested increments without
pretending they are already supported.
