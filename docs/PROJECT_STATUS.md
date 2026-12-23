# Ember — Project Status

**Last updated:** 2026-12-23  
**Repository:** https://github.com/okyanus-11/Ember  
**Primary branch:** **main**  
**Current state:** C++20 foundation, F32 tensor storage, elementwise addition, and scalar 2D matrix multiplication are implemented. No model inference is implemented yet.

## Current checkpoint

- [x] Repository and project identity established
- [x] Independent Ember-owned inference engine requirement documented
- [x] C++20 core language decision accepted in ADR 0001
- [x] CMake 3.20+ build foundation
- [x] CTest-based test harness with no third-party test/runtime dependency
- [x] GCC and Clang GitHub Actions CI workflow
- [x] SHA-256-aware CI checkout for this repository's Git object format
- [x] Owning contiguous row-major F32 tensor
- [x] Checked shape element-count calculation and explicit data-size validation
- [x] Rank-zero scalar and zero-extent empty tensor semantics
- [x] Bounds-checked indexed access and span-based value access
- [x] F32 same-shape elementwise addition
- [x] Scalar 2D F32 matrix multiplication with rank and dimension validation
- [x] Numerical tests for rectangular products, output shapes, zero inner dimensions, empty outputs, and invalid operands
- [ ] Reductions and stable softmax
- [ ] Normalization and activation operators
- [ ] Computation graph and executor
- [ ] GGUF parser
- [ ] Tokenizer
- [ ] First transformer architecture
- [ ] End-to-end CPU inference
- [ ] CLI and API
- [ ] MVP acceptance criteria satisfied

## Latest implementation commit

`7f37448d98fe142eb6654bf2056ef35e5985bbc1dafb5e145507b8b6104efe43` — `feat(engine): add scalar F32 matrix multiplication`

This commit adds `ember::ops::matmul`, its public header, CMake integration, and six additional test cases. The operator computes `[M,K] × [K,N] → [M,N]` using Ember's scalar CPU implementation.

## Implemented engine slice

### Tensor storage

- `ember::Tensor` owns contiguous `float` values in row-major order.
- Shape extents use `std::size_t`; non-empty shape products are checked for overflow before allocation.
- A rank-zero shape is a one-element scalar.
- Any shape containing a zero extent is an empty tensor, including shapes whose other extents would overflow if multiplied without the zero.
- Construction from explicit values requires an exact element-count match.
- `at()` checks bounds. `values()` exposes mutable or const `std::span` views without transferring ownership.

### Elementwise addition

- `ember::ops::add(left, right)` performs scalar CPU F32 elementwise addition.
- Inputs must have identical shapes. Broadcasting is not implemented.
- The operation returns a new tensor and does not mutate either input.

### Matrix multiplication

- `ember::ops::matmul(left, right)` requires two rank-2 tensors.
- The left inner dimension must equal the right row count.
- Output shape is `[left.rows, right.columns]`.
- A zero-sized inner dimension produces a zero-filled output; zero output rows or columns produce an empty tensor.
- The scalar `i-k-j` loop reuses each left-hand value while traversing contiguous right-hand/output rows.
- No external math, tensor, or inference library is used.

## Decisions already established

- Ember implements its own tensors, operators, graph execution, model loading, CPU kernels, and future GPU kernels.
- No llama.cpp, ggml, Ollama runtime, PyTorch, TensorFlow, ONNX Runtime, MLX, Triton, NumPy, or equivalent third-party inference/tensor runtime may be used in the production inference path.
- C++20 and CMake are accepted for the native core; see [ADR 0001](decisions/0001-core-language.md).
- The initial tensor is contiguous row-major F32 with an owning `std::vector<float>`; see [ADR 0002](decisions/0002-tensor-storage.md).
- The first backend is a portable scalar CPU reference implementation.
- GGUF parsing must be implemented by Ember itself.
- CUDA is deferred until CPU correctness is established.
- All features in Section 6 of HANDOFF.md remain long-term goals, not MVP requirements.

## Validation

The exact source files for this increment were built and tested locally:

| Compiler / configuration | Result |
|---|---|
| GCC 14.2, Debug | Pass |
| Clang 17, Release | Pass |
| GCC 14.2, AddressSanitizer + UndefinedBehaviorSanitizer | Pass |

The executable reports **14/14 test cases passed**. CTest registers and runs the test executable as one test.

The previous baseline GitHub Actions run [#6](https://github.com/okyanus-11/Ember/actions/runs/51380351208) passed on both GCC and Clang. The matrix multiplication commit's workflow run [#7](https://github.com/okyanus-11/Ember/actions/runs/51383501448) was still running at the last check; do not call that revision's remote CI green until it completes.

The workflow initializes a SHA-256 repository explicitly before fetching this repository's event ref. Do not replace that step with the default SHA-1 checkout unless the repository's object format changes.

## Known limitations

- Only F32 CPU storage, same-shape elementwise addition, and scalar 2D matrix multiplication exist.
- Tensor storage is owning and contiguous; strided views, broadcasting, other data types, SIMD, threading, and device storage are not implemented.
- Reductions, softmax, normalization, activations, and other neural-network operators do not exist yet.
- No computation graph, allocator/memory planner, KV cache, GGUF parser, tokenizer, architecture implementation, model loader, sampler, or text generation exists yet.
- No CLI, API, model registry/downloader, or GUI exists.
- The MVP is not complete.

## Next task

Implement a first set of scalar F32 operators in Ember's CPU backend:
1. A sum reduction over all tensor elements, including a defined result for empty tensors.
2. Numerically stable softmax over a one-dimensional tensor, with explicit handling of empty input and non-finite values.
3. Tests for ordinary values, large logits, underflow/overflow resistance, empty inputs, and invalid shapes.

Then add axis-aware reductions/softmax only after the one-dimensional reference behavior is tested. Continue with normalization and activation operators before building the computation graph.

## Workflow notes

- Work only in **okyanus-11/Ember** and use **main** as the primary branch.
- Add tests with each meaningful engine change and run the full CTest suite.
- Keep the scalar CPU path as the correctness reference for later optimized kernels.
- Do not claim model-format, architecture, API, or inference compatibility until the corresponding implementation and tests exist.
