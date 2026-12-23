# Ember — Project Status

**Last updated:** 2026-12-23  
**Repository:** https://github.com/okyanus-11/Ember  
**Primary branch:** **main**  
**Current state:** C++20 foundation, F32 tensor storage, elementwise addition, scalar 2D matrix multiplication, whole-tensor sum reduction, and stable 1D softmax are implemented. No model inference is implemented yet.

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
- [x] Whole-tensor F32 sum reduction with double-precision accumulation
- [x] Numerically stable 1D softmax
- [x] Edge-case tests for empty tensors, large logits, NaN, and infinities
- [ ] Axis-aware reductions and softmax
- [ ] Normalization and activation operators
- [ ] Computation graph and executor
- [ ] GGUF parser
- [ ] Tokenizer
- [ ] First transformer architecture
- [ ] End-to-end CPU inference
- [ ] CLI and API
- [ ] MVP acceptance criteria satisfied

## Latest implementation commit

`441f3ea3247fec110aa9481ff841f10e49d7095f87b1d3922edb7819d261bf9e` — `feat(engine): add F32 reduction and stable softmax`

This commit adds `ember::ops::reduce_sum` and `ember::ops::softmax`, CMake integration, and eight new test cases.

## Implemented engine slice

### Tensor storage

- `ember::Tensor` owns contiguous `float` values in row-major order.
- Shape extents use `std::size_t`; non-empty shape products are checked for overflow before allocation.
- A rank-zero shape is a one-element scalar.
- Any shape containing a zero extent is an empty tensor, including shapes whose other extents would overflow if multiplied without the zero.
- Construction from explicit values requires an exact element-count match.
- `at()` checks bounds. `values()` exposes mutable or const `std::span` views without transferring ownership.

### Implemented operators

- `ember::ops::add(left, right)`: same-shape F32 elementwise addition. Broadcasting is not implemented.
- `ember::ops::matmul(left, right)`: scalar 2D F32 multiplication `[M,K] × [K,N] → [M,N]`; rank and inner dimensions are validated.
- `ember::ops::reduce_sum(input)`: sum of all tensor elements, accumulated in double and returned as F32. Empty input returns the additive identity, zero.
- `ember::ops::softmax(input)`: stable one-dimensional softmax using max subtraction and a double-precision denominator.

### Softmax edge-case policy

- Rank must be exactly one; otherwise `std::invalid_argument` is thrown.
- Empty vectors return empty vectors.
- NaN values and vectors containing only negative infinity throw `std::domain_error`.
- If positive infinity occurs, probability is distributed uniformly among positive-infinity entries; all other entries receive zero.
- Negative infinity receives zero probability when another finite or positive-infinity maximum exists.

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

The executable reports **22/22 test cases passed**. CTest registers and runs the executable as one test.

The previous scalar matrix multiplication workflow run [#7](https://github.com/okyanus-11/Ember/actions/runs/51383501448) passed on GCC and Clang. The current reduction/softmax revision's GitHub Actions run [#8](https://github.com/okyanus-11/Ember/actions/runs/51384077483) is pending at the time of this update. Do not mark remote CI green for this revision until it completes successfully.

The workflow initializes a SHA-256 repository explicitly before fetching this repository's event ref. Do not replace that step with default SHA-1 checkout unless the repository's object format changes.

## Known limitations

- Only F32 CPU storage and the four operators listed above exist.
- Tensor storage is owning and contiguous; strided views, broadcasting, other data types, SIMD, threading, and device storage are not implemented.
- Axis-aware reductions, normalization, activation functions, and many neural-network operations are not implemented.
- No computation graph, allocator/memory planner, KV cache, GGUF parser, tokenizer, architecture implementation, model loader, sampler, or text generation exists yet.
- No CLI, API, model registry/downloader, or GUI exists.
- The MVP is not complete.

## Next task

Add tested scalar F32 activation and normalization operators needed for a transformer reference path:
1. ReLU, SiLU, and GELU with documented formulas.
2. RMSNorm over a one-dimensional vector with a validated positive epsilon.
3. Numerical tests for positive/negative inputs, extreme values, shape errors, and normalization properties.

After those pass, design the computation graph's node/value model and executor around Ember's existing tensor and operator interfaces.

## Workflow notes

- Work only in **okyanus-11/Ember** and use **main** as the primary branch.
- Add tests with each meaningful engine change and run the full CTest suite.
- Keep the scalar CPU path as the correctness reference for later optimized kernels.
- Do not claim model-format, architecture, API, or inference compatibility until the corresponding implementation and tests exist.
