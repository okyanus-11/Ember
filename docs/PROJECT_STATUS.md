# Ember — Project Status

**Last updated:** 2026-12-23  
**Repository:** https://github.com/okyanus-11/Ember  
**Primary branch:** **main**  
**Current state:** C++20 build/test foundation and the first Ember-owned F32 CPU tensor operation are implemented. No model inference is implemented yet.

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
- [x] Unit tests for tensor construction, invalid shapes/data, bounds, addition, and shape mismatch
- [ ] Additional F32 operators (matrix multiplication, reductions, softmax, normalization, activations)
- [ ] Computation graph and executor
- [ ] GGUF parser
- [ ] Tokenizer
- [ ] First transformer architecture
- [ ] End-to-end CPU inference
- [ ] CLI and API
- [ ] MVP acceptance criteria satisfied

## Latest implementation commit

**Engine implementation:**  
a350fc0b49f9555c3f39243dc0ab9f13afb71cd0a63ec628dcb1a08f8ed5ed9e — feat(engine): add initial F32 CPU tensor core

**CI compatibility fix:**  
52f692a750564e78647f5126373a0a243f0a17588f17b6dbc385e21a85ddfcba — ci: initialize SHA-256 Git worktree

The engine commit adds the CMake project, engine library, first tensor/elementwise implementation, eight test cases, two architecture decision records, an initial CI workflow, and an updated README. The CI fix ensures GitHub Actions initializes a SHA-256 worktree before fetching this repository.

## Implemented engine slice

### Tensor storage

- **ember::Tensor** owns contiguous float values in row-major order.
- Shape extents use std::size_t; non-empty shape products are checked for overflow before allocation.
- A rank-zero shape is a one-element scalar.
- Any shape containing a zero extent is an empty tensor, including shapes whose other extents would overflow if multiplied without the zero.
- Construction from explicit values requires an exact element-count match.
- at() checks bounds. values() exposes mutable or const std::span views without transferring ownership.

### First operator

- **ember::ops::add(left, right)** performs scalar CPU F32 elementwise addition.
- Inputs must have identical shapes. Broadcasting is not implemented.
- The operation returns a new tensor and does not mutate either input.

## Decisions already established

- Ember implements its own tensors, operators, graph execution, model loading, CPU kernels, and future GPU kernels.
- No llama.cpp, ggml, Ollama runtime, PyTorch, TensorFlow, ONNX Runtime, MLX, Triton, NumPy, or equivalent third-party inference/tensor runtime may be used in the production inference path.
- C++20 and CMake are accepted for the native core; see [ADR 0001](decisions/0001-core-language.md).
- The initial tensor is contiguous row-major F32 with an owning std::vector<float>; see [ADR 0002](decisions/0002-tensor-storage.md).
- The first backend is a portable scalar CPU reference implementation.
- GGUF parsing must be implemented by Ember itself.
- CUDA is deferred until CPU correctness is established.
- All features in Section 6 of HANDOFF.md remain long-term goals, not MVP requirements.

## Validation

The exact engine source files were built and tested in the local CMake workspace:

| Compiler / configuration | Result |
|---|---|
| GCC 14.2, Debug | Pass |
| Clang 17, Debug | Pass |
| GCC 14.2, Release | Pass |
| GCC 14.2, AddressSanitizer + UndefinedBehaviorSanitizer | Pass |

The test executable reports **8/8 test cases passed**. CTest registers and runs the test executable as one test.

GitHub Actions run [#4](https://github.com/okyanus-11/Ember/actions/runs/51380036926) passed on both matrix jobs:
- GCC: SHA-256 checkout, configure, build, and tests passed.
- Clang: SHA-256 checkout, configure, build, and tests passed.

The first three CI attempts exposed the repository's SHA-256 Git object format and the default SHA-1 initialization performed by actions/checkout. The workflow now initializes a SHA-256 repository explicitly and fetches the event ref. Do not remove this setup unless the repository's object format changes.

## Known limitations

- Only F32 CPU storage and scalar elementwise addition exist.
- Tensor storage is owning and contiguous; strided views, broadcasting, other data types, SIMD, threading, and device storage are not implemented.
- No matrix multiplication or neural-network operators exist yet.
- No computation graph, allocator/memory planner, KV cache, GGUF parser, tokenizer, architecture implementation, model loader, sampler, or text generation exists yet.
- No CLI, API, model registry/downloader, or GUI exists.
- The MVP is not complete.

## Next task

Implement a portable scalar **2D F32 matrix multiplication** operator in Ember's own CPU backend. Validate rank and inner-dimension compatibility, define output shape explicitly, and add numerical tests for rectangular matrices, degenerate dimensions, and invalid shapes. Keep the implementation independent of third-party tensor/inference libraries. After that, continue with reductions and softmax before starting graph execution.

## Workflow notes

- Work only in **okyanus-11/Ember** and use **main** as the primary branch.
- Add tests with each meaningful engine change and run the full CTest suite.
- Keep the scalar CPU path as the correctness reference for later optimized kernels.
- Do not claim model-format, architecture, API, or inference compatibility until the corresponding implementation and tests exist.
