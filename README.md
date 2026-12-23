# Ember

Ember is an open-source, local-first AI runtime being built around an
**independently implemented inference engine**. It is not an Ollama frontend,
a llama.cpp wrapper, or a rebranded third-party runtime.

> **Early development:** the repository currently contains a C++20 build and
> test foundation, an owning F32 CPU tensor, elementwise addition, and a
> scalar 2D matrix multiplication operator, scalar 2D matrix multiplication, whole-tensor sum reduction, and stable 1D softmax. Model loading and text generation
> are not implemented yet.

## Engineering constraints

- Inference math, tensor storage, graph execution, model loading, and CPU/GPU
  kernels are implemented by Ember.
- No llama.cpp, ggml, Ollama runtime, PyTorch, TensorFlow, ONNX Runtime, MLX,
  Triton, NumPy, or equivalent third-party inference/tensor runtime is used in
  the production inference path.
- Development starts with a portable scalar F32 CPU reference implementation.
  Custom GPU kernels come only after CPU correctness is established.
- GGUF will be parsed by Ember's own bounds-checked implementation.

## Requirements

- CMake 3.20 or newer
- A C++20 compiler (GCC 10+, Clang 10+, or a recent MSVC)

The current engine and tests have no third-party dependencies.

## Build

~~~sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
~~~

For a debug build, replace Release with Debug. Set
-DBUILD_TESTING=OFF to omit the test executable.

## Current engine slice

- **ember::Tensor:** owning, contiguous, row-major F32 storage.
- Checked shape element-count calculation and exact data-size validation.
- Rank-zero scalar and zero-extent empty tensor semantics.
- Bounds-checked indexed access and std::span value access.
- **ember::ops::add:** same-shape elementwise addition without broadcasting.
- **ember::ops::matmul:** scalar 2D matrix multiplication,
  [M,K] × [K,N] → [M,N], with rank and inner-dimension validation.
- **ember::ops::reduce_sum:** whole-tensor sum using a wider accumulation type; empty input returns zero.
- **ember::ops::softmax:** numerically stable 1D softmax with documented empty/non-finite behavior.

See docs/PROJECT_STATUS.md for the live checkpoint and docs/decisions/ for
accepted architecture decisions.
