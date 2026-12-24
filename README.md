# Ember

Ember is an open-source, local-first AI runtime built around an **independently implemented inference engine**. It is not an Ollama frontend, a llama.cpp wrapper, or a rebranded third-party runtime. The long-term product will offer a CLI, local API, SDKs, and an **optional browser-based Web UI**.

> **Early development:** Ember currently has a C++20 CPU engine foundation, F32 tensor operations, an eager computation graph executor, a GGUF v3 metadata/descriptor reader, and F32 tensor decoding. It cannot run a complete language model yet.

## Engineering constraints

- Tensor storage, mathematical operators, graph execution, format parsing, model execution, sampling, and CPU/GPU compute are implemented by Ember.
- No llama.cpp, ggml, Ollama runtime, PyTorch, TensorFlow, ONNX Runtime, MLX, Triton, NumPy, or equivalent third-party inference/tensor runtime is used in the production inference path.
- Development starts with a portable scalar F32 CPU reference implementation. Custom GPU kernels come only after CPU correctness is established.
- GGUF and future model formats are parsed by Ember's own bounds-checked code.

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

For a debug build, replace Release with Debug. Set `-DBUILD_TESTING=OFF` to omit the test executable.

## Current engine

- **`ember::Tensor`:** owning, contiguous, row-major F32 storage with checked shapes, scalar/empty tensor semantics, bounds-checked indexing, and `std::span` access.
- **Elementwise addition:** same-shape F32 addition; broadcasting is not yet implemented.
- **Matrix multiplication:** scalar 2D F32 `[M,K] × [K,N] → [M,N]`.
- **Reduction and softmax:** whole-tensor sum and numerically stable 1D softmax with explicit edge-case behavior.
- **Activations:** ReLU, SiLU, and exact GELU.
- **Normalization:** 1D RMSNorm, with optional learned scale weights.
- **Computation graph:** topologically ordered nodes for inputs, constants, existing tensor operators, and multiple outputs, executed through Ember's CPU kernels.
- **GGUF v3 parser:** little-endian header, typed metadata and arrays, tensor descriptors, alignment, and bounds validation.
- **F32 weight loading:** validated F32 payloads decode into Ember-owned tensors while preserving shape.

## GGUF support boundary

The current reader supports **little-endian GGUF version 3**. It parses metadata and tensor descriptors, validates tensor data ranges, and exposes raw payload spans for tensor types whose fixed-width size is known by the parser. Only F32 payloads currently decode into `ember::Tensor`.

Quantized descriptors can be retained, but quantized block sizes, dequantization, F16/BF16 conversion, and complete model loading are not implemented yet. Do not treat GGUF metadata parsing as full GGUF model support.

## Not implemented yet

- SentencePiece/Unigram and byte-level BPE tokenizers
- A tested transformer architecture and end-to-end text generation
- KV cache, sampler, model runtime/session lifecycle
- Quantized tensor decoding and optimized CPU kernels
- CUDA/Vulkan/Metal compute backends
- Model downloader/registry, CLI, API, and SDKs
- Optional browser-based Web UI (HTML/CSS/JavaScript; planned, not implemented)

## Optional browser interface

An optional local Web UI is a planned product goal. It will use HTML, CSS, and JavaScript, be served by Ember's local HTTP service, and communicate through Ember's public API. It will not contain inference logic and will not be required for CLI or engine use. Planned capabilities include browser chat, model management, generation settings, runtime/hardware monitoring, and logs. It is not implemented and is not an MVP prerequisite. See [the Web UI specification](docs/WEB_UI.md).

See [PROJECT_STATUS.md](docs/PROJECT_STATUS.md) for the implementation checkpoint and [HANDOFF.md](HANDOFF.md) for the development constraints and next task.
