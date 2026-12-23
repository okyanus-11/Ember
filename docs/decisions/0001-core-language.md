# ADR 0001: Use C++20 for the inference core

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

Ember needs a portable native implementation of tensor storage, mathematical
operators, graph execution, model loading, and inference. The core must remain
independent of existing inference engines and tensor-computation frameworks.

## Decision

Implement the inference core in **C++20**, built with CMake 3.20 or newer.
The first backend is a portable scalar CPU reference implementation. The
initial build and test setup has no third-party runtime or test-framework
dependencies; CTest runs a small in-repository test executable.

## Consequences

- C++20 provides standard ownership and container facilities, std::span,
  and the language features needed for a maintainable native engine.
- The engine can expose a stable native boundary to future Python and other
  language bindings without moving inference math out of the native core.
- The initial build is reproducible without downloading dependencies.
- A conventional test framework can be introduced later if its value justifies
  a pinned development dependency. It must not enter the production inference
  path.
- CUDA and other device backends remain deferred until CPU correctness exists.

## Constraints

No third-party inference or tensor runtime may be linked, vendored, wrapped, or
invoked by Ember's production inference path. In particular, llama.cpp, ggml,
Ollama, PyTorch, TensorFlow, ONNX Runtime, MLX, Triton, and NumPy are excluded.
