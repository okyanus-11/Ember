# Ember — Project Status

**Last updated:** 2026-12-24  
**Repository:** https://github.com/okyanus-11/Ember  
**Primary branch:** **main**  
**Current state:** The C++20 CPU foundation, initial operator set, eager graph executor, GGUF v3 metadata/descriptor parser, and F32 tensor decoding are implemented. Qwen2 byte-level BPE tokenizer source and tests are present in HEAD, but the current build blockers prevent tokenizer verification. End-to-end model inference is not implemented. An optional local browser-based Web UI is documented as a future feature, not an implemented capability.

## Current checkpoint

- [x] Independent Ember-owned inference engine requirement documented
- [x] C++20 core language and tensor storage decisions recorded as ADRs
- [x] CMake build and CTest foundation
- [x] GCC/Clang GitHub Actions CI with SHA-256-aware checkout
- [x] Owning contiguous row-major F32 tensor with checked shape sizing
- [x] Scalar/empty tensor semantics and checked indexed access
- [x] Same-shape elementwise addition
- [x] Scalar 2D F32 matrix multiplication
- [x] Whole-tensor sum reduction
- [x] Numerically stable one-dimensional softmax
- [x] ReLU, SiLU, and exact GELU
- [x] One-dimensional RMSNorm with optional learned scale vector
- [x] Topologically ordered computation graph and CPU executor
- [x] GGUF v3 little-endian header and metadata parser
- [x] GGUF metadata arrays and tensor descriptors
- [x] Tensor descriptor alignment, dimension, and payload-bound validation
- [x] F32 GGUF payload decoding into Ember-owned `Tensor` storage
- [ ] Qwen2 byte-level BPE tokenizer builds and all 13 tokenizer tests pass (implementation and tests exist; current compile blockers remain)
- [ ] First tested transformer architecture
- [ ] KV cache and sampler
- [ ] End-to-end CPU text generation from a real GGUF model
- [ ] Model registry/downloader and CLI
- [ ] API and SDKs
- [ ] Optional browser-based Web UI (planned; depends on the stable HTTP API)
- [ ] GPU backend
- [ ] MVP acceptance criteria satisfied

## Latest implementation commits

**GGUF parser:**  
`f60d400deeb201b690cd8cc5d850777d295820e34b91772f2b0b30e16b375dd0` — `feat(formats): add bounds-checked GGUF v3 parser`

**F32 GGUF tensor decoding:**  
`9d50ad59dd00af8b434e2def66ddfb302b786460ff5cfb2a8f0f2e554ef8e83c` — `feat(formats): decode GGUF F32 tensors into engine storage`

Earlier implementation history includes the C++20 tensor foundation, scalar matmul/reduction/softmax, activations/RMSNorm, graph execution, and SHA-256-aware CI checkout.

## Implemented engine details

### Tensor and operators

- `ember::Tensor` owns contiguous row-major `float` values.
- Non-empty shape products are checked for overflow. A rank-zero shape is a scalar; a zero-extent shape is empty.
- `ember::ops::add` requires identical shapes.
- `ember::ops::matmul` computes rank-2 `[M,K] × [K,N] → [M,N]` with a scalar CPU kernel.
- `ember::ops::reduce_sum` accumulates in double and returns F32; empty input returns zero.
- `ember::ops::softmax` is stable for 1D inputs and explicitly handles empty vectors, NaN, and infinities.
- `relu`, `silu`, and `gelu` apply elementwise.
- `rms_norm` operates on 1D vectors, supports optional learned scale weights, and validates epsilon/input values.

### Computation graph

- Nodes are added in topological order and may reference only earlier nodes.
- The executor supports named inputs, owned constants, multiple outputs, elementwise addition, matmul, sum, softmax, activations, and RMSNorm.
- Feed names and shapes are validated.
- The graph is an initial eager executor, not an optimizing compiler: memory planning, node fusion, automatic scheduling, batching, and graph serialization are not implemented.

### GGUF reader and F32 decoding

- Supports little-endian **GGUF v3** only.
- Parses scalar metadata and homogeneous metadata arrays, plus tensor names, dimensions, raw tensor type IDs, offsets, and alignment.
- Applies safety limits to entry counts, strings, arrays, and alignment.
- Checks malformed/truncated metadata, invalid dimensions, duplicate names/keys, misaligned offsets, and fixed-width payload bounds.
- Recognizes fixed-width types whose payload size is currently encoded in the parser; other type IDs are retained as descriptors without guessing their byte size.
- `GgufFile::tensor_data` exposes a raw view when byte size is known.
- `GgufFile::load_f32_tensor` decodes F32 only, using explicit little-endian byte assembly and `std::bit_cast`, into a new Ember-owned `Tensor`.
- F16, BF16, quantized block sizing/dequantization, sharded files, and complete model loading remain unsupported.

## Engineering decisions and constraints

- Ember must implement its own tensors, operators, graph execution, model loading, tokenization, sampling, CPU kernels, and future GPU kernels.
- No llama.cpp, ggml, Ollama runtime, PyTorch, TensorFlow, ONNX Runtime, MLX, Triton, NumPy, or equivalent third-party inference/tensor runtime may be used in the production inference path.
- C++20 and CMake are accepted for the native core; see [ADR 0001](decisions/0001-core-language.md).
- The initial tensor is contiguous row-major F32 with an owning `std::vector<float>`; see [ADR 0002](decisions/0002-tensor-storage.md).
- The scalar CPU backend remains the correctness reference.
- GitHub Actions must initialize a SHA-256 Git worktree before fetching this repository. The default SHA-1 checkout is incompatible with the repository's object format.
- CUDA remains deferred until CPU correctness and a stable backend boundary exist.

## Validation

The current 44-case suite was run in the local CMake workspace:

| Compiler / configuration | Result |
|---|---|
| GCC 14.2, Debug | Pass |
| Clang 17, Release | Pass |
| GCC 14.2, AddressSanitizer + UndefinedBehaviorSanitizer | Pass |

**44/44 test cases pass.** CTest runs the in-repository executable as one registered test. No third-party test or tensor framework is required.

GitHub Actions run [#15](https://github.com/okyanus-11/Ember/actions/runs/51387415444) passed on both GCC and Clang, including SHA-256 checkout, configure, build, and tests.

## Known limitations

- Qwen2 byte-level BPE tokenizer source and 13 tests are present in the current HEAD, but compilation blockers mean tokenizer behavior is not yet verified. Do not advertise tokenizer support as working until the tokenizer target builds and its tests pass.
- No transformer architecture, embeddings layer, attention implementation, feed-forward model block, KV cache, sampler, or text-generation loop exists.
- GGUF support is v3 little-endian metadata/descriptors plus F32 payload decode. It is not full quantized GGUF support.
- Graph execution is eager and stores intermediate tensors; no memory planner, graph optimizer, operator fusion, or multithreading exists.
- No SIMD specialization, GPU backend, model registry/downloader, CLI, API, SDK, or browser-based Web UI exists. The optional Web UI is planned and specified in [WEB_UI.md](WEB_UI.md); it is not an MVP prerequisite.
- Ember cannot currently load and run a real language model end to end. MVP acceptance criteria are not met.

## Next task

Restore a reliable build and verify the Qwen2 tokenizer implementation already present in HEAD:
1. Fix the CMake warning helper's escaped target variable.
2. Fix the tokenizer source lambda capture and namespace-qualify `GgufMetadataArray` in the tokenizer tests.
3. Ensure both test executables are registered with CTest.
4. Run all 44 engine tests and 13 tokenizer tests with GCC; run Clang verification when available.
5. Fix failures, verify CI, and update this status with exact results.

Do not start transformer implementation until this baseline is clean. The optional browser-based Web UI is a later feature that depends on the HTTP API; see [WEB_UI.md](WEB_UI.md).

## Workflow notes

- Work only in **okyanus-11/Ember** and use **main** as the primary branch.
- Add tests with each meaningful engine change and run the full CTest suite.
- Keep the scalar CPU path as the correctness reference for later optimized kernels.
- Do not claim model-format, architecture, API, or inference compatibility until the corresponding implementation and tests exist.
