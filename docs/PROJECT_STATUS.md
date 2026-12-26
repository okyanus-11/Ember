# Ember — Project Status

**Last updated:** 2026-12-26  
**Repository:** https://github.com/okyanus-11/Ember  
**Primary branch:** **main**  
**Current state:** The C++20 CPU foundation includes an owning F32 tensor, scalar operators, an eager graph executor, a bounds-checked GGUF v3 metadata/descriptor parser with F32 payload decoding, a tested Ember-owned Qwen2 byte-level BPE tokenizer, last-dimension RMSNorm, and Qwen2-compatible RoPE. The first target architecture has been selected, but transformer execution and end-to-end model inference are not implemented. An optional local browser-based Web UI remains a documented future feature.

## Current checkpoint

- [x] Independent Ember-owned inference engine requirement documented
- [x] C++20 core language and tensor storage decisions recorded as ADRs
- [x] First architecture target selected: Qwen2 family; reference configuration Qwen2.5-0.5B-Instruct (ADR 0004)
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
- [x] Last-dimension RMSNorm with optional shared learned scale vector
- [x] Qwen2-compatible split-half rotary position embeddings with absolute position offsets
- [x] Topologically ordered computation graph and CPU executor
- [x] GGUF v3 little-endian header and metadata parser
- [x] GGUF metadata arrays and tensor descriptors
- [x] Tensor descriptor alignment, dimension, and payload-bound validation
- [x] F32 GGUF payload decoding into Ember-owned Tensor storage
- [x] Qwen2 byte-level BPE tokenizer builds and all 13 tokenizer tests pass
- [ ] Causal grouped-query attention (GQA)
- [ ] First complete Qwen2 decoder block and architecture-level tests
- [ ] KV cache and sampler
- [ ] End-to-end CPU text generation from a real GGUF model
- [ ] Additional GGUF dtypes and quantized tensor decoding required by the reference checkpoint
- [ ] Model registry/downloader and CLI
- [ ] API and SDKs
- [ ] Optional browser-based Web UI (planned; depends on the stable HTTP API)
- [ ] GPU backend
- [ ] MVP acceptance criteria satisfied

## Recent implementation commits

- `9f903f6` — Qwen2-compatible RoPE and initial architecture decision
- `9f3c86d` — last-dimension RMSNorm
- `ef5345f` — restored CMake, tokenizer, and SHA-256 GitHub Actions build
- `118c6f0` — initial last-dimension RMSNorm implementation

## Implemented engine details

### Tensor and operators

- `ember::Tensor` owns contiguous row-major `float` values. Rank-zero shapes represent scalars; zero extents represent empty tensors.
- `ember::ops::add` requires identical shapes.
- `ember::ops::matmul` computes rank-2 `[M,K] × [K,N] → [M,N]` with a scalar CPU kernel.
- `ember::ops::reduce_sum` accumulates in double and returns F32; empty input returns zero.
- `ember::ops::softmax` is stable for 1D inputs and explicitly handles empty vectors, NaN, and infinities.
- `relu`, `silu`, and `gelu` apply elementwise.
- `rms_norm` normalizes a 1D vector; `rms_norm_last_dim` normalizes each innermost row of a rank-1-or-higher tensor. Both support optional learned scale weights and validate their inputs.
- `apply_rope` applies Qwen2-compatible split-half rotary embeddings to tensors shaped `[sequence, heads, head_dimension]`. It accepts an absolute position offset so the same operation can be used for prompt processing and incremental decoding.
- The Qwen2 tokenizer implements the reversible byte-to-Unicode mapping, ranked BPE merges, special-token segmentation, byte fallback, and decoding. ICU is used for NFC normalization and PCRE2 for the Unicode-aware pre-tokenizer regex; neither is an inference runtime.

### Computation graph

- Nodes are added in topological order and may reference only earlier nodes.
- The executor supports named inputs, owned constants, multiple outputs, elementwise addition, matmul, sum, softmax, activations, and the original 1D RMSNorm operation.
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
- The first architecture target is the Qwen2 decoder-only family; the reference configuration is Qwen2.5-0.5B-Instruct. See [ADR 0004](decisions/0004-qwen2-architecture.md).
- The scalar CPU backend remains the correctness reference.
- The tokenizer's ICU and PCRE2 dependencies provide Unicode primitives only; BPE is implemented in Ember.
- GitHub Actions initializes a SHA-256 Git worktree before fetching this repository.
- CUDA remains deferred until CPU correctness and a stable backend boundary exist.

## Validation

**Latest verified implementation commit:** `9f903f6a73c2c61211b12ddf06bffb4c74986c215a6813fc6f61aa4cf2612ace`

GitHub Actions run [#51907951192](https://github.com/okyanus-11/Ember/actions/runs/51907951192) completed successfully on both GCC and Clang. Each job completed SHA-256 checkout, CMake configuration, build, and both CTest targets:

| Compiler | Engine test executable | Tokenizer test executable | CTest |
|---|---:|---:|---:|
| GCC | 53/53 cases | 13/13 cases | 2/2 passed |
| Clang | 53/53 cases | 13/13 cases | 2/2 passed |

**66 test cases are registered across the two in-repository test executables.** The test executables return failure if any individual case fails. Local compilation was not performed in this environment; these results are from GitHub Actions.

## Known limitations

- No grouped-query attention, causal attention kernel, Qwen2 decoder block, transformer architecture, KV cache, sampler, or text-generation loop exists yet.
- GGUF support is v3 little-endian metadata/descriptors plus F32 payload decoding. The reference Qwen2.5-0.5B-Instruct checkpoint is published with BF16 weights; BF16/F16 and supported quantized decoding are not implemented.
- The tokenizer is currently limited to the GPT-2 byte-level BPE plus Qwen2 pre-tokenizer metadata contract. SentencePiece/Unigram, Llama-specific, WordPiece, and other tokenizer families are not supported.
- Graph execution is eager and stores intermediate tensors; no memory planner, graph optimizer, operator fusion, batching, or multithreading exists.
- No SIMD specialization, GPU backend, model registry/downloader, CLI, API, SDK, or browser-based Web UI exists. The optional Web UI is planned and specified in [WEB_UI.md](WEB_UI.md); it is not an MVP prerequisite.
- Ember cannot currently load and run a real language model end to end. MVP acceptance criteria are not met.

## Next task

Implement and test Ember-owned **causal grouped-query attention** as an independent CPU operator:

1. Define explicit tensor layouts for queries, keys, and values and validate all dimensions.
2. Map query heads to key/value heads without materializing duplicated key/value tensors.
3. Apply the causal mask using absolute query positions, including an offset for incremental decoding.
4. Compute scaled dot-product scores and a numerically stable softmax in the scalar CPU reference path.
5. Add synthetic numerical tests for causal behavior, multiple query heads per KV head, position offsets, empty sequences, and invalid dimensions.
6. Run all engine and tokenizer tests under GCC and Clang and keep CI green.

Do not start weight loading or end-to-end generation until the attention operator is verified. Keep the operation generic; do not hard-code the reference model's 14 query heads, 2 KV heads, or 896-wide hidden size.
