# Ember — Project Status

**Last updated:** 2026-12-26  
**Repository:** https://github.com/okyanus-11/Ember  
**Primary branch:** **main**  
**Current state:** The C++20 CPU engine includes an owning F32 tensor, scalar operators, eager graph execution, GGUF v3 parsing and conversion for F32/F16/BF16/Q4_0 payloads, a tested Qwen2 byte-level BPE tokenizer, Qwen2 operators, and a prefill-only stacked Qwen2 forward path that returns logits for supplied weights. Real GGUF-to-Qwen2 weight mapping/loading, persistent KV caching, sampling, and text generation remain unimplemented. The optional browser UI is still a future feature.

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
- [x] F32, F16, BF16, and Q4_0 GGUF payload conversion into Ember-owned F32 Tensor storage
- [x] Qwen2 byte-level BPE tokenizer builds and all 13 tokenizer tests pass
- [x] Causal grouped-query attention (GQA), including head mapping and incremental position offsets
- [x] Generic rank-2 linear projection with optional bias
- [x] Shape-checked SwiGLU activation (SiLU(gate) multiplied by up)
- [x] Qwen2 gate/up/down MLP composition with optional projection biases
- [x] Single Qwen2 decoder block: pre-norm causal attention, RoPE, GQA, output projection, residuals, post-attention norm, and MLP
- [x] F32 token embedding lookup with unsigned token-ID bounds validation
- [x] Qwen2 final RMSNorm and vocabulary logits projection; tied embeddings supported
- [x] Prefill-only Qwen2 model forward over an ordered stack of decoder layers
- [ ] First complete Qwen2 decoder block and architecture-level tests
- [ ] KV cache and sampler
- [ ] End-to-end CPU text generation from a real GGUF model
- [x] Q4_0 block size calculation, per-row alignment validation, and F32 dequantization
- [ ] Additional quantized formats and tensor-name-to-Qwen2 weight mapping
- [ ] Model registry/downloader and CLI
- [ ] API and SDKs
- [ ] Optional browser-based Web UI (planned; depends on the stable HTTP API)
- [ ] GPU backend
- [ ] MVP acceptance criteria satisfied

## Recent implementation commits

- `c95e01a` — prefill-only stacked Qwen2 forward path
- `62f22b5` — token embedding lookup and Qwen2 final logits projection
- `2f1217e` — first Qwen2 decoder block, prefill-only
- `f4c586a` / `009b39a` — Qwen2 gated MLP composition and corrected numerical fixture
- `758f43b` — generic linear projections and SwiGLU
- `53eaf81` — causal grouped-query attention and validation fixtures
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
- `causal_attention` accepts queries shaped `[query_sequence, query_heads, head_dimension]` and keys/values shaped `[key_sequence, kv_heads, head_dimension]`. It maps contiguous query-head groups to shared KV heads without copying K/V tensors, applies the causal mask using absolute query positions, and uses a max-shifted softmax. The key/value sequence must start at absolute position zero and include all query positions; a general paged or sliding KV cache is not implemented.
- `linear` projects `[rows, input_features]` using output-by-input weights `[output_features, input_features]`, with an optional bias vector. It uses double-precision accumulation and F32 output.
- `swiglu` computes SiLU(gate) multiplied elementwise by up, requiring identical shapes.
- `ember::architectures::qwen2::mlp` composes gate, up, and down projections around SwiGLU. It validates all matrix/bias dimensions and leaves RMSNorm plus residual wiring to the enclosing decoder block.
- `ember::architectures::qwen2::decoder_layer` implements one prefill-only decoder block over `[sequence, hidden_size]` activations. It validates config/weights, applies input RMSNorm, Q/K/V projections, RoPE, causal GQA, output projection and attention residual, post-attention RMSNorm, MLP, and MLP residual. It recomputes the full prefix attention for each call and does not expose or retain a KV cache.
- `ember::ops::embedding_lookup` gathers requested rows from a `[vocabulary_size, hidden_size]` matrix, validates every `uint32_t` token ID before allocation, preserves order and repeats, and returns `[sequence, hidden_size]`.
- `ember::architectures::qwen2::project_logits` applies final learned RMSNorm and a vocabulary-by-hidden linear projection. Tied embeddings are supported by passing the same tensor as the embedding table and LM-head matrix.
- `ember::architectures::qwen2::forward_logits` accepts token IDs, token embeddings, an ordered vector of decoder-layer weights, final RMSNorm, and an optional untied LM-head matrix. It validates model/layer dimensions, runs embedding lookup and every block in order, and returns raw F32 `[sequence, vocabulary_size]` logits. If the LM-head matrix is absent, the embedding matrix is reused. This is a full prefill forward path for caller-supplied synthetic or in-memory F32 weights; it is not a model loader, cache, sampler, or text-generation session.
- The Qwen2 tokenizer implements the reversible byte-to-Unicode mapping, ranked BPE merges, special-token segmentation, byte fallback, and decoding. ICU is used for NFC normalization and PCRE2 for the Unicode-aware pre-tokenizer regex; neither is an inference runtime.

### Computation graph

- Nodes are added in topological order and may reference only earlier nodes.
- The executor supports named inputs, owned constants, multiple outputs, elementwise addition, matmul, sum, softmax, activations, and the original 1D RMSNorm operation.
- Feed names and shapes are validated.
- The graph is an initial eager executor, not an optimizing compiler: memory planning, node fusion, automatic scheduling, batching, and graph serialization are not implemented.

### GGUF reader and F32 conversion

- Supports little-endian **GGUF v3** only.
- Parses scalar metadata and homogeneous metadata arrays, plus tensor names, dimensions, raw tensor type IDs, offsets, and alignment.
- Applies safety limits to entry counts, strings, arrays, and alignment.
- Checks malformed/truncated metadata, invalid dimensions, duplicate names/keys, misaligned offsets, and fixed-width payload bounds.
- Recognizes fixed-width types whose payload size is currently encoded in the parser; other type IDs are retained as descriptors without guessing their byte size.
- `GgufFile::tensor_data` exposes a raw view when byte size is known.
- `GgufFile::load_f32_tensor` converts GGUF F32, IEEE F16, BF16, and Q4_0 payloads into Ember-owned F32 `Tensor` storage. F16 conversion handles normal and subnormal values; BF16 is expanded from its high 16 bits. Both preserve signed zero, infinities, and NaNs.
- Q4_0 uses 32-value blocks, an F16 scale, and 16 bytes of packed low/high signed nibbles per block. The parser validates the fastest dimension per row, total block byte size, and payload bounds; the decoder rejects non-finite block scales and preserves signed scales.
- Other quantized block formats, sharded files, metadata-to-Qwen2 weight mapping, and complete model loading remain unsupported.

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

**Latest verified implementation commit:** `28f21d9b35f03b04c47c203b37d1ca7090c159b0206b3d131aa7a1343afd0f75`

GitHub Actions run [#51910662903](https://github.com/okyanus-11/Ember/actions/runs/51910662903) completed successfully on both GCC and Clang. Each job completed SHA-256 checkout, CMake configuration, build, and both CTest targets:

| Compiler | Engine test executable | Tokenizer test executable | CTest |
|---|---:|---:|---:|
| GCC | 85/85 cases | 13/13 cases | 2/2 passed |
| Clang | 85/85 cases | 13/13 cases | 2/2 passed |

**98 test cases are registered across the two in-repository test executables.** The test executables return failure if any individual case fails. Local compilation was not performed in this environment; these results are from GitHub Actions.

## Known limitations

- The Qwen2 forward path executes a configurable stack of supplied decoder-layer weights and returns raw logits, but has only been tested with tiny synthetic F32 weights. No checkpoint loader or real-model weights are connected yet. It is prefill-only, has no persistent KV cache, sampler, or text-generation loop.
- GGUF support includes v3 little-endian metadata/descriptors and conversion of F32/F16/BF16/Q4_0 payloads to F32. Other quantized block types are not decoded, and no complete GGUF-to-Qwen2 model loader exists.
- The tokenizer is currently limited to the GPT-2 byte-level BPE plus Qwen2 pre-tokenizer metadata contract. SentencePiece/Unigram, Llama-specific, WordPiece, and other tokenizer families are not supported.
- Graph execution is eager and stores intermediate tensors; no memory planner, graph optimizer, operator fusion, batching, or multithreading exists.
- No SIMD specialization, GPU backend, model registry/downloader, CLI, API, SDK, or browser-based Web UI exists. The optional Web UI is planned and specified in [WEB_UI.md](WEB_UI.md); it is not an MVP prerequisite.
- Ember cannot currently load and run a real language model end to end. MVP acceptance criteria are not met.

## Next task

Implement the **Qwen2 GGUF metadata and tensor-name mapping** needed to construct `ModelConfig` and `ModelWeights` from a real file:

1. Validate `general.architecture=qwen2` and read the required Qwen2 metadata fields for hidden size, block count, FFN size, attention heads, KV heads, RMSNorm epsilon, and RoPE base.
2. Define a strict mapping for token embeddings, each decoder block's attention norms and Q/K/V/O projections, post-attention norm, gate/up/down MLP projections, final norm, and optional output head.
3. Check tensor names, ranks, GGUF dimensions, and expected model dimensions before allocating the final weight bundle. Account explicitly for GGUF's stored matrix dimension order; test transposition with asymmetric matrices.
4. Decode F32/F16/BF16/Q4_0 tensors through the existing F32 conversion path. Keep unsupported quantization types as clear errors.
5. Build small synthetic GGUF files containing realistic Qwen2 metadata and named tensors, then test tied and untied output heads, missing/duplicate names, wrong shapes, unsupported types, and malformed metadata.
6. Run all engine and tokenizer tests under GCC and Clang.

Do not call this real-checkpoint support until a published small Qwen2 GGUF file loads completely and its logits can be compared against a trustworthy reference on a small deterministic input.
