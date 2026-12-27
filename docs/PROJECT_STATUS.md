# Ember — Project Status

**Last updated:** 2026-12-26  
**Repository:** https://github.com/okyanus-11/Ember  
**Primary branch:** **main**  
**Current state:** The C++20 CPU engine includes a Qwen2 GGUF loader, prefill and incremental decoder paths, a transactional per-layer KV cache, deterministic greedy sampling, and autoregressive token generation. GGUF parsing and F32/F16/BF16/Q4_0 conversion remain Ember-owned. Synthetic checkpoint loading, cached-vs-prefill logit equivalence, and generation are covered by GCC/Clang CI. A published real checkpoint has not yet been loaded. A minimal native CLI supports experimental model inspection and raw-prompt greedy completion; model management, API, SDKs, GPU backends, and the optional browser UI remain unimplemented.

## Latest session: 1.0.0 (2026-12-27)

This section supersedes the older notes below.

- Added: context reuse, vectorized and OpenMP CPU kernels, `pull`/`list`/`rm`, `serve` (web UI, OpenAI-style API).
- Tests: 6 CTest targets pass with GCC, Clang, and ASan/UBSan.
- Speed: 3.7x faster than the previous commit on one core (random weights, 4 layers of 0.5B shape).
- Real model: the owner loaded Qwen2.5-0.5B-Instruct Q4_0 and got coherent chat output (previous commit).
- Open: reference-logit comparison, license choice, lower-memory quantized compute.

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
- [x] First complete Qwen2 decoder block and architecture-level tests
- [x] Incremental one-token Qwen2 decoding with transactional per-layer KV cache
- [x] Deterministic greedy sampler and EOS-aware autoregressive token generation
- [x] Combined GGUF checkpoint loading for Qwen2 weights and tokenizer from one parse
- [x] Tokenizer-aware prompt encoding and generated-token decoding
- [ ] End-to-end CPU text generation from a real published GGUF model
- [x] Q4_0 block size calculation, per-row alignment validation, and F32 dequantization
- [x] Qwen2 GGUF metadata and tensor-name mapping for F32/F16/BF16/Q4_0 tensors
- [ ] Additional quantized formats beyond Q4_0
- [x] Minimal native CLI for Qwen2 GGUF inspection and raw-prompt greedy completion
- [ ] Model registry/downloader and full model-management CLI
- [ ] API and SDKs
- [ ] Optional browser-based Web UI (planned; depends on the stable HTTP API)
- [ ] GPU backend
- [ ] MVP acceptance criteria satisfied

## Recent implementation commits

- `b1d1c18` — document experimental native CLI usage
- `94b1534` — test combined checkpoint loading and tokenizer-aware text generation
- `fdcc573` — validate tokenizer and embedding vocabulary sizes
- `d46c822` — connect tokenizer to greedy text generation
- `0e175df` — avoid an unnecessary final generation forward pass
- `d52851c` — greedy generation tests and CTest registration
- `a543f0c` — transactional model-level cached token forward
- `4aa1e8f` — incremental decoder with per-layer K/V cache
- `bdc67b8` — preflight all Qwen2 GGUF tensor descriptors before weight allocation
- `ffd1786` — synthetic Qwen2 GGUF loader fixture and end-to-end prefill test
- `80469e5` — Qwen2 GGUF metadata and tensor-name loader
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
- `ember::architectures::qwen2::forward_logits` runs full-prompt prefill and returns raw F32 `[sequence, vocabulary_size]` logits.
- `decoder_layer_step` appends one token's RoPE-transformed K/V tensors to a per-layer cache and attends over the cached prefix. It validates cache positions and returns a new cache rather than mutating the old one.
- `forward_token_logits` applies one token through every layer and commits all layer caches only after the complete model forward and logits projection succeed.
- `sampling::greedy_sample` deterministically selects the lowest token ID among equal maximum logits and rejects empty or non-finite logits. `qwen2::generate_greedy` processes the prompt, generates up to the requested number of new tokens, and stops before appending a configured EOS token. `qwen2::load_checkpoint` parses a GGUF once and constructs both the Qwen2 model weights and tokenizer, validating vocabulary-size agreement. `generate_greedy_text` connects UTF-8 prompt encoding, cached generation, and generated-token decoding.
- The Qwen2 tokenizer implements the reversible byte-to-Unicode mapping, ranked BPE merges, special-token segmentation, byte fallback, and decoding. ICU is used for NFC normalization and PCRE2 for the Unicode-aware pre-tokenizer regex; neither is an inference runtime.

### Computation graph

- Nodes are added in topological order and may reference only earlier nodes.
- The executor supports named inputs, owned constants, multiple outputs, elementwise addition, matmul, sum, softmax, activations, and the original 1D RMSNorm operation.
- Feed names and shapes are validated.
- The graph is an initial eager executor, not an optimizing compiler: memory planning, node fusion, automatic scheduling, batching, and graph serialization are not implemented.

### GGUF reader, tensor conversion, and Qwen2 checkpoint loader

- Supports little-endian **GGUF v3** only.
- Parses scalar metadata and homogeneous metadata arrays, plus tensor names, dimensions, raw tensor type IDs, offsets, and alignment.
- Applies safety limits to entry counts, strings, arrays, and alignment.
- Checks malformed/truncated metadata, invalid dimensions, duplicate names/keys, misaligned offsets, and fixed-width payload bounds.
- Recognizes fixed-width types whose payload size is currently encoded in the parser; other type IDs are retained as descriptors without guessing their byte size.
- `GgufFile::tensor_data` exposes a raw view when byte size is known.
- `GgufFile::load_f32_tensor` converts GGUF F32, IEEE F16, BF16, and Q4_0 payloads into Ember-owned F32 `Tensor` storage. F16 conversion handles normal and subnormal values; BF16 is expanded from its high 16 bits. Both preserve signed zero, infinities, and NaNs.
- Q4_0 uses 32-value blocks, an F16 scale, and 16 bytes of packed low/high signed nibbles per block. The parser validates the fastest dimension per row, total block byte size, and payload bounds; the decoder rejects non-finite block scales and preserves signed scales.
- `qwen2::load_gguf_model` validates `general.architecture=qwen2`, required architecture metadata, tensor names, ranks, GGUF fastest-first dimensions, supported tensor types, and optional projection biases. It preflights the complete tensor descriptor set before decoding any model weights, then converts supported payloads to Ember-owned F32 matrices/vectors. Missing tensors, wrong dimensions, unsupported dtypes, and invalid metadata fail explicitly. Tied embeddings are used when `output.weight` is absent; an untied output matrix is loaded when present.
- The loader currently has synthetic-fixture coverage only. A published Qwen2 GGUF checkpoint has not yet been loaded or compared against reference logits. Other quantized block formats and sharded GGUF files remain unsupported.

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

- The combined Qwen2 checkpoint loader and text-generation path are covered with a tiny synthetic GGUF fixture, not a published checkpoint. A real Qwen2 GGUF model has not yet been loaded or compared against reference logits. The experimental CLI does not apply a chat template or provide model download/management.
- GGUF support includes v3 little-endian metadata/descriptors, F32/F16/BF16/Q4_0 conversion, and a strict Qwen2 metadata/tensor mapping loader. Other quantized block types and sharded files are not decoded.
- The tokenizer is currently limited to the GPT-2 byte-level BPE plus Qwen2 pre-tokenizer metadata contract. SentencePiece/Unigram, Llama-specific, WordPiece, and other tokenizer families are not supported.
- Graph execution is eager and stores intermediate tensors; no memory planner, graph optimizer, operator fusion, batching, or multithreading exists.
- No SIMD specialization, GPU backend, model registry/downloader, CLI, API, SDK, or browser-based Web UI exists. The optional Web UI is planned and specified in [WEB_UI.md](WEB_UI.md); it is not an MVP prerequisite.
- Ember can load a synthetic Qwen2 GGUF fixture and generate token IDs from synthetic weights, but a published checkpoint has not been tested end to end. The loader and generation path are not yet proven against a real model. MVP acceptance criteria are not met.

## Next task

Validate the first **published real Qwen2 GGUF checkpoint**:

1. Choose a small, license-compatible Qwen2 GGUF export and record its repository revision, filename, checksum, and license.
2. Run the combined checkpoint loader against the real file and fix any metadata, tokenizer, tensor-name, or dimension assumptions that do not match the actual export.
3. Compare Ember logits against a trustworthy reference using identical token IDs and positions. Check embedding orientation, Q/K/V/O matrices, RoPE, RMSNorm, GQA, MLP, final norm, and tied output weights.
4. Record numerical tolerances and add a documented opt-in real-model validation command. Do not commit large model weights or redistribute them without license permission.
5. Once real-model correctness is established, add CLI model inspection and interactive chat, then the localhost HTTP API. The optional browser UI depends on that API. CUDA remains after CPU correctness.

The MVP is not complete until a real supported model can be loaded and generate a coherent response through Ember's own engine.
