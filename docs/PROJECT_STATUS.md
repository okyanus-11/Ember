# Ember — Project Status

**Last updated:** 2026-12-27  
**Repository:** https://github.com/okyanus-11/Ember  
**Primary branch:** **main**  
**Current state:** Ember 1.0 is a complete local Qwen2 runtime: own C++20 CPU engine (tensors, GGUF parsing/dequantization, tokenizer, KV-cached generation, sampling), model pull/list/rm, terminal chat, and a loopback HTTP server with web UI and OpenAI-style API. The published Qwen2.5-0.5B-Instruct Q4_0 checkpoint has been validated logit-by-logit against an independent float64 reference and a development llama.cpp oracle on F32 weights (see [REAL_MODEL_VALIDATION.md](REAL_MODEL_VALIDATION.md)); other checkpoints/quantizations, SDKs, and GPU backends remain unimplemented.

## Latest session: reference-logit validation (2026-12-27)

This section supersedes the older notes below.

- Validated the published Qwen2.5-0.5B-Instruct Q4_0 checkpoint (SHA-256 `7671c0c3…af6ed`, see [REAL_MODEL_VALIDATION.md](REAL_MODEL_VALIDATION.md)): per-layer hidden states and logits match the committed independent float64 NumPy reference (`tests/reference/`, opt-in CTest `ember_reference_validation`) with max logit difference 8.1e-5 over 8 tokens and 5.8e-5 over 64 tokens, argmax agreement everywhere; prefill and incremental logits were bit-identical. A development-only llama.cpp oracle on F32-dequantized weights agrees to 7.0e-5, and a 40-token greedy rollout from fixed prompt ids produced identical token ids in both engines. The larger gap against llama.cpp on the Q4_0 file is its Q8_0 activation quantization and F16 KV cache, not an Ember error.
- Fixed during validation: tokenizer no longer NFC-normalizes input (matches reference byte-level BPE on all 12 probe strings; ICU dependency dropped); loader/decoder now honor explicit `qwen2.attention.head_dim` metadata.
- Tests: 7 CTest targets (engine 87 cases incl. a non-identity golden decoder-layer test, tokenizer 14, loader 3 incl. wide-head fixture, generation, runtime, e2e, opt-in reference validation). Full suite passes locally and under ASan/UBSan.
- Open: Ember license choice, lower-memory native quantized compute (weights currently expand to F32), validation of further checkpoints/quantizations.

## Latest session: 1.0.0 (2026-12-27)

Superseded by the reference-logit validation section above.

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
- [x] End-to-end CPU text generation from a real published GGUF model (Qwen2.5-0.5B-Instruct Q4_0; logits validated, see REAL_MODEL_VALIDATION.md)
- [x] Q4_0 block size calculation, per-row alignment validation, and F32 dequantization
- [x] Qwen2 GGUF metadata and tensor-name mapping for F32/F16/BF16/Q4_0 tensors
- [ ] Additional quantized formats beyond Q4_0/Q8_0 (K-quants not implemented)
- [x] Minimal native CLI for Qwen2 GGUF inspection and raw-prompt greedy completion
- [x] Model registry/downloader (`ember pull/list/rm` for the verified checkpoint) and native CLI
- [x] Local OpenAI-style HTTP API (`ember serve`); SDKs not implemented
- [x] Optional browser-based Web UI served by `ember serve`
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
- The Qwen2 tokenizer implements the reversible byte-to-Unicode mapping, ranked BPE merges, special-token segmentation, byte fallback, and decoding. Input bytes are encoded without Unicode normalization, matching reference byte-level BPE (composed and decomposed spellings tokenize differently, as in HF/llama.cpp). PCRE2 provides the Unicode-aware pre-tokenizer regex and is not an inference runtime.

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
- The loader is covered by synthetic fixtures and by the validated published checkpoint (see REAL_MODEL_VALIDATION.md). Other quantized block formats and sharded GGUF files remain unsupported.

## Engineering decisions and constraints

- Ember must implement its own tensors, operators, graph execution, model loading, tokenization, sampling, CPU kernels, and future GPU kernels.
- No llama.cpp, ggml, Ollama runtime, PyTorch, TensorFlow, ONNX Runtime, MLX, Triton, NumPy, or equivalent third-party inference/tensor runtime may be used in the production inference path.
- C++20 and CMake are accepted for the native core; see [ADR 0001](decisions/0001-core-language.md).
- The initial tensor is contiguous row-major F32 with an owning `std::vector<float>`; see [ADR 0002](decisions/0002-tensor-storage.md).
- The first architecture target is the Qwen2 decoder-only family; the reference configuration is Qwen2.5-0.5B-Instruct. See [ADR 0004](decisions/0004-qwen2-architecture.md).
- The scalar CPU backend remains the correctness reference.
- The tokenizer's PCRE2 dependency provides Unicode primitives only; BPE is implemented in Ember.
- GitHub Actions initializes a SHA-256 Git worktree before fetching this repository.
- CUDA remains deferred until CPU correctness and a stable backend boundary exist.

## Validation

**Current local verification (2026-12-27):** `ctest` passes all 7 targets
(engine, tokenizer, Qwen2 loader, generation, runtime, end-to-end, and the
opt-in reference validation when `EMBER_REFERENCE_MODEL` is set; it skips
cleanly without a model). The same suite passes under ASan/UBSan. Test
executables: engine 87 cases, tokenizer 14, Qwen2 loader 3, generation 5,
runtime 3, plus the Python end-to-end smoke test and the reference
comparison. Earlier GCC/Clang GitHub Actions results (85 engine + 13
tokenizer cases at that time) are superseded by the counts above; see git
history. Real-checkpoint evidence (logit/hidden-state tolerances, oracle
versions, token sequences) is recorded in REAL_MODEL_VALIDATION.md.

## Known limitations

- Only one published checkpoint (Qwen2.5-0.5B-Instruct Q4_0) has been validated end to end; see REAL_MODEL_VALIDATION.md for its evidence and scope. Other checkpoints, sizes, and quantizations (including K-quants) are unvalidated or unsupported.
- GGUF support includes v3 little-endian metadata/descriptors and F32/F16/BF16/Q4_0/Q8_0 conversion into F32 tensors. F16/BF16 payloads are covered by synthetic unit tests only (no real F16/BF16 file has been run). Sharded GGUF files are not decoded.
- Weights are expanded to F32 in memory (RAM use is several times the file size); there are no native quantized kernels yet.
- The tokenizer is limited to the GPT-2 byte-level BPE plus Qwen2 pre-tokenizer contract, without Unicode normalization (matching reference tokenizers). SentencePiece/Unigram, Llama-specific, WordPiece, and other tokenizer families are not supported.
- Graph execution is eager and stores intermediate tensors; no memory planner, graph optimizer, operator fusion, or batching exists.
- CPU only: no GPU backend, no SDKs. Chat uses Ember's built-in ChatML layout, not arbitrary GGUF chat templates (tool calls unsupported). The HTTP API is loopback-only with no authentication.
- MVP acceptance criteria are not all met: among other things the Ember license is still undecided and only one real checkpoint is validated.

## Next task

Real-checkpoint validation for Qwen2.5-0.5B-Instruct Q4_0 is complete
(see REAL_MODEL_VALIDATION.md). The next smallest meaningful tasks:

1. Decide and record Ember's own code license.
2. Add native quantized compute (at least Q4_0 matmul without F32
   expansion) behind the existing F32 reference path, with golden tests
   against the validated logits.
3. Validate further published checkpoints/quantizations with the
   reference harness (e.g. an F16/BF16 file and a larger Qwen2), recording
   evidence per checkpoint.
4. Keep CUDA behind CPU correctness; do not commit model weights.

