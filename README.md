# Ember

Ember is an open-source, local-first AI runtime built around an **independently implemented inference engine**. It is not an Ollama frontend, a llama.cpp wrapper, or a rebranded third-party runtime. The long-term product will offer a CLI, local API, SDKs, and an **optional browser-based Web UI**.

> **Early development:** Ember has a C++20 CPU engine, a tested Qwen2 tokenizer, GGUF v3 parsing with F32/F16/BF16/Q4_0/Q8_0-to-F32 tensor conversion, and a synthetic-weight Qwen2 prefill forward path that returns logits. A Qwen2 GGUF loader maps supported tensors into Ember-owned weights. Incremental decoding, a per-layer KV cache, greedy sampling, and token-ID generation are implemented and tested with synthetic weights/files. A combined checkpoint API now loads the model and tokenizer from one GGUF parse, and tokenizer-aware greedy text generation is implemented. A published checkpoint has not yet been validated. A minimal native CLI now supports model inspection and greedy prompt completion.

## Engineering constraints

- Tensor storage, mathematical operators, graph execution, format parsing, model execution, sampling, and CPU/GPU compute are implemented by Ember.
- No llama.cpp, ggml, Ollama runtime, PyTorch, TensorFlow, ONNX Runtime, MLX, Triton, NumPy, or equivalent third-party inference/tensor runtime is used in the production inference path.
- Development starts with a portable scalar F32 CPU reference implementation. Custom GPU kernels come only after CPU correctness is established.
- GGUF and future model formats are parsed by Ember's own bounds-checked code.

## Requirements

- CMake 3.20 or newer
- A C++20 compiler (GCC 10+, Clang 10+, or a recent MSVC)
- ICU development libraries
- PCRE2 8-bit development library and pkg-config (used by the Qwen2 pre-tokenizer)

On Arch Linux, install the build dependencies with:

~~~sh
sudo pacman -S --needed cmake gcc clang icu pcre2 pkgconf
~~~

On Ubuntu/Debian:

~~~sh
sudo apt-get install cmake build-essential libicu-dev libpcre2-dev pkg-config
~~~

ICU provides Unicode NFC normalization and PCRE2 executes the Qwen2 pre-tokenization pattern. BPE vocabulary lookup, byte mapping, merge ranking, encoding, and decoding are implemented by Ember. No external inference or tensor runtime is required.

## Build

~~~sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
~~~

For a debug build, replace Release with Debug. Set `-DBUILD_TESTING=OFF` to omit the test executable.

## CLI

The native `ember` executable currently provides experimental Qwen2 checkpoint inspection and raw-prompt greedy completion:

~~~sh
./build/ember inspect /path/to/model.gguf
./build/ember run /path/to/model.gguf "Write a short greeting." --max-new-tokens 64
./build/ember chat /path/to/model.gguf --temperature 0.7 --top-p 0.9
~~~

The CLI loads the complete model and tokenizer into memory. Real published-checkpoint compatibility has not yet been verified, `run` is raw completion, while `chat` applies the Qwen2.5 ChatML layout (not a general template engine). Both stream output and accept `--temperature`, `--top-k`, `--top-p` and `--seed`; decoding is greedy by default. BOS is added only when the GGUF sets `tokenizer.ggml.add_bos_token`. Q8_0 tensors are also converted to F32.

## Current engine

- **`ember::Tensor`:** owning, contiguous, row-major F32 storage with checked shapes, scalar/empty tensor semantics, bounds-checked indexing, and `std::span` access.
- **Elementwise addition:** same-shape F32 addition; broadcasting is not yet implemented.
- **Matrix multiplication:** scalar 2D F32 `[M,K] × [K,N] → [M,N]`.
- **Reduction and softmax:** whole-tensor sum and numerically stable 1D softmax with explicit edge-case behavior.
- **Activations:** ReLU, SiLU, and exact GELU.
- **Normalization:** 1D RMSNorm plus last-dimension RMSNorm for rank-1-or-higher activations, with optional shared learned scale weights.
- **Rotary position embeddings:** Qwen2-compatible split-half RoPE for sequence/head tensors, including absolute position offsets.
- **Attention:** scalar causal scaled dot-product attention with grouped-query head sharing and incremental-decoding position offsets.
- **Dense projections:** row-major sequence activations projected with output-by-input weights and optional bias.
- **SwiGLU:** shape-checked SiLU-gated elementwise multiplication for gated feed-forward networks.
- **Qwen2 MLP:** a standalone gate/up/down feed-forward sublayer with optional projection biases.
- **Qwen2 decoder block:** one complete prefill block combining pre-norm attention, causal GQA, RoPE, residual paths, and SwiGLU MLP.
- **Token embeddings:** checked gather from an Ember-owned `[vocabulary_size, hidden_size]` F32 matrix.
- **Qwen2 logits head:** final RMSNorm and vocabulary projection, with tied embeddings supported by reusing the embedding matrix.
- **Qwen2 model forward:** prefill-only stack of decoder blocks, token embeddings, and final vocabulary logits.
- **Tokenizer:** Ember-owned GPT-2 byte-level BPE with the Qwen2 pre-tokenizer, tested against synthetic GGUF metadata fixtures.
- **Computation graph:** topologically ordered nodes for inputs, constants, existing tensor operators, and multiple outputs, executed through Ember's CPU kernels.
- **GGUF v3 parser:** little-endian header, typed metadata and arrays, tensor descriptors, alignment, and bounds validation.
- **GGUF tensor conversion:** validated F32, IEEE F16, BF16, and Q4_0 payloads decode to Ember-owned F32 tensors with shape, row-alignment, and payload-size checks.
- **Qwen2 GGUF loader:** validates Qwen2 architecture metadata and all required tensor descriptors, maps embeddings/attention/MLP/norm weights, handles tied or separate output heads, and preflights shapes before decoding weights. Synthetic fixture tests exercise loading and a forward pass.
- **Incremental Qwen2 decoding:** one-token forward passes append per-layer K/V tensors, use absolute RoPE positions, and attend over cached prefixes. Cache updates are transactional.
- **Greedy generation:** deterministic argmax sampling, lowest-ID tie breaking, finite-logit validation, and optional EOS stopping. The combined checkpoint API connects tokenizer encoding, cached generation, and decoded output text.

## GGUF support boundary

The current reader supports **little-endian GGUF version 3**. It parses metadata and tensor descriptors, validates tensor data ranges, and converts F32, F16, BF16, Q4_0, and Q8_0 payloads into Ember-owned F32 tensors. Q4_0 uses 32-value blocks with strict per-row block alignment and finite F16 scales.

Other quantized block formats and sharded files are not supported. The Qwen2 loader is tested only with a synthetic checkpoint; a published real checkpoint and reference-logit comparison are still required before claiming model compatibility.

## Not implemented yet

- Other tokenizer families such as SentencePiece/Unigram, Llama, and WordPiece
- End-to-end validation with a published GGUF checkpoint
- Model registry/downloader, model lifecycle management, and persistent multi-session runtime
- Additional quantized formats beyond Q4_0 and Q8_0 and optimized CPU kernels
- CUDA/Vulkan/Metal compute backends
- Model downloader/registry, API, and SDKs
- Optional browser-based Web UI (HTML/CSS/JavaScript; planned, not implemented)

## Optional browser interface

An optional local Web UI is a planned product goal. It will use HTML, CSS, and JavaScript, be served by Ember's local HTTP service, and communicate through Ember's public API. It will not contain inference logic and will not be required for CLI or engine use. Planned capabilities include browser chat, model management, generation settings, runtime/hardware monitoring, and logs. It is not implemented and is not an MVP prerequisite. See [the Web UI specification](docs/WEB_UI.md).

The first architecture target is the Qwen2 decoder-only family, using Qwen2.5-0.5B-Instruct as the reference configuration. Synthetic-weight tests cover prefill, incremental KV-cached generation, and tokenizer-aware text generation. The real Qwen2.5-0.5B-Instruct checkpoint is the selected validation target but has not yet been loaded or compared with reference logits; see [ADR 0004](docs/decisions/0004-qwen2-architecture.md) and [the real-model validation procedure](docs/REAL_MODEL_VALIDATION.md).

See [PROJECT_STATUS.md](docs/PROJECT_STATUS.md) for the implementation checkpoint and [HANDOFF.md](HANDOFF.md) for the development constraints and next task.
