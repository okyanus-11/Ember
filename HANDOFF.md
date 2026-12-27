# Ember — Project Handoff

> **Purpose:** This document is the source of truth for continuing Ember development in a new ChatGPT conversation. Read it before changing code.
>
> **Repository:** https://github.com/okyanus-11/Ember  
> **Owner:** `okyanus-11`  
> **Default branch:** `main`  
> **Project name:** Ember  
> **Status at handoff update (2026-12-27):** Ember 1.0 has a tested prefill and incremental Qwen2 forward path, a transactional per-layer KV cache, sampling, a Qwen2 tokenizer (byte-level BPE without Unicode normalization, matching reference tokenizers), GGUF v3 parsing with F32/F16/BF16/Q4_0/Q8_0 conversion to F32, model pull/list/rm, terminal chat, and a loopback HTTP server with web UI and OpenAI-style API. The published Qwen2.5-0.5B-Instruct Q4_0 checkpoint (SHA-256 `7671c0c3…af6ed`) has been validated: per-layer hidden states and logits match an independent float64 NumPy reference and a development llama.cpp oracle on F32 weights to float32 rounding (max logit difference ~8e-5); see `docs/REAL_MODEL_VALIDATION.md`. SDKs and GPU backends remain future work, as do other checkpoints/quantizations and native quantized compute.

---

## 1. Mission

Build **Ember**, an open-source, local-first AI runtime and model-management platform with an **independently implemented inference engine**.

Ember is not an Ollama frontend, an Ollama fork, a llama.cpp wrapper, or a rebranding of an existing runtime. The project must implement its own model execution stack: tensor representation and operations, computation graph, graph execution, model loading, transformer architecture implementations, tokenizer integration, sampling, memory management, and hardware compute backends.

The long-term goal is a capable, cross-platform system for downloading, inspecting, configuring, and running local AI models, with a CLI, a documented local HTTP API, SDKs, and an **optional browser-based Web UI built with HTML, CSS, and JavaScript**. The Web UI is a client of Ember's public API, not a separate inference implementation. It must not be required to use the engine or CLI. A desktop-native GUI remains a separate possible future feature. See [the Web UI specification](docs/WEB_UI.md).

## 2. Non-negotiable engineering rules

1. **No llama.cpp or ggml in the runtime.** Do not link against, vendor, wrap, shell out to, or depend on llama.cpp, ggml, llama-cpp-python, Ollama, or another third-party inference engine.
2. **Implement Ember's inference engine ourselves.** This includes tensor operations, computation graph and execution, CPU kernels, model architecture execution, sampling, KV cache, memory scheduling, and eventually GPU kernels/backends.
3. **No substitute tensor/inference framework in the production inference path.** Do not use PyTorch, TensorFlow, ONNX Runtime, MLX, Triton, NumPy, or similar libraries to perform Ember's actual model inference. They may only be used as optional development-time reference or test oracles when clearly isolated and never required at runtime.
4. **Use platform APIs, not someone else's inference engine.** C++ standard library, compilers, CMake, OS APIs, CUDA Toolkit/driver APIs, Vulkan APIs, and Metal APIs are acceptable enabling tools. They do not replace Ember's compute implementation.
5. **Read format specifications and implement parsers.** GGUF is the first target format. Do not quietly add an external GGUF runtime/parser dependency. Libraries for ordinary HTTP, CLI, configuration, logging, tests, packaging, and API serving are allowed.
6. **CPU-first, GPU-second.** First build a simple, correct, portable CPU reference implementation. Optimize it only after correctness is tested. Then add custom CUDA kernels; later consider Vulkan, Metal, ROCm, and other backends.
7. **Start with a narrow, testable vertical slice.** Do not try to implement every feature before the first working model. The complete wishlist is the long-term direction, not the MVP gate.
8. **Correctness before speed.** Compare tensor operations and model outputs against trusted reference results in development tests. Document numerical tolerances.
9. **No fake compatibility claims.** Advertise an API or model architecture as supported only after compatibility tests pass.
10. **No unsafe shortcuts.** Treat model files and remote repository metadata as untrusted input. Validate bounds, dimensions, offsets, paths, tensor sizes, and allocations.
11. **Keep changes focused and tested.** Do not make cosmetic or unrelated commits to create the appearance of progress.
12. **Preserve user work.** Inspect the repository before modifying it. Never overwrite or delete existing work without understanding it.
13. **Keep the project open and reproducible.** Pin important development dependencies, document build steps, and provide reproducible tests and benchmarks.
14. **Respect licensing.** Ember's code license is not a license to redistribute model weights. Track upstream model licenses and third-party notices.

## 3. Recommended initial technical direction

C++20 is accepted for the inference core through ADR 0001. The remaining technical choices below are current defaults, not irreversible commitments; record material changes in an Architecture Decision Record (ADR) with reasoning.

### Core engine
- **Language:** C++20 for the inference engine and performance-critical compute code (accepted; see `docs/decisions/0001-core-language.md`).
- **Build system:** CMake.
- **Testing:** GoogleTest or Catch2 for C++ unit tests; Python pytest for Python-layer tests.
- **Formatting/static checks:** clang-format, clang-tidy, and Ruff for Python.
- **Initial numerical type:** F32 reference path. The current GGUF reader converts F16, BF16, Q4_0, and Q8_0 payloads into F32; native low-precision compute and additional quantization kernels remain future work.
- **First platform:** Linux, with Arch Linux as the developer's first test environment.
- **First model format:** GGUF, parsed by Ember's own code.
- **First backend:** Ember CPU backend, initially scalar and portable; later SIMD-specialized kernels.
- **First architecture:** the Qwen2 decoder-only family, with Qwen2.5-0.5B-Instruct as the reference configuration. See [ADR 0004](docs/decisions/0004-qwen2-architecture.md). This is a development target, not a compatibility claim.
- **GPU direction:** custom CUDA backend first, after CPU correctness; do not depend on PyTorch/Triton for production kernels.

### Management and interfaces
- **Python:** acceptable for CLI, model discovery/download orchestration, API service, tooling, and SDKs. Python must call Ember's native core; it must not perform the inference math.
- **CLI:** Typer is a reasonable choice.
- **API:** FastAPI is a reasonable choice for the management/API layer.
- **Metadata database:** SQLite.
- **Model discovery/download:** Hugging Face Hub APIs; ordinary HTTP/client libraries are allowed. Pin repository revisions and verify downloaded files.
- **Public API goals:** OpenAI-compatible first; Ollama-compatible endpoints later, only to the degree tested.
- **Packaging:** Python package and Linux installation first; Arch package/AUR after a reproducible installation works.

### Developer's initial test machine
- Dell Vostro 16 5630.
- Intel Core i7-1360P.
- 16 GB RAM.
- NVIDIA RTX 2050 with 4 GB VRAM.
- Arch Linux.
- Use CPU-only tests as the baseline and CUDA tests where the local toolchain permits. Do not assume a model will fit in VRAM; measure and report resource use.

## 4. Proposed architecture boundaries

Keep the engine independent from management and interfaces.

```text
Ember/
├── engine/                 # C++ inference engine; fully Ember-implemented
│   ├── tensor/             # Tensor storage, shapes, strides, dtypes
│   ├── ops/                # Mathematical operators
│   ├── graph/              # Computation graph and executor
│   ├── memory/             # Allocators, arenas, KV cache
│   ├── model/              # Model structures and architecture execution
│   ├── formats/            # GGUF and future format parsers
│   ├── tokenizer/          # Tokenizer implementations
│   ├── sampling/           # Decoding and samplers
│   ├── backends/
│   │   ├── cpu/            # Scalar reference and SIMD kernels
│   │   └── cuda/           # Future custom CUDA kernels
│   └── runtime/            # Model lifecycle and inference sessions
├── bindings/               # C ABI / Python bindings to the native engine
├── python/
│   └── ember/              # CLI, API, downloads, registry, configuration
├── web/                    # optional static HTML/CSS/JavaScript frontend
├── tests/
│   ├── engine/
│   ├── formats/
│   ├── models/
│   ├── api/
│   └── fixtures/
├── benchmarks/
├── docs/
│   ├── architecture/
│   ├── decisions/
│   ├── development/
│   └── user/
├── scripts/
├── CMakeLists.txt
├── pyproject.toml
├── README.md
├── LICENSE
├── CONTRIBUTING.md
├── SECURITY.md
└── HANDOFF.md
```

This is a suggested starting layout. Do not create empty folders for every future feature. Add modules as they become useful.

## 5. Build sequence — do not skip the foundations

### Phase 0 — Repository and design foundation
- Inspect the repository and confirm its branch, files, license, and Git state.
- Establish a clean project structure and build instructions.
- Write the initial README and development guide.
- Add CMake, C++ test framework, formatting, static analysis, and CI.
- Write ADRs for language, tensor layout, graph model, ownership/memory strategy, supported architecture, and GGUF scope.
- Define a small set of acceptance tests before implementation.

### Phase 1 — Tensor core and CPU reference
- Implement tensor dtype, shape, strides, storage, and bounds validation.
- Implement allocation and ownership rules.
- Implement basic F32 operators: elementwise arithmetic, reductions, transpose/reshape, matrix multiplication, softmax, normalization, and activation functions.
- Start with simple scalar CPU kernels.
- Add numerical and shape tests for every operator, including edge cases.
- Add a minimal benchmark harness.
- Do not proceed on the assumption that an operator works; make its tests pass.

### Phase 2 — Computation graph
- Define graph nodes, inputs, outputs, and operation registration.
- Implement graph construction, validation, execution, and error propagation.
- Add reusable buffers / memory planning where appropriate.
- Add operator scheduling and only then simple graph optimizations.
- Keep a straightforward reference execution path for testing optimized paths.

### Phase 3 — GGUF parser and tokenizer
- Implement a bounds-checked GGUF reader from the format specification.
- Parse metadata, tensor descriptors, dimensions, offsets, alignment, and supported tensor types.
- Validate malformed, truncated, oversized, and adversarial inputs.
- Implement memory-mapped or streamed weight access after the safe basic parser works.
- Implement tokenizer metadata/vocabulary loading and decoding/encoding needed for the first selected model.
- Keep format parsing separate from architecture execution.

### Phase 4 — First transformer architecture
- Select and document one decoder-only transformer architecture.
- Implement its layers using Ember operators: embeddings, normalization, positional encoding, attention, feed-forward blocks, residual paths, and output projection.
- Implement prompt processing and autoregressive single-token decoding.
- Implement a basic KV cache.
- Implement greedy decoding first, then temperature/top-k/top-p and stop conditions.
- Load one small, explicitly identified GGUF test model.
- Produce a real end-to-end response entirely through Ember's engine.
- Compare outputs/logits to an isolated reference implementation where practical, documenting precision and acceptable numerical differences.

### Phase 5 — Runtime and CLI
- Implement model registry and manifests with repository, revision, filename, checksum, license metadata, architecture, quantization, and runtime settings.
- Implement safe downloads, progress, resume, and checksum verification.
- Implement model import/list/show/remove.
- Implement model aliases and profiles.
- Implement interactive terminal chat and streaming.
- Implement process lifecycle, logs, and diagnostics.
- Add `ember doctor` and useful failure messages.

### Phase 6 — API
- Implement a native Ember API layer around the engine.
- Add OpenAI-compatible `/v1/models` and `/v1/chat/completions`, including streaming.
- Add validation, cancellation, health checks, and consistent errors.
- Default to localhost binding.
- Add other endpoints only when implemented and tested.

### Phase 6.5 — Optional browser-based Web UI
- Build a lightweight optional frontend using HTML, CSS, and JavaScript.
- Serve its static assets through Ember's local HTTP service.
- Communicate only through Ember's documented public API; do not place inference logic in the frontend.
- Provide chat, model-library/management, generation settings, runtime/hardware monitoring, logs, and API information as corresponding backend capabilities become available.
- Support streamed responses, cancellation, visible errors, and multiple chat sessions.
- Keep the feature optional; CLI and engine operation must not depend on frontend assets.
- Bind to localhost by default; require explicit secure configuration for remote access.
- Add tests for asset serving, API integration, streaming, cancellation, and failure handling.
- Document launch commands and configuration after CLI/API semantics are finalized.
- See [docs/WEB_UI.md](docs/WEB_UI.md) for the feature specification.

### Phase 7 — Correctness, performance, and quantization
- Add F16/BF16 support where appropriate.
- Implement quantized formats incrementally, with dedicated decode and compute tests.
- Add SIMD CPU kernels while retaining scalar reference kernels.
- Add KV cache optimizations and memory planning.
- Establish reproducible benchmarks for load time, prompt processing, time to first token, tokens/second, RAM, and VRAM.
- Compare against external engines only as benchmark baselines, never as Ember runtime dependencies.

### Phase 8 — Custom GPU compute
- Design a backend interface based on Ember's own tensor and graph abstractions.
- Implement CUDA device memory management and kernels directly using CUDA APIs.
- Validate each kernel against the CPU reference path.
- Add GPU selection, offloading, profiling, and hybrid CPU/GPU execution.
- Consider Vulkan, Metal, and ROCm after a stable backend design exists.

### Phase 9 — Broader compatibility and release
- Expand architectures and quantization formats systematically.
- Add tested Ollama-compatible endpoints.
- Add embeddings and other model capabilities.
- Add Windows/macOS packaging and additional backends.
- Implement the optional browser-based Web UI after the runtime and API are stable (see Phase 6.5). A desktop-native GUI and TUI remain separate future considerations.
- Publish release artifacts, signed checksums, docs, examples, and benchmark methodology.

## 6. Complete long-term feature wishlist

**All features below were explicitly selected by the project owner.** Treat every item as a desired eventual capability, not a promise that all items belong in v0.1. Maintain this list and link implementation issues/PRs to it as work proceeds.

### A. Core inference engine
- Custom tensor library
- Custom computation graph engine
- Custom graph executor
- Dynamic tensor shapes
- Static tensor shapes
- CPU reference implementation
- Automatic operation scheduling
- Operator fusion
- Lazy tensor evaluation
- Computation graph optimization
- Custom memory allocator
- Tensor serialization and debugging
- Multi-threaded execution
- Deterministic inference mode
- Numerical precision testing

### B. Model formats and loading
- GGUF parser written from scratch
- Safetensors parser written from scratch
- Hugging Face repository integration
- Sharded model support
- Split GGUF file support
- F16 model loading
- BF16 model loading
- F32 model loading
- Quantized weight loading
- Automatic model architecture detection
- Automatic tokenizer detection
- Model metadata inspection
- Model integrity verification
- Memory-mapped weight loading
- Custom model format specification
- Import local model files
- Model conversion tools
- Model format validation

### C. Neural network architectures
- Llama architecture
- Qwen architecture
- Mistral architecture
- Gemma architecture
- Phi architecture
- GPT-NeoX architecture
- Falcon architecture
- DeepSeek architecture
- Mixtral architecture
- Mixture of Experts (MoE)
- Grouped Query Attention (GQA)
- Multi-Head Attention (MHA)
- Multi-Query Attention (MQA)
- Rotary Position Embeddings (RoPE)
- ALiBi positional embeddings
- RMSNorm
- LayerNorm
- SwiGLU
- GELU
- SiLU
- Flash Attention implementation
- Sliding-window attention
- Alternative attention implementations
- Custom architecture plugin interface

### D. Tokenization
- Custom tokenizer engine
- BPE tokenizer
- SentencePiece tokenizer
- Unigram tokenizer
- WordPiece tokenizer
- Byte-level tokenization
- Special token support
- Chat template parser
- Jinja-compatible chat templates
- Custom tokenizer vocabulary loading
- Tokenizer encoding
- Tokenizer decoding
- Token counting
- Batch tokenization
- Tokenizer debugging tools

### E. Tensor operations and mathematics
- Matrix multiplication
- Matrix-vector multiplication
- Vector addition
- Vector multiplication
- Tensor reshaping
- Tensor transposition
- Tensor slicing
- Broadcasting
- Dot products
- Softmax
- Log-softmax
- Layer normalization
- RMS normalization
- Activation functions
- Rotary embeddings operations
- Attention calculations
- Convolution operations
- Reduction operations
- Quantization operations
- Dequantization operations
- Custom mathematical operator API

### F. Quantization engine
- F16 support
- BF16 support
- Q8_0 support
- Q6_K support
- Q5_K support
- Q4_0 support
- Q4_K support
- Q3_K support
- Q2_K support
- IQ quantization support
- INT8 quantization
- INT4 quantization
- FP8 support
- Custom quantization formats
- Quantization conversion tool
- Quantization quality evaluation
- Quantization-aware benchmarks
- Mixed-precision inference
- Dynamic precision selection
- Custom quantized matrix multiplication kernels

### G. CPU compute backend
- Generic CPU backend
- Multi-threaded CPU inference
- AVX2 optimization
- AVX-512 optimization
- FMA optimization
- ARM NEON optimization
- Apple Silicon CPU optimization
- Automatic SIMD detection
- CPU thread configuration
- NUMA awareness
- CPU affinity configuration
- CPU memory bandwidth optimization
- Custom CPU matrix multiplication kernels
- CPU performance profiling
- Fallback implementation for unsupported CPUs

### H. GPU compute backends
- Custom CUDA backend
- Custom CUDA kernels
- Custom Vulkan backend
- Custom Vulkan compute shaders
- Custom Metal backend
- Custom Metal kernels
- Custom ROCm backend
- GPU memory management
- GPU matrix multiplication kernels
- GPU quantization kernels
- GPU attention kernels
- GPU tensor operations
- CPU/GPU hybrid inference
- Automatic GPU selection
- Multi-GPU inference
- Tensor parallelism
- GPU layer offloading
- GPU memory monitoring
- GPU compute profiling
- GPU backend plugin interface

### I. Memory and inference management
- KV cache implementation
- Paged KV cache
- KV cache quantization
- KV cache memory optimization
- Memory-mapped model weights
- CPU RAM offloading
- GPU VRAM offloading
- Automatic memory estimation
- Memory fragmentation management
- Dynamic memory allocation
- Context window management
- Context shifting
- Automatic memory cleanup
- Memory usage monitoring
- Model loading optimization
- Model unloading
- Multiple loaded models
- Model swapping
- Inference process management
- Request batching
- Continuous batching
- Concurrent inference
- Inference queue management
- Idle model unloading

### J. Text generation and decoding
- Greedy decoding
- Temperature sampling
- Top-k sampling
- Top-p sampling
- Min-p sampling
- Typical sampling
- Repetition penalty
- Frequency penalty
- Presence penalty
- Mirostat sampling
- Random seed configuration
- Maximum token limits
- Stop sequences
- Streaming token generation
- JSON-constrained generation
- Grammar-constrained generation
- Tool calling
- Speculative decoding
- Draft model support
- Logits inspection
- Token probability output
- Custom sampler plugins
- Cancellation during generation

### K. Model management and discovery
- Hugging Face model search
- GGUF file selection
- Quantization filters
- Model size filters
- Architecture filters
- Model license inspection
- Model descriptions and metadata
- Download progress
- Resumable downloads
- Download queue
- Model aliases
- Model profiles
- Model version tracking
- Model repository history
- Local model imports
- Model deletion
- Duplicate file detection
- Shared model storage
- Model backups
- Model export
- Automatic model recommendations
- Hardware-based model recommendations
- Community model catalog
- Model comparison
- Model storage analytics

### L. API and integrations
- Native Ember API
- OpenAI-compatible API
- Ollama-compatible API
- Chat completions endpoint
- Text completions endpoint
- Streaming API
- Embeddings API
- Model listing API
- Model information API
- Runtime status API
- Model download API
- Model management API
- Request cancellation API
- Function calling API
- Structured output API
- API authentication
- API rate limiting
- Python SDK
- JavaScript SDK
- WebSocket streaming
- REST API documentation
- API versioning
- Remote API access

### M. CLI, TUI and GUI
- ember search
- ember pull
- ember run
- ember list
- ember show
- ember stop
- ember rm
- ember import
- ember serve
- ember ps
- ember doctor
- ember hardware
- ember benchmark
- ember logs
- ember update
- Interactive terminal chat
- Terminal streaming output
- CLI autocomplete
- Interactive model selector
- Terminal user interface
- Desktop graphical interface
- Optional browser-based Web UI using HTML, CSS, and JavaScript
- Locally served frontend backed exclusively by Ember's public API
- Browser chat with streaming, multiple sessions, and cancellation
- Model library, download manager, and model controls
- Generation settings and runtime configuration
- CPU/RAM/GPU/VRAM and inference monitoring when supported by the backend
- Runtime logs, diagnostics, and API documentation view
- Loopback-only default hosting with explicitly secured remote access
- Model library interface
- Chat interface
- Hardware monitoring dashboard
- Download manager interface
- Configuration editor
- Benchmark visualization
- Light/dark themes
- Multiple chat sessions
- Desktop notifications

### N. Hardware intelligence and optimization
- CPU identification
- RAM detection
- GPU identification
- VRAM detection
- CUDA availability detection
- Hardware compatibility checks
- Model memory estimates
- VRAM usage estimates
- Recommended quantization
- Recommended context length
- Recommended GPU layers
- Automatic thread selection
- Automatic backend selection
- Real-time CPU monitoring
- Real-time RAM monitoring
- Real-time GPU monitoring
- Real-time VRAM monitoring
- Power usage monitoring
- Thermal monitoring
- Hardware benchmark suite
- Performance recommendations
- Resource usage limits

### O. Benchmarking and diagnostics
- Tokens-per-second measurements
- Time-to-first-token measurements
- Model loading benchmarks
- Prompt processing benchmarks
- Memory benchmarks
- VRAM benchmarks
- CPU benchmarks
- GPU benchmarks
- Benchmark history
- Compare different backends
- Compare quantizations
- Compare model configurations
- Export benchmark reports
- Reproducible benchmark mode
- Runtime diagnostic reports
- Dependency diagnostics
- Backend diagnostics
- Model corruption detection
- Performance profiler
- Numerical accuracy tests
- Regression benchmarks

### P. Security and privacy
- Localhost-only API by default
- No telemetry by default
- Explicit opt-in telemetry
- API key authentication
- Secure remote access
- Safe model path validation
- Download integrity verification
- Hugging Face token protection
- Sensitive log redaction
- Process resource limits
- Request size limits
- Dependency vulnerability monitoring
- Security audit tooling
- No automatic execution of downloaded code
- License inspection
- Security disclosure process

### Q. Developer ecosystem and extensibility
- Backend plugin system
- Custom architecture plugins
- Custom tensor operators
- Custom sampler plugins
- Custom tokenizers
- Custom model formats
- Custom model sources
- Runtime lifecycle hooks
- Python extension interface
- JavaScript extension interface
- Plugin registry
- Plugin documentation
- Developer debugging tools
- Custom middleware
- Event system
- Docker integration
- Systemd integration
- External application integrations
- Example projects
- Third-party SDKs

### R. Distribution and publishing
- PyPI distribution
- uv installation support
- Arch Linux package
- AUR package
- Ubuntu/Debian packages
- Fedora packages
- Windows installer
- macOS installer
- Docker images
- Automatic update checker
- Version management
- Release checksums
- Signed release artifacts
- Automated GitHub releases
- GitHub Actions CI/CD
- Automated changelog
- Clean uninstallation
- Installation diagnostics
- Offline installation support
- Cross-platform packaging

### S. Testing and documentation
- Unit testing suite
- Integration testing suite
- Inference correctness tests
- Tensor operation tests
- Tokenizer tests
- Model loading tests
- API tests
- CPU-only CI
- GPU integration testing
- Cross-platform CI
- Static type checking
- Code coverage reports
- Dependency auditing
- Architecture documentation
- Installation guide
- CLI documentation
- API documentation
- Model development guide
- Contribution guidelines
- Security policy
- Issue templates
- Release notes
- Public roadmap

### T. Advanced and experimental features
- Vision-language models
- Image input
- Image embeddings
- Audio input
- Speech recognition
- Text-to-speech
- Audio generation
- Video understanding
- Multimodal inference
- Embedding model runtime
- Reranking model runtime
- Diffusion model support
- Image generation
- Retrieval-augmented generation integrations
- Built-in vector database integration
- Long-context optimizations
- Distributed inference
- Network model sharing
- Remote inference workers
- Model fine-tuning integrations
- LoRA adapter loading
- Multiple LoRA adapters
- Adapter switching
- Model merging tools
- On-device inference for ARM
- Power-efficient inference mode
- Research-oriented tensor debugging
- Custom neural network architectures
- Experimental inference algorithms
- Training-from-scratch research tools

## 7. First MVP definition

The first public version must be small enough to finish and substantial enough to prove Ember is real.

**MVP acceptance criteria:**
1. A clean checkout builds on the documented Linux environment.
2. Ember's own C++ tensor core passes unit and numerical correctness tests.
3. Ember's own computation graph can execute the required operations.
4. Ember's own GGUF reader safely reads a supported GGUF fixture and rejects malformed input.
5. One explicitly documented decoder-only architecture is implemented by Ember.
6. A small supported GGUF model can be loaded and run entirely through Ember's CPU backend.
7. Ember generates a coherent response using its own tokenizer/model execution/sampler path.
8. Basic CLI commands can inspect and run the model.
9. No prohibited third-party inference engine or tensor runtime is used in production.
10. README documents limitations, build steps, tests, and exact supported model architecture/format.

Do not claim MVP completion until each criterion has test evidence.

## 8. Repository and Git workflow

- Work in **this repository only**: `okyanus-11/Ember`.
- Use `main` as the primary branch unless a justified feature branch is useful.
- Check `git status`, current branch, recent commits, and existing files before each work session.
- Never force-push or discard uncommitted user changes.
- Make focused commits with descriptive messages.
- Keep CI green. Fix the underlying issue instead of suppressing tests. This repository uses Git's SHA-256 object format; GitHub Actions must initialize its worktree with `git init --object-format=sha256` before fetching (see `.github/workflows/ci.yml`).
- Add tests with each meaningful implementation.
- Update documentation when commands, interfaces, or supported functionality change.
- Track substantial features as GitHub issues or a clearly maintained roadmap.
- Do not mark a feature complete based only on a stub, placeholder, or untested code.
- Do not add dependencies without explaining why they are allowed and what role they serve.
- Keep inference engine boundaries enforceable in code review and CI.

Suggested first files: `CMakeLists.txt`, `README.md`, `LICENSE` (after license decision), `.gitignore`, `.clang-format`, `.clang-tidy`, `pyproject.toml` (only if Python tooling is introduced), `docs/architecture/overview.md`, `docs/decisions/0001-core-language.md`, and the initial engine test suite.

## 9. Work-continuity protocol for future chats

The owner wants development to continue through implementation, not stop after another planning document. Follow this protocol:

1. At the beginning of every new Ember session, read this file and inspect the live GitHub repository. The repository is the source of truth; conversation memory is not a substitute.
2. Check open issues, recent commits, the working tree, tests, and CI before choosing the next task.
3. Identify the **next smallest meaningful implementation task** from the roadmap. Then actually implement it, test it, and document it. Do not produce another broad plan instead of coding unless a genuine blocker requires a design decision.
4. Work in coherent increments. Prefer a tested vertical slice over broad stubs.
5. At the end of every session, update `docs/PROJECT_STATUS.md` with: completed work, current commit, tests run and results, known issues, exact next task, and any decisions that must be preserved. Update this handoff if core constraints or architecture change.
6. Do not claim something is implemented unless it exists in the repository and has appropriate test evidence.
7. If context, tool availability, or session limits prevent further work, leave a precise checkpoint and stop honestly. Never pretend to be working in the background.
8. Do not abandon the project because it is large. Reduce the next task to a manageable increment and continue from the recorded checkpoint in the next session.
9. Do not tell the owner the project is finished until the agreed release acceptance criteria and relevant tests are satisfied.
10. Do not promise uninterrupted, infinite, or background execution. A new chat must be started by the owner; this file makes that transition resumable.

## 10. Exact instruction to the next ChatGPT session

You are continuing development of **Ember** in the repository `https://github.com/okyanus-11/Ember`.

Read `HANDOFF.md` completely, inspect the current repository and Git state, and read `docs/PROJECT_STATUS.md` if it exists. Respect every non-negotiable rule, especially that Ember must have its own inference engine and must not use llama.cpp, ggml, Ollama, PyTorch, TensorFlow, ONNX Runtime, MLX, Triton, NumPy, or another third-party inference/tensor runtime in its production inference path.

Do not stop at planning. Select the next smallest meaningful task, implement it in the repository, add tests, run the tests, fix failures, and commit coherent working changes. Keep the project status and handoff current. If a task is too large, break it down and complete the first useful increment. Be honest about blockers and never claim untested work is complete.

**Immediate next task:** reference-logit validation for Qwen2.5-0.5B-Instruct Q4_0 is complete (see `docs/REAL_MODEL_VALIDATION.md`); do not redo it, and do not generalize its evidence to other checkpoints. Next, in order: (1) decide Ember's own code license; (2) add native quantized compute (at least Q4_0 matmul without F32 expansion) behind the F32 reference path, checking against the validated logits; (3) validate further published checkpoints/quantizations with `tests/reference/compare_logits.py`, recording evidence per checkpoint in `docs/REAL_MODEL_VALIDATION.md`. The loader now honors explicit `qwen2.attention.head_dim` metadata, and the tokenizer encodes bytes without Unicode normalization (ICU is no longer a dependency). Keep CUDA behind CPU correctness.
