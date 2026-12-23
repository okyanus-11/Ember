# Ember — Project Status

**Last updated:** 2026-12-23  
**Repository:** https://github.com/okyanus-11/Ember  
**Primary branch:** `main`  
**Current state:** Planning and handoff committed; implementation has not started.

## Current checkpoint

- [x] Repository created: `okyanus-11/Ember`
- [x] Project identity established: Ember
- [x] Core requirement established: independent, Ember-owned inference engine
- [x] Long-term feature wishlist selected in full by the owner
- [x] Development handoff and feature catalog committed in `HANDOFF.md`
- [ ] C++20 build foundation
- [ ] Automated test foundation
- [ ] F32 CPU tensor core
- [ ] Computation graph
- [ ] GGUF parser
- [ ] Tokenizer
- [ ] First transformer architecture
- [ ] End-to-end CPU inference
- [ ] CLI and API
- [ ] MVP acceptance criteria satisfied

## Current commit

`d6e2bf6148f2ea256d7f904c53d93595da7e99d165f2e65ba69b4a93151a18aa` — `docs: add Ember development handoff and master feature roadmap`

## Decisions already established

- Ember must implement its own inference engine.
- No llama.cpp, ggml, Ollama runtime, PyTorch, TensorFlow, ONNX Runtime, MLX, Triton, NumPy, or equivalent third-party inference/tensor runtime in the production inference path.
- C++20 is the proposed core language; confirm through a short ADR before substantial implementation.
- Start with a portable F32 CPU reference implementation.
- GGUF is the first model format, parsed by Ember's own code.
- CUDA is the first planned custom GPU backend, but only after CPU correctness.
- Python may be used for CLI, model management, API serving, tooling, and SDKs; inference math remains in the native Ember engine.
- All features in Section 6 of `HANDOFF.md` are desired long-term features, not MVP requirements.

## Next task

Inspect the repository, then establish the minimal C++20/CMake project and test harness for Ember's own F32 CPU tensor core. Implement a first simple tensor operation with correctness tests. Do not begin with the GUI, model downloader, API server, or CUDA.

## Validation status

No implementation tests have been run yet because the repository contains no implementation. Do not report CI or tests as passing until they have actually been configured and run.
