# ADR 0004: First transformer architecture target

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

Ember needs one concrete decoder-only architecture target so that operators,
tensor layouts, model loading, and numerical tests can be developed against a
real format contract. The existing tokenizer supports the Qwen2 GPT-2 BPE
metadata variant, so choosing a Qwen2-family target keeps the first vertical
slice coherent.

## Decision

The first architecture target is the **Qwen2 decoder-only transformer family**.
The reference configuration is **Qwen2.5-0.5B-Instruct**. Its published
configuration identifies Qwen2ForCausalLM, model_type=qwen2, and the
following dimensions and parameters:

| Parameter | Reference value |
|---|---:|
| Hidden size | 896 |
| Intermediate size | 4864 |
| Transformer layers | 24 |
| Query attention heads | 14 |
| Key/value attention heads | 2 |
| Vocabulary size | 151936 |
| RMSNorm epsilon | 1e-6 |
| RoPE theta | 1,000,000 |
| Maximum position embeddings | 32768 |
| Tied input/output embeddings | Yes |
| Sliding-window attention | Disabled |

The architecture uses grouped-query attention (GQA) and rotary positional
embeddings (RoPE). The MLP activation is SiLU. The official configuration is
available at:
https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json

Architecture-family documentation:
https://huggingface.co/docs/transformers/model_doc/qwen2

## Implementation constraints

- Implement the architecture using Ember-owned tensor operations and CPU
  kernels. External runtimes may be used only as isolated test references,
  never as production inference dependencies.
- Keep operator dimensions generic; do not hard-code the 0.5B dimensions into
  reusable tensor operations.
- Build the architecture from independently testable pieces: normalization,
  RoPE, Q/K/V projection, grouped-query causal attention, output projection,
  SwiGLU MLP, residual paths, and final logits.
- The first complete model-loading path must validate GGUF metadata and tensor
  shapes before allocating model state.
- The published reference configuration uses BF16 weights. Ember's current
  GGUF decoder only loads F32; BF16/F16 and supported quantized decoding must
  be implemented before this reference checkpoint can run directly from a
  typical GGUF export.
- Start with deterministic synthetic F32 weights and tiny test dimensions to
  verify the math before loading a real model.
- Treat chat templates and instruction formatting as separate functionality
  from the base model's forward pass.

## Real GGUF validation target

Use the official [Qwen/Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) repository as the first real-checkpoint validation target. Its model card identifies the architecture as Qwen2 and the license as Apache-2.0. The repository currently lists the file `qwen2.5-0.5b-instruct-q4_0.gguf` at approximately 429 MB. Q4_0 is selected because Ember already decodes Q4_0, F16, BF16, and F32 into its own F32 tensors; Q4_K_M and other K-quants are not supported by Ember yet.

This is a validation target, not a compatibility claim. Before accepting the model:
- Record the exact Hugging Face revision and the downloaded file's SHA-256.
- Confirm every tensor type is supported by Ember and every expected Qwen2 tensor name is present.
- Compare logits with a trustworthy reference implementation in development-only tests.
- Do not commit the model binary or redistribute weights as part of the source repository.

See [REAL_MODEL_VALIDATION.md](../REAL_MODEL_VALIDATION.md) for the validation procedure and current status.

## Consequences

- Qwen2.5-0.5B-Instruct is a reference target, not a claim of current model
  compatibility or support.
- Qwen2-compatible RoPE, GQA, and RMSNorm become explicit architecture
  requirements.
- The first implementation remains a scalar CPU correctness reference.
- CUDA optimization is deferred until the complete CPU path is tested.
