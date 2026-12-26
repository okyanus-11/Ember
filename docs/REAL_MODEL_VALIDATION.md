# Real Qwen2 GGUF Validation

**Status: not yet run against a published checkpoint.**

## Selected checkpoint

- Repository: [Qwen/Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF)
- License shown by the model repository: Apache-2.0
- Target file: `qwen2.5-0.5b-instruct-q4_0.gguf`
- Published file size shown by Hugging Face: approximately 429 MB
- Architecture: Qwen2
- Reason for selecting Q4_0: Ember currently converts F32, F16, BF16, and Q4_0 payloads into Ember-owned F32 tensors. Q4_K_M and other K-quant formats are not implemented.

This checkpoint is a test target, not a compatibility claim. No real checkpoint bytes are stored in this repository.

## Required validation record

Before calling the checkpoint supported, record:

- Exact repository revision/commit.
- Exact filename.
- SHA-256 of the downloaded file.
- GGUF metadata values observed by Ember.
- Tensor count and type distribution.
- Whether every tensor name and shape maps successfully.
- Tokenizer vocabulary size and special-token IDs.
- Reference implementation/version used only as a development oracle.
- Token IDs, positions, numerical tolerances, and per-stage comparison results.

## Current CLI entry point

After building Ember, the experimental native CLI can inspect or run the selected checkpoint:

~~~sh
./build/ember inspect qwen2.5-0.5b-instruct-q4_0.gguf
./build/ember run qwen2.5-0.5b-instruct-q4_0.gguf "Explain what a tensor is." --max-new-tokens 64
~~~

The current CLI uses raw-prompt completion; it does not yet apply the model's chat template. A successful CLI build is not proof of real-checkpoint compatibility.

## Validation sequence

1. Parse the GGUF with Ember's own parser.
2. Load model weights and tokenizer through `qwen2::load_checkpoint`.
3. Confirm the tokenizer vocabulary equals the embedding vocabulary.
4. Run a deterministic short prompt through `generate_greedy_text`.
5. Compare intermediate and final logits with a trusted reference using identical token IDs and positions.
6. Investigate any mismatch in matrix orientation, Q/K/V biases, RoPE, RMSNorm, grouped-query attention, MLP, final normalization, or tied embeddings.
7. Run the normal GCC and Clang CI suite after every fix.

Reference libraries may be used only in isolated development tests. They must never become production inference dependencies.

## Current blockers

- A published checkpoint has not yet been downloaded into a validation environment.
- Real-checkpoint tensor-name/type compatibility is unverified.
- Reference-logit comparisons have not been run.
- The chat template is not yet integrated into the text-generation API.

Do not mark the real-model milestone complete until the evidence above is recorded and the model generates through Ember's own engine.
