# Real Qwen2 GGUF Validation

**Status: validated for the checkpoint below (2026-12-27).** Ember's
per-layer hidden states and logits agree with an independent float64
reference implementation, and with a development-only llama.cpp oracle
run on F32 weights, to within float32 rounding. This validates exactly
one checkpoint; it is not a claim about other models or quantizations.

## Selected checkpoint

- Repository: [Qwen/Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF)
- Repository revision (from the download URL in `tools/models.cpp`): `9217f5d`
- File: `qwen2.5-0.5b-instruct-q4_0.gguf`, 428,730,208 bytes
- SHA-256: `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`
  (verified locally with `sha256sum`; `ember pull` checks the same digest)
- License shown by the model repository: Apache-2.0 (Ember's own code
  license is a separate, still-open decision)
- GGUF metadata: `qwen2`, 24 layers, embedding length 896, feed-forward
  length 4864, 14 attention heads, 2 KV heads, RoPE freq base 1e6,
  RMSNorm epsilon 1e-6, context length 32768; no `qwen2.attention.head_dim`
  key (head dimension is the derived 896/14 = 64)
- Tensors: 291 total — 121 F32, 169 Q4_0, 1 Q8_0 (`output.weight`);
  no `output.bias` tensor. Tokenizer vocabulary 151,936, matching the
  embedding matrix. No model bytes are stored in this repository.

## How it was validated

Two independent references, both development-only oracles: neither is
linked into, or required by, the Ember runtime.

1. **NumPy float64 reference (committed).** `tests/reference/qwen2_numpy_reference.py`
   parses the GGUF itself, dequantizes every payload type to float64,
   and runs the full Qwen2 forward pass. `ember_logit_dump` (built only
   under `BUILD_TESTING`) dumps Ember's embedding output, the hidden
   state after every decoder layer, and the logits from both the
   prefill and the incremental KV-cached paths.
   `tests/reference/compare_logits.py` checks every tensor elementwise
   with `|ember - reference| <= 1e-3 + 1e-5 * |reference|` and requires
   exact argmax agreement on every position.
2. **llama.cpp oracle (not committed).** A small throwaway program
   linked against a local llama.cpp build (ggml commit `5e01c729d`)
   fed identical token ids and dumped logits. On the original Q4_0
   file its logits differ from Ember's by ~0.09 on average. Root cause,
   verified by toggling one factor at a time: ggml's Q4_0 kernels
   quantize activations to Q8_0 blocks, and its default KV cache is
   F16 (switching only the KV cache to F32 still leaves a ~0.09 mean
   gap from activation quantization). On an F32-dequantized copy of the
   same weights with an F32 KV cache and flash attention disabled,
   llama.cpp and Ember agree to float32 rounding (below). The Q4_0-file
   gap is therefore llama.cpp's quantized-kernel numerics, not an
   Ember error; Ember dequantizes weights to exact F32 values first.

### Token sequences exercised

- 8 tokens (the harness default): `9707,1879,151643,31015,3444,9707,100,200`
- 64 tokens: `id[i] = (i*3707 + 123) mod 151000` for `i` in 0..63
  (RoPE positions 0..63, attention over longer prefixes)
- Greedy rollout: prompt ids `785,6722,315,9625,374`
  ("The capital of France is") generated for 40 steps on the F32
  weights by both Ember and the llama.cpp oracle — **all 40 token ids
  identical**. (The stock `llama-completion` app wraps prompts in a
  ChatML template, so it cannot be used for raw-completion rollouts;
  the oracle program above feeds raw token ids instead.)

### Results

| Comparison | Sequence | Max \|Δlogits\| | Argmax |
|---|---|---:|---|
| Ember vs NumPy float64 | 8 tokens | 8.1e-5 | 8/8 |
| Ember vs NumPy float64 | 64 tokens | 5.8e-5 | 64/64 |
| Ember vs llama.cpp (F32 weights) | 8 tokens | 7.0e-5 | 8/8 |
| Ember vs llama.cpp (F32 weights) | 64 tokens | 4.9e-5 | 64/64 |

- Per-layer hidden states match the NumPy reference at every layer
  (worst element 6.5e-4 where the reference value itself is ~1600,
  i.e. one float32 ulp at that magnitude; worst tolerance ratio 0.31
  of the allowed bound).
- Prefill and incremental-KV logits were bit-identical on both
  sequences in the tested build.
- Tokenizer: Ember's encoding was compared with llama.cpp's tokenizer
  on 12 strings (ASCII, whitespace, ChatML specials, Turkish/accented
  text, emoji, code, numbers/contractions, repeated text). After the
  fix below, all 12 produce identical token ids.

## Issues found and fixed during validation

1. **Unicode normalization (fixed).** Ember NFC-normalized input
   before BPE; reference byte-level tokenizers do not. Decomposed text
   (e.g. `e` + combining acute) tokenized differently from llama.cpp.
   NFC normalization was removed (which also dropped the ICU
   dependency), with a regression test; the 12-string probe above now
   matches llama.cpp exactly.
2. **Explicit head dimension (fixed).** The loader always derived
   `head_dim = hidden / heads` and ignored `qwen2.attention.head_dim`
   metadata. A GGUF whose head dimension differs from that quotient
   was rejected by shape validation. The loader and decoder now honor
   the metadata (derived when absent), covered by a synthetic
   wide-head GGUF fixture test.

No numerical discrepancy was found in Ember's tensor ops, GGUF
dequantization (F32/F16/BF16/Q4_0/Q8_0 paths exercised by the real
checkpoint except F16/BF16 payloads, which are covered by synthetic
unit tests), RoPE, GQA, RMSNorm, MLP, or LM head:
the remaining differences are float32 rounding/summation order.

## Reproduce

~~~sh
cmake -S . -B build && cmake --build build --parallel
EMBER_REFERENCE_MODEL=path/to/qwen2.5-0.5b-instruct-q4_0.gguf \
  ctest --test-dir build -R ember_reference_validation --output-on-failure
~~~

Requires Python 3 with NumPy (development only). Override the token
sequence with `EMBER_REFERENCE_IDS=id,id,...`. Without a model the
test is skipped. The llama.cpp oracle steps are not committed; they
are a one-off external check and must never become a runtime dependency.

## Not verified

- Any other checkpoint, architecture variant, or quantization
  (K-quants, larger Qwen2 sizes, F16/BF16 files) — synthetic fixtures only.
- Sampling distributions beyond greedy argmax agreement.
- Chat-template equivalence for tool calls or templates other than
  Ember's built-in ChatML layout.
- GPU execution (none exists).
