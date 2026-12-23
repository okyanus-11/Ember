# ADR 0003: Qwen2 byte-level BPE tokenizer

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

The first target tokenizer needs to be selected from an actual GGUF metadata
contract, not from a vague claim that one tokenizer implementation supports
every model family. The GGUF metadata identifies tokenizer model, pre-tokenizer,
vocabulary, token types, BPE merges, and special-token IDs.

Qwen2 GGUF exports use the GPT-2 byte-level BPE vocabulary together with the
Qwen2 pre-tokenizer. The reference pattern and NFC normalization behavior are
documented in the Hugging Face Transformers Qwen2 tokenizer implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/tokenization_qwen2.py

The GGUF metadata contract is documented at:
https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

## Decision

Implement the first tokenizer as Ember-owned GPT-2 byte-level BPE with the
Qwen2 pre-tokenizer. Accept only GGUF metadata where:

- tokenizer.ggml.model is gpt2.
- tokenizer.ggml.pre is qwen2.
- tokenizer.ggml.tokens is a string array.
- tokenizer.ggml.merges, when present, is a string array of ordered pairs.
- tokenizer.ggml.token_type, when present, has one int32/uint32 entry per token.

Ember implements vocabulary lookup, the reversible byte-to-Unicode alphabet,
BPE merge ranking, special-token segmentation, token ID handling, byte
fallback handling, and decoding itself.

ICU is used only for Unicode NFC normalization. PCRE2 is used only to execute
the Unicode-aware Qwen2 pre-tokenization regular expression. Neither library
performs BPE or model inference. Both are ordinary system libraries, not
inference runtimes.

## Scope and limitations

- This increment supports the Qwen2 GPT-2 BPE metadata variant only.
- SentencePiece/Unigram, Llama, WordPiece, and other tokenizer families are not
  claimed as supported.
- It does not implement model chat-template rendering.
- It does not imply that the transformer architecture or model weights can
  already be loaded for end-to-end generation.
- Unknown-token and byte-fallback behavior is explicit and validated.
