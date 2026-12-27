# Ember

Local Qwen2 inference with an Ember-owned C++20 CPU engine: tensors, GGUF parsing, tokenizer, model execution and sampling are implemented here, with no llama.cpp, ggml or ML framework in the production path.

## Install (Linux)

Needs CMake 3.20+, a C++20 compiler with OpenMP, PCRE2 and pkg-config. `ember pull` also uses `curl` and `sha256sum`.

~~~sh
sudo pacman -S --needed cmake gcc pcre2 pkgconf curl          # Arch
sudo apt-get install cmake build-essential libpcre2-dev pkg-config curl  # Ubuntu

cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
sudo cmake --install build      # optional: puts `ember` on your PATH
~~~

The build is tuned for the CPU it runs on. Add `-DEMBER_NATIVE=OFF` to build a binary for other machines.

## Use

~~~sh
ember pull qwen2.5-0.5b         # about 410 MiB, checksum-verified, resumable
ember chat qwen2.5-0.5b         # terminal chat; /new starts over, /exit quits
ember serve qwen2.5-0.5b        # web UI + local APIs at http://127.0.0.1:11434
ember run qwen2.5-0.5b "The capital of France is"
ember list
ember rm qwen2.5-0.5b
~~~

A path to a `.gguf` file works wherever a model name does. Run `ember help` for options.

## API

`ember serve` uses Ollama's default local port (`127.0.0.1:11434`) and provides an Ollama-style API subset: `GET /api/version`, `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `POST /api/generate`, and `POST /api/chat`. Generation and chat support NDJSON streaming, `stream: false`, and common sampling options (`num_predict`, `temperature`, `top_k`, `top_p`, `seed`, `repeat_penalty`, and `stop`, including options nested under `options`). It also provides OpenAI-style `GET /v1/models` and `POST /v1/chat/completions`:

~~~sh
curl http://127.0.0.1:11434/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
~~~

The server listens on loopback only, rejects other hosts and web origins, and runs one generation at a time. It has no authentication: any local program can use it.

## Scope and limits

- Model execution is currently limited to the Qwen2 architecture and its Qwen2 BPE tokenizer. This is not yet equivalent to Ollama's broad architecture/model registry.
- GGUF v3 tensor decoding includes F32/F16/BF16, integer I8/I16/I32/I64, FP8 E4M3, Q1_0/Q2_0, Q4_0/Q4_1, Q5_0/Q5_1, Q8_0/Q8_1, Q2_K through Q8_K, IQ4_NL/IQ4_XS, TQ1_0/TQ2_0/PTQ1_0, MXFP4 and NVFP4. GGUF type IDs with recognized layouts but no decoder (including several IQ formats) fail explicitly. No sharded GGUF support yet.
- Only Qwen2.5-0.5B-Instruct Q4_0 has been validated as a real checkpoint. Other architecture/checkpoint/quantization combinations require end-to-end validation.
- CPU only. Quantized weights are expanded to F32 in memory; native low-bit matmul and GPU backends are not implemented.
- Chat uses the Qwen2.5 ChatML layout, not arbitrary GGUF templates. The Ollama-style API accepts model names, streaming, stop strings and common sampling options, but the full Ollama model-management API, tool calling and embeddings endpoints are not included.
- A 0.5B model is small: expect factual mistakes and odd answers.
- Windows and non-GGUF model containers such as SafeTensors are not supported yet.

## Development: reference validation

With Python 3 and NumPy (development only; never a runtime dependency)
and a downloaded checkpoint, compare Ember against the independent
float64 reference in `tests/reference/`:

~~~sh
EMBER_REFERENCE_MODEL=path/to/qwen2.5-0.5b-instruct-q4_0.gguf \
  ctest --test-dir build -R ember_reference_validation --output-on-failure
~~~

See [PROJECT_STATUS.md](docs/PROJECT_STATUS.md) and [HANDOFF.md](HANDOFF.md).
