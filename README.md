# Ember

Local Qwen2 inference with its own engine: tensors, GGUF parsing, tokenizer, model execution and sampling are implemented here, with no llama.cpp, ggml or ML framework.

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
ember serve qwen2.5-0.5b        # web UI at http://127.0.0.1:11435
ember run qwen2.5-0.5b "The capital of France is"
ember list
ember rm qwen2.5-0.5b
~~~

A path to a `.gguf` file works wherever a model name does. Run `ember help` for options.

## API

OpenAI-style `GET /v1/models` and `POST /v1/chat/completions` (with `stream`, `max_tokens`, `temperature`, `top_p`, `seed`):

~~~sh
curl http://127.0.0.1:11435/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
~~~

The server listens on loopback only, rejects other hosts and web origins, and runs one generation at a time. It has no authentication: any local program can use it.

## Scope and limits

- Qwen2-architecture GGUF files with F32, F16, BF16, Q4_0 or Q8_0 tensors. Only Qwen2.5-0.5B-Instruct Q4_0 has been loaded and run.
- For that checkpoint, per-layer hidden states and logits match an independent float64 reference (max logit difference ~8e-5); see [REAL_MODEL_VALIDATION.md](docs/REAL_MODEL_VALIDATION.md). Other checkpoints and quantizations are not yet validated.
- CPU only. Weights are expanded to F32, so RAM use is several times the file size.
- Chat uses the Qwen2.5 ChatML layout, not arbitrary templates.
- A 0.5B model is small: expect factual mistakes and odd answers.
- Not included: GPU backends, other model families, K-quants, Windows.

## Development: reference validation

With Python 3 and NumPy (development only; never a runtime dependency)
and a downloaded checkpoint, compare Ember against the independent
float64 reference in `tests/reference/`:

~~~sh
EMBER_REFERENCE_MODEL=path/to/qwen2.5-0.5b-instruct-q4_0.gguf \
  ctest --test-dir build -R ember_reference_validation --output-on-failure
~~~

See [PROJECT_STATUS.md](docs/PROJECT_STATUS.md) and [HANDOFF.md](HANDOFF.md).
