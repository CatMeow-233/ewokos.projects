# llm — GGUF LLM inference + OpenAI-compatible API

Local large-model inference stack, replacing the earlier model-specific
`projects/qwen` / `projects/llama`. Compute is dispatched through **KUDA**
(`projects/kuda`) to the GA10B GPU (orin.nano via gpud); the same C sources
also build on a host with `-DLLM_HOST -DKUDA_SIM` for protocol-level
verification.

| Directory | Content |
|---|---|
| `libs/gguf` | GGUF model file parsing |
| `libs/tok` | Tokenizer |
| `libs/engine` | **libllm**: generic inference engine; picks the architecture variant from `general.architecture` (llama / mistral / qwen2 / qwen3 / gemma / gemma2 / gemma4 / phi3 / qwen35, the hybrid gated delta net model, with MTP drafting: `LLM_SPEC=mtp`) |
| `bin/llm` | CLI: interactive chat by default (multi-turn history, streaming output); `-s` starts the OpenAI HTTP service (`--port`, default 8080); also `--gen/--raw/--selftest/--turn/--prof` |
| `bin/llm_server` | Standalone HTTP service: `/v1/models`, `/v1/chat/completions`, `/v1/completions`, both SSE streaming and non-streaming |
| `scripts` | Host build / selftest / OpenAI API test scripts |
| `docs` | [handover.md](docs/handover.md) handover document (architecture table, on-board status, performance) |

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

The top-level Makefile orders `bin` after `libs` (gguf -> tok -> engine).

## Running

Requires a GGUF model file; supported architectures and chat templates
are detailed in the handover document, section 2.