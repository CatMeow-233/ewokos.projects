# evokes.apps
more apps for evokes

Larger standalone projects built by `make projs` (see `Makefile`'s `DIRS`).
Highlights:

- **PyTorch** (`PyTorch/`) — milestone: an inference-first, PyTorch-compatible
  `torch` subset (libtorch.a C core + dlopen'd `_torch` CPython extension +
  pure-Python `torch`/`torch.nn` package) dispatching through KUDA on the
  CPython 3.12 port; guest suite in `data/test/pytorch/`
- **vLLM** (`vLLM/`) — milestone: a vLLM-compatible serving subset on the
  torch subset + KUDA — offline `LLM`/`SamplingParams` engine with
  continuous batching, paged KV blocks (CoW, prefix caching), GGUF/HF/
  npz loading with Q4_K/Q6_K keep-quantized weights, and an
  OpenAI-compatible HTTP server (`python3 -m
  vllm.entrypoints.openai.api_server`, SSE streaming); guest suite in
  `data/test/vllm/`
- **python** (`python/3.12/`) — static CPython 3.12 port; builds the plain
  interpreter + stdlib extensions only. PyTorch/vLLM drive its explicit
  `torch-ext`/`vllm-ext` targets to install `_torch`/`_vllm` as dlopen'd
  extensions into lib-dynload (dependency direction: PyTorch/vLLM → Python)
- **kuda** (`kuda/`) — CUDA-driver-API-compatible compute layer (CPU sim +
  per-machine BSP back ends)
- **llm** (`llm/`) — on-device quantized LLM inference over KUDA
- GPU API stacks (`opengl/`, `vulkan/`, `opencl/`), `sdl2`, `imgui`, `nx11`,
  browser, `lighttpd`, `git`, emulators (`macemu`, `minivmac`, `nesemu`,
  `re3`) and games
