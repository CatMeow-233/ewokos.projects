"""Offline generate demo for the vLLM subset.

Usage: python3 generate.py MODEL [--device cpu|kuda] [--max-tokens N]
MODEL is a .gguf file, an HF directory (config.json + model.safetensors)
or a .npz fixture with a config.json sidecar (scripts/make_fixtures.py).
Installed to site-packages/vllm/examples/generate.py by projects/vLLM.
"""

import sys

from vllm import LLM, SamplingParams


def main(argv):
    device = "cpu"
    max_tokens = 16
    args = []
    i = 0
    while i < len(argv):
        if argv[i] == "--device":
            device = argv[i + 1]
            i += 2
        elif argv[i] == "--max-tokens":
            max_tokens = int(argv[i + 1])
            i += 2
        else:
            args.append(argv[i])
            i += 1
    if len(args) != 1:
        print("usage: python3 generate.py MODEL [--device cpu|kuda] "
              "[--max-tokens N]")
        return 1
    llm = LLM(args[0], device=device)
    prompts = ["Hello, my name is", "The capital of France is"]
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    for out in llm.generate(prompts, params):
        print("prompt: %r" % out.prompt)
        for c in out.outputs:
            print("  [%d] %r (%s)" % (c.index, c.text, c.finish_reason))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))