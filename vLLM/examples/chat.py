"""Chat demo for the vLLM subset (LLM.chat over the arch chat template).

Usage: python3 chat.py MODEL [--device cpu|kuda] [--max-tokens N]
GGUF models render through libllmtok's templates (llama3/mistral/ChatML
by arch); HF models fall back to ChatML.  Installed to
site-packages/vllm/examples/chat.py by projects/vLLM.
"""

import sys

from vllm import LLM, SamplingParams


def main(argv):
    device = "cpu"
    max_tokens = 32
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
        print("usage: python3 chat.py MODEL [--device cpu|kuda] "
              "[--max-tokens N]")
        return 1
    llm = LLM(args[0], device=device)
    # keep it tiny: the llama3 template (GGUF arch=llama) is verbose and
    # the bundled test fixture only has a 128-token context
    messages = [
        {"role": "user", "content": "Hi?"},
    ]
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    for out in llm.chat(messages, params):
        print(out.outputs[0].text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))