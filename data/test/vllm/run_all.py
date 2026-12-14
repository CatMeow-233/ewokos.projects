"""EwokOS vLLM subset (projects/vLLM) - guest test suite runner.

Run inside the guest:
    /bin/python3 /data/test/vllm/run_all.py

Discovers every test_*.py next to this file and runs them in-process
(no fork/subprocess needed).  Exit code 0 = all pass.  The suite covers
the paged block manager, continuous-batching scheduler, sampler, the
GGUF/HF/npz loaders + tokenizers, and end-to-end generate on both the
cpu and kuda devices against a pure-Python reference forward.

Skipped wholesale when the vllm package or the torch/_vllm extensions are
not installed (e.g. a python build without the PyTorch/vLLM projects
built).  On the guest the KUDA CPU-sim backend is always present, so
the cpu<->kuda equivalence tests run there too.
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

try:
    import torch          # noqa: F401  (the pure-Python package over _torch)
    import _vllm          # noqa: F401  (the GGUF/tokenizer bridge)
    import vllm           # noqa: F401  (the pure-Python package)
    HAVE_VLLM = True
except ImportError:
    HAVE_VLLM = False

if __name__ == "__main__":
    if not HAVE_VLLM:
        print("vllm/torch/_vllm not installed - skipping vLLM suite")
        sys.exit(0)
    suite = unittest.defaultTestLoader.discover(HERE, pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)