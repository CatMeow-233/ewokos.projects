"""EwokOS PyTorch subset (projects/PyTorch) - test suite runner.

Run inside the guest:
    /bin/python3 /data/test/pytorch/run_all.py

Discovers every test_*.py next to this file and runs them in-process
(no fork/subprocess needed).  Exit code 0 = all pass.
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(HERE, pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)