"""Fixed-weight two-layer MLP + LayerNorm forward, checked against
hand-computed expected values (pure Python math, no torch involved).

Runs on CPU and, when available, on KUDA; both must match the reference.
Installed to site-packages/torch/examples/mlp.py by projects/PyTorch.
"""

import math
import sys

import torch
from torch import nn


def ref_forward(x, gamma, beta, w1, b1, w2, b2, eps=1e-5):
    """Reference: LayerNorm -> Linear+ReLU -> Linear, plain Python."""
    out = []
    for row in x:
        n = len(row)
        mean = sum(row) / n
        var = sum((v - mean) ** 2 for v in row) / n
        inv = 1.0 / math.sqrt(var + eps)
        normed = [(row[i] - mean) * inv * gamma[i] + beta[i]
                  for i in range(n)]
        hidden = []
        for j in range(len(w1)):
            acc = b1[j] + sum(w1[j][i] * normed[i] for i in range(n))
            hidden.append(acc if acc > 0.0 else 0.0)  # ReLU
        logits = [b2[k] + sum(w2[k][j] * hidden[j]
                              for j in range(len(hidden)))
                  for k in range(len(w2))]
        out.append(logits)
    return out


def main():
    torch.manual_seed(0)

    x = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    gamma = [1.0, 0.5, 2.0]
    beta = [0.0, 1.0, -1.0]
    w1 = [[1.0, 0.0, -1.0], [0.0, 1.0, 0.0],
          [1.0, 1.0, 1.0], [0.5, -0.5, 0.0]]
    b1 = [0.5, -1.0, 0.0, 0.25]
    w2 = [[1.0, -1.0, 0.5, 0.0], [0.0, 2.0, -0.5, 1.0]]
    b2 = [0.1, -0.2]

    model = nn.Sequential(
        nn.LayerNorm(3),
        nn.Linear(3, 4),
        nn.ReLU(),
        nn.Linear(4, 2),
    )
    model.eval()
    # Overwrite the random init with the fixed weights via state_dict.
    sd = {
        "0.weight": torch.tensor(gamma),
        "0.bias": torch.tensor(beta),
        "1.weight": torch.tensor(w1),
        "1.bias": torch.tensor(b1),
        "3.weight": torch.tensor(w2),
        "3.bias": torch.tensor(b2),
    }
    model.load_state_dict(sd)

    expected = ref_forward(x, gamma, beta, w1, b1, w2, b2)
    xt = torch.tensor(x)

    failures = 0
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("kuda")
        print("kuda device:", torch.cuda.get_device_name())

    for dev in devices:
        model.to(dev)
        y = model(xt.to(dev))
        got = y.tolist()
        ok = True
        for r in range(2):
            for c in range(2):
                if abs(got[r][c] - expected[r][c]) > 1e-4:
                    ok = False
                    print("FAIL %s [%d][%d]: got %.6f want %.6f"
                          % (dev, r, c, got[r][c], expected[r][c]))
        # softmax over the logits must sum to 1 per row
        probs = torch.softmax(y, dim=-1).tolist()
        for r in range(2):
            if abs(sum(probs[r]) - 1.0) > 1e-5:
                ok = False
                print("FAIL %s softmax row %d sums to %.6f"
                      % (dev, r, sum(probs[r])))
        print("%s: logits=%s %s" % (dev, got, "OK" if ok else "FAILED"))
        if not ok:
            failures += 1

    print("mlp demo: %s" % ("PASS" if failures == 0 else "FAIL"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())