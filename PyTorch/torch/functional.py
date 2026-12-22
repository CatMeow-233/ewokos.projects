"""torch.nn.functional subset (inference)."""

import _torch


def relu(input, inplace=False):
    r = input.relu()
    if inplace:
        input.copy_(r)
        return input
    return r


def gelu(input, approximate="none"):
    """Deviation: always the tanh approximation (matches the KUDA kernel)."""
    return input.gelu()


def silu(input, inplace=False):
    r = input.silu()
    if inplace:
        input.copy_(r)
        return input
    return r


def softmax(input, dim=-1, dtype=None):
    return _torch.softmax(input, dim)


def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    return _torch.layer_norm(input, normalized_shape, weight, bias, eps)


def rms_norm(input, normalized_shape, weight=None, eps=1e-5):
    if isinstance(normalized_shape, int):
        cols = normalized_shape
    else:
        cols = 1
        for s in normalized_shape:
            cols *= s
    if weight is None:
        from . import ones
        weight = ones(cols)
    return _torch.rms_norm(input, weight, eps)


def linear(input, weight, bias=None):
    return _torch.linear(input, weight, bias)