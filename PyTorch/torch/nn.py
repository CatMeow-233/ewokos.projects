"""torch.nn subset: forward-only Modules over the _torch core."""

from . import functional as F
from . import Tensor, randn, ones, zeros

# upstream spells it torch.nn.functional; expose the same alias
functional = F


class Module:
    """Minimal nn.Module: parameter registration, to(), state_dict().

    No hooks, no autograd, no buffers distinct from parameters.
    """

    def __init__(self):
        self.training = True
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_modules", {})

    def __setattr__(self, name, value):
        params = self.__dict__.get("_parameters")
        modules = self.__dict__.get("_modules")
        if params is not None:
            if isinstance(value, Tensor):
                params[name] = value
            elif name in params:
                del params[name]
        if modules is not None:
            if isinstance(value, Module):
                modules[name] = value
            elif name in modules:
                del modules[name]
        object.__setattr__(self, name, value)

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def named_parameters(self, prefix=""):
        for name, p in self.__dict__.get("_parameters", {}).items():
            yield prefix + name, p
        for name, m in self.__dict__.get("_modules", {}).items():
            yield from m.named_parameters(prefix + name + ".")

    def parameters(self):
        for _, p in self.named_parameters():
            yield p

    def named_modules(self, prefix=""):
        yield prefix, self
        for name, m in self.__dict__.get("_modules", {}).items():
            yield from m.named_modules(prefix + name + "." if prefix or name
                                       else name)

    def to(self, device):
        for name, p in list(self.__dict__.get("_parameters", {}).items()):
            setattr(self, name, p.to(device))
        for m in self.__dict__.get("_modules", {}).values():
            m.to(device)
        return self

    def cpu(self):
        return self.to("cpu")

    def cuda(self):
        return self.to("kuda")

    def train(self, mode=True):
        self.training = mode
        for m in self.__dict__.get("_modules", {}).values():
            m.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def state_dict(self):
        return dict(self.named_parameters())

    def load_state_dict(self, state_dict, strict=True):
        own = dict(self.named_parameters())
        if strict:
            missing = set(own) - set(state_dict)
            unexpected = set(state_dict) - set(own)
            if missing or unexpected:
                raise RuntimeError(
                    "state_dict mismatch: missing=%s unexpected=%s"
                    % (sorted(missing), sorted(unexpected)))
        for name, p in own.items():
            if name in state_dict:
                src = state_dict[name]
                if p.shape != src.shape:
                    raise RuntimeError("shape mismatch for %s: %s vs %s"
                                       % (name, p.shape, src.shape))
                p.copy_(src)
        return self

    def __repr__(self):
        lines = [self.__class__.__name__ + "("]
        for name, m in self.__dict__.get("_modules", {}).items():
            body = repr(m).replace("\n", "\n  ")
            lines.append("  (%s): %s" % (name, body))
        lines.append(")")
        return "\n".join(lines)


class Linear(Module):
    """y = x @ W^T + b.  Deviation: W ~ randn * in_features**-0.5 (no
    kaiming-uniform; this subset has no uniform RNG)."""

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = randn(out_features, in_features) * \
            (in_features ** -0.5)
        self.bias = zeros(out_features) if bias else None

    def forward(self, input):
        return F.linear(input, self.weight, self.bias)


class ReLU(Module):
    def forward(self, input):
        return F.relu(input)


class GELU(Module):
    def forward(self, input):
        return F.gelu(input)


class SiLU(Module):
    def forward(self, input):
        return F.silu(input)


class LayerNorm(Module):
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        if elementwise_affine:
            self.weight = ones(*self.normalized_shape)
            self.bias = zeros(*self.normalized_shape)
        else:
            self.weight = None
            self.bias = None

    def forward(self, input):
        return F.layer_norm(input, self.normalized_shape,
                            self.weight, self.bias, self.eps)


class RMSNorm(Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.weight = ones(*self.normalized_shape)

    def forward(self, input):
        return F.rms_norm(input, self.normalized_shape, self.weight, self.eps)


class Flatten(Module):
    def __init__(self, start_dim=1, end_dim=-1):
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, input):
        return input.flatten(self.start_dim, self.end_dim)


class Sequential(Module):
    def __init__(self, *modules):
        super().__init__()
        for i, m in enumerate(modules):
            setattr(self, str(i), m)

    def forward(self, input):
        for m in self.__dict__["_modules"].values():
            input = m(input)
        return input

    def __len__(self):
        return len(self.__dict__["_modules"])

    def __getitem__(self, idx):
        mods = list(self.__dict__["_modules"].values())
        return mods[idx]