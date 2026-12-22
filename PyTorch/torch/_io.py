"""torch.save / torch.load — npz subset, NOT the PyTorch pickle format.

A saved file is an uncompressed zip of .npy members (little-endian '<f4'
or '<i8', C order).  A dict of tensors maps to one member per key; a bare
tensor is stored under the key "tensor" and returned as a tensor again.
No numpy dependency: headers are parsed with ast.literal_eval.
"""

import ast
import struct
import zipfile

import _torch


_MAGIC = b"\x93NUMPY"


def _npy_bytes(t):
    descr = "<i8" if t.dtype == _torch.int64 else "<f4"
    header = "{'descr': '%s', 'fortran_order': False, 'shape': %s, }" % (
        descr, repr(tuple(t.shape)))
    # v1.0 header: pad with spaces so 10 + len(header) is a multiple of 64,
    # terminated by a newline.
    pad = 64 - (10 + len(header) + 1) % 64
    header = header + " " * pad + "\n"
    return (_MAGIC + bytes((1, 0)) + struct.pack("<H", len(header))
            + header.encode("latin1") + t._bytes())


def _parse_npy(data):
    if data[:6] != _MAGIC:
        raise ValueError("not a .npy member")
    if data[6] != 1:
        raise ValueError("unsupported .npy version %d" % data[6])
    hlen = struct.unpack("<H", data[8:10])[0]
    hdr = ast.literal_eval(data[10:10 + hlen].decode("latin1"))
    if hdr["fortran_order"]:
        raise ValueError("fortran_order .npy not supported")
    descr = hdr["descr"]
    if descr == "<f4":
        dtype = _torch.float32
    elif descr == "<i8":
        dtype = _torch.int64
    else:
        raise ValueError("unsupported dtype %r (only '<f4'/'<i8')" % descr)
    payload = data[10 + hlen:]
    t = _torch.frombuffer(payload, dtype)
    shape = tuple(hdr["shape"])
    if shape != t.shape:
        t = t.reshape(shape)
    return t


def save(obj, f):
    """Save a Tensor or a dict of Tensors as an npz file (path or file)."""
    if isinstance(obj, _torch.Tensor):
        entries = {"tensor": obj}
    elif isinstance(obj, dict):
        entries = obj
    else:
        raise TypeError("save expects a Tensor or a dict of Tensors")
    for k, t in entries.items():
        if not isinstance(t, _torch.Tensor):
            raise TypeError("save: value for %r is not a Tensor" % k)
    with zipfile.ZipFile(f, "w", zipfile.ZIP_STORED) as z:
        for k, t in entries.items():
            z.writestr(k + ".npy", _npy_bytes(t))


def load(f, map_location=None):
    """Load an npz written by save().  map_location is accepted and ignored
    (tensors always materialize on the host; tag with .to(device))."""
    out = {}
    with zipfile.ZipFile(f, "r") as z:
        for name in z.namelist():
            if name.endswith(".npy"):
                out[name[:-4]] = _parse_npy(z.read(name))
    if list(out) == ["tensor"]:
        return out["tensor"]
    return out