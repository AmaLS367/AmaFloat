"""Reading `.amaf` containers (`amafloat compress`), one tensor at a time, and modifying them."""
import json

import torch

from . import _amafloat as _C

DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
          "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
          "BOOL": torch.bool, "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2}


def _path(p):
    return None if p is None else str(p)


def _specs(mods):
    """Modifications as `[kind:]path[@scale]`; (path, scale) pairs are accepted too."""
    if isinstance(mods, str) or not hasattr(mods, "__iter__"):
        mods = [mods]
    elif isinstance(mods, tuple) and len(mods) == 2 and isinstance(mods[1], (int, float)):
        mods = [mods]
    return [f"{m[0]}@{float(m[1])!r}" if isinstance(m, tuple) else str(m) for m in mods]


def merge(model, out, mods=(), overlay=None, device="auto", copy=False, verify=True):
    """Write the `.amaf` model `model` (a file or a directory of shards) to `out` with
    modifications applied, without unpacking it. `model` is only read.

    `mods`, in the order they apply: `"path"`, `"path@0.8"` or `("path", 0.8)` for LoRA, rsLoRA, DoRA,
    IA3 and Heretic files, `"delta:path"` and `"replace:path"` for whole tensors. Whatever does not fit
    the model is an error. Files without changes are hard links unless `copy`."""
    changed, kept, written, seconds = _C.merge(str(model), str(out), _specs(mods), _path(overlay), device, copy, verify)
    return {"changed": changed, "kept": kept, "bytes_written": written, "seconds": seconds}


def create_overlay(model, path, mods, link=False):
    """Keep modifications of `model` in the new directory `path`, for `AmafFile(..., overlay=path)` and
    `amafloat run --overlay`. With `link` the files stay where they are instead of being copied."""
    _C.create_overlay(str(model), str(path), _specs(mods), link)


class AmafFile:
    """The tensors of the safetensors file an `.amaf` file was made from. `metadata` is that
    file's `__metadata__` (or None).

    `mods` and `overlay` (a directory made by `create_overlay`) change what `tensor` returns, not
    the file; see `merge`. If the file is one shard, `model` is the directory of all of them."""

    def __init__(self, path, overlay=None, mods=(), model=None, device="auto"):
        self._file = _C.AmafFile(str(path), _path(overlay), _specs(mods), _path(model), device)
        header = json.loads(self._file.header())
        self.metadata = header.pop("__metadata__", None)
        self._info = {k: (v["dtype"], tuple(v["shape"])) for k, v in header.items()}
        self._index = {k: i for i, k in enumerate(self._file.names())}

    def keys(self):
        return list(self._index)

    def _new(self, name, device):
        dtype, shape = self._info[name]
        if dtype not in DTYPES:
            raise ValueError(f"{name}: unsupported dtype {dtype}")
        return torch.empty(shape, dtype=DTYPES[dtype], device=device)

    def empty(self, name):
        """The tensor's shape and dtype as a meta tensor (nothing is decoded)."""
        return self._new(name, "meta")

    def tensor(self, name):
        """Decode one tensor into host memory."""
        t = self._new(name, "cpu")
        self._file.decode(self._index[name], t.data_ptr(), t.numel() * t.element_size())
        return t
