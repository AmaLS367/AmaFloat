"""Reading `.amaf` containers (`amafloat compress`), one tensor at a time."""
import json

import torch

from . import _amafloat as _C

DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
          "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
          "BOOL": torch.bool, "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2}


class AmafFile:
    """The tensors of the safetensors file an `.amaf` file was made from. `metadata` is that
    file's `__metadata__` (or None)."""

    def __init__(self, path):
        self._file = _C.AmafFile(str(path))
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
