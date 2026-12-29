"""Public extension API for model loaders and weight/LoRA adapters.

Adapters receive immutable weight descriptions, never the scheduler's entries. GPU
layout and checkpoint encoding stay private to AmaFloat. Adapter-owned state belongs
in the adapter, rather than on ``CompressedModel``.
"""

from dataclasses import dataclass
from functools import wraps

import torch

from ._amaf import DTYPES
from ._lora import Branch as LoraBranch, add_branches as add_lora_branches
from ._model import (
    BLOB_PREFIX, EXC_IDX_PREFIX, EXC_VAL_PREFIX, META_KEY, SRC_DTYPE,
    _Factor as LoraFactor,
)


@dataclass(frozen=True)
class WeightInfo:
    """Logical weight metadata; ``wrapper`` is the adapter supplied to ``set_wrap``.

    ``tied`` contains (name, module) pairs sharing this weight. ``source_dtype`` is
    its original dtype; ``dtype`` is the current decoder output dtype.
    """

    name: str
    module: object
    shape: tuple
    stride: tuple
    numel: int
    dtype: object
    source_dtype: object
    source_encoding: str
    tied: tuple
    wrapper: object

    def modules(self):
        return (self.module,) + tuple(m for _, m in self.tied)


def _weight_info(entry):
    return WeightInfo(entry.name, entry.module, tuple(entry.shape), tuple(entry.stride),
                      entry.n, entry.dtype, SRC_DTYPE[entry.src], entry.src,
                      tuple(entry.tied), entry.wrap)


def weight_transform(callback):
    """Adapt ``callback(WeightInfo, decoded_tensor)`` for ``set_weight_transform``
    or the ``transform`` option of ``set_factors``. Modify the tensor in place.
    """
    @wraps(callback)
    def transform(entry, tensor):
        return callback(_weight_info(entry), tensor)
    return transform


class CompressedCheckpoint:
    """Inspect a saved compressed model and read its ordinary tensors on the CPU."""

    def __init__(self, path):
        self.path = str(path)

    def empty_state(self):
        """Original state dict as meta tensors, including tied compressed weights."""
        import json
        from safetensors import safe_open

        with safe_open(self.path, framework="pt", device="cpu") as f:
            metadata = json.loads(f.metadata()[META_KEY])
            result = {k: torch.empty(f.get_slice(k).get_shape(), dtype=DTYPES[f.get_slice(k).get_dtype()], device="meta")
                      for k in f.keys() if not k.startswith((BLOB_PREFIX, EXC_IDX_PREFIX, EXC_VAL_PREFIX))}
        for name, md in metadata.items():
            for tied in (name, *md.get("tied", ())):
                key = (tied + "." if tied else "") + "weight"
                result[key] = torch.empty(md["shape"], dtype=SRC_DTYPE[md.get("src", "bf16")], device="meta")
        return result

    def state(self):
        """Only ordinary tensors; compressed weights are loaded by ``amafloat.load``."""
        from safetensors import safe_open

        with safe_open(self.path, framework="pt", device="cpu") as f:
            return {k: f.get_tensor(k) for k in f.keys()
                    if not k.startswith((BLOB_PREFIX, EXC_IDX_PREFIX, EXC_VAL_PREFIX))}


__all__ = ["CompressedCheckpoint", "LoraBranch", "LoraFactor", "WeightInfo",
           "add_lora_branches", "weight_transform"]
