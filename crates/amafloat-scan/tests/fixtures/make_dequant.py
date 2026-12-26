"""Reference weights of quant.gguf, by ggml's own Python package.

uv run --with gguf tests/fixtures/make_dequant.py
"""

import json
from pathlib import Path

import gguf
from gguf.quants import dequantize

here = Path(__file__).parent
out = {}
for t in gguf.GGUFReader(here / "quant.gguf").tensors:
    try:
        w = dequantize(t.data, t.tensor_type).reshape(-1)
    except NotImplementedError:
        continue
    # Every 7th weight: all lanes and sub-blocks come up, the file stays small.
    out.setdefault(t.tensor_type.name, {"tensor": t.name, "weights": [float(x) if abs(x) < 1e30 else None for x in w[:1024:7]]})
(here / "quant.dequant.json").write_text(json.dumps(out) + "\n")
print({k: len(v["weights"]) for k, v in out.items()})
