"""Writes floats.safetensors: tensors built so that every AmaBits float detector fires.

The expected findings next to it are AmaBits' own output on this file:
  node scripts/scan-patterns.mjs floats.safetensors --depth deep --out report.json
  python3 make_float_safetensors.py --expect report.json
"""
import json, struct, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
H, W = 128, 256


def bf16(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def from_bits(b):
    return (b.astype(np.uint32) << 16).view(np.float32)


def tensors(rng):
    normal = lambda h=H, w=W, s=0.02: (rng.standard_normal((h, w)) * s).astype(np.float32)
    out = []
    add = lambda name, dtype, a: out.append((name, dtype, a))

    add("plain.bf16", "BF16", bf16(normal()))
    add("plain.f16", "F16", normal().astype(np.float16))
    add("plain.f32", "F32", normal())
    add("plain.f64", "F64", normal().astype(np.float64))
    add("bf16_in_f32", "F32", from_bits(bf16(normal())))
    # Magnitude follows the row and the column: exponent contexts and deltas.
    scale = np.exp2(np.repeat(rng.integers(-9, -1, H // 4), 4))[:, None] * np.exp2(np.repeat(rng.integers(-3, 4, W // 16), 16))[None, :]
    add("scaled.bf16", "BF16", bf16((rng.uniform(1, 1.9, (H, W)) * scale).astype(np.float32)))
    grid = np.round(normal(s=20)).clip(-60, 60) * np.exp2(rng.uniform(-9, -7, H))[:, None]
    add("grid_rows.bf16", "BF16", bf16(grid.astype(np.float32)))
    add("grid_rows.f16", "F16", grid.astype(np.float16))
    col = np.round(normal(s=20)).clip(-60, 60) * np.exp2(rng.uniform(-9, -7, W))[None, :]
    add("grid_cols.bf16", "BF16", bf16(col.astype(np.float32)))
    asym = rng.integers(0, 16, (H, W)) * np.float32(0.0137) + np.float32(0.731)
    add("grid_offset.f32", "F32", asym.astype(np.float32))
    base = normal(8, W)
    similar = base[rng.integers(0, 8, H)] * rng.choice([1, -1, 0.5], H)[:, None].astype(np.float32)
    add("similar.bf16", "BF16", bf16(similar + normal(s=2e-5)))
    low = normal(H, 3, 1) @ normal(3, W, 0.01)
    add("low_rank.f32", "F32", low.astype(np.float32))
    add("low_rank.bf16", "BF16", bf16(low))
    hi = bf16(normal()) & 0xFF80
    add("lo_of_hi.bf16", "BF16", (hi | ((hi >> 7) * 5 & 0x7F)).astype(np.uint16))
    prev = hi.copy()
    prev[:, 1:] = (hi[:, 1:] & 0xFF80) | (((hi[:, :-1] >> 7) * 37) & 0x7F)
    add("lo_of_prev.bf16", "BF16", prev.astype(np.uint16))
    mag = np.exp2(np.cumsum(rng.integers(-1, 2, H)).clip(-8, 8) - 6.0)[:, None]
    ctx = bf16((rng.uniform(1, 2, (H, W)) * mag * rng.choice([-1, 1], (H, W))).astype(np.float32))
    # The low bits follow the running mean of the row's exponent bytes, as the scanner sees it.
    center, seen = 0.0, 0
    for r in range(H):
        total = 0
        for c in range(W):
            offset = 0.0 if r == 0 else (total - c * center) / (c + 8)
            ctx[r, c] = (ctx[r, c] & 0xFF80) | (min(4, max(0, int(np.floor(offset * 1.5 + 0.5)) + 2)) * 25)
            total += (int(ctx[r, c]) >> 8) & 0x7F
        seen += total
        center = seen / ((r + 1) * W)
    add("lo_of_row.bf16", "BF16", ctx)
    column = rng.standard_normal(W) * 0.05
    add("columns.bf16", "BF16", bf16((column[None, :] + normal(s=0.004)).astype(np.float32)))
    sparse = normal() * (rng.random((H, W)) < 0.6)
    add("sparse.bf16", "BF16", bf16(sparse.astype(np.float32)))
    add("palette.bf16", "BF16", bf16(rng.choice([0.25, -0.5, 1.5, 3.0, -0.0625], (H, W)).astype(np.float32)))
    dup = bf16(normal())
    dup[64:] = dup[:64]
    add("dup_rows.bf16", "BF16", dup)
    alternating = np.abs(normal()) * np.where(np.arange(W) % 2, -1, 1)
    add("alternating.bf16", "BF16", bf16(alternating.astype(np.float32)))
    half = normal(H, W // 2)
    add("mirror.bf16", "BF16", bf16(np.concatenate([half, half[:, ::-1]], axis=1)))
    signs = np.tile(rng.choice([-1.0, 1.0], (H, 8)), (1, W // 8))
    add("period.bf16", "BF16", bf16((np.abs(normal()) * signs).astype(np.float32)))
    square = normal(128, 128)
    add("symmetric.f32", "F32", (np.triu(square) + np.triu(square, 1).T).astype(np.float32))
    # One pair of planes coupled for a stretch, the other way round in the next.
    local = bf16(normal())
    flat = local.reshape(-1)
    for start in range(0, flat.size, 512):
        bit = (flat[start:start + 512] >> 3) & 1
        bit ^= (start // 512) & 1
        flat[start:start + 512] = (flat[start:start + 512] & ~np.uint16(1 << 2)) | (bit << 2)
    add("local.bf16", "BF16", local)
    add("fp8.e4m3", "F8_E4M3", rng.integers(0, 40, (H, W)).astype(np.uint8))
    add("fp8.e5m2", "F8_E5M2", (rng.integers(56, 68, (H, W)) | (rng.integers(0, 2, (H, W)) << 7)).astype(np.uint8))
    add("fp8.e8m0", "F8_E8M0", rng.integers(120, 130, (H, W)).astype(np.uint8))
    add("vector", "BF16", bf16(normal(1, 4096))[0])
    return out


def write():
    header, data = {}, b""
    for name, dtype, a in tensors(np.random.default_rng(7)):
        raw = np.ascontiguousarray(a).tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    (HERE / "floats.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + data)


def expect(report):
    findings = json.loads(Path(report).read_text())["findings"]
    rows = sorted([f["id"], f["detector"], f["savings"]["netBytes"]] for f in findings
                  if f["detector"].startswith("float_"))
    (HERE / "floats.expected.json").write_text("[\n" + ",\n".join(json.dumps(r) for r in rows) + "\n]\n")
    print(len(rows), "findings;", len({r[1] for r in rows}), "detectors:", sorted({r[1] for r in rows}))


if __name__ == "__main__":
    expect(sys.argv[2]) if sys.argv[1:2] == ["--expect"] else write()
