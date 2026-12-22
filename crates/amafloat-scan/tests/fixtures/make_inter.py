"""Writes inter.safetensors, inter.gguf and inter.amaf: tensor pairs for every AmaBits inter-tensor detector.

  cargo build --release -p amafloat-cli
  python3 make_inter.py
The expected findings next to them are AmaBits' own output:
  node scripts/scan-patterns.mjs inter.gguf --depth deep --out report.json
  python3 make_inter.py --expect gguf report.json    (and the same for safetensors and amaf)
"""
import json, struct, subprocess, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CLI = HERE.parents[3] / "target/release/amafloat"


def bf16(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def float_tensors(rng):
    normal = lambda shape=(64, 64), s=0.02: (rng.standard_normal(shape) * s).astype(np.float32)
    noisy = lambda a, s: a * (1 + rng.standard_normal(a.shape).astype(np.float32) * s)
    out = []
    add = lambda name, dtype, a: out.append((name, dtype, a))

    tied = bf16(normal((96, 64)))
    add("token_embd.weight", "BF16", tied)
    add("output.weight", "BF16", tied.copy())
    near = bf16(normal((80, 64)))
    other = near.copy()
    other.reshape(-1)[::200] ^= 3
    add("blk.0.near.weight", "BF16", near)
    add("blk.1.near.weight", "BF16", other)

    base = normal()
    add("blk.0.values.weight", "F32", base)
    add("blk.1.values.weight", "F32", noisy(base, 1e-4).astype(np.float32))
    for dtype, cast in (("BF16", bf16), ("F16", lambda a: a.astype(np.float16))):
        key = dtype.lower()
        signs = rng.choice([-1.0, 1.0], (64, 64)).astype(np.float32)
        add(f"blk.0.signs_{key}.weight", dtype, cast(np.abs(normal()) * signs))
        add(f"blk.1.signs_{key}.weight", dtype, cast(np.abs(normal()) * signs))
        flipped = normal()
        add(f"blk.0.flipped_{key}.weight", dtype, cast(flipped))
        add(f"blk.1.flipped_{key}.weight", dtype, cast(-noisy(flipped, 0.05)))
    for dtype, cast in (("BF16", bf16), ("F32", lambda a: a)):
        key = dtype.lower()
        # Shared magnitudes, independent signs.
        scale = np.exp2(rng.integers(-9, -1, (64, 64))).astype(np.float32)
        for layer in (0, 1):
            add(f"blk.{layer}.scales_{key}.weight", dtype, cast((rng.uniform(1, 1.9, (64, 64)) * scale * rng.choice([-1, 1], (64, 64))).astype(np.float32)))
    add("blk.0.mixed.weight", "BF16", bf16(base))
    add("blk.1.mixed.weight", "F16", noisy(base, 0.05).astype(np.float16))
    add("blk.0.unrelated.weight", "BF16", bf16(normal((48, 64))))
    add("blk.1.unrelated.weight", "BF16", bf16(normal((48, 64))))
    # Stacks of square row bands, some of them alike across experts.
    stack = normal((256, 64))
    for i, name in enumerate(("a", "b", "c")):
        t = noisy(stack, 0.02 * (i + 1)).astype(np.float32)
        t[64 * i:64 * (i + 1)] = normal((64, 64))
        add(f"expert.{name}.weight", "BF16", bf16(t))
    return out


def safetensors():
    header, data = {}, b""
    for name, dtype, a in float_tensors(np.random.default_rng(5)):
        raw = np.ascontiguousarray(a).tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    return struct.pack("<Q", len(text)) + text + data


def gguf():
    rng = np.random.default_rng(9)
    width, rows = 512, 64
    blocks = rows * width // 32
    tensors = []

    def q8(scales, codes):
        return b"".join(struct.pack("<H", s) + c.astype(np.int8).tobytes() for s, c in zip(scales.tolist(), codes))

    def q4(scales, codes):
        return b"".join(struct.pack("<H", s) + c.astype(np.uint8).tobytes() for s, c in zip(scales.tolist(), codes))

    random_scales = lambda: rng.integers(0x2000, 0x3800, blocks)
    random_q8 = lambda: rng.integers(-60, 60, (blocks, 32))
    codes = random_q8()
    tensors.append(("token_embd.weight", 8, q8(random_scales(), codes)))
    tensors.append(("output.weight", 8, tensors[0][2]))
    # Scales that follow each other from layer to layer.
    shared = random_scales()
    for layer in range(3):
        tensors.append((f"blk.{layer}.scaled.weight", 8, q8(shared + rng.integers(0, 3, blocks), random_q8())))
    nibbles = lambda: rng.integers(0, 256, (blocks, 16))
    for layer in range(2):
        tensors.append((f"blk.{layer}.nibbles.weight", 2, q4(shared + rng.integers(0, 40, blocks), nibbles())))
    # Codes that follow each other, scales that do not.
    for layer in range(2):
        tensors.append((f"blk.{layer}.codes.weight", 8, q8(random_scales(), codes + rng.integers(-1, 2, codes.shape))))
    signs = rng.choice([-1, 1], (blocks, 32))
    for layer in range(2):
        tensors.append((f"blk.{layer}.signs.weight", 8, q8(random_scales(), signs * rng.integers(1, 100, signs.shape))))
    # A different format in the same role.
    tensors.append(("blk.0.mixed.weight", 8, q8(shared, random_q8())))
    tensors.append(("blk.1.mixed.weight", 2, q4(shared + rng.integers(0, 3, blocks), nibbles())))

    string = lambda s: struct.pack("<Q", len(s)) + s.encode()
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 0)
    data = b""
    for name, ty, raw in tensors:
        data += bytes(-len(data) % 32)
        header += string(name) + struct.pack("<IQQIQ", 2, width, rows, ty, len(data))
        data += raw
    header += bytes(-len(header) % 32)
    return header + data


def write():
    (HERE / "inter.safetensors").write_bytes(safetensors())
    (HERE / "inter.gguf").write_bytes(gguf())
    subprocess.run([CLI, "compress", "--force", HERE / "inter.safetensors", HERE / "inter.amaf"], check=True)


def expect(kind, report):
    report = json.loads(Path(report).read_text())
    report = report.get("report", report)
    rows = sorted([f["id"], f["detector"], f["savings"]["netBytes"]] for f in report["findings"]
                  if f["detector"].startswith("inter_tensor") or f["detector"].endswith("_inter_region"))
    acct = report["overlapAccounting"]
    totals = [acct["rawSumInterTensorBytes"], acct["nonOverlappingTotalBytes"]]
    (HERE / f"inter.{kind}.expected.json").write_text(
        '{"totals": ' + json.dumps(totals) + ', "findings": [\n' + ",\n".join(json.dumps(r) for r in rows) + "\n]}\n")
    print(kind, totals, len(rows), "findings;", sorted({r[1] for r in rows}))


if __name__ == "__main__":
    expect(*sys.argv[2:4]) if sys.argv[1:2] == ["--expect"] else write()
