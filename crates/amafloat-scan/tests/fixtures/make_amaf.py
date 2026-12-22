"""Writes coded.amaf and crafted.amaf: between them every encoding the AmaBits `.amaf` detectors read.

  cargo build --release -p amafloat-cli
  python3 make_amaf.py
The expected findings next to it are AmaBits' own output on this file:
  node scripts/scan-patterns.mjs coded.amaf --depth deep --out report.json
  python3 make_amaf.py --expect coded report.json    (and the same for crafted.amaf)
"""
import heapq, json, struct, subprocess, sys, tempfile, zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CLI = HERE.parents[3] / "target/release/amafloat"
H, W = 160, 256


def bf16(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def from_bits(b):
    return (b.astype(np.uint32) << 16).view(np.float32)


def tensors(rng):
    normal = lambda h=H, w=W, s=0.02: (rng.standard_normal((h, w)) * s).astype(np.float32)
    out = []
    add = lambda name, dtype, a: out.append((name, dtype, a))

    # Columns carry a mean and a scale: bf16_hi_huff with structure in the high bytes.
    column = rng.standard_normal(W) * 0.05
    add("columns.bf16", "BF16", bf16((column[None, :] + normal(s=0.004)).astype(np.float32)))
    add("plain.bf16", "BF16", bf16(normal()))
    hi = bf16(normal()) & 0xFF80
    add("lo_of_hi.bf16", "BF16", (hi | ((hi >> 7) * 5 & 0x7F)).astype(np.uint16))
    mag = np.exp2(np.cumsum(rng.integers(-1, 2, H)).clip(-6, 6) - 5.0)[:, None]
    add("row_scaled.bf16", "BF16", bf16((rng.uniform(1, 1.9, (H, W)) * mag * rng.choice([-1, 1], (H, W))).astype(np.float32)))
    base = normal(8, W)
    similar = base[rng.integers(0, 8, H)] * rng.choice([1, -1, 0.5], H)[:, None].astype(np.float32)
    add("similar.bf16", "BF16", bf16(similar + normal(s=2e-4)))
    add("low_rank.bf16", "BF16", bf16(normal(H, 3, 1) @ normal(3, W, 0.01)))
    add("dup_rows.bf16", "BF16", np.tile(bf16(normal(32, W)), (5, 1)))
    signs = np.tile(rng.choice([-1.0, 1.0], (H, 8)), (1, W // 8))
    add("period.bf16", "BF16", bf16((np.abs(normal()) * signs).astype(np.float32)))

    # Exact grids: row_int, with exceptions, negative zeros and offsets.
    step = lambda n: np.exp2(rng.uniform(-9, -7, n)).astype(np.float32)
    rows = np.round(normal(s=20)).clip(-60, 60) * step(H)[:, None]
    rows_bits = bf16(rows)
    flat = rows_bits.reshape(-1)
    flat[rng.choice(flat.size, 300, replace=False)] = bf16(rng.standard_normal(300).astype(np.float32))
    add("grid_rows.bf16", "BF16", rows_bits)
    add("grid_cols.bf16", "BF16", bf16((np.round(normal(s=20)).clip(-60, 60) * step(W)[None, :]).astype(np.float32)))
    group = np.round(normal(s=4)).clip(-7, 7) * np.repeat(step(H * W // 32).reshape(H, W // 32), 32, axis=1)
    add("grid_groups.bf16", "BF16", bf16(group.astype(np.float32)))
    tile = np.round(normal(s=4)).clip(-7, 7) * np.kron(step((H // 16) * (W // 16)).reshape(H // 16, W // 16), np.ones((16, 16), np.float32))
    add("grid_tiles.bf16", "BF16", bf16(tile.astype(np.float32)))
    offset = (rng.integers(0, 40, (H, W)) + rng.integers(-3000, 3000, H)[:, None]) * np.float32(2.0 ** -12)
    add("grid_offsets.bf16", "BF16", bf16(offset.astype(np.float32)))

    # BF16 values in F32 tensors: f32_wide over both inner codecs.
    wide = from_bits(bf16(normal()))
    flat = wide.reshape(-1)
    flat[rng.choice(flat.size, 200, replace=False)] *= np.float32(1.0000001)
    add("wide_huff.f32", "F32", wide)
    add("wide_grid.f32", "F32", from_bits(bf16(rows)))

    # var_bit and raw.
    add("constant.bf16", "BF16", np.full((H, W), 0x3C00, np.uint16))
    add("palette.bf16", "BF16", bf16(rng.choice([0.25, -0.5], (H, W), p=[0.9, 0.1]).astype(np.float32)))
    add("plain.f16", "F16", (column[None, :] + normal(s=0.004)).astype(np.float16))
    add("low_rank.f16", "F16", (normal(H, 3, 1) @ normal(3, W, 0.01)).astype(np.float16))
    add("plain.f32", "F32", normal())
    add("grid.f32", "F32", (np.round(normal(s=20)).clip(-60, 60) * np.float32(0.0137)).astype(np.float32))
    add("noise.f16", "F16", rng.integers(0, 65536, (64, 64)).astype(np.uint16).view(np.float16))
    add("vector", "BF16", bf16(normal(1, 4096))[0])
    # Enough blocks for the offset tables to be worth delta coding.
    add("big.bf16", "BF16", bf16(normal(1024, 512) * np.exp2(rng.integers(-3, 3, (1024, 1)))))
    prev = bf16(normal()) & 0xFF80
    prev[:, 1:] = prev[:, 1:] | (((prev[:, :-1] >> 7) * 37) & 0x7F)
    add("lo_of_prev.bf16", "BF16", prev.astype(np.uint16))
    return out


def huffman_lengths(freq):
    while True:
        heap = [(f, s, {s: 0}) for s, f in enumerate(freq) if f]
        heapq.heapify(heap)
        while len(heap) > 1:
            a, b = heapq.heappop(heap), heapq.heappop(heap)
            heapq.heappush(heap, (a[0] + b[0], a[1], {s: d + 1 for s, d in (a[2] | b[2]).items()}))
        depth = heap[0][2]
        lengths = [max(1, depth[s]) if s in depth else 0 for s in range(256)]
        if max(lengths) <= 12:
            return lengths
        freq = [f // 2 + 1 if f else 0 for f in freq]


class Crafted:
    """A hand-written `.amaf` for the encodings the current compressor no longer produces."""

    def __init__(self):
        self.file = bytearray(b"AMAF" + struct.pack("<I", 4)).ljust(64, b"\0")
        self.tensors, self.source = [], 0

    def section(self, raw):
        self.file += b"\0" * (-len(self.file) % 64)
        at = len(self.file)
        self.file += raw
        return {"offset": at, "len": len(raw)}

    def plane(self, values, offset, width, mode, block=4096):
        head = {"mode": mode, "bit_offset": offset, "bit_width": width}
        part = ((values >> offset) & ((1 << width) - 1)).astype(np.uint8)
        if mode == "constant":
            return head | {"value": int(part[0])}
        if mode == "raw":
            bits = np.unpackbits(part[:, None], axis=1, bitorder="little")[:, :width]
            return head | {"data": self.section(np.packbits(bits.reshape(-1), bitorder="little").tobytes())}
        lengths = huffman_lengths(np.bincount(part, minlength=256).tolist())
        code, previous, codes = 0, 0, {}
        for length, symbol in sorted((l, s) for s, l in enumerate(lengths) if l):
            code <<= length - previous
            previous = length
            codes[symbol] = format(code, f"0{length}b")
            code += 1
        offsets, stream = [0], bytearray()
        for start in range(0, part.size, block):
            text = "".join(codes[v] for v in part[start:start + block].tolist())
            text += "0" * (-len(text) % 32)
            stream += b"".join(struct.pack("<I", int(text[i:i + 32], 2)) for i in range(0, len(text), 32))
            offsets.append(len(stream) // 4)
        return head | {"lengths": lengths, "offsets": self.section(np.asarray(offsets, "<u4").tobytes()), "stream": self.section(bytes(stream))}

    def add(self, name, dtype, shape, size, payload):
        self.tensors.append({"name": name, "dtype": dtype, "shape": list(shape), "src_start": self.source, "src_end": self.source + size} | payload)
        self.source += size

    def var_bit(self, name, a, planes):
        flat = a.reshape(-1)
        encoded = [self.plane(flat, *p) for p in planes]
        self.add(name, "BF16", a.shape, flat.size * 2, {"encoding": "var_bit", "n": flat.size, "bit_width": 16, "block_size": 4096, "planes": encoded})

    def save(self, path):
        manifest = json.dumps({"format_version": 4, "source_header": "{}", "source_data_len": self.source, "tensors": self.tensors}).encode()
        at = len(self.file)
        self.file += manifest + struct.pack("<QQII", at, len(manifest), zlib.crc32(manifest), 0) + b"AMAFTAIL"
        path.write_bytes(self.file)


def craft(rng):
    normal = lambda h=H, w=W, s=0.02: (rng.standard_normal((h, w)) * s).astype(np.float32)
    column = rng.standard_normal(W) * 0.05
    columns = lambda: bf16((column[None, :] + normal(s=0.004)).astype(np.float32))
    out = Crafted()
    hi = bf16(normal()) & 0xFF80
    lo_of_hi = (hi | ((hi >> 7) * 5 & 0x7F)).astype(np.uint16)
    out.var_bit("vb.huff_hi", lo_of_hi, [(0, 7, "raw"), (7, 1, "raw"), (8, 8, "huffman")])
    out.var_bit("vb.raw_hi", columns(), [(0, 8, "raw"), (8, 8, "raw")])
    out.var_bit("vb.joint", columns(), [(0, 7, "raw"), (7, 2, "huffman"), (9, 7, "huffman")])
    narrow = bf16(np.round(normal(s=20)).clip(-60, 60) * np.float32(2.0 ** -8))
    out.var_bit("vb.grid", narrow, [(0, 4, "constant"), (4, 3, "raw"), (7, 1, "raw"), (8, 8, "huffman")])

    sparse = normal() * (rng.random((H, W)) < 0.6)
    out.var_bit("vb.sparse", bf16(sparse.astype(np.float32)), [(0, 8, "raw"), (8, 8, "raw")])

    # f32_wide over a raw inner tensor.
    bits = bf16(normal()).reshape(-1)
    n = bits.size
    inner = {"encoding": "raw", "data": out.section(bits.astype("<u2").tobytes())}
    index = np.sort(rng.choice(n, 100, replace=False)).astype("<u4")
    low = rng.integers(1, 4, 100).astype("<u2")
    out.add("wide.raw", "F32", (H, W), n * 4, {"encoding": "f32_wide", "n": n, "inner": inner,
            "exc_idx": out.section(index.tobytes()), "exc_lo": out.section(low.tobytes())})

    # row_int with per-unit code offsets. The scanner only reads its sections.
    codes = (rng.integers(0, 8, n) * 3).astype(np.uint16)
    planes = [out.plane(codes, 0, 8, "huffman")]
    scales = np.exp2(rng.integers(-9, -6, H)).astype("<f4")
    offsets = rng.integers(-2, 3, H).astype("<i2")
    out.add("grid.offsets", "BF16", (H, W), n * 2, {"encoding": "row_int", "n": n, "layout": "row", "rows": H, "cols": W, "unit_len": W,
            "code_min": -12, "block_size": 4096, "codes": planes, "scales": out.section(scales.tobytes()),
            "offsets": out.section(offsets.tobytes()), "exc_idx": out.section(b""), "exc_val": out.section(b"")})
    out.save(HERE / "crafted.amaf")


def write():
    craft(np.random.default_rng(13))
    header, data = {}, b""
    for name, dtype, a in tensors(np.random.default_rng(11)):
        raw = np.ascontiguousarray(a).tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "m.safetensors"
        src.write_bytes(struct.pack("<Q", len(text)) + text + data)
        subprocess.run([CLI, "compress", "--force", src, HERE / "coded.amaf"], check=True)


def expect(name, report):
    report = json.loads(Path(report).read_text())
    findings = report.get("report", report)["findings"]
    rows = sorted([f["id"], f["detector"], f["savings"]["netBytes"]] for f in findings
                  if not f["detector"].startswith("inter_tensor"))
    (HERE / f"{name}.expected.json").write_text("[\n" + ",\n".join(json.dumps(r) for r in rows) + "\n]\n")
    print(len(rows), "findings;", len({r[1] for r in rows}), "detectors:", sorted({r[1] for r in rows}))


if __name__ == "__main__":
    expect(*sys.argv[2:4]) if sys.argv[1:2] == ["--expect"] else write()
