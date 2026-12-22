"""Writes quant.gguf: one small tensor per GGML block type, with planted structure.

The expected findings next to it are AmaBits' own output on this file:
  node scripts/scan-patterns.mjs quant.gguf --depth deep --out report.json
  python3 make_quant_gguf.py --expect report.json
"""
import json, random, struct, sys
from pathlib import Path

HERE = Path(__file__).parent
# name, ggml type, block size, block bytes, F16 scale offsets
TYPES = [("q4_0", 2, 32, 18, [0]), ("q4_1", 3, 32, 20, [0, 2]), ("q5_0", 6, 32, 22, [0]),
         ("q5_1", 7, 32, 24, [0, 2]), ("q8_0", 8, 32, 34, [0]), ("q8_1", 9, 32, 36, [0, 2]),
         ("q2_k", 10, 256, 84, [80, 82]), ("q3_k", 11, 256, 110, [108]), ("q4_k", 12, 256, 144, [0, 2]),
         ("q5_k", 13, 256, 176, [0, 2]), ("q6_k", 14, 256, 210, [208]), ("tq1_0", 34, 256, 54, [52]),
         ("tq2_0", 35, 256, 66, [64])]
WIDTH, ROWS = 1024, 96
# Extra tensors for detectors the mixed tensors do not reach: name, type, block size, block bytes.
EXTRA = [("fixed_zeros", 34, 256, 54), ("dictionary", 2, 32, 18), ("complements", 2, 32, 18),
         ("alternating", 8, 32, 34), ("coupled_bits", 10, 256, 84), ("smooth_scales", 8, 32, 34),
         ("diagonal", 8, 32, 34), ("coupled_min", 3, 32, 20)]


def tq1_byte(rng, size):
    """A canonical byte of `size` trits."""
    q = rng.randrange(3 ** size) * 3 ** (5 - size)
    return (q * 256 + 242) // 243


def block(rng, name, block_bytes, scales, row, col):
    if name == "tq1_0":
        b = bytearray([tq1_byte(rng, 5) for _ in range(48)] + [tq1_byte(rng, 4) for _ in range(4)] + [0, 0])
    else:
        # Skewed, horizontally correlated codes.
        b = bytearray()
        prev = 0
        for _ in range(block_bytes):
            prev = prev if rng.random() < 0.35 else min(rng.randrange(256), rng.randrange(256))
            b.append(prev)
    for k, off in enumerate(scales):
        value = 0x3C00 + (row // 4) * 8 + k * 64 + (col % 4) + rng.randrange(3)
        b[off:off + 2] = struct.pack("<H", value)
    return bytes(b)


def tensor(rng, name, block_size, block_bytes, scales):
    per_row = WIDTH // block_size
    rows = []
    for r in range(ROWS):
        if r >= 8 and r % 16 == 5:
            rows.append(rows[r - 3])  # duplicate rows
            continue
        blocks = []
        for c in range(per_row):
            if 40 <= r < 48 and c % 8 == 0:
                blocks.append(bytes(block_bytes))  # zero blocks
            elif 56 <= r < 72:
                # Flat rectangles and a repeated tile for the patch detectors.
                flat = bytearray([0x11] * block_bytes)
                for off in scales:
                    flat[off:off + 2] = b"\x00\x3c"
                blocks.append(bytes(flat) if r < 64 else (rows[r - 8][c * block_bytes:(c + 1) * block_bytes]))
            elif c > 0 and r % 7 == 3 and c % 5 == 4:
                blocks.append(bytes(0xFF - x for x in blocks[c - 1]))  # inverted blocks
            else:
                blocks.append(block(rng, name, block_bytes, scales, r, c))
        rows.append(b"".join(blocks))
    return b"".join(rows)


def one_zero_byte(rng, size):
    """A canonical byte of `size` trits with exactly one zero (digit 1)."""
    digits = [rng.choice((0, 2)) for _ in range(size)]
    digits[rng.randrange(size)] = 1
    q = 0
    for d in digits:
        q = q * 3 + d
    return (q * 3 ** (5 - size) * 256 + 242) // 243


def extra(rng, name, block_size, block_bytes):
    per_row = WIDTH // block_size
    words = [bytes(rng.randrange(256) for _ in range(block_bytes)) for _ in range(20)]
    scales = [[0] * per_row for _ in range(ROWS)]
    out = []
    for r in range(ROWS):
        for c in range(per_row):
            if name == "fixed_zeros":
                b = bytes([one_zero_byte(rng, 5) for _ in range(48)] + [one_zero_byte(rng, 4) for _ in range(4)])
                b += struct.pack("<H", 0x3C00 + rng.randrange(4))
            elif name == "dictionary":
                b = words[rng.randrange(20)]
            elif name == "complements":
                # Block 0 of the file order, then pairs of a random block and its complement.
                if (r * per_row + c) % 2 == 0:
                    b = bytes(rng.randrange(256) for _ in range(block_bytes))
                else:
                    b = bytes(0xFF - x for x in out[-1])
            elif name == "alternating":
                mags = [rng.randrange(1, 100)] * 16
                b = b"\x00\x3c" + bytes(x for m in mags for x in (m, 256 - m))
            elif name == "coupled_bits":
                raw = bytearray(rng.randrange(256) for _ in range(block_bytes))
                for i, x in enumerate(raw):
                    raw[i] = (x & ~32) | ((x & 8) << 2)
                b = bytes(raw)
            elif name == "diagonal":
                # Row r is row 0 shifted right by r codes.
                b = b"\x00\x3c" + bytes(((c * 32 + i - r) * 37 ^ (c * 32 + i - r) >> 3) & 255 for i in range(32))
            elif name == "coupled_min":
                e = rng.randrange(8)
                b = struct.pack("<HH", (8 + e) << 10, (16 + e) << 10) + bytes(rng.randrange(256) for _ in range(16))
            else:  # smooth_scales: each scale is the mean of its left and upper neighbours plus noise
                left = scales[r][c - 1] if c else (scales[r - 1][c] if r else 2000)
                up = scales[r - 1][c] if r else left
                scales[r][c] = max(0, (left + up) // 2 + rng.randrange(-3, 4) + (9 if c == 0 else 0))
                b = struct.pack("<H", 0x3000 + scales[r][c]) + bytes(rng.randrange(256) for _ in range(32))
            out.append(b)
    return b"".join(out)


def string(s):
    return struct.pack("<Q", len(s)) + s.encode()


def write():
    rng = random.Random(7)
    header = b"GGUF" + struct.pack("<IQQ", 3, len(TYPES) + len(EXTRA), 0)
    data = b""
    for name, ty, block_size, block_bytes, scales in TYPES:
        data += bytes(-len(data) % 32)
        header += string(f"blk.0.{name}.weight") + struct.pack("<IQQIQ", 2, WIDTH, ROWS, ty, len(data))
        data += tensor(rng, name, block_size, block_bytes, scales)
    for name, ty, block_size, block_bytes in EXTRA:
        data += bytes(-len(data) % 32)
        header += string(f"blk.1.{name}.weight") + struct.pack("<IQQIQ", 2, WIDTH, ROWS, ty, len(data))
        data += extra(rng, name, block_size, block_bytes)
    header += bytes(-len(header) % 32)
    (HERE / "quant.gguf").write_bytes(header + data)


def expect(report):
    findings = json.loads(Path(report).read_text())["findings"]
    rows = sorted([f["id"], f["detector"], f["savings"]["netBytes"]] for f in findings
                  if f["detector"].startswith("gguf_"))
    (HERE / "quant.expected.json").write_text("[\n" + ",\n".join(json.dumps(r) for r in rows) + "\n]\n")
    print(len(rows), "findings;", len({r[1] for r in rows}), "detectors:", sorted({r[1] for r in rows}))


if __name__ == "__main__":
    expect(sys.argv[2]) if sys.argv[1:2] == ["--expect"] else write()
