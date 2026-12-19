"""Per-layer cost of amafloat weights in VRAM on real tensors: decode time, decode + GEMM vs a
plain BF16 GEMM, VRAM of the weight, and bit-identical outputs.

    python scripts/bench_grid_layers.py <tensor.safetensors>... [--tokens 4096,1]

Each file holds one BF16 matrix (e.g. cut out of a checkpoint); 3D tensors use their first
matrix. Grid and Huffman storage are both measured.
"""
import argparse
import json
import struct

import torch
from torch import nn

import amafloat


def load(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        h.pop("__metadata__", None)
        name, t = next(iter(h.items()))
        data = bytearray(f.read())
    w = torch.frombuffer(data, dtype=torch.bfloat16).view(t["shape"])
    while w.dim() > 2:
        w = w[0]
    return name, w.contiguous()


def timeit(fn, reps=50):
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--tokens", default="4096,1")
    ap.add_argument("--swap", action="store_true", help="measure Huffman first")
    args = ap.parse_args()
    torch.cuda.init()
    for path in args.files:
        name, w = load(path)
        out_f, in_f = w.shape
        lin = nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16)
        lin.weight.data.copy_(w)
        res = {"tensor": name, "shape": [out_f, in_f], "bf16_mib": w.numel() * 2 / 2**20}
        for mode in (["huffman", "grid"] if "--swap" in __import__("sys").argv else ["grid", "huffman"]):
            m = nn.Sequential(nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16))
            m[0].weight.data.copy_(w)
            cm = amafloat.compress(m, min_numel=1, grid=mode == "grid", pin_large=False, prefetch=False)
            e = cm.entries[0]
            res[mode] = {"kind": e.grid["kind"] if e.grid else "huffman", "vram_mib": (e.blob.numel() + e.exc_bytes()) / 2**20}
            # Decode alone into the scratch slot (the layer's whole extra cost).
            res[mode]["decode_ms"] = timeit(lambda: cm._launch(0, 0, torch.cuda.current_stream()))
            for t in [int(x) for x in args.tokens.split(",")]:
                x = torch.randn(t, in_f, device="cuda", dtype=torch.bfloat16)
                ref = lin.cuda()(x)
                with torch.no_grad():
                    got = m(x)
                    def call():  # forget the decoded slots: every call decodes again
                        cm.active, cm.active_slot = None, None
                        cm.resident = [None] * len(cm.resident)
                        return m(x)

                    ms = timeit(call)
                base = timeit(lambda: lin(x))
                res[mode][f"t{t}"] = {"base_ms": round(base, 4), "amaf_ms": round(ms, 4), "slowdown": round(ms / base, 3), "bit_identical": bool(torch.equal(ref, got))}
            del cm, m
            torch.cuda.empty_cache()
        print(json.dumps(res))


if __name__ == "__main__":
    main()
