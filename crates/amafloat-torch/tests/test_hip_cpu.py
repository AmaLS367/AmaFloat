"""The AMD path without an AMD GPU: driver.rs against a HIP library that runs the kernels on the CPU
(fake_hip.cpp), with waves of 32 and 64 lanes. Needs a C++ compiler, no GPU."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

CXX = shutil.which("clang++") or shutil.which("g++")
pytestmark = pytest.mark.skipif(sys.platform != "linux" or not CXX, reason="needs Linux and a C++ compiler")

# One process per wave size: hip_init switches the whole process to HIP.
SCRIPT = r"""
import sys, torch
from amafloat import _amafloat as C
C.hip_init(sys.argv[1], sys.argv[1], ["gfx1100"])
torch.manual_seed(0)

def buf(b): return torch.frombuffer(bytearray(b), dtype=torch.uint8)

def aligned(n, dtype):
    t = torch.empty(n + 256, dtype=dtype)
    return t[(-t.data_ptr() % 256) // t.element_size():][:n]

def decode(blobs, nt, grid, is_bytes):
    # several tensors in one launch; blobs = (blob, rows, slices, offsets, values, fmt, out dtype)
    descs, outs, keep, block = b"", [], [], 0
    for blob, rows, slices, off, fmt, dtype in blobs:
        src = aligned(len(blob), torch.uint8); src.copy_(buf(blob)); keep.append(src)
        out = aligned(rows * 256, dtype); outs.append(out)
        groups, streams = (rows, 32) if is_bytes else (rows // C.HR, 32 * C.HR)
        descs += C.desc(src.data_ptr(), (*off, 0)[:4], out.data_ptr(), slices, groups, block, fmt)
        block += (slices * streams + nt - 1) // nt
    d = aligned(len(descs), torch.uint8); d.copy_(buf(descs))
    C.launch(d.data_ptr(), len(blobs), block, nt, grid, 0, is_bytes)
    return outs

sizes = (1, 5000, 300_001)
for nt in (64, 128, 256):
    for grid in (0, 3):
        # 16-bit symbols in every output format
        for src, fmt, dtype in ((torch.bfloat16, 0, torch.bfloat16), (torch.bfloat16, 1, torch.float16),
                                (torch.bfloat16, 2, torch.float32), (torch.float16, 3, torch.float32)):
            w = [(torch.randn(n) * 10 ** (torch.rand(n) * 7 - 7)).to(src) for n in sizes]
            enc = [C.encode(t.data_ptr(), t.numel(), 4) for t in w]
            for t, o in zip(w, decode([(*e, fmt, dtype) for e in enc], nt, grid, False)):
                assert torch.equal(o[:t.numel()], t.to(dtype)), (nt, grid, fmt)
        # int8, with an odd number of 32-lane queues, so that a 64-lane wave has unequal halves
        w = [(torch.randn(n) * 30).clamp(-127, 127).to(torch.int8) for n in sizes]
        enc = [C.encode_bytes(t.data_ptr(), t.numel(), 100) for t in w]
        assert enc[-1][2] % 2 == 0 or enc[-1][2] > 2
        for t, o in zip(w, decode([(*e, 0, torch.int8) for e in enc], nt, grid, True)):
            assert torch.equal(o[:t.numel()], t), (nt, grid, "int8")

# weights on a grid: codes times one scale per row
for shape in ((64, 512), (33, 129)):
    w = (torch.randint(-7, 8, shape).float() * (torch.rand(shape[0], 1) * 0.01 + 0.001)).to(torch.bfloat16).contiguous()
    g = C.grid_encode(w.data_ptr(), list(shape))
    if g is None: continue
    p = [aligned(len(g[k]), torch.uint8).copy_(buf(g[k])) if g[k] else None for k in ("sym", "scale", "offset", "table")]
    for fmt, dtype in enumerate((torch.bfloat16, torch.float16, torch.float32)):
        out = aligned(w.numel(), dtype)
        C.grid_launch(*(t.data_ptr() if t is not None else 0 for t in p), out.data_ptr(), w.numel(), g["geom"], g["code_min"], g["neg_zero"], g["bits"], fmt, 0)
        idx = torch.frombuffer(bytearray(g["exc_idx"]), dtype=torch.int32).long() if g["exc_idx"] else torch.empty(0, dtype=torch.long)
        want = w.flatten().to(dtype); ok = out == want; ok[idx] = True
        assert ok.all(), (shape, fmt)
    print("grid", shape)
C.hip_host_register(w.data_ptr(), 64); C.hip_host_unregister(w.data_ptr())
print("ok")
"""


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    out = tmp_path_factory.mktemp("hip") / "libfakehip.so"
    subprocess.run([CXX, "-O2", "-std=c++17", "-w", "-shared", "-fPIC", str(Path(__file__).with_name("fake_hip.cpp")), "-o", str(out)], check=True)
    return out


@pytest.mark.parametrize("wave", [32, 64])
def test_decoders_on_waves(fake, wave):
    import os

    r = subprocess.run([sys.executable, "-c", SCRIPT, str(fake)], capture_output=True, text=True, env={**os.environ, "FAKE_WAVE": str(wave)})
    assert r.returncode == 0, r.stderr
    assert r.stdout.split()[-1] == "ok" and "grid" in r.stdout


def test_compile_errors_are_reported(fake):
    code = ("import sys; from amafloat import _amafloat as C; C.hip_init(sys.argv[1], sys.argv[1], ['gfx1'])\n"
            "try: C.launch(1, 1, 1, 64, 0, 0)\nexcept RuntimeError as e: print(e)")
    r = subprocess.run([sys.executable, "-c", code, str(fake)], capture_output=True, text=True)
    assert "does not compile for \"gfx1\"" in r.stdout and "fail" in r.stdout, r.stderr
