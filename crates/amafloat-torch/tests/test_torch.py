"""Bit-exactness of amafloat.compress / save / load against the BF16 module (needs CUDA)."""
import copy
import functools
import gc
import os
import shutil
import subprocess
import time

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

import amafloat


def model(seed=0):
    torch.manual_seed(seed)
    layers = []
    for i in range(6):
        layers += [nn.Linear(320 if i else 64, 320, bias=i % 2 == 0), nn.GELU()]
    m = nn.Sequential(
        nn.Conv2d(4, 64, 3, padding=1), nn.Flatten(2), Transpose(),
        *layers, nn.Linear(320, 1000), nn.LayerNorm(1000),
    )
    with torch.no_grad():  # trained-weight-like exponents
        for p in m.parameters():
            p.normal_(0, 0.02)
    return m.to(torch.bfloat16)


class Transpose(nn.Module):
    def forward(self, x):
        return x.transpose(1, 2)


def run(m, x, reps=3):
    with torch.no_grad():
        return [m(x) for _ in range(reps)]


def test_compress_bit_exact(tmp_path):
    ref = model().cuda()
    x = torch.randn(2, 4, 16, 16, device="cuda", dtype=torch.bfloat16)
    want = run(ref, x)
    for kw in [dict(), dict(prefetch=False), dict(unit_elems=1 << 16), dict(gps=1)]:
        m = copy.deepcopy(ref).cpu()
        cm = amafloat.compress(m, min_numel=1024, **kw)
        m.cuda()
        got = run(m, x)
        for a, b in zip(want, got):
            assert torch.equal(a, b), kw
        assert "gps" in kw or cm.stats()["ratio"] < 0.75
        assert cm.stats()["layers"] == 8

    path = tmp_path / "m.amaf.safetensors"
    amafloat.save(m, path)
    with torch.device("meta"):
        m2 = model()
    amafloat.load(m2, path)
    m2.cuda()
    for a, b in zip(want, run(m2, x)):
        assert torch.equal(a, b)

    m2._amafloat.remove()
    for (k, a), (k2, b) in zip(sorted(ref.state_dict().items()), sorted(m2.state_dict().items())):
        assert k == k2 and torch.equal(a, b), k


def test_shuffled_order():
    """Execution order differs from registration order and changes between calls."""
    ref = model(1).cuda()
    m = copy.deepcopy(ref).cpu()
    amafloat.compress(m, min_numel=1024, unit_elems=1 << 17)
    m.cuda()
    x = torch.randn(1, 320, device="cuda", dtype=torch.bfloat16)
    lin = [l for l in ref if isinstance(l, nn.Linear) and l.in_features == 320 and l.out_features == 320]
    lin2 = [l for l in m if isinstance(l, nn.Linear) and l.in_features == 320 and l.out_features == 320]
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for _ in range(20):
            order = torch.randperm(len(lin), generator=g).tolist()
            a, b = x, x
            for i in order:
                a, b = lin[i](a), lin2[i](b)
            assert torch.equal(a, b)


def test_budget():
    """Resident (decoded once) weights within a VRAM budget, changed at run time."""
    ref = model(2).cuda()
    x = torch.randn(2, 4, 16, 16, device="cuda", dtype=torch.bfloat16)
    want = run(ref, x)
    m = copy.deepcopy(ref).cpu()
    cm = amafloat.compress(m, min_numel=1024, unit_elems=1 << 17, budget=150_000, pin_large=False)
    m.cuda()
    assert cm.stats()["resident_layers"] == 0  # deferred until the first pass has run
    for step, budget in enumerate([None, 0, 10**9, 150_000, 0]):
        if budget is not None:
            cm.set_budget(budget)
        got = run(m, x)
        for a, b in zip(want, got):
            assert torch.equal(a, b), budget
        st = cm.stats()
        if budget == 0:
            assert cm.resident_bytes() <= 0  # only weights that compress to more than BF16
        elif budget == 10**9:
            assert st["resident_layers"] == 8 and st["units"] == 0 and st["scratch_bytes"] == 0
        else:
            assert 0 < st["resident_layers"] < 8 and cm.resident_bytes() <= 150_000
    # remove() turns resident weights back into parameters too.
    cm.set_budget(10**9)
    assert amafloat.stats(m)["units"] == 0
    m._amafloat.remove()
    for (k, a), (k2, b) in zip(sorted(ref.state_dict().items()), sorted(m.state_dict().items())):
        assert k == k2 and torch.equal(a, b), k


def test_offload():
    """offload() frees the VRAM of the weights, onload() restores them (also with a budget)."""
    ref = model(3).cuda()
    x = torch.randn(2, 4, 16, 16, device="cuda", dtype=torch.bfloat16)
    want = run(ref, x)
    m = copy.deepcopy(ref).cpu()
    cm = amafloat.compress(m, min_numel=1024, unit_elems=1 << 17, offloaded=True)
    m.cuda()
    assert all(e.blob.device.type == "cpu" for e in cm.entries)
    cm.onload()
    for a, b in zip(want, run(m, x)):
        assert torch.equal(a, b)
    cm.set_budget(150_000)
    for budget in [150_000, 0, 10**9]:
        cm.set_budget(budget)
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        cm.offload()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() < before
        assert all(e.blob.device.type == "cpu" and e.dense is None for e in cm.entries)
        cm.onload()
        for a, b in zip(want, run(m, x)):
            assert torch.equal(a, b), budget


def test_weight_transform_updates_streamed_and_resident_weights():
    ref = model(9).cuda()
    x = torch.randn(2, 4, 16, 16, device="cuda", dtype=torch.bfloat16)
    m = copy.deepcopy(ref).cpu()
    cm = amafloat.compress(m, min_numel=1024, unit_elems=1 << 17, pin_large=False)
    m.cuda()
    target = cm.entries[0].name
    patched = copy.deepcopy(ref)
    with torch.no_grad():
        patched.get_submodule(target).weight.add_(0.125)
    want_base = run(ref, x, reps=1)[0]
    want_patched = run(patched, x, reps=1)[0]
    assert not torch.equal(want_base, want_patched)

    def transform(entry, weight):
        if entry.name == target:
            weight.add_(0.125)

    for budget in (0, 10**9, 0):
        cm.set_budget(budget)
        cm.set_weight_transform(transform)
        assert all(torch.equal(want_patched, y) for y in run(m, x))
        cm.offload()
        cm.onload()
        assert all(torch.equal(want_patched, y) for y in run(m, x))
        cm.set_weight_transform(None)
        assert all(torch.equal(want_base, y) for y in run(m, x))

    cm.set_weight_transform(transform)
    cm.remove()
    assert all(torch.equal(want_base, y) for y in run(m, x))


def test_fp16_output():
    """Decoding into FP16 equals weight.to(torch.float16), for every BF16 bit pattern."""
    torch.manual_seed(4)
    bits = torch.arange(0, 1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    bits = bits[~torch.isnan(bits)]
    lin = nn.Linear(256, bits.numel() // 256, bias=False).to(torch.bfloat16)
    with torch.no_grad():
        lin.weight.copy_(bits[: lin.weight.numel()].view_as(lin.weight))
    want = lin.weight.detach().clone()
    m = nn.Sequential(lin, nn.Linear(256, 512, bias=False).to(torch.bfloat16))
    want2 = m[1].weight.detach().clone()
    cm = amafloat.compress(m, min_numel=1024)
    for budget in [0, 10**9]:
        cm.set_dtype(torch.float16)
        cm.set_budget(budget)
        cm.profiling = False
        cm.set_budget(budget)
        with torch.no_grad():
            got = []
            for mod in m:
                h = mod.register_forward_pre_hook(lambda mod, a: got.append(mod.weight.clone()))
                mod(torch.zeros(1, 256, device="cuda", dtype=torch.float16))
                h.remove()
        assert got[0].dtype == torch.float16
        assert torch.equal(got[0].view(torch.int16), want.cuda().to(torch.float16).view(torch.int16)), budget
        assert torch.equal(got[1], want2.cuda().to(torch.float16)), budget
        cm.set_dtype(torch.bfloat16)
    cm.remove()
    assert m[0].weight.dtype == torch.bfloat16 and torch.equal(m[0].weight.view(torch.int16), want.cuda().view(torch.int16))


def f32_model(kind, seed=1):
    """F32 model whose weights hold BF16 or FP16 values (`kind`), a few values made exact F32."""
    m = model(seed).float()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.02)  # F32 values first (BF16 values are FP16 values too)
            p.copy_(p.to(torch.float16 if kind == "f16" else torch.bfloat16).float())
            flat = p.view(-1)
            flat[:: max(1, flat.numel() // 5)] += 1e-7  # exceptions: neither BF16 nor FP16
    return m


def test_f32_weights_decode_exactly_in_f32(tmp_path):
    for kind, src in [("bf16", "f32_bf16"), ("f16", "f32_f16")]:
        ref = f32_model(kind).cuda()
        x = torch.randn(2, 4, 16, 16, device="cuda")
        want = run(ref, x)
        for kw in [dict(), dict(prefetch=False), dict(unit_elems=1 << 16)]:
            m = copy.deepcopy(ref).cpu()
            cm = amafloat.compress(m, min_numel=1024, **kw)
            m.cuda()
            st = cm.stats()
            assert st["sources"] == {src: 8} and st["exceptions"] > 0, st
            # 16-bit symbols, Huffman-coded, vs 32-bit weights (FP16 symbols code worse)
            assert st["ratio"] < (0.4 if kind == "bf16" else 0.47), st
            for a, b in zip(want, run(m, x)):
                assert a.dtype == torch.float32 and torch.equal(a, b), (kind, kw)
            cm.set_budget(1 << 40)  # everything resident (decoded once, exceptions included)
            for a, b in zip(want, run(m, x)):
                assert torch.equal(a, b), (kind, "resident")

        path = tmp_path / f"{kind}.amaf.safetensors"
        amafloat.save(m, path)
        with torch.device("meta"):
            m2 = f32_model(kind)
        amafloat.load(m2, path)
        m2.cuda()
        for a, b in zip(want, run(m2, x)):
            assert torch.equal(a, b)
        m2._amafloat.remove()
        for (k, a), (k2, b) in zip(sorted(ref.state_dict().items()), sorted(m2.state_dict().items())):
            assert k == k2 and a.dtype == b.dtype and torch.equal(a, b), k


def test_genuine_f32_is_left_alone():
    m = model(2).float()  # random F32 values: neither BF16 nor FP16
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.02)
    try:
        amafloat.compress(m, min_numel=1024)
    except ValueError:
        return
    raise AssertionError("genuine F32 weights were compressed")


class TiedLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(500, 64)
        self.mid = nn.Linear(64, 64)
        self.head = nn.Linear(64, 500, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, ids):
        return self.head(torch.tanh(self.mid(self.emb(ids))))


def test_tied_weights_share_one_entry(tmp_path):
    torch.manual_seed(3)
    ref = TiedLM().to(torch.bfloat16).cuda()
    ids = torch.randint(0, 500, (2, 9), device="cuda")
    want = run(ref, ids)
    m = copy.deepcopy(ref).cpu()
    cm = amafloat.compress(m, min_numel=1024)
    m.cuda()
    assert cm.stats()["layers"] == 2
    for a, b in zip(want, run(m, ids)):
        assert torch.equal(a, b)
    path = tmp_path / "tied.amaf.safetensors"
    amafloat.save(m, path)
    with torch.device("meta"):
        m2 = TiedLM()
    amafloat.load(m2, path)
    m2.cuda()
    for a, b in zip(want, run(m2, ids)):
        assert torch.equal(a, b)
    m2._amafloat.remove()
    assert m2.head.weight is m2.emb.weight and torch.equal(m2.emb.weight, ref.emb.weight)


def test_large_weights_are_pinned_when_streaming_costs_more():
    """A tied embedding far larger than the other weights stays decoded: two scratch slots
    of its size would cost more VRAM than its compression saves."""
    torch.manual_seed(4)
    ref = TiedLM()
    ref.emb = ref.head.weight = None
    ref.emb = nn.Embedding(20000, 64)
    ref.head.weight = ref.emb.weight
    ref = ref.to(torch.bfloat16).cuda()
    ids = torch.randint(0, 20000, (2, 9), device="cuda")
    want = run(ref, ids)
    m = copy.deepcopy(ref).cpu()
    cm = amafloat.compress(m, min_numel=1024)
    m.cuda()
    st = cm.stats()
    assert any(e.pin and e.name == "emb" for e in cm.entries), st
    assert st["vram_bytes"] <= 20000 * 64 * 2 + 64 * 64 * 2, st
    for a, b in zip(want, run(m, ids)):
        assert torch.equal(a, b)


def quantized_model(seed=5):
    """BF16 model whose Linear weights are pre-quantized: int4 per group of 32 (asymmetric),
    FP8 E4M3 per 128 x 128 block, FP4 E2M1 times 2^e per 32 down a column (MXFP4)."""
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(256, 384), nn.GELU(), nn.Linear(384, 256), nn.GELU(), nn.Linear(256, 512))
    e2m1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
    with torch.no_grad():
        w = m[0].weight  # [384, 256]: int4, zero point per group
        q = torch.randint(0, 16, w.shape).float()
        s = torch.rand(384, 8, 1) * 0.01 + 0.001
        z = torch.randint(4, 12, (384, 8, 1)).float()
        w.copy_(((q.view(384, 8, 32) - z) * s).view(384, 256))
        w = m[2].weight  # [256, 384]: FP8 E4M3 blocks
        f8 = torch.randn(w.shape).to(torch.float8_e4m3fn).float()
        sc = (torch.rand(2, 1, 3, 1) * 0.001 + 1e-4).expand(2, 128, 3, 128).reshape(256, 384)
        w.copy_(f8 * sc)
        w = m[4].weight  # [512, 256]: MXFP4 down columns
        f4 = e2m1[torch.randint(0, 16, w.shape)]
        ex = (2.0 ** -torch.randint(4, 12, (16, 1, 256)).float()).expand(16, 32, 256).reshape(512, 256)
        w.copy_(f4 * ex)
    return m.to(torch.bfloat16)


def test_host_streaming():
    ref = quantized_model().cuda()
    x = torch.randn(2, 8, 256, device="cuda", dtype=torch.bfloat16)
    want = run(ref, x)
    m = copy.deepcopy(ref).cpu()
    cm = amafloat.compress(m, min_numel=1024, unit_elems=1 << 16, host_streaming=True)
    m.cuda()
    assert cm.host_streaming and all(entry.blob.device.type == "cpu" for entry in cm.entries)
    assert cm.stats()["staging_bytes"] > 0
    for a, b in zip(want, run(m, x)):
        assert torch.equal(a, b)

    for budget in [0, 10**9, 0]:
        cm.set_budget(budget)
        for a, b in zip(want, run(m, x)):
            assert torch.equal(a, b)
        assert all(entry.blob.device.type == "cpu" for entry in cm.entries)
    cm.offload()
    assert cm.stats()["vram_bytes"] == 0
    cm.onload()
    for a, b in zip(want, run(m, x)):
        assert torch.equal(a, b)


def test_offload_does_not_pin(tmp_path):
    """Weights from a file return to its mapping, others to ordinary memory; saving over the
    mapped file is safe."""
    ref = model(3).cuda()
    x = torch.randn(2, 4, 16, 16, device="cuda", dtype=torch.bfloat16)
    want = run(ref, x)
    m = copy.deepcopy(ref).cpu()
    cm = amafloat.compress(m, min_numel=1024, offloaded=True)
    cm.onload()
    cm.offload()
    assert not any(e.blob.is_pinned() for e in cm.entries)
    path = tmp_path / "m.amaf.safetensors"
    amafloat.save(m, path)

    m = copy.deepcopy(ref).cpu()
    cm = amafloat.load(m, path, offloaded=True)
    ptrs = [e.blob.data_ptr() for e in cm.entries]
    m.cuda()
    for budget in [0, 10**9]:
        cm.onload()
        cm.set_budget(budget)
        for a, b in zip(want, run(m, x)):
            assert torch.equal(a, b)
        cm.offload()
        assert [e.blob.data_ptr() for e in cm.entries] == ptrs
        assert not any(e.blob.is_pinned() for e in cm.entries)
    amafloat.save(m, path)
    assert [p.name for p in tmp_path.iterdir()] == [path.name]
    cm.onload()
    for a, b in zip(want, run(m, x)):
        assert torch.equal(a, b)


@pytest.mark.skipif(not os.path.exists("/proc/self/smaps"), reason="needs /proc")
@pytest.mark.parametrize("streaming", [False, True])
def test_file_mapping_stays_clean(tmp_path, streaming):
    """Uploading mapped weights must not turn their pages into private copies."""
    path = tmp_path / "m.amaf.safetensors"
    m = model(3)
    amafloat.compress(m, min_numel=1024)
    amafloat.save(m, path)
    m = model(3)
    cm = amafloat.load(m, path, offloaded=not streaming, host_streaming=streaming, pin_memory=False, pin_large=False)
    m.cuda()
    cm.onload()
    run(m, torch.randn(2, 4, 16, 16, device="cuda", dtype=torch.bfloat16))
    ours, dirty = False, []
    with open("/proc/self/smaps") as f:
        for line in f:
            if "-" in line.split()[0]:
                ours = str(path) in line
            elif ours and line.startswith("Anonymous:"):
                dirty.append(int(line.split()[1]))
    assert dirty and sum(dirty) == 0


@pytest.mark.parametrize("pin", [True, False])
def test_host_streaming_pins_one_buffer(tmp_path, pin):
    ref = quantized_model().cuda()
    x = torch.randn(2, 8, 256, device="cuda", dtype=torch.bfloat16)
    want = run(ref, x)
    m = copy.deepcopy(ref).cpu()
    amafloat.compress(m, min_numel=1024)
    path = tmp_path / "m.amaf.safetensors"
    amafloat.save(m, path)
    m = copy.deepcopy(ref).cpu()
    cm = amafloat.load(m, path, host_streaming=True, pin_memory=pin)
    m.cuda()
    assert all(e.blob.is_pinned() == pin for e in cm.entries)
    assert len({e.blob.untyped_storage().data_ptr() for e in cm.entries}) == 1 or not pin
    for a, b in zip(want, run(m, x)):
        assert torch.equal(a, b)
    amafloat.save(m, path)
    blob = cm.entries[0].blob
    cm.remove()
    for a, b in zip(want, run(m, x)):
        assert torch.equal(a, b)
    del cm, m
    gc.collect()
    assert not blob.is_pinned()  # unregistered with the model


@pytest.mark.parametrize("prefetch", [True, False])
@pytest.mark.parametrize("cache", [0, 100_000, None])
def test_disk_streaming(tmp_path, cache, prefetch):
    """Weights read from the file in every pass, with none, some or all of them kept in RAM."""
    ref = quantized_model().cuda()
    x = torch.randn(2, 8, 256, device="cuda", dtype=torch.bfloat16)
    want = run(ref, x)
    m = copy.deepcopy(ref).cpu()
    amafloat.compress(m, min_numel=1024)
    path = tmp_path / "m.amaf.safetensors"
    amafloat.save(m, path)
    m = copy.deepcopy(ref).cpu()
    cm = amafloat.load(m, path, host_streaming=True, disk_streaming=True, disk_cache=cache, unit_elems=1 << 16, prefetch=prefetch)
    m.cuda()
    assert cm.stats()["disk_streaming"] and len(cm.units) > 2
    for _ in range(3):
        for a, b in zip(want, run(m, x)):
            assert torch.equal(a, b)
    before = cm.disk.read_bytes
    run(m, x)
    assert (cm.disk.read_bytes == before) == (cache is None)
    for budget in [10**9, 0]:
        cm.set_budget(budget)
        for a, b in zip(want, run(m, x)):
            assert torch.equal(a, b)
    cm.release_cache()
    assert not cm.disk.jobs and not cm.disk.pins
    for a, b in zip(want, run(m, x)):
        assert torch.equal(a, b)
    cm.offload()
    assert cm.stats()["vram_bytes"] == 0 and not cm.disk.jobs
    cm.onload()
    for a, b in zip(want, run(m, x)):
        assert torch.equal(a, b)
    cm.remove()
    for a, b in zip(want, run(m, x)):
        assert torch.equal(a, b)


def test_drive_buffers_are_given_back(tmp_path):
    """`offload` and `release_cache` free the host memory; the next pass fills it again."""
    from amafloat._disk import DiskReader

    path = tmp_path / "data"
    path.write_bytes(os.urandom(1 << 20) * 48)
    units = [[(i * (8 << 20) + 100, (8 << 20) - 200)] for i in range(6)]

    def anon():
        with open("/proc/self/status") as f:
            return next(int(line.split()[1]) << 10 for line in f if line.startswith("RssAnon"))

    torch.cuda.init()
    torch.empty(1, device="cuda")
    d = DiskReader(path, 1 << 30)
    want = path.read_bytes()
    before = anon()
    for give_back in (d.sleep, d.reset, d.sleep):
        if not d.asleep:
            d.build(units)
        for u, [(offset, n)] in enumerate(units):
            assert bytes(d.take(u)[0].numpy()) == want[offset : offset + n]
            ev = torch.cuda.Event()
            ev.record()
            d.release(u, ev)
        assert anon() - before > 40 << 20
        torch.cuda.synchronize()
        give_back()
        assert anon() - before < 16 << 20


def test_cgroup_room(tmp_path):
    from amafloat._disk import _cgroup_room

    own = tmp_path / "own"
    own.write_text("0::/a/b\n")
    for d, limit, current, cache in (("a", "1000", 700, 100), ("a/b", "max", 500, 0)):
        (tmp_path / d).mkdir()
        (tmp_path / d / "memory.max").write_text(limit + "\n")
        (tmp_path / d / "memory.current").write_text(f"{current}\n")
        (tmp_path / d / "memory.stat").write_text(f"anon 5\ninactive_file {cache}\nactive_file 0\n")
    assert _cgroup_room(str(tmp_path), str(own)) == 400
    (tmp_path / "a" / "memory.max").write_text("max\n")
    assert _cgroup_room(str(tmp_path), str(own)) is None
    assert _cgroup_room(str(tmp_path), str(tmp_path / "none")) is None


def test_tensor_file(tmp_path):
    """Same tensors as `safe_open`; writing to one leaves the file alone."""
    from amafloat._disk import TensorFile
    from safetensors import safe_open
    from safetensors.torch import save_file

    path = tmp_path / "t.safetensors"
    save_file({"big": torch.randn(300, 301), "odd": torch.arange(70001, dtype=torch.uint8), "half": torch.randn(200, 333).bfloat16(),
               "small": torch.ones(3), "scalar": torch.tensor(2.5), "empty": torch.empty(0, 4)}, path, metadata={"a": "b"})
    with TensorFile(path) as f, safe_open(path, framework="pt") as ref:
        assert f.metadata() == ref.metadata() and set(f.keys()) == set(ref.keys())
        got = {k: f.get_tensor(k) for k in f.keys()}
        for k, t in got.items():
            assert t.dtype == ref.get_tensor(k).dtype and t.shape == ref.get_tensor(k).shape and torch.equal(t, ref.get_tensor(k))
    before = path.read_bytes()
    got["big"].zero_()
    assert path.read_bytes() == before
    path.write_bytes(before[:-1000])
    with TensorFile(path) as f, pytest.raises(ValueError, match="truncated"):
        [f.get_tensor(k) for k in f.keys()]


def test_load_without_a_weight(tmp_path):
    """`exclude` leaves a weight to the caller, `decode_host` gives its values."""
    ref = model(3)
    m = copy.deepcopy(ref)
    names = [e.name for e in amafloat.compress(m, min_numel=1024).entries]
    path = tmp_path / "m.amaf.safetensors"
    amafloat.save(m, path)
    for name in names:
        assert torch.equal(amafloat.decode_host(path, name), ref.get_submodule(name).weight)
    m = copy.deepcopy(ref)
    cm = amafloat.load(m, path, state=False, exclude=names[:1])
    assert [e.name for e in cm.entries] == names[1:]
    with pytest.raises(ValueError, match="not in the file"):
        amafloat.load(copy.deepcopy(ref), path, exclude=["nope"])


@pytest.mark.parametrize("streaming", [False, True])
def test_staged_uploads(tmp_path, monkeypatch, streaming):
    """The uploads of AMD GPUs, through small pinned buffers, on any GPU."""
    from amafloat import _hip

    monkeypatch.setattr(_hip, "_staged", lambda: True)
    monkeypatch.setattr(_hip, "CHUNK", 5000)
    monkeypatch.setattr(_hip, "_rings", {})
    t = torch.randn(3, 7001)
    for x in [t, t.T, t[:0], t[0, 0]]:
        assert torch.equal(_hip.upload(x, "cuda").cpu(), x)
    ref = quantized_model().cuda()
    x = torch.randn(2, 8, 256, device="cuda", dtype=torch.bfloat16)
    want = run(ref, x)
    m = copy.deepcopy(ref).cpu()
    amafloat.compress(m, min_numel=1024)
    path = tmp_path / "m.amaf.safetensors"
    amafloat.save(m, path)
    m = copy.deepcopy(ref).cpu()
    cm = amafloat.load(m, path, host_streaming=streaming, pin_memory=False, unit_elems=1 << 16)
    m.cuda()
    for budget in [0, 10**9, 0]:
        cm.set_budget(budget)
        for a, b in zip(want, run(m, x)):
            assert torch.equal(a, b)
    assert _hip._rings


def test_grid_weights_decode_exactly(tmp_path):
    ref = quantized_model().cuda()
    x = torch.randn(3, 256, device="cuda", dtype=torch.bfloat16)
    want = run(ref, x)
    for kw in [dict(), dict(prefetch=False)]:
        m = copy.deepcopy(ref).cpu()
        cm = amafloat.compress(m, min_numel=1024, pin_large=False, **kw)
        m.cuda()
        st = cm.stats()
        assert st["grid_layers"] == 3, st
        assert st["ratio"] < 0.45, st
        for a, b in zip(want, run(m, x)):
            assert torch.equal(a, b), (kw, st["grid_kinds"])
    # Decoded straight into FP16, exactly like weight.to(float16).
    cm.set_dtype(torch.float16)
    m.half()  # the uncompressed parameters (biases)
    want16 = run(copy.deepcopy(ref).half(), x.half())
    for a, b in zip(want16, run(m, x.half())):
        assert torch.equal(a, b)
    cm.set_dtype(torch.bfloat16)
    m.bfloat16()
    path = tmp_path / "q.amaf.safetensors"
    amafloat.save(m, path)
    with torch.device("meta"):
        m2 = quantized_model()
    amafloat.load(m2, path)
    m2.cuda()
    for a, b in zip(want, run(m2, x)):
        assert torch.equal(a, b)
    m2._amafloat.remove()
    for (k, a), (k2, b) in zip(sorted(ref.state_dict().items()), sorted(m2.state_dict().items())):
        assert k == k2 and torch.equal(a, b), k


def test_f32_wide_grid_weights_decode_exactly(tmp_path):
    """Pre-quantized BF16 weights widened to F32 (with a few exact-F32 exceptions) use the
    grid codec and decode straight to F32 bit-identically (streamed, resident, save/load)."""
    ref = quantized_model().float()
    with torch.no_grad():
        for layer in (ref[0], ref[2], ref[4]):
            flat = layer.weight.view(-1)
            # Off-grid BF16 value (grid exception) plus exact-F32 values (non-zero low
            # 16 bits: F32 exceptions, including index 0 and strided indices).
            flat[1] = (flat[1] + 2e-4).to(torch.bfloat16).float()
            bits = flat.view(torch.int32)
            bits[0] |= 0x1234
            bits[:: max(1, flat.numel() // 4)] |= 0x0001
    ref = ref.cuda()
    x = torch.randn(3, 256, device="cuda", dtype=torch.float32)
    want = run(ref, x)
    m = copy.deepcopy(ref).cpu()
    cm = amafloat.compress(m, min_numel=1024, pin_large=False)
    m.cuda()
    st = cm.stats()
    assert st["grid_layers"] == 3 and st["sources"] == {"f32_bf16": 3}, st
    for a, b in zip(want, run(m, x)):
        assert a.dtype == torch.float32 and torch.equal(a, b), st["grid_kinds"]
    cm.set_budget(1 << 40)
    for a, b in zip(want, run(m, x)):
        assert a.dtype == torch.float32 and torch.equal(a, b), "resident"
    path = tmp_path / "q_f32.amaf.safetensors"
    amafloat.save(m, path)
    with torch.device("meta"):
        m2 = quantized_model().float()
    amafloat.load(m2, path)
    m2.cuda()
    for a, b in zip(want, run(m2, x)):
        assert a.dtype == torch.float32 and torch.equal(a, b), "reloaded"
    m2._amafloat.remove()
    for (k, a), (k2, b) in zip(sorted(ref.state_dict().items()), sorted(m2.state_dict().items())):
        assert k == k2 and a.dtype == b.dtype and torch.equal(a, b), k


def test_compress_from_amaf(tmp_path):
    """`.amaf` (amafloat compress) into a module built without its weights."""
    cli = os.environ.get("AMAFLOAT_CLI") or shutil.which("amafloat")
    if cli is None:
        pytest.skip("needs the amafloat CLI (AMAFLOAT_CLI or PATH)")
    ref = model().cuda()
    x = torch.randn(2, 4, 16, 16, device="cuda", dtype=torch.bfloat16)
    want = run(ref, x)
    save_file({k: v.cpu() for k, v in ref.state_dict().items()}, tmp_path / "m.safetensors")
    subprocess.run([cli, "compress", tmp_path / "m.safetensors", tmp_path / "m.amaf"], check=True)
    f = amafloat.AmafFile(tmp_path / "m.amaf")
    with torch.device("meta"):
        m = model()
    names = [k[: -len(".weight")] for k in f.keys() if k.endswith(".weight") and f.empty(k).numel() >= 1024]
    cm = amafloat.compress_from(m, {n: functools.partial(f.tensor, n + ".weight") for n in names}, offloaded=True)
    done = {e.name + ".weight" for e in cm.entries}
    m.load_state_dict({k: f.tensor(k) for k in f.keys() if k not in done}, strict=False, assign=True)
    m.cuda()
    cm.onload()
    for a, b in zip(want, run(m, x)):
        assert torch.equal(a, b)


class Int8Linear(nn.Module):
    """A quantized layer: int8 codes times a scale per row."""

    def __init__(self, k, n, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        w = torch.randn(n, k, generator=g)
        s = w.abs().amax(1, keepdim=True) / 127
        self.weight = nn.Parameter((w / s).round().to(torch.int8), requires_grad=False)
        self.register_buffer("scale", s)

    def forward(self, x):
        return x @ (self.weight.float() * self.scale).T


def int8_model():
    m = nn.Sequential(Int8Linear(256, 700, 1), nn.Linear(700, 512), Int8Linear(512, 333, 2), Int8Linear(333, 256, 3))
    with torch.no_grad():
        m[1].weight.normal_(0, 0.02)
    m[1].weight.data = m[1].weight.data.to(torch.bfloat16).float()
    return m


def test_int8_codes(tmp_path):
    """int8 weights beside a float one: streamed, resident, host-streamed, saved and loaded."""
    ref = int8_model().cuda()
    x = torch.randn(3, 256, device="cuda")
    want = run(ref, x)
    for kw in [dict(), dict(unit_elems=1 << 16), dict(prefetch=False), dict(host_streaming=True), dict(gps=1)]:
        m = copy.deepcopy(ref).cpu()
        cm = amafloat.compress(m, min_numel=1024, pin_large=False, dtypes=(torch.int8, torch.float32), **kw)
        m.cuda()
        st = cm.stats()
        assert st["sources"] == {"i8": 3, "f32_bf16": 1}, st
        for budget in [0, 10**9, 0]:
            cm.set_budget(budget)
            for a, b in zip(want, run(m, x)):
                assert torch.equal(a, b), (kw, budget)
        cm.offload()
        cm.onload()
        for a, b in zip(want, run(m, x)):
            assert torch.equal(a, b), kw
    path = tmp_path / "i8.amaf.safetensors"
    amafloat.save(m, path)
    m2 = int8_model()
    amafloat.load(m2, path)
    m2.cuda()
    for a, b in zip(want, run(m2, x)):
        assert torch.equal(a, b)
    m2._amafloat.remove()
    for k, a in ref.state_dict().items():
        assert m2.state_dict()[k].dtype == a.dtype and torch.equal(a, m2.state_dict()[k]), k


def test_wrap_and_activate():
    """`set_wrap` changes what the module sees; `activate` decodes without a module call."""
    ref = int8_model().cuda()
    m = copy.deepcopy(ref).cpu()
    cm = amafloat.compress(m, min_numel=1024, pin_large=False, dtypes=(torch.int8,), unit_elems=1 << 16)
    m.cuda()
    x = torch.randn(3, 256, device="cuda")
    want = run(ref, x, reps=1)[0]
    seen = []
    cm.set_wrap("2", lambda w: seen.append(w.device.type) or w.view(w.shape))
    assert torch.equal(run(m, x, reps=1)[0], want) and seen
    for name in ("2", "0", "3", "2"):
        cm.activate(name)
        assert torch.equal(m.get_submodule(name).weight, ref.get_submodule(name).weight), name
    cm.offload()
    assert seen[-1] == "meta"


class ScaledWrap:
    """Like the ComfyUI nodes' wrapper of int8 weights: values that depend on the transform live here."""

    def __init__(self):
        self.patched = self.kept = None

    def __call__(self, w):
        if w.device.type == "meta":
            self.patched = None
        elif self.patched is None and self.kept is not None:
            self.patched = self.kept.to(w.device)
        return w

    def state(self):
        return self.patched

    def keep(self, scale):
        self.kept, self.patched = None if scale is None else scale.cpu(), None


def passes_until_baked(m, cm, x, want, names):
    for _ in range(200):
        assert torch.equal(run(m, x, reps=1)[0], want)
        if all(e.base is not None for e in cm.entries if e.name in names) and cm.baker.thread is None:
            return
        time.sleep(0.01)
    raise AssertionError(f"never compressed: rejected {cm.baker.rejected}, jobs {cm.baker.jobs}, {[(e.name, e.base is not None, e.blob.numel()) for e in cm.entries]}")


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("kw", [dict(), dict(unit_elems=1 << 16), dict(prefetch=False)])
def test_bake(tmp_path, kw, mapped):
    """Patched weights compressed in the background: the same output, and no patching afterwards."""
    ref = int8_model()
    ref[3] = Int8Linear(333, 1500, 3)  # large enough not to be kept decoded
    ref.cuda()
    ref[1].weight.data = ref[1].weight.data.to(torch.bfloat16)
    ref[1].bias.data = ref[1].bias.data.to(torch.bfloat16)
    ref[1].forward = lambda x, f=ref[1]: nn.functional.linear(x.to(torch.bfloat16), f.weight, f.bias).float()
    x = torch.randn(3, 256, device="cuda")
    names, calls = {"0", "1", "3"}, []

    def bf16(m):
        m[1].forward = lambda x, f=m[1]: nn.functional.linear(x.to(torch.bfloat16), f.weight, f.bias).float()
        return m

    def change(name, w):
        w.copy_(w.flip(0)) if w.dtype == torch.int8 else w.mul_(1.5)

    wrap = ScaledWrap()

    def transform(e, w):
        if e.name in names:
            calls.append(e.name)
            change(e.name, w)
            if e.name == "3":
                wrap.patched = torch.full((1,), 7.0, device="cuda")

    patched = bf16(copy.deepcopy(ref))
    with torch.no_grad():
        for n in names:
            change(n, patched.get_submodule(n).weight)
    base, want = run(bf16(ref), x, 1)[0], run(patched, x, 1)[0]
    assert not torch.equal(base, want)

    m = bf16(copy.deepcopy(ref).cpu())
    opts = dict(min_numel=1024, pin_large=False)
    cm = amafloat.compress(m, dtypes=(torch.int8, torch.bfloat16), **opts, **kw)
    if mapped:
        path = tmp_path / "m.amaf.safetensors"
        amafloat.save(m, path)
        m = bf16(copy.deepcopy(ref).cpu())
        cm = amafloat.load(m, path, pin_large=False, **kw)
    m.cuda()
    cm.set_wrap("3", wrap)
    originals = {e.name: e.blob.cpu() for e in cm.entries}
    room = [1 << 40]
    for _ in range(2):  # twice: the second transform starts from the original weights again
        cm.set_weight_transform(transform)
        cm.bake(names, lambda: room[0])
        passes_until_baked(m, cm, x, want, names)
        calls.clear()
        assert all(torch.equal(y, want) for y in run(m, x)) and not calls
        assert wrap.patched.item() == 7
        for budget in (10**9, 0):
            cm.set_budget(budget)
            assert all(torch.equal(y, want) for y in run(m, x)) and not calls
        cm.offload()  # kept in host memory
        assert all(e.base is not None for e in cm.entries if e.name in names)
        cm.onload()
        assert all(torch.equal(y, want) for y in run(m, x)) and not calls
        assert wrap.patched.item() == 7
        cm.set_weight_transform(None)
        assert all(torch.equal(e.blob.cpu(), originals[e.name]) for e in cm.entries)
        assert all(torch.equal(y, base) for y in run(m, x))

    # No room to move them to host memory: back to patching, then compressed again.
    cm.set_weight_transform(transform)
    cm.bake(names, lambda: room[0])
    passes_until_baked(m, cm, x, want, names)
    room[0] = 0
    cm.offload()
    assert all(e.base is None for e in cm.entries)
    cm.onload()
    calls.clear()
    assert all(torch.equal(y, want) for y in run(m, x)) and calls
    room[0] = 1 << 40
    passes_until_baked(m, cm, x, want, names)

    # A saved file holds the original weights.
    out = tmp_path / "saved.amaf.safetensors"
    amafloat.save(m, out)
    assert torch.equal(run(m, x, 1)[0], want)
    m2 = bf16(copy.deepcopy(ref).cpu())
    amafloat.load(m2, out)
    m2.cuda()
    assert torch.equal(run(m2, x, 1)[0], base)
    cm.remove()
    assert torch.equal(run(m, x, 1)[0], base)


def test_bake_skips_weights_that_grow():
    ref = model().cuda()
    x = torch.randn(2, 4, 16, 16, device="cuda", dtype=torch.bfloat16)
    m = copy.deepcopy(ref).cpu()
    cm = amafloat.compress(m, min_numel=1024, pin_large=False)
    m.cuda()
    noise = {e.name: torch.randint(-(2**15), 2**15, e.shape, dtype=torch.int16, device="cuda") & 0x3FFF for e in cm.entries}
    cm.set_weight_transform(lambda e, w: w.copy_(noise[e.name].view(torch.bfloat16)))
    want = run(m, x, 1)[0]
    cm.bake(noise, lambda: 1 << 40)
    for _ in range(50):
        assert torch.equal(run(m, x, 1)[0], want)
        time.sleep(0.01)
    assert cm.baker.rejected == set(noise) and all(e.base is None for e in cm.entries)
