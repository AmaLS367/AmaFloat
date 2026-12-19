"""Bit-exactness of amafloat.compress / save / load against the BF16 module (needs CUDA)."""
import copy

import torch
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
