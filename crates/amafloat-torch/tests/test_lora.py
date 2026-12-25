"""LoRAs on compressed models (needs CUDA)."""
import copy

import pytest
import torch
from torch import nn

import amafloat
from amafloat._lora import Branch, add_branches
from amafloat._model import _Factor
from test_torch import model, run

X = dict(size=(2, 4, 16, 16), device="cuda", dtype=torch.bfloat16)


SOURCE = {}  # the plain tensor of each factor


def factor(t):
    f = _Factor(t)
    SOURCE[id(f)] = t
    KEEP.append(f)
    return f


KEEP = []


def factors(shape, rank=16, seed=0, dtype=torch.bfloat16):
    """down, up of a LoRA for a weight of this shape (convolutions: k x k down, 1 x 1 up)."""
    g = torch.Generator().manual_seed(seed)
    down = torch.randn(rank, *shape[1:], generator=g) * 0.05
    up = torch.randn(shape[0], rank, *[1] * (len(shape) - 2), generator=g) * 0.02
    return down.to(dtype), up.to(dtype)


def reference(ref, name, branches):
    """The same branch arithmetic on an uncompressed module, with plain GPU factors."""
    m = ref.get_submodule(name)
    for b, _ in branches:
        for f in (b.down, b.up):
            f.view = SOURCE[id(f)].cuda()
    return m.register_forward_hook(lambda m, a, o: add_branches(m, a[0], o, branches))


MODES = {
    "streamed": dict(),
    "small units": dict(unit_elems=1 << 16),
    "no prefetch": dict(prefetch=False),
    "resident": dict(budget=1 << 30),
    "host": dict(host_streaming=True),
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_branch_matches_plain(mode, dtype):
    ref = model().cuda()
    m = copy.deepcopy(ref).cpu()
    x = torch.randn(**X)
    layers = {"0": (64, 4, 3, 3), "3": (320, 64), "5": (320, 320), "15": (1000, 320)}
    plain = run(ref, x)[0]

    def make():
        return {n: [(Branch(*map(factor, factors(s, seed=i, dtype=dtype)), scale=0.5), 0.8),
                    (Branch(*map(factor, factors(s, 4, seed=50 + i, dtype=dtype))), 1.0)] for i, (n, s) in enumerate(layers.items())}

    want_b, got_b = make(), make()
    hooks = [reference(ref, n, b) for n, b in want_b.items()]
    want = run(ref, x)
    assert not torch.equal(want[0], plain)
    [h.remove() for h in hooks]

    cm = amafloat.compress(m, min_numel=4096, **MODES[mode])
    m.cuda()
    run(m, x)
    names = {e.name for e in cm.entries}
    fs = {n: [f for b, _ in bs for f in b.factors()] for n, bs in got_b.items()}
    cm.set_factors({n: f for n, f in fs.items() if n in names}, [f for n, l in fs.items() if n not in names for f in l])
    hooks = [m.get_submodule(n).register_forward_hook(lambda m, a, o, b=b: add_branches(m, a[0], o, b)) for n, b in got_b.items()]
    for a, b in zip(want, run(m, x)):
        assert torch.equal(a, b)

    # Schedule changes with the LoRAs active.
    for change in (lambda: cm.set_budget(300_000), lambda: cm.set_budget(0), lambda: (cm.offload(), cm.onload()), lambda: cm.set_budget(1 << 30)):
        change()
        for a in run(m, x):
            assert torch.equal(a, want[0])
    [h.remove() for h in hooks]
    cm.set_factors({}, [])
    assert torch.equal(run(m, x)[0], plain)


def test_out_and_in_slice():
    l = nn.Linear(8, 12).cuda()
    x = torch.randn(3, 8, device="cuda")
    down, up = factors((4, 8), 2, dtype=torch.float32)
    b = Branch(factor(down), factor(up), out_slice=(4, 4))
    b2 = Branch(factor(down[:, :3]), factor(torch.cat([up] * 3)), in_slice=(5, 3))
    for f in b.factors() + b2.factors():
        f.view = SOURCE[id(f)].cuda()
    d = torch.zeros(12, 8)
    d[4:8] += up @ down
    d[:, 5:8] += torch.cat([up] * 3) @ down[:, :3]
    want = l(x) + x @ d.cuda().T
    assert torch.allclose(add_branches(l, x, l(x), [(b, 1.0), (b2, 1.0)]), want, atol=1e-6)


def test_factors_are_compressed():
    down, up = factors((2048, 2048), 32)
    f = _Factor(down)
    assert f.blob is not None and f.ram_bytes() < 0.8 * down.numel() * 2
    assert _Factor(down[:, :8]).blob is None  # too small to gain
    assert _Factor(torch.randn(256, 256)).blob is None  # genuine F32
