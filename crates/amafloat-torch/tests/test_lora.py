"""LoRAs on compressed models (needs CUDA)."""
import copy
import gc

import pytest
import torch
from torch import nn

from safetensors.torch import save_file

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


# --- load_lora / set_loras --------------------------------------------------------------------

LAYERS = {"0": (64, 4, 3, 3), "3": (320, 64), "5": (320, 320), "7": (320, 320), "15": (1000, 320)}


def lora_file(seed=0, fmt="peft", rank=8, alpha=None, layers=LAYERS):
    names = {"peft": ("transformer.{}.lora_A.weight", "transformer.{}.lora_B.weight"), "diffusers": ("unet.{}.lora.down.weight", "unet.{}.lora.up.weight"),
             "kohya": ("lora_unet_{}.lora_down.weight", "lora_unet_{}.lora_up.weight"), "comfy": ("diffusion_model.{}.lora_A.weight", "diffusion_model.{}.lora_B.weight")}[fmt]
    sd = {}
    for i, (n, shape) in enumerate(layers.items()):
        for key, t in zip(names, factors(shape, rank, seed * 100 + i)):
            sd[key.format(n)] = t
        if alpha is not None:
            sd[names[0].format(n).split(".lora")[0] + ".alpha"] = torch.tensor(float(alpha))
    return sd


def compressed(**kw):
    ref = model().float()  # BF16 values, computed in F32: small errors show
    with torch.no_grad():
        for l in ref:
            if hasattr(l, "weight"):
                l.weight *= 4  # the output then depends on every layer
    m = copy.deepcopy(ref)
    cm = amafloat.compress(m, min_numel=4096, **kw)
    m.cuda()
    x = torch.randn(**X).float()
    return ref.cuda(), m, cm, x


def delta(sd, n, fmt_scale=1.0):
    d, u = (next(v for k, v in sd.items() if k.split(".lora_")[0].endswith(n) and e in k).float() for e in ("lora_A", "lora_B"))
    return (u.flatten(1) @ d.flatten(1)).cuda() * fmt_scale


def merged_copy(ref, deltas):
    """F32 model with these weight differences."""
    r = copy.deepcopy(ref).float()
    with torch.no_grad():
        for n, d in deltas:
            w = r.get_submodule(n).weight
            w += d.reshape(w.shape)
    return r


def close(got, want, plain, tol=2e-3):
    """The error is measured against what the LoRA changes."""
    effect = (plain - want).norm()
    assert effect / want.norm() > 0.01
    err = (got - want).norm() / effect
    assert err < tol, err


@pytest.mark.parametrize("mode", MODES)
def test_two_loras_equal_the_merged_weights(mode):
    ref, m, cm, x = compressed(**MODES[mode])
    plain = run(m, x)[0]
    a, b = lora_file(1), lora_file(2, rank=4, alpha=2)
    amafloat.load_lora(m, a, "a")
    amafloat.load_lora(m, b, "b", keep="vram")
    assert torch.equal(run(m, x)[0], plain)
    amafloat.set_loras(m, {"a": 0.8, "b": 1.5})
    want = merged_copy(ref, [(n, delta(a, n) * 0.8) for n in LAYERS] + [(n, delta(b, n) * 1.5 * 2 / 4) for n in LAYERS])(x.float())
    both = run(m, x)
    assert torch.equal(both[0], both[2])
    close(both[0], want, plain)

    amafloat.set_loras(m, {"b": 1.0})
    close(run(m, x)[0], merged_copy(ref, [(n, delta(b, n) * 2 / 4) for n in LAYERS])(x.float()), plain)
    amafloat.set_loras(m, {"b": 1.5, "a": 0.8})
    close(run(m, x)[0], want, plain)
    amafloat.unload_lora(m, "a")
    assert list(amafloat.loras(m)) == ["b"]
    amafloat.set_loras(m, {})
    assert torch.equal(run(m, x)[0], plain)


@pytest.mark.parametrize("cache", [0, None])
def test_lora_with_weights_from_the_drive(tmp_path, cache):
    """The layers are read from the file in every pass, their LoRA tensors come from RAM."""
    ref, m, cm, x = compressed(host_streaming=True)
    path = tmp_path / "m.amaf.safetensors"
    amafloat.save(m, path)
    d = copy.deepcopy(ref).cpu()
    disk = amafloat.load(d, path, host_streaming=True, disk_streaming=True, disk_cache=cache)
    d.cuda()
    assert disk.disk is not None
    for net in (m, d):
        amafloat.load_lora(net, lora_file(1), "a")
        amafloat.set_loras(net, {"a": 0.8})
    want, got = run(m, x), run(d, x)
    assert all(torch.equal(a, b) for a, b in zip(want, got))
    amafloat.set_loras(d, {})
    amafloat.set_loras(m, {})
    assert torch.equal(run(d, x)[0], run(m, x)[0]) and not torch.equal(run(d, x)[0], want[0])


def test_key_formats_and_header_alpha(tmp_path):
    _, m, _, x = compressed()
    outs = []
    for fmt in ("peft", "diffusers", "kohya", "comfy"):
        amafloat.load_lora(m, lora_file(1, fmt, alpha=4), fmt)
        amafloat.set_loras(m, {fmt: 1.0})
        outs.append(run(m, x)[0])
    save_file(lora_file(1), tmp_path / "l.safetensors", metadata={"lora_adapter_metadata": '{"transformer.r": 8, "transformer.lora_alpha": 4}'})
    amafloat.load_lora(m, tmp_path / "l.safetensors", "file")
    amafloat.set_loras(m, {"file": 1.0})
    outs.append(run(m, x)[0])
    assert all(torch.equal(o, outs[0]) for o in outs)
    amafloat.load_lora(m, lora_file(1), "no alpha")
    amafloat.set_loras(m, {"no alpha": 0.5})  # scale 1 * 0.5 = alpha 4 / rank 8
    assert torch.equal(run(m, x)[0], outs[0])


def test_mistakes_are_reported():
    _, m, cm, x = compressed()
    plain = run(m, x)[0]
    with pytest.raises(ValueError, match="no key.*other.layer"):
        amafloat.load_lora(m, {"other.layer.lora_A.weight": torch.ones(2, 4)}, "wrong")
    with pytest.raises(ValueError, match="LoRA for 5"):
        amafloat.load_lora(m, lora_file(layers={"5": (320, 64)}), "shape")
    with pytest.raises(ValueError, match="LoRA for 15"):
        amafloat.load_lora(m, lora_file(layers={"15": (320, 320)}), "shape")
    with pytest.warns(UserWarning, match="1 keys.*nothing.here"):
        amafloat.load_lora(m, {**lora_file(), "nothing.here.lora_A.weight": torch.ones(2, 4)}, "a")
    with pytest.raises(ValueError, match="already"):
        amafloat.load_lora(m, lora_file(), "a")
    with pytest.raises(KeyError, match="nope"):
        amafloat.set_loras(m, {"a": 1.0, "nope": 1.0})
    with pytest.raises(KeyError):
        amafloat.unload_lora(m, "nope")
    amafloat.set_loras(m, {"a": 0})
    assert torch.equal(run(m, x)[0], plain) and amafloat.loras(m)["a"]["strength"] == 0


def test_memory_and_strength_changes():
    big = nn.Sequential(*[nn.Linear(2048, 2048) for _ in range(8)]).to(torch.bfloat16)
    cm = amafloat.compress(big)
    big.cuda()
    x = torch.randn(4, 2048, device="cuda", dtype=torch.bfloat16)
    run(big, x)
    layers = {"0": (2048, 2048), "1": (2048, 2048)}
    gc.collect()  # models of earlier tests
    before = torch.cuda.memory_allocated()
    amafloat.load_lora(big, lora_file(1, rank=64, layers=layers), "a")
    raw = 4 * 64 * 2048 * 2
    info = amafloat.loras(big)["a"]
    assert torch.cuda.memory_allocated() == before and info["vram_bytes"] == 0 and info["ram_bytes"] < 0.8 * raw
    amafloat.set_loras(big, {"a": 1.0})
    assert 0 < amafloat.loras(big)["a"]["vram_bytes"] < 0.8 * raw
    out = run(big, x)[0]
    builds = []
    cm._build, build = lambda: builds.append(1), cm._build
    amafloat.set_loras(big, {"a": 0.5})
    assert not builds and not torch.equal(run(big, x)[0], out)
    cm._build = build
    amafloat.set_loras(big, {})
    assert torch.cuda.memory_allocated() <= before + (1 << 20)


# --- adapters merged into the weight ------------------------------------------------------------


def special(kind, shape, seed=0):
    """(tensors by ending, F32 function weight -> weight with the adapter at strength s)."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: (torch.randn(*s, generator=g) * 0.1).to(torch.bfloat16)
    o, i = shape[0], torch.Size(shape[1:]).numel()
    if kind == "loha":
        t = dict(hada_w1_a=r(o, 4), hada_w1_b=r(4, i), hada_w2_a=r(o, 4), hada_w2_b=r(4, i), alpha=torch.tensor(2.0))
        d = (t["hada_w1_a"].float() @ t["hada_w1_b"].float()) * (t["hada_w2_a"].float() @ t["hada_w2_b"].float()) * 0.5
    elif kind == "lokr":
        t = dict(lokr_w1=r(4, 4), lokr_w2_a=r(o // 4, 8), lokr_w2_b=r(8, i // 4), alpha=torch.tensor(4.0))
        d = torch.kron(t["lokr_w1"].float(), t["lokr_w2_a"].float() @ t["lokr_w2_b"].float()) * 0.5
    elif kind == "diff":
        t = dict(diff=r(*shape) * 0.1)
        d = t["diff"].float()
    else:
        t = {"lora_down.weight": r(4, *shape[1:]), "lora_up.weight": r(o, 4, *[1] * (len(shape) - 2)), "alpha": torch.tensor(2.0), "dora_scale": r(o, *[1] * (len(shape) - 1)).abs() + 0.3}
        d = t["lora_up.weight"].float().flatten(1) @ t["lora_down.weight"].float().flatten(1) * 0.5
        g_ = t["dora_scale"].float().reshape(-1, 1).cuda()

        def dora(w, s):
            f = w.flatten(1) + d.cuda()
            f = f * g_ / f.norm(dim=1, keepdim=True)
            return (w.flatten(1) + s * (f - w.flatten(1))).reshape(w.shape)

        return t, dora
    return t, lambda w, s: w + s * d.cuda().reshape(w.shape)


@pytest.mark.parametrize("mode", ["streamed", "small units", "resident", "host"])
@pytest.mark.parametrize("kind", ["loha", "lokr", "diff", "dora"])
def test_merged_adapters(mode, kind):
    ref, m, cm, x = compressed(**MODES[mode])
    plain, before = run(m, x)[0], {k: v.clone() for k, v in m.state_dict().items() if v.device.type != "meta"}
    names = ["0", "3", "5", "9"]  # "0" is not compressed
    assert "0" not in {e.name for e in cm.entries}
    shapes = {n: tuple(ref.get_submodule(n).weight.shape) for n in names}
    sp = {n: special(kind, s, j) for j, (n, s) in enumerate(shapes.items())}
    sd = {f"diffusion_model.{n}.{k}": v for n, (t, _) in sp.items() for k, v in t.items()}
    sd["diffusion_model.16.diff"] = torch.full((1000,), 0.25)  # LayerNorm
    sd["diffusion_model.16.diff_b"] = torch.full((1000,), 0.5)
    sd["diffusion_model.5.diff_b"] = torch.full((320,), 0.125)
    amafloat.load_lora(m, sd, "s")
    l = lora_file(3, layers={"5": (320, 320), "7": (320, 320)})
    amafloat.load_lora(m, l, "plain")

    def want(order, s):
        r = copy.deepcopy(ref).float()
        with torch.no_grad():
            for n, w in ((n, r.get_submodule(n).weight) for n in shapes | {"7": 0}):
                for step in order:
                    if step == "s" and n in sp:
                        w.copy_(sp[n][1](w, s))
                    elif step == "plain" and n in ("5", "7"):
                        w += delta(l, n)
            r[16].weight += 0.25 * s
            r[16].bias += 0.5 * s
        h = r[5].register_forward_hook(lambda m, a, o: o + 0.125 * s)
        return r(x.float())

    for order, s in ((["s"], 1.0), (["s"], 0.5), (["plain", "s"], 1.0), (["s", "plain"], 1.0)):
        amafloat.set_loras(m, {n: s if n == "s" else 1.0 for n in order})
        got = run(m, x)
        assert torch.equal(got[0], got[2])
        close(got[0], want(order, s), plain, 1e-2)
    cm.offload(), cm.onload()
    assert torch.equal(run(m, x)[0], got[0])
    amafloat.set_loras(m, {})
    assert torch.equal(run(m, x)[0], plain)
    for k, v in before.items():
        assert torch.equal(m.state_dict()[k], v), k


def test_save_and_remove_use_the_base_weights(tmp_path):
    ref, m, cm, x = compressed()
    plain = run(m, x)[0]
    sd = lora_file(1) | {"16.diff": torch.ones(1000), "9.diff": torch.ones(320, 320)}
    amafloat.load_lora(m, sd, "a")
    amafloat.set_loras(m, {"a": 1.0})
    assert not torch.equal(run(m, x)[0], plain)
    amafloat.save(m, tmp_path / "m.safetensors")
    with torch.device("meta"):
        m2 = model()
    amafloat.load(m2, tmp_path / "m.safetensors")
    m2.cuda()
    assert torch.equal(run(m2, x)[0], plain)
    cm.remove()
    assert torch.equal(run(m, x)[0], plain)
    want, got = ref.state_dict(), m.state_dict()
    assert want.keys() == got.keys()
    for k in want:
        assert torch.equal(got[k], want[k]), k


def test_real_key_sets_convert_without_peft():
    diffusers = pytest.importorskip("diffusers")

    class Block(nn.Module):  # one block with the names of diffusers' Wan transformer
        def __init__(self):
            super().__init__()
            self.attn1 = nn.ModuleDict({"to_q": nn.Linear(256, 256)})

    root = nn.Module()
    root.blocks = nn.ModuleList([Block()])
    root.to(torch.bfloat16)
    amafloat.compress(root, min_numel=1024)
    down, up = factors((256, 256), 4)
    sd = {"diffusion_model.blocks.0.self_attn.q.lora_down.weight": down, "diffusion_model.blocks.0.self_attn.q.lora_up.weight": up,
          "diffusion_model.blocks.0.self_attn.q.diff_b": torch.ones(256)}
    with pytest.raises(ValueError, match="pipeline="):
        amafloat.load_lora(root, sd, "a")
    amafloat.load_lora(root, sd | {"diffusion_model.blocks.0.norm3.diff": torch.zeros(256)}, "zero", pipeline=diffusers.WanPipeline)
    with pytest.warns(UserWarning, match="norm3.diff"):  # dropped by the converter
        amafloat.load_lora(root, sd | {"diffusion_model.blocks.0.norm3.diff": torch.ones(256)}, "norm", pipeline=diffusers.WanPipeline)
    amafloat.load_lora(root, sd, "a", pipeline=diffusers.WanPipeline)
    layer = root._amafloat.loras.loaded["a"].layers["blocks.0.attn1.to_q"]
    assert layer.plain and layer.branches[0].bias is not None


def test_old_attention_processor_keys():
    root = nn.Module()
    root.attn1 = nn.Module()
    root.attn1.to_q, root.attn1.to_out = nn.Linear(256, 256), nn.ModuleList([nn.Linear(256, 256), nn.Dropout(0.0)])
    root.to(torch.bfloat16)
    amafloat.compress(root, min_numel=1024)
    sd = {}
    for n in ("to_q", "to_out"):
        down, up = factors((256, 256), 4)
        k = f"unet.attn1.processor.{n}_lora."
        sd |= {k + "down.weight": down, k + "up.weight": up, k + "down.weight.alpha": torch.tensor(2.0)}
    amafloat.load_lora(root, sd, "a")
    layers = root._amafloat.loras.loaded["a"].layers
    assert set(layers) == {"attn1.to_q", "attn1.to_out.0"} and all(l.scale == 0.5 for l in layers.values())
