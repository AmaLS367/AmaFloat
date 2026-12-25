"""Several LoRAs on one compressed model.

The tensors of every loaded LoRA are kept Huffman-coded in host memory. Those of the active
ones are also on the GPU, still compressed, and are decoded together with the layer they
belong to. A plain LoRA runs beside its layer, `W x + s * B(A x)`: the base weights stay as
they are, so changing its strength costs nothing."""

import torch
import torch.nn.functional as F
from torch import nn


def _is_conv(m):
    return isinstance(m, nn.modules.conv._ConvNd)


class Branch:
    """A LoRA beside one Linear or Conv layer. `down`, `up`, `mid` and `bias` are `_Factor`s.
    `out_slice` / `in_slice`: (offset, length) of the output / input features it covers."""

    __slots__ = ("down", "up", "mid", "bias", "scale", "out_slice", "in_slice")

    def __init__(self, down=None, up=None, mid=None, bias=None, scale=1.0, out_slice=None, in_slice=None):
        self.down, self.up, self.mid, self.bias = down, up, mid, bias
        self.scale, self.out_slice, self.in_slice = scale, out_slice, in_slice

    def factors(self):
        return [f for f in (self.down, self.up, self.mid, self.bias) if f is not None]

    def __call__(self, m, x):
        conv = _is_conv(m)
        y = None
        if self.down is not None:
            if self.in_slice is not None:
                x = x.narrow(1 if conv else -1, *self.in_slice)
            down, up = self.down.view.to(x.dtype), self.up.view.to(x.dtype)
            if conv:
                ones = (1,) * len(m.kernel_size)
                convnd = (F.conv1d, F.conv2d, F.conv3d)[len(ones) - 1]
                up = up.reshape(up.shape[0], up.shape[1], *ones)
                if self.mid is not None:
                    h = m._conv_forward(convnd(x, down.reshape(*down.shape[:2], *ones)), self.mid.view.to(x.dtype), None)
                else:  # with the layer's stride, padding and dilation
                    h = m._conv_forward(x, down.reshape(down.shape[0], -1, *m.kernel_size), None)
                y = convnd(h, up)
            else:
                y = F.linear(F.linear(x, down), up)
        if self.bias is not None:
            b = self.bias.view.to(x.dtype)
            b = b.reshape(-1, *[1] * len(m.kernel_size)) if conv else b
            y = b if y is None else y + b
        return y


def _add_linear(x, out, branches):
    """`add_branches` for whole-matrix branches of a Linear layer: all of them in two matrix
    products, the second one accumulating into `out`. Memory traffic, not arithmetic, is what a
    low-rank branch costs, and this way the output is passed over once."""
    dt = x.dtype
    s = [b.scale * strength for b, strength in branches]
    down = [b.down.view.to(dt) for b, _ in branches]
    up = [b.up.view.to(dt) for b, _ in branches]
    h = F.linear(x.reshape(-1, x.shape[-1]), down[0] if len(down) == 1 else torch.cat(down))
    if any(v != s[0] for v in s):
        h = h * torch.cat([h.new_full((d.shape[0],), v) for d, v in zip(down, s)])
        s = [1.0]
    flat = out.reshape(-1, out.shape[-1])
    up = (up[0] if len(up) == 1 else torch.cat(up, 1)).t()
    if torch.is_grad_enabled() or not flat.is_contiguous():
        return torch.addmm(flat, h, up, alpha=s[0]).view(out.shape)
    return flat.addmm_(h, up, alpha=s[0]).view(out.shape)  # a Linear layer's output is its own


def add_branches(m, x, out, branches):
    """The layer's output `out` plus the branches [(Branch, strength)] for its input `x`."""
    if not _is_conv(m) and x.dtype == out.dtype:
        whole = [(b, s) for b, s in branches if b.down is not None and b.out_slice is None and b.in_slice is None]
        if whole:
            out = _add_linear(x, out, whole)
            done = {id(b) for b, _ in whole}
            branches = [(Branch(bias=b.bias, scale=b.scale) if id(b) in done else b, s) for b, s in branches if id(b) not in done or b.bias is not None]
    for b, strength in branches:
        y = b(m, x).to(out.dtype)
        if b.out_slice is None:
            out = torch.add(out, y, alpha=b.scale * strength)
        else:
            out = out.clone()
            out.narrow(1 if _is_conv(m) else -1, *b.out_slice).add_(y, alpha=b.scale * strength)
    return out


# --- adapters that change the weight itself ---------------------------------------------------


def _low_rank(up, down, mid, shape):
    """The weight difference of a LoRA as a tensor of this shape."""
    if mid is None:
        return (up.flatten(1) @ down.flatten(1)).reshape(shape)
    return torch.einsum("or,rs...,si->oi...", up.flatten(1), mid, down.flatten(1)).reshape(shape)


def _hadamard_part(a, b, t):
    return a @ b if t is None else torch.einsum("ij...,jr,ip->pr...", t, b, a)


def _difference(kind, t, shape):
    """Weight difference (F32, without the alpha / rank factor) from an adapter's tensors `t`."""
    if kind == "lora":
        return _low_rank(t["up"], t["down"], t.get("mid"), shape)
    if kind == "diff":
        return t["diff"].reshape(shape)
    if kind == "loha":
        d = _hadamard_part(t["hada_w1_a"], t["hada_w1_b"], t.get("hada_t1")) * _hadamard_part(t["hada_w2_a"], t["hada_w2_b"], t.get("hada_t2"))
        return d.reshape(shape)
    w1 = t["lokr_w1"] if "lokr_w1" in t else t["lokr_w1_a"] @ t["lokr_w1_b"]
    if "lokr_w2" in t:
        w2 = t["lokr_w2"]
    elif "lokr_t2" in t:
        w2 = _hadamard_part(t["lokr_w2_a"], t["lokr_w2_b"], t["lokr_t2"])
    else:
        w2 = t["lokr_w2_a"] @ t["lokr_w2_b"].flatten(1)
    return torch.kron(w1.reshape(*w1.shape, *[1] * (w2.dim() - w1.dim())).contiguous(), w2.contiguous()).reshape(shape)


# --- files ------------------------------------------------------------------------------------

# Key endings, longest first: PEFT / diffusers, older diffusers, kohya and ComfyUI, LyCORIS.
_ENDINGS = {
    ".lora_A.weight": "down", ".lora_A.default.weight": "down", ".lora_down.weight": "down", ".lora.down.weight": "down",
    ".lora_linear_layer.down.weight": "down", "_lora.down.weight": "down",
    ".lora_B.weight": "up", ".lora_B.default.weight": "up", ".lora_up.weight": "up", ".lora.up.weight": "up",
    ".lora_linear_layer.up.weight": "up", "_lora.up.weight": "up",
    ".lora_B.bias": "up_bias", ".lora_B.default.bias": "up_bias", ".lora_mid.weight": "mid",
    ".lora_magnitude_vector": "dora", ".lora_magnitude_vector.weight": "dora", ".lora_magnitude_vector.default.weight": "dora", ".dora_scale": "dora",
    ".alpha": "alpha", ".lora_A.weight.alpha": "alpha", ".lora_down.weight.alpha": "alpha", ".lora.down.weight.alpha": "alpha",
    ".lora_linear_layer.down.weight.alpha": "alpha", "_lora.down.weight.alpha": "alpha",
    ".diff": "diff", ".diff_b": "bias", ".w_norm": "diff", ".b_norm": "bias",
    **{"." + k: k for k in ("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b", "hada_t1", "hada_t2", "lokr_w1", "lokr_w1_a", "lokr_w1_b",
                            "lokr_w2", "lokr_w2_a", "lokr_w2_b", "lokr_t2")},
}
_ORDERED = sorted(_ENDINGS, key=len, reverse=True)
_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "base_model.model.", "transformer.", "unet.", "lora_unet_", "lora_transformer_")
_TEXT = ("text_encoder", "lora_te", "text_encoders.", "clip_l.", "clip_g.", "t5xxl.")
_KINDS = (("loha", {"hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b"}), ("lora", {"down", "up"}), ("diff", {"diff"}))


def _module_name(base, modules, flat):
    """The submodule a LoRA key refers to: by name, without a known prefix, or with `_` for `.`."""
    base = base.replace(".processor.", ".")  # older diffusers: attn1.processor.to_q_lora
    for _ in range(3):
        if base in modules:
            return base + ".0" if base.endswith(".to_out") and base + ".0" in modules else base
        if base in flat:
            return flat[base]
        prefix = next((p for p in _PREFIXES if base.startswith(p)), None)
        if prefix is None:
            return None
        base = base[len(prefix) :]
    return None


def _parse(sd, modules):
    """({module name: {part: tensor}}, [keys that match nothing], [text encoder keys])."""
    flat = {n.replace(".", "_"): n for n in modules if n}
    found, unknown, text = {}, [], []
    for key, t in sd.items():
        if key.startswith(_TEXT):
            text.append(key)
            continue
        end = next((e for e in _ORDERED if key.endswith(e)), None)
        name = _module_name(key[: -len(end)], modules, flat) if end else None
        if name is None or getattr(modules[name], "weight", None) is None:
            unknown.append(key)
        else:
            found.setdefault(name, {})[_ENDINGS[end]] = t
    return found, unknown, text


def _convert(pipeline, sd, module):
    """Keys of other trainers in diffusers names, by the pipeline's own converter."""
    config = getattr(module, "config", None)
    kw = {"unet_config": config} if hasattr(config, "down_block_types") else {}  # SDXL needs it
    out = pipeline.lora_state_dict(dict(sd), **kw)
    if isinstance(out, tuple):
        out, alphas = out[0], out[1] or {}
        out = {**out, **{k: torch.as_tensor(float(v)) for k, v in alphas.items()}}
    return out


def _read(source):
    """(state dict, PEFT config or {}) of a file or dict. diffusers keeps the config in the
    file's header, PEFT in adapter_config.json next to the file."""
    import json
    import os

    if not isinstance(source, (str, os.PathLike)):
        return dict(source), {}
    from safetensors import safe_open

    with safe_open(str(source), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        sd = {k: f.get_tensor(k) for k in f.keys()}
    if "lora_adapter_metadata" in meta:
        return sd, json.loads(meta["lora_adapter_metadata"])
    side = os.path.join(os.path.dirname(str(source)), "adapter_config.json")
    if os.path.basename(str(source)) == "adapter_model.safetensors" and os.path.exists(side):
        with open(side) as f:
            return sd, json.load(f)
    return sd, {}


def _config_scale(config, name, rank):
    """alpha / rank of a module from a PEFT config, or None if the config does not say."""
    import re

    for p in ("", "transformer.", "unet."):
        alpha = config.get(p + "lora_alpha")
        if alpha is None:
            continue
        for pattern, a in (config.get(p + "alpha_pattern") or {}).items():
            if name == pattern or re.fullmatch(rf"(.*\.)?({pattern})", name):
                alpha = a
                break
        return alpha / (rank**0.5 if config.get(p + "use_rslora") else rank)
    return None


class _Layer:
    """One LoRA's part for one module: a `Branch`, tensors to merge into the weight, or both."""

    def __init__(self, name, m, shape, parts, config, factor):
        self.name, self.shape = name, shape
        conv = _is_conv(m)
        parts = dict(parts)
        alpha = parts.pop("alpha", None)
        bias, up_bias, self.dora = parts.pop("bias", None), parts.pop("up_bias", None), parts.pop("dora", None)
        lokr = any(k.startswith("lokr_") for k in parts)
        kind = "lokr" if lokr else next((k for k, need in _KINDS if need <= parts.keys()), None)
        if parts and kind is None:
            raise ValueError(f"LoRA for {name}: incomplete tensors {sorted(parts)}")
        rank = None
        if kind == "lora":
            rank = parts["down"].shape[0]
        elif kind == "loha":
            rank = parts["hada_w1_b"].shape[0]
        elif lokr:
            rank = next((parts[k].shape[0] for k in ("lokr_w2_b", "lokr_w1_b") if k in parts), None)
        self.scale = 1.0
        if rank and alpha is not None:
            self.scale = float(alpha) / rank
        elif kind == "lora":
            self.scale = _config_scale(config, name, rank) or 1.0
        self._check(kind, parts, bias, up_bias)

        self.kind = kind
        plain = kind == "lora" and self.dora is None and (conv or isinstance(m, nn.Linear)) and getattr(m, "groups", 1) == 1
        output = conv or isinstance(m, nn.Linear)  # a bias difference can be added to the output
        self.param_bias = None if bias is None or output else bias
        self.branches = []
        if plain:
            t = {k: factor(v) for k, v in parts.items()}
            self.branches.append(Branch(t["down"], t["up"], t.get("mid"), None if up_bias is None else factor(up_bias), self.scale))
            self.tensors = t
        else:
            self.tensors = {k: factor(v, merge=True) for k, v in parts.items()}
            if up_bias is not None:
                self.branches.append(Branch(bias=factor(up_bias), scale=self.scale))
        if bias is not None and output:
            self.branches.append(Branch(bias=factor(bias)))
        if self.dora is not None:
            self.dora = factor(self.dora, merge=True)
        self.plain = plain

    def _check(self, kind, parts, bias, up_bias):
        """Compare the shapes with the layer's, without computing anything."""
        try:
            if kind is not None:
                meta = {k: torch.empty(v.shape, device="meta") for k, v in parts.items()}
                ok = _difference(kind, meta, self.shape).shape == self.shape
            else:
                ok = True
            ok = ok and all(b is None or b.numel() == self.shape[0] for b in (bias, up_bias))
            if kind == "lora" and "mid" not in parts:
                ok = ok and parts["down"].numel() * self.shape[0] == parts["down"].shape[0] * torch.Size(self.shape).numel()
        except (RuntimeError, IndexError):
            ok = False
        if not ok:
            shapes = {k: tuple(v.shape) for k, v in parts.items()}
            raise ValueError(f"LoRA for {self.name}: tensors {shapes} do not fit a weight of shape {tuple(self.shape)}")

    def factors(self):
        fs = [f for b in self.branches for f in b.factors()]
        seen = {id(f) for f in fs}
        fs += [f for f in self.tensors.values() if id(f) not in seen]
        return fs + ([self.dora] if self.dora is not None else [])

    def merge(self, w, strength):
        """The F32 weight `w` with this adapter."""
        if self.kind is None:
            return w
        d = _difference(self.kind, {k: f.slot_view.float() for k, f in self.tensors.items()}, self.shape)
        if self.dora is None:
            return w.add_(d, alpha=self.scale * strength)
        new = w + self.scale * d
        g = self.dora.slot_view.float()
        # The magnitudes are per output row, or (older files) per input column.
        rows = g.dim() == 1 or g.shape[0] == self.shape[0]
        flat = new.flatten(1) if rows else new.transpose(0, 1).flatten(1)
        norm = flat.norm(dim=1).clamp_min(torch.finfo(torch.float32).eps)
        ratio = g.flatten() / norm
        new *= ratio.reshape(-1, *[1] * (w.dim() - 1)) if rows else ratio.reshape(1, -1, *[1] * (w.dim() - 2))
        return torch.lerp(w, new, strength)


class _Lora:
    def __init__(self, layers, keep):
        self.layers, self.keep, self.strength = layers, keep, 0.0

    def factors(self):
        return [f for l in self.layers.values() for f in l.factors()]


class Loras:
    """The LoRAs loaded on one `CompressedModel` (`cm.loras`)."""

    def __init__(self, cm):
        self.cm, self.loaded, self.hooks, self.saved = cm, {}, [], {}
        self.branches, self.merged, self.active = {}, {}, ()

    def add(self, name, lora):
        self.loaded[name] = lora
        if lora.keep == "vram":
            strengths, self.active = self.strengths(), None  # rebuild with its parked tensors
            self.apply(strengths)

    def strengths(self):
        return {n: l.strength for n, l in self.loaded.items() if l.strength != 0}

    def apply(self, strengths):
        """Make exactly these LoRAs active, in this order."""
        cm = self.cm
        missing = [n for n in strengths if n not in self.loaded]
        if missing:
            raise KeyError(f"no LoRA named {missing[0]!r} is loaded (loaded: {sorted(self.loaded)})")
        strengths = {n: float(s) for n, s in strengths.items() if s != 0}
        for n, l in self.loaded.items():
            l.strength = strengths.get(n, 0.0)
        if tuple(strengths) == self.active and not self.merged and not self.saved:  # only strengths differ
            self._link(strengths)
            return

        entries = {n: e for e in cm.entries for n in [e.name] + [t for t, _ in e.tied]}
        by_module = {}
        for n, s in strengths.items():
            for l in self.loaded[n].layers.values():
                by_module.setdefault(l.name, []).append((l, s))
        self.branches, merged, by_entry, loose = {}, {}, {}, []
        for name, items in by_module.items():
            # DoRA rescales the whole weight, so what comes with it must be merged too, in order.
            whole = any(l.dora is not None for l, _ in items)
            for l, s in items:
                into_weight = l.kind is not None and (whole or not l.plain)
                if into_weight:
                    merged.setdefault(name, []).append((l, s))
                for f in l.tensors.values():
                    f.merge = into_weight
                bs = [b for b in l.branches if not (into_weight and b.down is not None)]
                if into_weight and l.plain and l.branches[0].bias is not None:
                    bs.append(Branch(bias=l.branches[0].bias, scale=l.scale))
                if bs:
                    self.branches.setdefault(name, []).extend((b, n) for n in strengths if self.loaded[n].layers.get(name) is l for b in bs)
                if name in entries:
                    by_entry.setdefault(entries[name].name, []).extend(l.factors())
                else:
                    loose += l.factors()
        self._restore()
        in_entries = {entries[n].name: v for n, v in merged.items() if n in entries}
        stale = set(in_entries) | set(self.merged)
        parked = [f for n, l in self.loaded.items() if l.keep == "vram" and n not in strengths for f in l.factors() if f.raw is None]
        change = {}
        if stale:

            def transform(e, view):
                items = in_entries.get(e.name)
                if items:
                    w = view.to(torch.float32, copy=True)
                    for l, s in items:
                        w = l.merge(w, s)
                    view.copy_(w)

            change = dict(transform=transform if in_entries else None, stale=stale)
        cm.set_factors(by_entry, loose, parked, **change)
        self.merged, self.active = in_entries, tuple(strengths)
        self._patch({n: v for n, v in merged.items() if n not in entries}, by_module)
        self._link(strengths)

    def _link(self, strengths):
        for h in self.hooks:
            h.remove()
        self.hooks = []
        for name, items in self.branches.items():
            now = [(b, strengths[n]) for b, n in items]

            def hook(m, args, kwargs, out, now=now):
                return add_branches(m, args[0] if args else kwargs["input"], out, now)

            self.hooks.append(self.cm.root.get_submodule(name).register_forward_hook(hook, with_kwargs=True))

    def _patch(self, merged, by_module):
        """Adapters of parameters that are not compressed: changed in place, originals kept."""
        device = self.cm.device
        for name, items in merged.items():
            p = self.cm.root.get_submodule(name).weight
            for l, _ in items:  # also when the compressed weights are offloaded now
                for f in l.factors():
                    self._decoded(f)
            w = p.detach().to(device, torch.float32, copy=True)
            for l, s in items:
                w = l.merge(w, s)
            self._write(name + ".weight", p, w)
        for name, items in by_module.items():
            extra = [(l.param_bias, s) for l, s in items if l.param_bias is not None]
            if extra:
                p = self.cm.root.get_submodule(name).bias
                self._write(name + ".bias", p, sum((b.to(p.device, torch.float32) * s for b, s in extra), p.detach().float()))

    def _decoded(self, f):
        if f.slot_view is None:
            self.cm._load_factors([f], torch.cuda.current_stream(self.cm.device), True)

    def _write(self, key, p, value):
        self.saved[key] = (p, p.detach().to("cpu", copy=True))
        with torch.no_grad():
            p.copy_(value)

    def _restore(self):
        with torch.no_grad():
            for p, original in self.saved.values():
                p.copy_(original)
        self.saved = {}

    def originals(self):
        return {k: v for k, (_, v) in self.saved.items()}


# --- API --------------------------------------------------------------------------------------


def _model(module):
    cm = getattr(module, "_amafloat", None)
    if cm is None:
        raise ValueError("the module is not compressed: call amafloat.compress or amafloat.load first")
    return cm


def load_lora(module, source, name, pipeline=None, keep="ram", dtype=None):
    """Load a LoRA for the compressed `module` under `name`; it stays inactive until `set_loras`.

    `source`: a safetensors file or a state dict. `pipeline`: the diffusers pipeline (or its
    class), needed for files that use the key names of other trainers. `keep`: "ram", or
    "vram" to also hold the compressed tensors on the GPU while the LoRA is inactive.
    `dtype`: round the tensors to this dtype first (by default they are kept exactly).
    Plain LoRAs, DoRA, LoHa, LoKr and weight / bias differences are supported."""
    from ._model import _Factor

    cm = _model(module)
    if keep not in ("ram", "vram"):
        raise ValueError(f"keep must be 'ram' or 'vram', not {keep!r}")
    if cm.loras is None:
        cm.loras = Loras(cm)
    if name in cm.loras.loaded:
        raise ValueError(f"a LoRA named {name!r} is already loaded")
    entries = {n: e for e in cm.entries for n in [e.name] + [t for t, _ in e.tied]}
    modules = dict(module.named_modules())
    sd, config = _read(source)
    found, unknown, text = _parse(sd, modules)
    if unknown and pipeline is not None:
        converted = _parse(_convert(pipeline, sd, module), modules)
        if len(converted[0]) > len(found):
            found, unknown, text = converted
            # diffusers leaves these out without a word: usually, but not always, they are zero.
            unknown = unknown + [k for k, t in sd.items() if k.endswith((".diff", ".diff_b")) and "norm" in k and t.any()]
    if not found:
        hint = "" if pipeline is not None else " If it was made for this model, pass pipeline= so that its keys can be converted."
        raise ValueError(f"no key of the LoRA matches the model, e.g. {(unknown or text)[:3]}.{hint}")

    def factor(t, merge=False):
        return _Factor(t if dtype is None else t.to(dtype), merge)

    layers = {}
    for n, parts in found.items():
        m = modules[n]
        shape = torch.Size(entries[n].shape if n in entries else m.weight.shape)
        layer = _Layer(n, m, shape, parts, config, factor)
        if not layer.plain and layer.kind is not None and n in entries and entries[n].src == "i8":
            raise ValueError(f"LoRA for {n}: only plain LoRAs work on int8 layers")
        if isinstance(m, nn.Embedding) and layer.kind is None:
            unknown.append(n)
            continue
        layers[n] = layer
    if unknown:
        import warnings

        warnings.warn(f"LoRA {name!r}: {len(unknown)} keys match nothing in the model and are ignored: {', '.join(unknown[:8])}{', ...' if len(unknown) > 8 else ''}")
    cm.loras.add(name, _Lora(layers, keep))


def set_loras(module, strengths):
    """Make exactly the named LoRAs active, e.g. `{"style": 0.8, "lcm": 1.0}`; `{}` for none."""
    cm = _model(module)
    if cm.loras is None:
        cm.loras = Loras(cm)
    cm.loras.apply(dict(strengths))


def unload_lora(module, name):
    """Remove a loaded LoRA (it is deactivated first)."""
    ls = _model(module).loras
    if ls is None or name not in ls.loaded:
        raise KeyError(f"no LoRA named {name!r} is loaded")
    ls.apply({n: s for n, s in ls.strengths().items() if n != name})
    parked = ls.loaded.pop(name).keep == "vram"
    if parked:
        ls.active = None  # rebuild without its parked tensors
        ls.apply(ls.strengths())


def loras(module):
    """{name: strength, layers, ram_bytes, vram_bytes} of the loaded LoRAs. The decoded copies in
    the shared scratch buffers are not counted (see `stats`)."""
    ls = _model(module).loras
    return {} if ls is None else {
        n: {"strength": l.strength, "layers": len(l.layers), "ram_bytes": sum(f.ram_bytes() for f in l.factors()), "vram_bytes": sum(f.vram_bytes() for f in l.factors())}
        for n, l in ls.loaded.items()
    }
