"""LoRAs that stay compressed: the AmaFloat LoRA node.

A plain LoRA on a compressed layer runs beside it (`W x + s * B(A x)`), with A and B decoded
together with the layer. Everything else in the file (DoRA, LoHa, LoKr, weight and bias
differences, layers that are not compressed) becomes ordinary ComfyUI weight patches."""

import logging
import os
import uuid
import weakref

import torch

import comfy.lora
import comfy.lora_convert
import comfy.utils
import comfy.weight_adapter
import folder_paths
from amafloat.integration import LoraBranch as Branch, LoraFactor, add_lora_branches as add_branches
from .state import state

ATTACHMENT = "amafloat_loras"
LIBRARY_BYTES = 2 << 30  # host memory for LoRAs kept per model; the least recently used go first
# Adapters that only add to the weight, and where their DoRA scale is.
_ADDITIVE = {"lora": 4, "loha": 7, "lokr": 8}


class _File:
    """One LoRA file for one compressed model."""

    def __init__(self, path, entries, dtype):
        self.dtype = dtype  # None: the tensors as they are in the file
        sd, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
        self.metadata = metadata
        self.sd = comfy.lora_convert.convert_lora(sd)
        self.branches, self.rest, self.keep = {}, None, "ram"  # weight key -> [(Branch, alpha)]
        self.entries = entries

    def split(self, model):
        loaded = comfy.lora.load_lora(self.sd, comfy.lora.model_lora_keys_unet(model, {}))
        self.sd, self.rest = None, {}
        for target, patch in loaded.items():
            key, offset, function = (target, None, None) if isinstance(target, str) else (tuple(target) + (None,))[:3]
            branch = self._branch(self.entries.get(key), patch, offset) if function is None else None
            if branch is None:
                self.rest[target] = patch
            else:
                self.branches.setdefault(key, []).append((branch, patch.weights[2], offset))
        self.entries = None  # mappings can point back to the model; keep only LoRA factors

    def _factor(self, t):
        return LoraFactor(t if self.dtype is None or t.dtype == self.dtype else t.to(self.dtype))

    def _branch(self, target, patch, offset):
        if target is None or getattr(patch, "name", None) != "lora" or not isinstance(patch, comfy.weight_adapter.WeightAdapterBase):
            return None
        up, down, alpha, mid, dora, reshape = patch.weights
        e, m = target
        shape = list(e.shape)
        if dora is not None or reshape is not None or getattr(m, "groups", 1) != 1 or (offset is not None and (len(shape) != 2 or offset[0] not in (0, 1))):
            return None
        if offset is not None:
            shape[offset[0]] = offset[2]
        rank, inputs = down.shape[0], down.numel() // down.shape[0]
        if mid is None and (up.shape[0], up.numel() // up.shape[0], inputs) != (shape[0], rank, int(e.numel // e.shape[0]) if offset is None else shape[1]):
            return None  # ComfyUI reports it
        part = None if offset is None else (offset[1], offset[2])
        return Branch(self._factor(down), self._factor(up), None if mid is None else self._factor(mid), scale=1.0 if alpha is None else alpha / rank,
                      out_slice=part if part and offset[0] == 0 else None, in_slice=part if part and offset[0] == 1 else None)

    def factors(self):
        return [f for bs in self.branches.values() for b, _, _ in bs for f in b.factors()]

    def nbytes(self):
        return sum(f.ram_bytes() for f in self.factors())


def _targets(cm):
    """ComfyUI weight key -> (entry, module), tied modules included."""
    return {"diffusion_model." + (n + "." if n else "") + "weight": (e, m) for e in cm.weights() for n, m in [(e.name, e.module)] + list(e.tied)}


def _library(cm):
    return state(cm).loras


def _open(path, cm, model, keep, dtype):
    library, st = _library(cm), os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size, dtype)
    if key not in library:
        f = _File(path, _targets(cm), dtype)
        f.split(model)
        library[key] = f
        logging.info("AmaFloat: LoRA %s: %d compressed layers beside the weights (%.0f MiB in RAM), %d ordinary patches",
                     os.path.basename(path), len(f.branches), f.nbytes() / 2**20, len(f.rest))
    library.move_to_end(key)
    f = library[key]
    f.keep = keep
    # The models that use an evicted LoRA still hold it.
    while len(library) > 1 and sum(x.nbytes() for x in library.values()) > LIBRARY_BYTES:
        library.popitem(last=False)
    return f


def active(mp):
    """[(file, strength, {weight key: patches that came before it})] of a ModelPatcher."""
    return mp.get_attachment(ATTACHMENT) or ()


def _additive(patch):
    strength_model, v = patch[2], patch[1]
    if strength_model != 1.0:
        return False
    if isinstance(v, comfy.weight_adapter.WeightAdapterBase):
        i = _ADDITIVE.get(v.name)
        return i is not None and v.weights[i] is None
    return isinstance(v, tuple) and len(v) == 2 and v[0] == "diff"


def plan(mp, cm, selected):
    """What the LoRAs of `mp` need: ({entry name: factors}, {weight key: [(Branch, strength)]}).
    Patches that rescale or replace a weight depend on the order: the LoRAs of such a layer are
    added to its patches in `selected` instead."""
    targets, by_entry, beside, into = _targets(cm), {}, {}, {}
    for f, strength, before in active(mp):
        for key, items in f.branches.items():
            e = targets[key][0]
            merge = e.name in selected and not all(_additive(p) for p in selected[e.name][1])
            fs = by_entry.setdefault(e.name, {})
            for branch, alpha, offset in items:
                fs.update((id(x), x) for x in branch.factors())
                for x in branch.factors():
                    x.merge = merge
                if merge:
                    into.setdefault(e.name, []).append((before.get(key, 0), branch, alpha, offset, strength))
                else:
                    beside.setdefault(key, []).append((branch, strength))
    for name, items in into.items():
        key, patches = selected[name]
        selected[name] = (key, _with_loras(patches, items))
    return {n: list(fs.values()) for n, fs in by_entry.items()}, beside


def _with_loras(patches, items):
    """A function returning `patches` with these LoRAs in their places, from the decoded tensors."""

    def build():
        out = []
        for i in range(len(patches) + 1):
            for before, b, alpha, offset, strength in items:
                if before == i:
                    weights = (b.up.slot_view, b.down.slot_view, alpha, None if b.mid is None else b.mid.slot_view, None, None)
                    out.append((strength, comfy.weight_adapter.LoRAAdapter(set(), weights), 1.0, offset, None))
            out += patches[i : i + 1]
        return out

    return build


def link(cm, beside):
    """Install the forward hooks of these branches (in place of the previous ones)."""
    for h, ref in state(cm).lora_hooks:
        h.remove()
        m = ref()
        if m is not None and type(m).__name__ == "_Int8Linear":
            m.__dict__.pop("comfy_force_forward", None)
    state(cm).lora_hooks = []
    targets = _targets(cm) if beside else {}
    for key, branches in beside.items():
        m = targets[key][1]
        # ComfyUI's fused operations read an int8 weight without calling the module.
        m.comfy_force_forward = True

        def hook(m, args, kwargs, out, branches=branches):
            return add_branches(m, args[0] if args else kwargs["input"], out, branches)

        state(cm).lora_hooks.append((m.register_forward_hook(hook, with_kwargs=True), weakref.ref(m)))


def parked(mp, cm):
    """Compressed tensors of inactive LoRAs that stay in VRAM (keep = vram)."""
    used = {id(f) for f, _, _ in active(mp)}
    return [x for f in _library(cm).values() if f.keep == "vram" and id(f) not in used for x in f.factors() if x.raw is None]


class AmaFloatLora:
    """Apply a LoRA to a compressed model, keeping the LoRA compressed too. Chain for more."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "lora_name": (folder_paths.get_filename_list("loras"),),
            "strength": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}),
            "keep": (["ram", "vram"], {"default": "ram", "tooltip": "Where the compressed LoRA waits while it is not in use. "
                                       "vram: switching back to it needs no upload."}),
            "precision": (["exact", "bf16"], {"default": "exact", "tooltip": "exact: the LoRA's values are kept as they are in the file. "
                                              "bf16: FP16 and F32 LoRAs are rounded to BF16, which takes less memory."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "run"
    CATEGORY = "AmaFloat"
    DESCRIPTION = "Applies a LoRA to an AmaFloat model without unpacking either. Chain several nodes to combine LoRAs. The text encoder is not changed."

    def run(self, model, lora_name, strength, keep="ram", precision="exact"):
        cm = getattr(model.model.diffusion_model, "_amafloat", None)
        if cm is None:
            raise RuntimeError("AmaFloat LoRA: the model is not compressed. Put this node after AmaFloat Compress Model or AmaFloat Load Compressed Model.")
        if strength == 0:
            return (model,)
        f = _open(folder_paths.get_full_path_or_raise("loras", lora_name), cm, model.model, keep, torch.bfloat16 if precision == "bf16" else None)
        if not f.branches and not f.rest:
            raise RuntimeError(f"AmaFloat LoRA: nothing in {lora_name} matches this model")
        out = model.clone()
        before = {key: len(out.patches.get(key, ())) for key in f.branches}
        if f.rest:
            out.add_patches(f.rest, strength)
        if f.metadata:
            out.set_attachments("lora_metadata", f.metadata)
        out.set_attachments(ATTACHMENT, tuple(active(model)) + ((f, strength, before),))
        out.patches_uuid = uuid.uuid4()
        return (out,)
