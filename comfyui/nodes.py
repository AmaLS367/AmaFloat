"""ComfyUI nodes for AmaFloat: lossless Huffman-coded BF16 / int8 diffusion-model weights in VRAM.

The compressed layers are plain `torch.nn` modules whose `weight` is decoded right before use
(see `crates/amafloat-torch`). ComfyUI discovers their weight names from metadata-only state
dict entries. Weight patches are applied to the decoded buffers instead of the compressed blobs.
The compressed weights follow the model: they go to the GPU when ComfyUI loads the model and
back to host memory when it unloads it.
"""

import dataclasses
import functools
import inspect
import json
import logging
import os
import weakref

import torch

import comfy.cli_args
import comfy.float
import comfy.lora
import comfy.model_detection
import comfy.model_management
import comfy.model_patcher
import comfy.patcher_extension
import comfy.utils
import folder_paths

import amafloat
from amafloat.integration import CompressedCheckpoint, weight_transform
from .state import models, state

try:
    from . import lora
except ImportError:  # amafloat-torch without multi-LoRA support
    lora = None

CB_KEY = "amafloat"
SUFFIX = ".amaf.safetensors"
AMAF_SUFFIX = ".amaf"
MIN_NUMEL = 1 << 16  # weights with fewer values stay as they are
COMPRESSIBLE = (torch.bfloat16, torch.float16, torch.float32)
INT8_FORMAT = "int8_tensorwise"  # ComfyUI's int8 layers (plain or rotated), stored as int8 codes


def _cast(t, x):
    if t is None or (t.dtype == x.dtype and t.device == x.device):
        return t
    return t.to(device=x.device, dtype=x.dtype)


class _Linear(torch.nn.Linear):
    _amafloat_dtype = None  # ComfyUI rounds the float weights of a quantized model to this at load

    def forward(self, x):
        weight = self.weight if self._amafloat_dtype is None else self.weight.to(self._amafloat_dtype)
        return torch.nn.functional.linear(x, _cast(weight, x), _cast(self.bias, x))


def _conv(base):
    class Conv(base):
        def forward(self, x, *args, **kwargs):
            return self._conv_forward(x, _cast(self.weight, x), _cast(self.bias, x))

    Conv.__name__ = Conv.__qualname__ = "AmaFloat" + base.__name__
    return Conv


# Like comfy.ops: weight and bias follow the input's dtype (manual casting, float32 inputs).
_PLAIN = {torch.nn.Linear: _Linear, **{c: _conv(c) for c in (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)}}


class _Int8Linear(torch.nn.Module):
    """A ComfyUI int8 layer whose codes are compressed. `weight` is the same `QuantizedTensor`
    ComfyUI would use, around the decoded codes, so its int8 kernels run unchanged."""

    weight_function = []
    bias_function = []
    comfy_force_forward = False

    @property
    def weight(self):
        # ComfyUI's fused operations (e.g. activation + linear) read the weight without calling
        # the module, so the forward pre-hook does not run: decode here.
        cm, entry = self._amafloat_entry
        if state(cm).running:
            cm.activate(entry.name)
        return self.__dict__["weight"]

    def forward(self, x):
        weight = self.weight.to(dtype=x.dtype)
        if self._full_precision_mm:
            weight = weight.dequantize()
        return torch.nn.functional.linear(x, weight, _cast(self.bias, x))

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        for name, value in self._amafloat_extra.items():  # weight_scale, comfy_quant
            destination[prefix + name] = value


class _Int8Wrap:
    """Builds the `QuantizedTensor` of one layer around its decoded codes. The scales follow
    the codes: on the GPU while the weights are, in host memory otherwise."""

    def __init__(self, template):
        self.cls, self.layout, self.params = type(template), template._layout_cls, template._params
        self.params = dataclasses.replace(self.params, scale=self.params.scale.detach().cpu())
        self.on_gpu = self.patched = self.kept = None

    def __call__(self, codes):
        if codes.device.type == "meta":  # offloaded
            self.on_gpu = self.patched = None
            return self.cls(codes, self.layout, self.params)
        if self.kept is not None and self.patched is None:
            self.patched = dataclasses.replace(self.base(codes.device), scale=self.kept.to(codes.device))
        params = self.patched or self.base(codes.device)
        return self.cls(codes, self.layout, params)

    def base(self, device):
        if self.on_gpu is None:
            self.on_gpu = dataclasses.replace(self.params, scale=self.params.scale.to(device))
        return self.on_gpu

    def state(self):
        """The scales of the patched weight just decoded, for `keep`."""
        return self.patched.scale

    def keep(self, scale):
        """The compressed codes are now those of the patched weight, which has these scales
        (None: the original ones again)."""
        self.kept, self.patched = None if scale is None else scale.cpu(), None

    def store(self, quantized, codes):
        """Keep a requantized (patched) weight: the codes in place, the scales here."""
        codes.copy_(quantized._qdata)
        if self.patched is None:
            self.patched = dataclasses.replace(self.base(codes.device), scale=quantized._params.scale.clone())
        else:  # decoded again with the same patches: the same values
            self.patched.scale.copy_(quantized._params.scale)


def _mixed_linear(m):
    """A linear layer of ComfyUI's mixed-precision (quantized) models. Has no `weight` until loaded."""
    return hasattr(type(m), "quant_format") and type(m).__name__ == "Linear"


def _compressible_module(m):
    # Of the mixed-precision classes only the linear layers: others (expert banks) read
    # their weight in ways of their own.
    return _mixed_linear(m) or (hasattr(m, "weight") and not hasattr(type(m), "quant_format"))


def _int8_weight(m):
    """The module's weight if it is an int8 layer that can be compressed, else None."""
    w = m._parameters.get("weight")
    if not _mixed_linear(m) or m.quant_format != INT8_FORMAT or not isinstance(getattr(w, "_qdata", None), torch.Tensor):
        return None
    params = w._params
    ok = w._qdata.dim() == 2 and w._qdata.dtype == torch.int8 and not (getattr(params, "tiled", False) or getattr(params, "transposed", False))
    return w if ok and getattr(m, "pre_quant_scale", None) is None else None


def _adopt_int8(cm, e, template):
    """Turn a ComfyUI int8 module into `_Int8Linear`, with the codes coming from entry `e`."""
    m = e.module
    template = type(template)(template._qdata.to("meta"), template._layout_cls, template._params)
    m.__dict__.pop("weight", None)
    m._parameters["weight"] = template
    extra = {k: v for k, v in m.state_dict().items() if k not in ("weight", "bias")}
    del m._parameters["weight"]
    m.__class__ = _Int8Linear
    m._amafloat_entry, m._amafloat_extra = (cm, e), extra
    cm.set_wrap(e.name, _Int8Wrap(template))


def _plain_class(cls):
    """A plain torch module class for a ComfyUI op class (comfy.ops.*.Linear -> _Linear)."""
    if hasattr(cls, "quant_format") and cls.__name__ == "Linear":
        return _Linear  # a float layer of a mixed-precision model: not derived from nn.Linear
    for c in cls.__mro__:
        if c.__module__.startswith("torch.nn."):
            return _PLAIN.get(c, c)
    return cls


def _detach_from_comfy_ops(cm):
    """Compressed layers run as plain torch modules: ComfyUI's cast path would copy the
    decoded weight into its own buffers (or keep the BF16 weight resident)."""
    if state(cm).run_hooks is None:
        state(cm).run_hooks = (cm.root.register_forward_pre_hook(lambda *_: setattr(state(cm), "running", True)),
                               cm.root.register_forward_hook(lambda *_: setattr(state(cm), "running", False), always_call=True))
    for e in cm.weights():
        for m in e.modules():
            if isinstance(m, _Int8Linear):
                continue
            plain = _plain_class(type(m))
            if _mixed_linear(m) and m.factory_kwargs["dtype"] != e.dtype:
                m._amafloat_dtype = m.factory_kwargs["dtype"]
            if plain is not type(m):
                m.__class__ = plain
            for attr in ("_v", "_v_weight", "_v_signature", "comfy_cast_weights", "weight_function", "bias_function",
                         "weight_lowvram_function", "bias_lowvram_function"):
                m.__dict__.pop(attr, None)
            # Fused ComfyUI linear operations can bypass the forward pre-hook that
            # activates the decoded weight. Always go through the module's forward.
            m.comfy_force_forward = True


def _weight_key(name):
    return (name + "." if name else "") + "weight"


def _expose_compressed_weights(cm):
    """Advertise the names and shapes expected by ComfyUI's LoRA key mapping."""
    if state(cm).metadata_hook is not None:
        return
    placeholders = {
        _weight_key(name): torch.empty_strided(e.shape, e.stride, dtype=e.source_dtype, device="meta")
        for e in cm.weights() for name in [e.name] + [t for t, _ in e.tied]
    }

    def state_dict_post_hook(module, state_dict, prefix, local_metadata):
        if getattr(module, "_amafloat", None) is cm:
            for name, placeholder in placeholders.items():
                state_dict.setdefault(prefix + name, placeholder)

    state(cm).metadata_hook = cm.root.register_state_dict_post_hook(state_dict_post_hook)


def _compressed_patches(mp, cm):
    """Collect the current clone's patches, without handing scratch weights to ComfyUI."""
    selected = {}
    for e in cm.weights():
        keys = ["diffusion_model." + _weight_key(name) for name in [e.name] + [t for t, _ in e.tied]]
        for key in keys:
            if key in mp.weight_wrapper_patches:
                raise RuntimeError(f"AmaFloat does not support weight wrapper patches on {key}")
            if key not in mp.patches:
                continue
            if len(keys) != 1:
                raise RuntimeError(f"AmaFloat does not support separate patches on tied weight {key}")
            patches = mp.patches[key]
            shape = comfy.lora.calculate_shape(patches, e.module.weight, key)
            if tuple(shape) != e.shape:
                raise RuntimeError(f"AmaFloat cannot resize compressed weight {key} from {e.shape} to {shape}")
            selected[e.name] = (key, patches)
    return selected


def _make_weight_transform(selected, dynamic):
    """Use the same patch calculator as ComfyUI on one decoded weight at a time."""
    if not selected:
        return None

    def transform(entry, weight):
        patch = selected.get(entry.name)
        if patch is None:
            return
        key, patches = patch
        if callable(patches):  # with LoRAs of the AmaFloat LoRA node, decoded by now
            patches = patches()
        if entry.source_encoding == "i8":
            # As ComfyUI: patch the dequantized weight and quantize it again, with new scales.
            wrap = entry.wrapper
            quantized = wrap.cls(weight, wrap.layout, wrap.base(weight.device))
            dtype = quantized.dtype if dynamic else comfy.model_management.lora_compute_dtype(weight.device)
            value = quantized.to(dtype=dtype).dequantize()
            result = comfy.lora.calculate_weight(patches, value, key, **({"intermediate_dtype": dtype} if dynamic else {}))
            # Its dynamic loader seeds the rounding with the module's name, the other one with the key.
            seed = comfy.utils.string_to_seed(key.removesuffix(".weight") if dynamic else key)
            wrap.store(quantized.requantize_from_float(result, scale="recalculate", stochastic_rounding=seed), weight)
            return
        if dynamic:
            # ComfyUI's dynamic loader computes its LowVramPatch in the weight dtype.
            result = comfy.lora.calculate_weight(patches, weight, key, intermediate_dtype=weight.dtype)
        else:
            # Match the conventional ModelPatcher's full-precision merge and rounding.
            dtype = comfy.model_management.lora_compute_dtype(weight.device)
            result = comfy.lora.calculate_weight(patches, weight.to(dtype, copy=True), key)
            result = comfy.float.stochastic_rounding(result, weight.dtype, seed=comfy.utils.string_to_seed(key))
        if result.shape != weight.shape:
            raise RuntimeError(f"AmaFloat patch changed the shape of {key}")
        if result is not weight:
            weight.copy_(result)

    return weight_transform(transform)


def _drop_patched_scales(cm):
    if cm.on_gpu:
        torch.cuda.synchronize(cm.device)
    for e in cm.weights():
        if isinstance(e.wrapper, _Int8Wrap):
            e.wrapper.patched = None


def _host_room():
    """Host memory that patched weights may take: the rest stays free for other models."""
    cpu = torch.device("cpu")
    mm = comfy.model_management
    return mm.get_free_memory(cpu) - max(4 << 30, mm.get_total_memory(cpu) // 8)


def _auto_budget(cm, reserve_mb):
    """Budget for budget_mb = -1, evaluated after the first forward pass: free VRAM minus that
    pass's working memory (activations, casts, scratch) minus the reserve."""
    dev = cm.device
    torch.cuda.synchronize(dev)
    base = torch.cuda.memory_allocated(dev)
    torch.cuda.reset_peak_memory_stats(dev)

    def budget():
        free, _ = torch.cuda.mem_get_info(dev)
        cached = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
        work = max(0, torch.cuda.max_memory_allocated(dev) - base)
        nbytes = max(0, free + cached + cm.resident_bytes() - work - int(reserve_mb * 2**20))
        logging.info(f"AmaFloat: auto budget {nbytes / 2**20:.0f} MiB (free {free / 2**20:.0f}, working set {work / 2**20:.0f} MiB)")
        return nbytes

    return budget


def _layer_dtype(m):
    d = getattr(m, "weight_comfy_model_dtype", None)
    return d if d in (torch.bfloat16, torch.float16) else torch.bfloat16


def _offload(cm):
    """Take the weights off the GPU. Those with a LoRA merged in wait in host memory for the next
    run if that leaves plenty of it free. Returns whether they do."""
    keep = cm.baking
    if cm.on_gpu:
        total = comfy.model_management.get_total_memory(torch.device("cpu"))
        keep = keep and _host_room() >= cm.stats()["compressed_bytes"] + total // 8
        cm.offload(patched=keep)
    return keep


_loading = set()  # ids of the models ComfyUI is loading right now


def _bytes_to_load(patcher):
    """VRAM the model still needs for its weights, the compressed ones included."""
    cm = _compressed(patcher)
    if cm is None:
        return patcher.model_size() - patcher.loaded_size()
    # Its model_size() may be from before the compression.
    rest = sum(p.numel() * p.element_size() for p in patcher.model.parameters() if p.device.type == "cpu")
    return rest + (0 if cm.on_gpu or cm.host_streaming else cm.stats()["compressed_bytes"])


def _compressed(patcher):
    model = getattr(patcher, "model", None)
    return getattr(getattr(model, "diffusion_model", None), "_amafloat", None) or getattr(model, "_amafloat_clip", None)


def _free_vram(dev):
    """Free VRAM. HIP does not count what the desktop and other programs take on an AMD card, the
    driver does (Linux)."""
    free = comfy.model_management.get_free_memory(dev)
    try:
        p = torch.cuda.get_device_properties(dev)
        with open(f"/sys/bus/pci/devices/{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0/mem_info_vram_used") as f:
            used = int(f.read())
    except (OSError, ValueError, AttributeError):  # not an AMD card, or not Linux
        return free
    cached = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
    return min(free, p.total_memory - used + cached)


def _make_room(patchers, memory_required, minimum=0):
    """Free VRAM for models about to be loaded, where ComfyUI would not. With dynamic VRAM it
    unloads no model for another one but pages weights out on demand. It cannot page out the
    compressed weights, and does not know that they are about to be loaded. Idle models go
    completely: what stays of them would be missing once sampling needs more than estimated.

    `minimum` is ComfyUI's estimate for a batch of one, without reserves: `memory_required` counts
    two and would warn about videos that fit."""
    mm = comfy.model_management
    batch = {id(p.model) for p in patchers}
    for dev in {p.load_device for p in patchers if not mm.is_device_cpu(p.load_device)}:
        here = [p for p in patchers if p.load_device == dev]
        ours = [cm for p in here if (cm := _compressed(p)) is not None]
        idle = [cm for cm in models() if cm.on_gpu and cm.device == dev and not state(cm).sampling and all(cm is not o for o in ours)]
        if not ours and not idle:
            continue
        need = 1.1 * sum(_bytes_to_load(p) for p in here) + max(mm.minimum_inference_memory(), memory_required + mm.extra_reserved_memory())
        if idle and need > _free_vram(dev):
            for cm in idle:
                _offload(cm)
            mm.soft_empty_cache()
        if ours and need > (free := _free_vram(dev)):
            logging.info(f"AmaFloat: unloading idle models ({need / 2**20:.0f} MiB needed, {free / 2**20:.0f} MiB free)")
            mm.free_memory(1e30, dev, keep_loaded=[m for m in mm.current_loaded_models if m.model is not None and id(m.model.model) in batch])
            least, free = sum(_bytes_to_load(p) for p in here) + minimum, _free_vram(dev)
            if least > free and not all(cm.host_streaming for cm in ours):
                logging.warning(f"AmaFloat: this will probably not fit in VRAM (about {least / 2**20:.0f} MiB needed, {free / 2**20:.0f} MiB free). "
                                "Set host_streaming to \"on\" in the AmaFloat node, and load LoRAs with the AmaFloat LoRA node.")


def _wrap_loader():
    mm = comfy.model_management
    original = mm.load_models_gpu
    if hasattr(original, "_amafloat"):
        return

    @functools.wraps(original)
    def load_models_gpu(models_, memory_required=0, *args, **kw):
        models_ = list(models_)
        patchers = {id(p): p for m in models_ for p in [m, *m.model_patches_models()] if hasattr(p, "model")}.values()
        added = {id(p.model) for p in patchers} - _loading
        _loading.update(added)
        try:
            if models():
                _make_room(patchers, memory_required, kw.get("minimum_memory_required") or 0)
            return original(models_, memory_required, *args, **kw)
        finally:
            _loading.difference_update(added)

    load_models_gpu._amafloat = True
    mm.load_models_gpu = load_models_gpu


_wrap_loader()


def _installed(patcher):
    return CB_KEY in patcher.callbacks.get(comfy.patcher_extension.CallbacksMP.ON_PRE_RUN, {})


def _cover_other_patchers(model, cm, budget_mb, reserve_mb):
    """Compression happens in place, in the model ComfyUI caches. MODEL outputs from before the
    Compress node share it and know nothing about it: set them up when they first run."""
    state(cm).budget = budget_mb, reserve_mb
    if state(cm).cover_hook is not None:
        return
    ref = weakref.ref(model)

    def hook(*_):
        mp = getattr(ref(), "current_patcher", None)
        if mp is not None and not _installed(mp):
            _install(mp, cm, *state(cm).budget)(mp)

    state(cm).cover_hook = cm.root.register_forward_pre_hook(hook, prepend=True)


def _install(patcher, cm, budget_mb, reserve_mb):
    """Keep the compressed weights in step with ComfyUI's loading / unloading of the model.
    Returns the function that loads them for a patcher about to run."""
    # Preserve the loader's existing accounting before adding logical weight metadata.
    patcher.model_size()
    _expose_compressed_weights(cm)
    _cover_other_patchers(patcher.model, cm, budget_mb, reserve_mb)
    # What the weights are set up for now: shared by all patchers of the model.

    def is_active(mp):
        return state(cm).patcher is not None and state(cm).patcher() is mp

    def on_load(mp, device_to, *args, **kw):
        if device_to is not None and comfy.model_management.is_device_cpu(device_to):
            return
        selected = _compressed_patches(mp, cm)
        by_entry, beside = lora.plan(mp, cm, selected) if lora else ({}, {})
        patch_id = (mp.patches_uuid, mp.is_dynamic()) if selected else None
        if lora:
            parked = lora.parked(mp, cm)
            factors = {id(f): f.merge for fs in by_entry.values() for f in fs}, {id(f) for f in parked}
            if patch_id != state(cm).patches or factors != state(cm).factors:
                change = {}
                if patch_id != state(cm).patches:
                    _drop_patched_scales(cm)
                    change = dict(transform=_make_weight_transform(selected, mp.is_dynamic()), stale={e.name for e in cm.weights()})
                cm.set_factors(by_entry, (), parked, **change)
                state(cm).factors = factors
            lora.link(cm, beside)
        elif patch_id != state(cm).patches:
            _drop_patched_scales(cm)
            cm.set_weight_transform(_make_weight_transform(selected, mp.is_dynamic()))
        if patch_id != state(cm).patches:
            state(cm).patches = patch_id
            if selected:
                logging.info("AmaFloat: applying weight patches to %d compressed layers", len(selected))
        # Decode straight into the dtype ComfyUI would cast each layer's weight to when it loads
        # it (FP16 for most layers where it computes in FP16): no extra cast per forward pass.
        cm.set_dtype(_layer_dtype)
        # Compress the patched weights as well, instead of patching them after every decode.
        if selected and not cm.baking:
            cm.bake(selected, _host_room)
        if not cm.on_gpu:
            cm.onload()
        if budget_mb >= 0:
            cm.set_budget(int(budget_mb * 2**20))
        else:
            cm.profile_budget(budget_factory=lambda: _auto_budget(cm, reserve_mb))
        state(cm).patcher = weakref.ref(mp)

    def on_pre_run(mp):
        # The legacy ModelPatcher can skip ON_LOAD if the ordinary parameters are
        # already loaded, even though a previous clone offloaded the compressed ones.
        if not cm.on_gpu or not is_active(mp):
            on_load(mp, mp.load_device)
        state(cm).sampling = True

    def on_detach(mp, unpatch_all=True, *args, **kw):
        # Clones share the compressed module. A discarded clone must not evict
        # the weights that another clone is currently using.
        if state(cm).patcher is not None and not is_active(mp):
            return
        # ComfyUI also detaches a model right before it loads it again: ON_LOAD sorts out what changed.
        if not unpatch_all and id(mp.model) in _loading:
            return
        state(cm).sampling = False
        if not _offload(cm):
            _drop_patched_scales(cm)
            cm.set_weight_transform(None)
            state(cm).patches = None
        if lora:
            lora.link(cm, {})
            cm.set_factors({})
            state(cm).factors = ({}, set())
        state(cm).patcher = None

    def on_cleanup(mp):
        state(cm).sampling = False
        if hasattr(cm, "release_cache"):  # the VAE that usually follows needs the host memory more
            cm.release_cache()

    for cb_type, fn in ((comfy.patcher_extension.CallbacksMP.ON_LOAD, on_load),
                        (comfy.patcher_extension.CallbacksMP.ON_PRE_RUN, on_pre_run),
                        (comfy.patcher_extension.CallbacksMP.ON_CLEANUP, on_cleanup),
                        (comfy.patcher_extension.CallbacksMP.ON_DETACH, on_detach)):
        patcher.remove_callbacks_with_key(cb_type, CB_KEY)
        patcher.add_callback_with_key(cb_type, CB_KEY, fn)
    return on_pre_run


def _budget_inputs():
    return {
        # Step 1: the frontend rounds to min + k * step, a larger one would turn 0 into -1.
        "budget_mb": ("INT", {"default": 0, "min": -1, "max": 1 << 20, "step": 1,
                              "tooltip": "Extra VRAM (MiB) for layers kept decoded as BF16 (no decode cost). "
                                         "0 = fully compressed, -1 = all free VRAM minus reserve_mb."}),
        "reserve_mb": ("INT", {"default": 1024, "min": 0, "max": 1 << 20, "step": 64,
                               "tooltip": "With budget_mb = -1: VRAM left free for activations, VAE, ..."}),
    }


def _host_streaming_input():
    return {"host_streaming": (["auto", "on", "off"], {"default": "auto",
        "tooltip": "Keep compressed weights in pinned host RAM and stream layer groups to CUDA. Auto enables this when the full compressed model exceeds GPU capacity."})}


def _host_streaming(value):
    return "auto" if value == "auto" else value == "on"


def _pin_args():
    """Follow ComfyUI's --disable-pinned-memory (amafloat-torch 0.2.0 has no such option)."""
    if getattr(comfy.cli_args.args, "disable_pinned_memory", False) and "pin_memory" in inspect.signature(amafloat.CompressedModel).parameters:
        return {"pin_memory": False}
    return {}


def _compress_model(dm, device, min_numel, **kw):
    """`amafloat.compress` that also takes the codes of int8 layers."""
    mods = dict(dm.named_modules())
    if not any(hasattr(type(m), "quant_format") for m in mods.values()):
        return amafloat.compress(dm, device=device, min_numel=min_numel, offloaded=True, **kw)
    int8 = {n: w for n, m in mods.items() if (w := _int8_weight(m)) is not None and w._qdata.numel() >= min_numel}
    templates = {n: type(w)(w._qdata.to("meta"), w._layout_cls, w._params) for n, w in int8.items()}
    sources = {}
    w = None
    for n, m in mods.items():
        w = m._parameters.get("weight")
        if n in int8:
            sources[n] = lambda m=m: m._parameters["weight"]._qdata
        elif _compressible_module(m) and type(w) in (torch.Tensor, torch.nn.Parameter) and w.dtype in COMPRESSIBLE and w.numel() >= min_numel:
            sources[n] = lambda m=m: m._parameters["weight"]
    del int8, w
    cm = amafloat.compress_from(dm, sources, device=device, offloaded=True, **kw)
    for e in cm.weights():
        if e.name in templates:
            _adopt_int8(cm, e, templates[e.name])
    return cm


def _unload(model):
    """Without dynamic VRAM, ComfyUI writes LoRAs into the weights of the loaded model and keeps the
    original ones aside. Unloading puts them back, so that they are the ones to be compressed."""
    mm = comfy.model_management
    if any(m.model is not None and m.model.model is model.model for m in mm.current_loaded_models):
        getattr(mm, "unload_model_and_clones", lambda _: mm.unload_all_models())(model)


class AmaFloatCompress:
    """Compress the BF16 and int8 weights of a diffusion model (in place, on the CPU)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            **_budget_inputs(),
            "min_numel": ("INT", {"default": MIN_NUMEL, "min": 1, "max": 1 << 30,
                                  "tooltip": "Weights with fewer values stay as they are."}),
        }, "optional": _host_streaming_input()}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "run"
    CATEGORY = "AmaFloat"
    DESCRIPTION = "Lossless: keeps the model's large weights Huffman-coded in VRAM (BF16: ~2/3 of the size, int8: ~90 %); outputs are bit-identical."

    def run(self, model, budget_mb, reserve_mb, min_numel, host_streaming="auto"):
        dm = model.model.diffusion_model
        cm = getattr(dm, "_amafloat", None)
        if cm is None:
            if not model.is_dynamic():
                _unload(model)
            device = comfy.model_management.get_torch_device()
            try:
                cm = _compress_model(dm, device, min_numel, host_streaming=_host_streaming(host_streaming), **_pin_args())
            except ValueError:
                raise RuntimeError("AmaFloat: the model has no compressible weights (BF16, FP16, int8, or BF16/FP16 values in F32; "
                                   "load it with weight_dtype 'default' on a GPU with BF16 support, or start ComfyUI with --bf16-unet)")
            _detach_from_comfy_ops(cm)
            st = cm.stats()
            logging.info(f"AmaFloat: {st['layers']} layers, {st['bf16_bytes'] / 2**20:.0f} -> {st['compressed_bytes'] / 2**20:.0f} MiB")
        out = model.clone()
        _install(out, cm, budget_mb, reserve_mb)
        return (out,)


class AmaFloatSave:
    """Save a compressed diffusion model to models/diffusion_models/<name>.amaf.safetensors."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "filename": ("STRING", {"default": "model"}),
        }}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "AmaFloat"

    def run(self, model, filename):
        dm = model.model.diffusion_model
        if getattr(dm, "_amafloat", None) is None:
            raise RuntimeError("AmaFloat Save: the model is not compressed (use AmaFloat Compress first)")
        if model.patches or model.injections.get("bypass_lora") or (lora and lora.active(model)):
            raise RuntimeError("AmaFloat Save stores the base weights. Remove the LoRA before saving, or merge it before compression.")
        name = filename if filename.endswith(SUFFIX) else filename + SUFFIX
        # ComfyUI lists the old models/unet first.
        roots = folder_paths.get_folder_paths("diffusion_models")
        root = next((r for r in roots if os.path.basename(os.path.normpath(r)) == "diffusion_models"), roots[0])
        path = os.path.join(root, name)
        amafloat.save(dm, path)
        logging.info(f"AmaFloat: saved {path}")
        return ()


def _amaf_files():
    files = [f for f in folder_paths.get_filename_list("diffusion_models") if f.endswith(SUFFIX)]
    # ComfyUI does not list the .amaf extension (and its own loaders could not read it).
    for root in folder_paths.get_folder_paths("diffusion_models"):
        if os.path.isdir(root):
            files += [f for f in folder_paths.recursive_search(root)[0] if f.endswith(AMAF_SUFFIX)]
    return sorted(set(files))


def _build_model(sd, path, metadata=None):
    """The empty ComfyUI model (and its patcher) for a state dict of meta tensors."""
    model_config = comfy.model_detection.model_config_from_unet(sd, "", metadata=metadata)
    if model_config is None:
        raise RuntimeError(f"AmaFloat: could not detect the model type of {path}")
    load_device = comfy.model_management.get_torch_device()
    offload_device = comfy.model_management.unet_offload_device()
    # The same compute dtype as ComfyUI's own loader picks for the original file.
    quantized = getattr(model_config, "quant_config", None) is not None
    dtype = comfy.model_management.unet_dtype(model_params=comfy.utils.calculate_parameters(sd),
                                              supported_dtypes=list(model_config.supported_inference_dtypes),
                                              weight_dtype=None if quantized else comfy.utils.weight_dtype(sd))
    manual_cast = comfy.model_management.unet_manual_cast(None if quantized else dtype, load_device, model_config.supported_inference_dtypes)
    model_config.set_inference_dtype(dtype, manual_cast, device=load_device)
    model = model_config.get_model(sd, "")
    patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=load_device, offload_device=offload_device)
    if not comfy.model_management.is_device_cpu(offload_device):
        model.to(offload_device)
    return model, patcher, load_device


def _load_rest(model, cm, rest, keys, assign):
    """Load the uncompressed tensors `rest` through ComfyUI (dtype handling, lazy init). `keys`:
    entry name -> (key, dtype) of its weight in the file.

    Layers of a mixed-precision (quantized) model set themselves up from their weight: they get
    a one-element tensor expanded to its shape, and what ComfyUI makes of it (layout, scales)
    becomes the wrapper of the decoded weight."""
    mixed = [e for e in cm.weights() if _mixed_linear(e.module)]
    for e in mixed:
        key, dtype = keys[e.name]
        rest[key] = torch.zeros((1,) * len(e.shape), dtype=dtype).expand(e.shape)
    model.load_model_weights(rest, "", assign=assign)
    for e in mixed:
        if e.source_encoding == "i8":
            template = _int8_weight(e.module)
            if template is None:
                raise RuntimeError(f"AmaFloat: {e.name} is not an int8 layer this ComfyUI version supports")
            _adopt_int8(cm, e, template)
        else:
            cm.reset_weight(e.name)


def _load_amaf(path, budget_mb, reserve_mb, host_streaming="auto"):
    """`load_compressed` for a `.amaf` file (`amafloat compress` of a BF16 checkpoint): the
    tensors are decoded on the CPU one at a time and re-encoded for the GPU."""
    f = amafloat.AmafFile(path)
    sd = {k: f.empty(k) for k in f.keys()}
    source = {id(t): k for k, t in sd.items()}  # survives ComfyUI's key renaming
    # As ComfyUI's loader: strip the prefix a full checkpoint has.
    prefix = comfy.model_detection.unet_prefix_from_state_dict(sd)
    sd = comfy.utils.state_dict_prefix_replace(dict(sd), {prefix: ""}, filter_keys=True) or sd
    model, patcher, load_device = _build_model(sd, path, f.metadata)
    dm = model.diffusion_model
    modules = dict(dm.named_modules(remove_duplicate=False))
    weights = {}  # module name -> name in the file
    int8 = {k[: -len("comfy_quant")] + "weight" for k, t in sd.items() if k.endswith(".comfy_quant")
            and json.loads(f.tensor(source[id(t)]).numpy().tobytes()).get("format") == INT8_FORMAT}
    int8 = {source[id(sd[k])] for k in int8 if k in sd and sd[k].dtype == torch.int8 and sd[k].dim() == 2}
    for key, t in model.model_config.process_unet_state_dict(dict(sd)).items():
        name, _, leaf = key.rpartition(".")
        if (leaf == "weight" and id(t) in source and t.numel() >= MIN_NUMEL and (t.dtype in COMPRESSIBLE or source[id(t)] in int8)
                and name in modules and _compressible_module(modules[name])):
            weights[name] = source[id(t)]
    try:
        cm = amafloat.compress_from(dm, {n: functools.partial(f.tensor, k) for n, k in weights.items()},
                                    device=load_device, offloaded=True,
                                    host_streaming=_host_streaming(host_streaming), **_pin_args())
    except ValueError:
        raise RuntimeError(f"AmaFloat: {path} has no compressible weights (BF16, FP16, int8, or BF16/FP16 values in F32)")
    done = {source_name for e in cm.weights() for n in [e.name] + [t for t, _ in e.tied] if (source_name := weights.get(n))}
    # Everything else goes through ComfyUI's own loading, under the file's (unrenamed) keys.
    rest = {k: f.tensor(source[id(t)]) for k, t in sd.items() if source[id(t)] not in done}
    renamed = {source[id(t)]: (k, t.dtype) for k, t in sd.items()}
    _load_rest(model, cm, rest, {e.name: renamed[weights[e.name]] for e in cm.weights() if e.name in weights}, patcher.is_dynamic())
    _detach_from_comfy_ops(cm)
    _install(patcher, cm, budget_mb, reserve_mb)
    st = cm.stats()
    logging.info(f"AmaFloat: {st['layers']} layers, {st['bf16_bytes'] / 2**20:.0f} -> {st['compressed_bytes'] / 2**20:.0f} MiB")
    return patcher


def load_compressed(path, budget_mb=0, reserve_mb=1024, host_streaming="auto"):
    """Build a ComfyUI MODEL from a file written by AmaFloat Save, without ever holding the
    BF16 weights."""
    if path.endswith(AMAF_SUFFIX):
        return _load_amaf(path, budget_mb, reserve_mb, host_streaming)
    checkpoint = CompressedCheckpoint(path)
    sd = checkpoint.empty_state()

    model, patcher, load_device = _build_model(sd, path)
    cm = amafloat.load(model.diffusion_model, path, device=load_device, offloaded=True, state=False,
                       host_streaming=_host_streaming(host_streaming), **_pin_args())
    rest = checkpoint.state()
    _load_rest(model, cm, rest, {e.name: (_weight_key(e.name), e.source_dtype) for e in cm.weights()}, patcher.is_dynamic())
    _detach_from_comfy_ops(cm)
    _install(patcher, cm, budget_mb, reserve_mb)
    if cm.host_streaming:
        logging.info("AmaFloat: streaming compressed weights from host RAM")
    return patcher


class AmaFloatLoader:
    """Load a compressed diffusion model (*.amaf.safetensors or *.amaf in models/diffusion_models)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "unet_name": (_amaf_files(),),
            **_budget_inputs(),
        }, "optional": _host_streaming_input()}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "run"
    CATEGORY = "AmaFloat"

    def run(self, unet_name, budget_mb, reserve_mb, host_streaming="auto"):
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        return (load_compressed(path, budget_mb, reserve_mb, host_streaming),)


class _HostEmbedding(torch.nn.Module):
    """A token embedding whose table stays in host memory: only the rows of a prompt are needed."""

    def __init__(self, table):
        super().__init__()
        self.table = [table]  # in a list, so that ComfyUI does not see (and move) a weight

    @property
    def weight(self):
        return self.table[0]

    def forward(self, ids, out_dtype=None):
        rows = torch.nn.functional.embedding(ids.cpu(), self.table[0])
        return rows.to(device=ids.device, dtype=out_dtype or rows.dtype)


def load_compressed_clip(path, clip_type, host_streaming="auto"):
    """Build a ComfyUI CLIP from a text encoder file in the layout of AmaFloat Save."""
    import comfy.sd

    if not hasattr(amafloat, "decode_host"):
        raise RuntimeError("AmaFloat: loading a compressed text encoder needs a newer amafloat-torch than 0.4.0")
    checkpoint = CompressedCheckpoint(path)
    sd = checkpoint.empty_state()
    # ComfyUI detects and builds the encoder from names and shapes; there are no values to load yet.
    original, comfy.sd.CLIP.load_sd = comfy.sd.CLIP.load_sd, lambda *_, **__: ([], [])
    try:
        clip = comfy.sd.load_text_encoder_state_dicts([dict(sd)], embedding_directory=folder_paths.get_folder_paths("embeddings"), clip_type=clip_type)
    finally:
        comfy.sd.CLIP.load_sd = original
    te = clip.cond_stage_model
    root = getattr(getattr(te, getattr(te, "clip", "") or "", None), "transformer", None)
    # With dynamic VRAM the layers have no parameters yet: look for the modules.
    modules = dict(root.named_modules()) if root is not None else {}
    if unknown := [k for k in sd if not hasattr(modules.get(k.rpartition(".")[0]), k.rpartition(".")[2])]:
        raise RuntimeError(f"AmaFloat: unsupported text encoder {path}: {unknown[:4]}")
    embedding = next((n for n, m in root.named_modules() if m is root.get_input_embeddings()), None)
    host = [embedding] if f"{embedding}.weight" in sd and f"{embedding}.weight" not in (rest := checkpoint.state()) else []
    if host:
        root.set_input_embeddings(_HostEmbedding(amafloat.decode_host(path, embedding)))
    device = clip.patcher.load_device
    cm = amafloat.load(root, path, device=device, offloaded=True, state=False, exclude=host, disk_cache=0,  # one pass per prompt: nothing to reuse
                       host_streaming=_host_streaming(host_streaming), **_pin_args())
    # Assigned, not copied: the empty parameters may be on the meta device.
    root.load_state_dict(rest, strict=False, assign=True)
    for p in root.parameters():
        p.requires_grad_(False)
    _detach_from_comfy_ops(cm)
    te._amafloat_clip = cm

    def onload(*_):
        if not cm.on_gpu:
            cm.onload()

    # Images go through the vision part before the encoder itself runs.
    for m in (root, getattr(root, "visual", None)):
        if m is not None:
            m.register_forward_pre_hook(onload, prepend=True)
    clip.patcher.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_DETACH, CB_KEY, lambda *_, **__: cm.offload() if cm.on_gpu else None)
    st = cm.stats()
    logging.info(f"AmaFloat: text encoder, {st['layers']} layers, {st['bf16_bytes'] / 2**20:.0f} -> {st['compressed_bytes'] / 2**20:.0f} MiB"
                 + (", read from the drive for every prompt" if st.get("disk_streaming") else ""))
    return clip


class AmaFloatCLIPLoader:
    """Load a compressed text encoder (*.amaf.safetensors in models/text_encoders)."""

    @classmethod
    def INPUT_TYPES(cls):
        import nodes

        return {"required": {
            "clip_name": (sorted(f for f in folder_paths.get_filename_list("text_encoders") if f.endswith(SUFFIX)),),
            "type": nodes.CLIPLoader.INPUT_TYPES()["required"]["type"],
        }, "optional": _host_streaming_input()}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "run"
    CATEGORY = "AmaFloat"

    def run(self, clip_name, type, host_streaming="auto"):
        import comfy.sd

        path = folder_paths.get_full_path_or_raise("text_encoders", clip_name)
        return (load_compressed_clip(path, getattr(comfy.sd.CLIPType, type.upper()), host_streaming),)


NODE_CLASS_MAPPINGS = {
    "AmaFloatCLIPLoader": AmaFloatCLIPLoader,
    "AmaFloatCompress": AmaFloatCompress,
    "AmaFloatSave": AmaFloatSave,
    "AmaFloatLoader": AmaFloatLoader,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AmaFloatCLIPLoader": "AmaFloat Load Compressed CLIP",
    "AmaFloatCompress": "AmaFloat Compress Model",
    "AmaFloatSave": "AmaFloat Save Compressed Model",
    "AmaFloatLoader": "AmaFloat Load Compressed Model",
}
if lora:
    NODE_CLASS_MAPPINGS["AmaFloatLora"] = lora.AmaFloatLora
    NODE_DISPLAY_NAME_MAPPINGS["AmaFloatLora"] = "AmaFloat LoRA"
