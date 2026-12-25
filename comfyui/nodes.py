"""ComfyUI nodes for AmaFloat: lossless Huffman-coded BF16 diffusion-model weights in VRAM.

The compressed layers are plain `torch.nn` modules whose `weight` is decoded right before use
(see `crates/amafloat-torch`). ComfyUI discovers their weight names from metadata-only state
dict entries. Weight patches are applied to the decoded buffers instead of the compressed blobs.
The compressed weights follow the model: they go to the GPU when ComfyUI loads the model and
back to host memory when it unloads it.
"""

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
from amafloat._amaf import DTYPES
from amafloat._model import BLOB_PREFIX, EXC_IDX_PREFIX, EXC_VAL_PREFIX, FORMATS, META_KEY, SRC_DTYPE

CB_KEY = "amafloat"
SUFFIX = ".amaf.safetensors"
AMAF_SUFFIX = ".amaf"
MIN_NUMEL = 1 << 16  # weights with fewer values stay as they are
COMPRESSIBLE = (torch.bfloat16, torch.float16, torch.float32)
_OUR_PREFIXES = (BLOB_PREFIX, EXC_IDX_PREFIX, EXC_VAL_PREFIX)


def _cast(t, x):
    if t is None or (t.dtype == x.dtype and t.device == x.device):
        return t
    return t.to(device=x.device, dtype=x.dtype)


class _Linear(torch.nn.Linear):
    def forward(self, x):
        return torch.nn.functional.linear(x, _cast(self.weight, x), _cast(self.bias, x))


def _conv(base):
    class Conv(base):
        def forward(self, x, *args, **kwargs):
            return self._conv_forward(x, _cast(self.weight, x), _cast(self.bias, x))

    Conv.__name__ = Conv.__qualname__ = "AmaFloat" + base.__name__
    return Conv


# Like comfy.ops: weight and bias follow the input's dtype (manual casting, float32 inputs).
_PLAIN = {torch.nn.Linear: _Linear, **{c: _conv(c) for c in (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)}}


def _plain_class(cls):
    """A plain torch module class for a ComfyUI op class (comfy.ops.*.Linear -> _Linear)."""
    for c in cls.__mro__:
        if c.__module__.startswith("torch.nn."):
            return _PLAIN.get(c, c)
    return cls


def _detach_from_comfy_ops(cm):
    """Compressed layers run as plain torch modules: ComfyUI's cast path would copy the
    decoded weight into its own buffers (or keep the BF16 weight resident)."""
    for e in cm.entries:
        for m in e.mods():
            plain = _plain_class(type(m))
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
    if hasattr(cm, "_comfy_metadata_hook"):
        return
    placeholders = {
        _weight_key(name): torch.empty_strided(e.shape, e.stride, dtype=SRC_DTYPE[e.src], device="meta")
        for e in cm.entries for name in [e.name] + [t for t, _ in e.tied]
    }

    def state_dict_post_hook(module, state_dict, prefix, local_metadata):
        if getattr(module, "_amafloat", None) is cm:
            for name, placeholder in placeholders.items():
                state_dict.setdefault(prefix + name, placeholder)

    cm._comfy_metadata_hook = cm.root.register_state_dict_post_hook(state_dict_post_hook)


def _compressed_patches(mp, cm):
    """Collect the current clone's patches, without handing scratch weights to ComfyUI."""
    selected = {}
    for e in cm.entries:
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

    return transform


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
    return d if ("bf16", d) in FORMATS else torch.bfloat16


def _others_need_room(patcher):
    """Whether another loaded model has more weights outside VRAM than there is free VRAM."""
    dev = patcher.load_device
    others = [m.model for m in comfy.model_management.current_loaded_models if m.device == dev]
    missing = [o.model_size() - o.loaded_size() for o in others if o is not None and o.model is not patcher.model]
    return max(missing, default=0) > comfy.model_management.get_free_memory(dev)


def _install(patcher, cm, budget_mb, reserve_mb):
    """Keep the compressed weights in step with ComfyUI's loading / unloading of the model."""
    # Preserve the loader's existing accounting before adding logical weight metadata.
    patcher.model_size()
    _expose_compressed_weights(cm)
    active_patches = object()
    active_patcher = None

    def on_load(mp, device_to, *args, **kw):
        nonlocal active_patches, active_patcher
        if device_to is not None and comfy.model_management.is_device_cpu(device_to):
            return
        selected = _compressed_patches(mp, cm)
        patch_id = (mp.patches_uuid, mp.is_dynamic()) if selected else None
        if patch_id != active_patches:
            cm.set_weight_transform(_make_weight_transform(selected, mp.is_dynamic()))
            active_patches = patch_id
            if selected:
                logging.info("AmaFloat: applying weight patches to %d compressed layers", len(selected))
        # Decode straight into the dtype ComfyUI would cast each layer's weight to when it loads
        # it (FP16 for most layers where it computes in FP16): no extra cast per forward pass.
        cm.set_dtype(_layer_dtype)
        if not cm.on_gpu:
            cm.onload()
        if budget_mb >= 0:
            cm.set_budget(int(budget_mb * 2**20))
        else:
            if not cm.profiling:  # re-measure on the next pass with nothing resident
                cm.set_budget(0)
                cm.profiling = True
            cm.set_budget(_auto_budget(cm, reserve_mb))
        active_patcher = weakref.ref(mp)

    def on_pre_run(mp):
        # The legacy ModelPatcher can skip ON_LOAD if the ordinary parameters are
        # already loaded, even though a previous clone offloaded the compressed ones.
        if not cm.on_gpu or active_patcher is None or active_patcher() is not mp:
            on_load(mp, mp.load_device)

    def on_detach(mp, *args, **kw):
        nonlocal active_patches, active_patcher
        # Clones share the compressed module. A discarded clone must not evict
        # the weights that another clone is currently using.
        if active_patcher is not None and active_patcher() is not mp:
            return
        if cm.on_gpu:
            cm.offload()
        cm.set_weight_transform(None)
        active_patches = None
        active_patcher = None

    def on_cleanup(mp):
        # Sampling is over. With dynamic VRAM, ComfyUI does not unload a model for another one:
        # it pages weights out on demand, but it cannot page ours. Make room ourselves when a
        # model it may run next (text encoder, VAE) does not fit beside them. ON_PRE_RUN reloads.
        if cm.on_gpu and mp.is_dynamic() and _others_need_room(mp):
            cm.offload()
            comfy.model_management.soft_empty_cache()

    for cb_type, fn in ((comfy.patcher_extension.CallbacksMP.ON_LOAD, on_load),
                        (comfy.patcher_extension.CallbacksMP.ON_PRE_RUN, on_pre_run),
                        (comfy.patcher_extension.CallbacksMP.ON_CLEANUP, on_cleanup),
                        (comfy.patcher_extension.CallbacksMP.ON_DETACH, on_detach)):
        patcher.remove_callbacks_with_key(cb_type, CB_KEY)
        patcher.add_callback_with_key(cb_type, CB_KEY, fn)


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


class AmaFloatCompress:
    """Compress the BF16 weights of a diffusion model (in place, on the CPU)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            **_budget_inputs(),
            "min_numel": ("INT", {"default": MIN_NUMEL, "min": 1, "max": 1 << 30,
                                  "tooltip": "Weights with fewer values stay BF16."}),
        }, "optional": _host_streaming_input()}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "run"
    CATEGORY = "AmaFloat"
    DESCRIPTION = "Lossless: keeps the model's large BF16 weights Huffman-coded in VRAM (~2/3 of the size); outputs are bit-identical."

    def run(self, model, budget_mb, reserve_mb, min_numel, host_streaming="auto"):
        dm = model.model.diffusion_model
        cm = getattr(dm, "_amafloat", None)
        if cm is None:
            device = comfy.model_management.get_torch_device()
            try:
                cm = amafloat.compress(dm, device=device, min_numel=min_numel, offloaded=True,
                                       host_streaming=_host_streaming(host_streaming), **_pin_args())
            except ValueError:
                raise RuntimeError("AmaFloat: the model has no compressible weights (BF16, FP16, or BF16/FP16 values in F32; "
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
        if model.patches or model.injections.get("bypass_lora"):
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
    # The same compute dtype as ComfyUI's own loader picks for the BF16 file.
    dtype = comfy.model_management.unet_dtype(model_params=comfy.utils.calculate_parameters(sd),
                                              supported_dtypes=list(model_config.supported_inference_dtypes),
                                              weight_dtype=comfy.utils.weight_dtype(sd))
    manual_cast = comfy.model_management.unet_manual_cast(dtype, load_device, model_config.supported_inference_dtypes)
    model_config.set_inference_dtype(dtype, manual_cast, device=load_device)
    model = model_config.get_model(sd, "")
    patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=load_device, offload_device=offload_device)
    if not comfy.model_management.is_device_cpu(offload_device):
        model.to(offload_device)
    return model, patcher, load_device


def _load_amaf(path, budget_mb, reserve_mb):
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
    for key, t in model.model_config.process_unet_state_dict(dict(sd)).items():
        name, _, leaf = key.rpartition(".")
        if (leaf == "weight" and id(t) in source and t.numel() >= MIN_NUMEL and t.dtype in COMPRESSIBLE
                and hasattr(modules.get(name), "weight")):
            weights[name] = source[id(t)]
    try:
        cm = amafloat.compress_from(dm, {n: functools.partial(f.tensor, k) for n, k in weights.items()},
                                    device=load_device, offloaded=True)
    except ValueError:
        raise RuntimeError(f"AmaFloat: {path} has no compressible weights (BF16, FP16, or BF16/FP16 values in F32)")
    done = {source_name for e in cm.entries for n in [e.name] + [t for t, _ in e.tied] if (source_name := weights.get(n))}
    # Everything else goes through ComfyUI's own loading, under the file's (unrenamed) keys.
    rest = {k: f.tensor(source[id(t)]) for k, t in sd.items() if source[id(t)] not in done}
    model.load_model_weights(rest, "", assign=patcher.is_dynamic())
    _detach_from_comfy_ops(cm)
    _install(patcher, cm, budget_mb, reserve_mb)
    st = cm.stats()
    logging.info(f"AmaFloat: {st['layers']} layers, {st['bf16_bytes'] / 2**20:.0f} -> {st['compressed_bytes'] / 2**20:.0f} MiB")
    return patcher


def load_compressed(path, budget_mb=0, reserve_mb=1024, host_streaming="auto"):
    """Build a ComfyUI MODEL from a file written by AmaFloat Save, without ever holding the
    BF16 weights."""
    if path.endswith(AMAF_SUFFIX):
        return _load_amaf(path, budget_mb, reserve_mb)
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        meta = json.loads(f.metadata()[META_KEY])
        sd = {k: f.get_slice(k) for k in f.keys() if not k.startswith(_OUR_PREFIXES)}
        sd = {k: torch.empty(v.get_shape(), dtype=DTYPES[v.get_dtype()], device="meta") for k, v in sd.items()}
    for name, md in meta.items():
        dt = SRC_DTYPE[md.get("src", "bf16")]
        for n in [name] + md.get("tied", []):
            sd[(n + "." if n else "") + "weight"] = torch.empty(md["shape"], dtype=dt, device="meta")

    model, patcher, load_device = _build_model(sd, path)
    cm = amafloat.load(model.diffusion_model, path, device=load_device, offloaded=True, state=False,
                       host_streaming=_host_streaming(host_streaming), **_pin_args())
    # The other tensors go through ComfyUI's own loading (dtype handling, lazy init).
    with safe_open(path, framework="pt", device="cpu") as f:
        rest = {k: f.get_tensor(k) for k in f.keys() if not k.startswith(_OUR_PREFIXES)}
    model.load_model_weights(rest, "", assign=patcher.is_dynamic())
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


NODE_CLASS_MAPPINGS = {
    "AmaFloatCompress": AmaFloatCompress,
    "AmaFloatSave": AmaFloatSave,
    "AmaFloatLoader": AmaFloatLoader,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AmaFloatCompress": "AmaFloat Compress Model",
    "AmaFloatSave": "AmaFloat Save Compressed Model",
    "AmaFloatLoader": "AmaFloat Load Compressed Model",
}
