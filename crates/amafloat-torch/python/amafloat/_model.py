import json
import os
import struct

import torch
from torch import nn

from . import _amafloat as _C

# Elements of one decode unit (a run of consecutive layers decoded in one launch, and the
# size of a scratch slot) unless a single weight is larger.
UNIT_ELEMS = 1 << 24
# Output formats of the decode kernel: weights can be decoded straight into the compute dtype
# (BF16 -> FP16 rounds to nearest even, exactly like `tensor.to(torch.float16)`).
FORMATS = {torch.bfloat16: 0, torch.float16: 1}
META_KEY = "amafloat"
BLOB_PREFIX = "amaf::"


class _Entry:
    __slots__ = ("name", "module", "shape", "stride", "n", "rows", "slices", "offsets", "blob", "unit", "idx", "pos", "dense", "keep", "dtype")

    def padded(self):
        return self.rows * _C.K

    def meta(self):
        return {"shape": list(self.shape), "stride": list(self.stride), "n": self.n, "rows": self.rows, "slices": self.slices, "offsets": list(self.offsets)}


def _bf16_weight(m):
    w = m._parameters.get("weight") if hasattr(m, "_parameters") else None
    return w if isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 else None


def _targets(root, min_numel, exclude):
    seen, out = {}, []
    for name, m in root.named_modules():
        w = _bf16_weight(m)
        if w is None or w.numel() < min_numel or any(e in name for e in exclude):
            continue
        if id(w) in seen:  # tied weight: leave both copies alone
            out = [t for t in out if t[1] is not seen[id(w)]]
            continue
        seen[id(w)] = m
        out.append((name, m))
    return out


def _dense(w):
    """True if `w` covers exactly `numel` consecutive storage elements (any dim order)."""
    expect = 1
    for size, stride in sorted(((sz, st) for sz, st in zip(w.shape, w.stride()) if sz != 1), key=lambda t: t[1]):
        if stride != expect:
            return False
        expect *= size
    return True


def _encode(e, w, gps, device):
    w = w.detach()
    if w.device.type != "cpu":
        w = w.cpu()
    # Keep dense non-contiguous layouts (e.g. channels_last): encode memory order, and the
    # decoded view gets the same strides (kernel selection in cuBLAS / cuDNN depends on them).
    if not _dense(w):
        w = w.contiguous()
    e.stride = tuple(w.stride())
    flat = w.as_strided((w.numel(),), (1,))
    blob, e.rows, e.slices, e.offsets = _C.encode(flat.data_ptr(), flat.numel(), gps)
    e.shape, e.n = tuple(w.shape), w.numel()
    e.blob = torch.frombuffer(bytearray(blob), dtype=torch.uint8).to(device)


class CompressedModel:
    """Compressed weights of a module tree and the decode schedule (attached as `root._amafloat`).

    Streamed weights are decoded before every use into two scratch slots. With a VRAM budget
    (`set_budget`), some weights are instead decoded once and kept as BF16 (*resident*): they
    cost no decode time. Weights with the least compute per weight byte (measured on the
    first forward pass) become resident first, since their decode is the hardest to hide."""

    def __init__(self, root, entries, device, slots=2, prefetch=True, unit_elems=UNIT_ELEMS, block=64, side_grid=None, budget=None, offloaded=False, dtype=torch.bfloat16):
        assert slots >= 2
        self.block, self.nslots, self.unit_elems = block, slots, unit_elems
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.side_grid = sms * int(os.environ.get("AMAF_SIDE_PER_SM", "0")) if side_grid is None else side_grid
        self.root, self.entries, self.device, self.prefetch = root, entries, torch.device(device), prefetch
        self.side = torch.cuda.Stream(self.device, priority=int(os.environ.get("AMAF_SIDE_PRIO", "0")))
        for e in entries:
            e.dense, e.keep, e.dtype = None, False, dtype
            e.module._parameters.pop("weight", None)
        # Activation rows per weight row (≈ FLOPs per weight byte), recorded on the first pass.
        self.rows_seen, self.profiling, self.pending = {}, True, None
        self.hooks, self.units, self.scratch, self.table = [], [], [], None
        self.root_hook = root.register_forward_hook(self._after_forward)
        self.on_gpu = False
        if offloaded:
            self.offload()
        else:
            self.onload()
        if budget is not None:
            self.set_budget(budget)

    # --- layout ---------------------------------------------------------------------------

    def _build(self):
        """(Re)build units, scratch slots, descriptors and hooks for the streamed entries."""
        for h in self.hooks:
            h.remove()
        self.hooks = []
        streamed = [e for e in self.entries if e.dense is None]
        # Units: consecutive entries (registration order ~ execution order) up to unit_elems.
        self.units, cur, size = [], [], 0
        for e in streamed:
            if cur and size + e.padded() > self.unit_elems:
                self.units.append(cur)
                cur, size = [], 0
            e.unit, e.idx, e.pos = len(self.units), len(cur), size
            cur.append(e)
            size += e.padded()
        if cur:
            self.units.append(cur)
        self.scratch, self.table = [], None  # free the old slots before allocating new ones
        slots = self.nslots if self.units else 0
        self.slot_elems = max((sum(e.padded() for e in u) for u in self.units), default=0)
        self.scratch = [torch.empty(self.slot_elems, dtype=torch.bfloat16, device=self.device) for _ in range(slots)]
        # Descriptors for every (unit, slot), and the weight views.
        table, self.launch_args, self.views = bytearray(), [], []
        for u in self.units:
            args, views = [], []
            for s in range(slots):
                start, block0 = len(table), 0
                out = self.scratch[s].data_ptr()
                for e in u:
                    table += _C.desc(e.blob.data_ptr(), tuple(e.offsets), out + 2 * e.pos, e.slices, e.rows // _C.HR, block0, FORMATS[e.dtype])
                    block0 += self._blocks(e)
                args.append((start, len(u), block0))
                views.append([self.scratch[s].view(e.dtype).as_strided(e.shape, e.stride, e.pos) for e in u])
            self.launch_args.append(args)
            self.views.append(views)
        if table:
            self.table = torch.frombuffer(table, dtype=torch.uint8).to(self.device)
            base = self.table.data_ptr()
            self.launch_args = [[(base + o, nd, b) for (o, nd, b) in a] for a in self.launch_args]
        # Schedule state.
        self.resident = [None] * slots  # unit held by each slot
        self.ready = [torch.cuda.Event() for _ in range(slots)]  # decode done (side stream)
        self.waited = [True] * slots
        self.free = [torch.cuda.Event() for _ in range(slots)]  # last reader done (compute stream)
        cur_stream = torch.cuda.current_stream(self.device)
        for ev in self.free + self.ready:
            ev.record(cur_stream)
        self.active, self.active_slot, self.next_of = None, None, {}
        for e in self.entries:
            if e.dense is not None:
                e.module.__dict__["weight"] = e.dense.as_strided(e.shape, e.stride, 0)
            else:
                e.module.__dict__["weight"] = self.views[e.unit][0][e.idx]
                self.hooks.append(e.module.register_forward_pre_hook(self._pre_hook(e)))
        torch.cuda.synchronize(self.device)

    def _blocks(self, e):
        return (e.slices * 32 * _C.HR + self.block - 1) // self.block

    def _decode_one(self, e, out, stream):
        """Decode entry `e` into `out` (BF16 or FP16; its blob must be on the GPU)."""
        d = _C.desc(e.blob.data_ptr(), tuple(e.offsets), out.data_ptr(), e.slices, e.rows // _C.HR, 0, FORMATS[out.dtype])
        d = torch.frombuffer(bytearray(d), dtype=torch.uint8).to(self.device)
        _C.launch(d.data_ptr(), 1, self._blocks(e), self.block, 0, stream.cuda_stream)
        stream.synchronize()  # keeps `d` alive until the kernel has run

    @staticmethod
    def _cost(e):
        """Extra VRAM of keeping `e` resident: its BF16 copy minus the compressed blob."""
        return 2 * e.padded() - e.blob.numel()

    # --- budget ---------------------------------------------------------------------------

    def resident_bytes(self):
        return sum(self._cost(e) for e in self.entries if e.dense is not None)

    def set_budget(self, nbytes):
        """Keep weights decoded as BF16 within `nbytes` of extra VRAM (0 = stream everything;
        a callable is evaluated when the budget is applied). Before the first forward pass the
        choice is deferred until that pass has run."""
        if self.profiling:
            self.pending = nbytes
            return
        self.pending = None
        if callable(nbytes):  # evaluated once the first pass has run (e.g. from its peak memory)
            nbytes = nbytes()
        order = sorted(self.entries, key=lambda e: (self.rows_seen.get(id(e), float("inf")), -e.n))
        used = 0
        changed = False
        for e in order:
            c = self._cost(e)
            keep = used + c <= nbytes
            used += c if keep else 0
            changed |= keep != e.keep
            e.keep = keep
        if changed and self.on_gpu:
            self.onload()

    # --- placement ------------------------------------------------------------------------

    def _release(self):
        cs = torch.cuda.current_stream(self.device)
        cs.wait_stream(self.side)
        torch.cuda.synchronize(self.device)
        for h in self.hooks:
            h.remove()
        self.hooks, self.units, self.scratch, self.views, self.table = [], [], [], [], None
        for e in self.entries:  # drop the views, so the memory behind them can be freed
            e.module.__dict__["weight"] = torch.empty(e.shape, dtype=e.dtype, device="meta")

    def offload(self):
        """Free all VRAM held for the weights: compressed blobs go to pinned host memory.
        The module cannot run until `onload()`."""
        if self.on_gpu:
            self._release()
        for e in self.entries:
            e.dense = None
            if e.blob.device.type != "cpu":
                e.blob = e.blob.to("cpu")
            if not e.blob.is_pinned() and torch.cuda.is_available():
                e.blob = e.blob.pin_memory()
            e.module.__dict__["weight"] = torch.empty(e.shape, dtype=e.dtype, device="meta")
        self.on_gpu = False

    def onload(self):
        """Put the weights back on the GPU (compressed, plus resident decoded copies within the
        budget) and rebuild the decode schedule. Also applies a changed budget or dtype."""
        if self.on_gpu:
            self._release()
        cs = torch.cuda.current_stream(self.device)
        for e in self.entries:  # release first, then allocate
            if e.dense is not None and not e.keep:
                e.dense = None
        torch.cuda.empty_cache()  # the freed blocks rarely match the new sizes
        for e in self.entries:
            if e.keep:
                if e.dense is None:
                    blob = e.blob.to(self.device, non_blocking=True)
                    e.blob, keep_cpu = blob, e.blob
                    e.dense = torch.empty(e.padded(), dtype=e.dtype, device=self.device)
                    self._decode_one(e, e.dense, cs)
                    e.blob = keep_cpu if keep_cpu.device.type == "cpu" else blob.to("cpu")
            elif e.blob.device.type == "cpu":
                e.blob = e.blob.to(self.device, non_blocking=True)
        self.on_gpu = True
        self._build()

    def set_dtype(self, dtype):
        """Decode into `dtype` (torch.bfloat16 or torch.float16) from now on: the layers then
        see weights already cast to their compute dtype, exactly as `weight.to(dtype)` gives.
        `dtype` may be a function of the module, for a dtype per layer."""
        new = [dtype(e.module) if callable(dtype) else dtype for e in self.entries]
        for d in new:
            if d not in FORMATS:
                raise ValueError(f"unsupported dtype {d}: one of {list(FORMATS)}")
        if all(e.dtype == d for e, d in zip(self.entries, new)):
            return
        was_on_gpu = self.on_gpu
        if was_on_gpu:
            self._release()
        for e, d in zip(self.entries, new):
            if e.dtype != d:
                e.dense, e.dtype = None, d
            e.module.__dict__["weight"] = torch.empty(e.shape, dtype=e.dtype, device="meta")
        if was_on_gpu:
            self.on_gpu = False
            self.onload()

    def _after_forward(self, _m, _args, _out):
        if self.profiling:
            self.profiling = False
            if self.pending is not None:
                self.set_budget(self.pending)

    # --- schedule -------------------------------------------------------------------------

    def _launch(self, u, slot, stream, grid=0):
        p, nd, blocks = self.launch_args[u][slot]
        _C.launch(p, nd, blocks, self.block, grid, stream.cuda_stream)

    def _set_views(self, u, slot):
        for e, v in zip(self.units[u], self.views[u][slot]):
            e.module.__dict__["weight"] = v

    def _activate(self, u):
        if u == self.active:  # fast path: the rest of the current unit
            if not self.waited[self.active_slot]:
                torch.cuda.current_stream(self.device).wait_event(self.ready[self.active_slot])
                self.waited[self.active_slot] = True
            return
        cs = torch.cuda.current_stream(self.device)
        nslots = len(self.scratch)
        if self.active is not None:
            # Every reader of the active slot is enqueued: it is free once they have run.
            self.free[self.active_slot].record(cs)
            self.next_of[self.active] = u
        if u in self.resident:
            s = self.resident.index(u)
            if not self.waited[s]:
                cs.wait_event(self.ready[s])
                self.waited[s] = True
        else:
            # Decode now, on the compute stream, into a slot other than the active one.
            s = 0 if self.active_slot is None else (self.active_slot + 1) % nslots
            if not self.waited[s]:
                cs.wait_event(self.ready[s])  # a prefetch may still be writing it
            self._launch(u, s, cs)
            self.resident[s], self.waited[s] = u, True
        self._set_views(u, s)
        self.active, self.active_slot = u, s
        if not self.prefetch:
            return
        j = self.next_of.get(u)
        if j is None or j == u or j in self.resident:
            return
        s2 = (s + 1) % nslots
        self.side.wait_event(self.free[s2])
        self._launch(j, s2, self.side, self.side_grid)
        self.ready[s2].record(self.side)
        self.resident[s2], self.waited[s2] = j, False

    def _pre_hook(self, e):
        activate, u, key, rows = self._activate, e.unit, id(e), self.rows_seen
        conv = isinstance(e.module, nn.modules.conv._ConvNd)
        emb = isinstance(e.module, nn.Embedding)

        def hook(_m, args):
            if self.profiling and args and isinstance(args[0], torch.Tensor):
                x = args[0]
                if emb:
                    r = x.numel()
                elif conv:
                    r = x.numel() // max(1, x.shape[1] if x.dim() > 1 else 1)
                else:
                    r = x.numel() // max(1, x.shape[-1] if x.dim() else 1)
                rows[key] = max(rows.get(key, 0), r)
            activate(u)

        return hook

    # --- info -----------------------------------------------------------------------------

    def stats(self):
        orig = sum(e.n * 2 for e in self.entries)
        comp = sum(e.blob.numel() for e in self.entries)
        res = [e for e in self.entries if e.dense is not None]
        return {
            "layers": len(self.entries),
            "units": len(self.units),
            "bf16_bytes": orig,
            "compressed_bytes": comp,
            "ratio": comp / orig if orig else 1.0,
            "scratch_bytes": sum(t.numel() * 2 for t in self.scratch),
            "resident_layers": len(res),
            "resident_bytes": sum(2 * e.padded() for e in res),
            "vram_bytes": sum(e.blob.numel() for e in self.entries if e.dense is None)
            + sum(2 * e.padded() for e in res) + sum(t.numel() * 2 for t in self.scratch),
        }

    def remove(self):
        """Decode every weight back into a regular BF16 parameter and drop the hooks."""
        self.set_dtype(torch.bfloat16)
        if not self.on_gpu:
            self.onload()
        for h in self.hooks:
            h.remove()
        self.root_hook.remove()
        cs = torch.cuda.current_stream(self.device)
        cs.wait_stream(self.side)
        for e in self.entries:
            if e.dense is not None:
                w = e.dense.as_strided(e.shape, e.stride, 0).clone()
            else:
                self._launch(e.unit, 0, cs)
                w = self.views[e.unit][0][e.idx].clone()
            e.module.__dict__.pop("weight", None)
            e.module.weight = nn.Parameter(w, requires_grad=False)
        del self.root._amafloat


def _attach(root, entries, device, **kw):
    if getattr(root, "_amafloat", None) is not None:
        raise RuntimeError("module is already compressed")
    cm = CompressedModel(root, entries, device, **kw)
    root._amafloat = cm
    return cm


def compress(module, device="cuda", min_numel=1 << 16, exclude=(), gps=0, offloaded=False, **kw):
    """Compress the BF16 `weight` of every submodule with at least `min_numel` values
    (Linear, Conv, ...): encoded on the CPU, stored on `device`, decoded before each use.
    Other parameters are left where they are (move the model with `.to()` as usual; the
    compressed weights do not move; use `offload()` / `onload()` of the returned
    CompressedModel). `offloaded=True` keeps them in host memory until `onload()`."""
    torch.cuda.init()
    entries = []
    for name, m in _targets(module, min_numel, exclude):
        e = _Entry()
        e.name, e.module = name, m
        _encode(e, m._parameters["weight"], gps, "cpu" if offloaded else device)
        m._parameters["weight"] = None  # free the BF16 copy as soon as possible
        entries.append(e)
    if not entries:
        raise ValueError("no BF16 weights to compress")
    return _attach(module, entries, device, offloaded=offloaded, **kw)


def set_budget(module, nbytes=None, reserve=1 << 30):
    """Let `module` keep weights decoded as BF16 (no decode cost) within `nbytes` of extra
    VRAM. `nbytes=None`: use what is free on the device now (plus what resident weights
    already hold) minus `reserve` for activations. Call it after moving the rest of the
    pipeline to the GPU. Returns the extra bytes in use."""
    cm = module._amafloat
    if nbytes is None:
        free, _ = torch.cuda.mem_get_info(cm.device)
        cached = torch.cuda.memory_reserved(cm.device) - torch.cuda.memory_allocated(cm.device)
        nbytes = max(0, free + cached + cm.resident_bytes() - reserve)
    cm.set_budget(nbytes)
    return cm.resident_bytes()


def stats(module):
    return module._amafloat.stats()


def save(module, path):
    """Save the whole state of a compressed module (compressed weights + everything else)
    to one safetensors file."""
    from safetensors.torch import save_file

    cm = module._amafloat
    names = {e.name + ("." if e.name else "") + "weight" for e in cm.entries}
    sd = {k: v.detach().contiguous() for k, v in module.state_dict().items() if k not in names}
    meta = {}
    for e in cm.entries:
        sd[BLOB_PREFIX + e.name] = e.blob
        meta[e.name] = e.meta()
    save_file(sd, str(path), metadata={META_KEY: json.dumps(meta)})


def load(module, path, device="cuda", offloaded=False, state=True, **kw):
    """Load a file written by `save` into `module` (e.g. built on the meta device with
    `accelerate.init_empty_weights()`): uncompressed tensors are assigned, compressed weights
    go to `device`. `state=False`: only the compressed weights (load the rest yourself, after
    this call). Returns the CompressedModel."""
    from safetensors import safe_open

    torch.cuda.init()
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = json.loads(f.metadata()[META_KEY])
        rest = {k: f.get_tensor(k) for k in f.keys() if state and not k.startswith(BLOB_PREFIX)}
        blobs = {k[len(BLOB_PREFIX) :]: f.get_tensor(k) for k in f.keys() if k.startswith(BLOB_PREFIX)}
    mods = dict(module.named_modules())
    entries = []
    for name, md in meta.items():
        e = _Entry()
        e.name, e.module = name, mods[name]
        e.shape, e.n, e.rows, e.slices, e.offsets = tuple(md["shape"]), md["n"], md["rows"], md["slices"], tuple(md["offsets"])
        e.stride = tuple(md.get("stride") or torch.empty(e.shape, device="meta").stride())
        e.blob = blobs[name] if offloaded else blobs[name].to(device)
        # A placeholder, so lazy-init loaders do not allocate the missing weight.
        e.module._parameters["weight"] = nn.Parameter(torch.empty(e.shape, dtype=torch.bfloat16, device="meta"), requires_grad=False)
        entries.append(e)
    if state:
        missing, unexpected = module.load_state_dict(rest, strict=False, assign=True)
        compressed = {e.name + ("." if e.name else "") + "weight" for e in entries}
        missing = [k for k in missing if k not in compressed]
        if missing or unexpected:
            raise RuntimeError(f"state mismatch: missing {missing[:8]}, unexpected {unexpected[:8]}")
    return _attach(module, entries, device, offloaded=offloaded, **kw)
