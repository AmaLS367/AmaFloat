import json
import struct

import torch
from torch import nn

from . import _amafloat as _C

# Elements of one decode unit (a run of consecutive layers decoded in one launch, and the
# size of a scratch slot) unless a single weight is larger.
UNIT_ELEMS = 1 << 24
META_KEY = "amafloat"
BLOB_PREFIX = "amaf::"


class _Entry:
    __slots__ = ("name", "module", "shape", "stride", "n", "rows", "slices", "offsets", "blob", "unit", "idx", "pos")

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
    """Compressed weights of a module tree and the decode schedule (attached as `root._amafloat`)."""

    def __init__(self, root, entries, device, slots=2, prefetch=True, unit_elems=UNIT_ELEMS, block=64, side_grid=None):
        assert slots >= 2
        self.block = block
        # Background decode: a few blocks per SM, beside the compute stream's kernels.
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.side_grid = sms * int(__import__("os").environ.get("AMAF_SIDE_PER_SM", "0")) if side_grid is None else side_grid
        self.root, self.entries, self.device, self.prefetch = root, entries, torch.device(device), prefetch
        # Units: consecutive entries (registration order ~ execution order) up to unit_elems.
        self.units, cur, size = [], [], 0
        for e in entries:
            if cur and size + e.padded() > unit_elems:
                self.units.append(cur)
                cur, size = [], 0
            e.unit, e.idx, e.pos = len(self.units), len(cur), size
            cur.append(e)
            size += e.padded()
        if cur:
            self.units.append(cur)
        self.slot_elems = max(sum(e.padded() for e in u) for u in self.units)
        self.scratch = [torch.empty(self.slot_elems, dtype=torch.bfloat16, device=self.device) for _ in range(slots)]
        # Descriptors for every (unit, slot), and the weight views.
        table, self.launch_args, self.views = bytearray(), [], []
        for u in self.units:
            args, views = [], []
            for s in range(slots):
                start, block0 = len(table), 0
                out = self.scratch[s].data_ptr()
                for e in u:
                    table += _C.desc(e.blob.data_ptr(), tuple(e.offsets), out + 2 * e.pos, e.slices, e.rows // _C.HR, block0)
                    block0 += (e.slices * 32 * _C.HR + block - 1) // block
                args.append((start, len(u), block0))
                views.append([self.scratch[s].as_strided(e.shape, e.stride, e.pos) for e in u])
            self.launch_args.append(args)
            self.views.append(views)
        self.table = torch.frombuffer(table, dtype=torch.uint8).to(self.device)
        base = self.table.data_ptr()
        self.launch_args = [[(base + o, nd, b) for (o, nd, b) in a] for a in self.launch_args]
        # Schedule state.
        self.side = torch.cuda.Stream(self.device, priority=int(__import__("os").environ.get("AMAF_SIDE_PRIO", "0")))
        self.resident = [None] * slots  # unit held by each slot
        self.ready = [torch.cuda.Event() for _ in range(slots)]  # decode done (side stream)
        self.waited = [True] * slots
        self.free = [torch.cuda.Event() for _ in range(slots)]  # last reader done (compute stream)
        cur_stream = torch.cuda.current_stream(self.device)
        for ev in self.free + self.ready:
            ev.record(cur_stream)
        self.active, self.active_slot, self.next_of = None, None, {}
        self.hooks = []
        for e in entries:
            m = e.module
            m._parameters.pop("weight", None)
            m.__dict__["weight"] = self.views[e.unit][0][e.idx]
            self.hooks.append(m.register_forward_pre_hook(self._pre_hook(e.unit)))
        torch.cuda.synchronize(self.device)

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

    def _pre_hook(self, u):
        activate = self._activate

        def hook(_m, _args):
            activate(u)

        return hook

    # --- info -----------------------------------------------------------------------------

    def stats(self):
        orig = sum(e.n * 2 for e in self.entries)
        comp = sum(e.blob.numel() for e in self.entries)
        return {
            "layers": len(self.entries),
            "units": len(self.units),
            "bf16_bytes": orig,
            "compressed_bytes": comp,
            "ratio": comp / orig if orig else 1.0,
            "scratch_bytes": sum(t.numel() * 2 for t in self.scratch),
        }

    def remove(self):
        """Decode every weight back into a regular BF16 parameter and drop the hooks."""
        for h in self.hooks:
            h.remove()
        cs = torch.cuda.current_stream(self.device)
        cs.wait_stream(self.side)
        for u in range(len(self.units)):
            self._launch(u, 0, cs)
            for e, v in zip(self.units[u], self.views[u][0]):
                e.module.__dict__.pop("weight", None)
                e.module.weight = nn.Parameter(v.clone(), requires_grad=False)
        del self.root._amafloat


def _attach(root, entries, device, **kw):
    if getattr(root, "_amafloat", None) is not None:
        raise RuntimeError("module is already compressed")
    cm = CompressedModel(root, entries, device, **kw)
    root._amafloat = cm
    return cm


def compress(module, device="cuda", min_numel=1 << 16, exclude=(), gps=0, **kw):
    """Compress the BF16 `weight` of every submodule with at least `min_numel` values
    (Linear, Conv, ...): encoded on the CPU, stored on `device`, decoded before each use.
    Other parameters are left where they are (move the model with `.to()` as usual; the
    compressed weights do not move). Returns the CompressedModel."""
    torch.cuda.init()
    entries = []
    for name, m in _targets(module, min_numel, exclude):
        e = _Entry()
        e.name, e.module = name, m
        _encode(e, m._parameters["weight"], gps, device)
        m._parameters["weight"] = None  # free the BF16 copy as soon as possible
        entries.append(e)
    if not entries:
        raise ValueError("no BF16 weights to compress")
    return _attach(module, entries, device, **kw)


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


def load(module, path, device="cuda", **kw):
    """Load a file written by `save` into `module` (e.g. built on the meta device with
    `accelerate.init_empty_weights()`): uncompressed tensors are assigned, compressed weights
    go to `device`. Returns the CompressedModel."""
    from safetensors import safe_open

    torch.cuda.init()
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = json.loads(f.metadata()[META_KEY])
        rest = {k: f.get_tensor(k) for k in f.keys() if not k.startswith(BLOB_PREFIX)}
        blobs = {k[len(BLOB_PREFIX) :]: f.get_tensor(k) for k in f.keys() if k.startswith(BLOB_PREFIX)}
    mods = dict(module.named_modules())
    entries = []
    for name, md in meta.items():
        e = _Entry()
        e.name, e.module = name, mods[name]
        e.shape, e.n, e.rows, e.slices, e.offsets = tuple(md["shape"]), md["n"], md["rows"], md["slices"], tuple(md["offsets"])
        e.stride = tuple(md.get("stride") or torch.empty(e.shape, device="meta").stride())
        e.blob = blobs[name].to(device)
        e.module._parameters["weight"] = None
        entries.append(e)
    missing, unexpected = module.load_state_dict(rest, strict=False, assign=True)
    compressed = {e.name + ("." if e.name else "") + "weight" for e in entries}
    missing = [k for k in missing if k not in compressed]
    if missing or unexpected:
        raise RuntimeError(f"state mismatch: missing {missing[:8]}, unexpected {unexpected[:8]}")
    return _attach(module, entries, device, **kw)
