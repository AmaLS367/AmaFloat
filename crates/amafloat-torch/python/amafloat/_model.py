import json
import logging
import os
import struct
import warnings
import weakref

import torch
from torch import nn

from . import _amafloat as _C
from . import _hip
from ._bake import Baker, _unregister, pinned, restore
from ._disk import AHEAD as DISK_AHEAD, RESERVE, DiskReader, TensorFile, available_ram, tensor_offsets

# Elements of one decode unit (a run of consecutive layers decoded in one launch, and the
# size of a scratch slot) unless a single weight is larger.
UNIT_ELEMS = 1 << 24
# What a compressed weight was: its 16-bit symbols are BF16 or FP16 values; "f32_*" weights
# are F32 tensors whose values are (all but a few exceptions) BF16 or FP16 values. "i8" weights
# are int8 codes of an already quantized layer (`compress_from`), decoded into int8.
SRC_DTYPE = {"i8": torch.int8, "bf16": torch.bfloat16, "f16": torch.float16, "f32_bf16": torch.float32, "f32_f16": torch.float32}
# Output formats of the decode kernel per (source, output dtype). BF16 weights can be decoded
# straight into FP16 (rounded to nearest even, exactly like `tensor.to(torch.float16)`); F32
# weights are decoded into F32, so the model computes in its own precision.
FORMATS = {("bf16", torch.bfloat16): 0, ("bf16", torch.float16): 1, ("f16", torch.float16): 0, ("f32_bf16", torch.float32): 2, ("f32_f16", torch.float32): 3, ("i8", torch.int8): 0}
# Threads per block of the int8 decoder (its code table is 16 times that of the BF16 one).
BYTE_BLOCK = 128
# An F32 weight is compressed only if at most this share of its values are exceptions.
MAX_EXCEPTIONS = 0.01
META_KEY = "amafloat"
BLOB_PREFIX = "amaf::"
EXC_IDX_PREFIX = "amaf_exc_idx::"
EXC_VAL_PREFIX = "amaf_exc_val::"


class _Entry:
    __slots__ = ("name", "module", "shape", "stride", "n", "rows", "slices", "offsets", "blob", "unit", "idx", "pos", "dense", "keep", "dtype", "src", "exc_idx", "exc_val", "tied", "pin", "grid", "host", "wrap", "base", "file")

    def __init__(self):
        self.file = None  # (offset, bytes) of the blob in the file it was loaded from
        self.host = None  # CPU tensor mapped from the file, kept while `blob` is on the GPU
        self.base = None  # the original weight while a patched one is in `blob`, see `_bake.py`
        self.wrap = None  # optional: makes the module's `weight` from the decoded tensor (`set_wrap`)

    def mods(self):
        """The module and the modules that share (tie) its weight."""
        return [self.module] + [m for _, m in self.tied]

    def set_weight(self, w):
        if self.wrap is not None:
            w = self.wrap(w)
        for m in self.mods():
            m.__dict__["weight"] = w

    def padded(self):
        return self.rows * _C.K

    def nbytes(self):
        """Bytes of the decoded (padded) weight in its output dtype."""
        return self.padded() * self.dtype.itemsize

    def exc_bytes(self):
        return 0 if self.exc_idx is None else self.exc_idx.numel() * (8 + self.exc_val.element_size())

    def fmt(self):
        return FORMATS[(self.src, self.dtype)]

    def gfmt(self, dtype=None):
        """Output format of `grid_decode` (0 = BF16, 1 = FP16, 2 = F32)."""
        return {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}[dtype or self.dtype]

    def exc_for(self, dtype):
        """(index, values) of the exceptions as integers of `dtype`'s width, for a scatter
        over a decoded copy in `dtype`. Grid entries keep BF16 bits; F32 entries F32 bits."""
        if self.exc_val.dtype == torch.int16 and dtype == torch.float16:
            return self.exc_idx, self.exc_val.view(torch.bfloat16).to(torch.float16).view(torch.int16)
        return self.exc_idx, self.exc_val

    def grid_parts(self, base=None):
        """Device addresses of the grid parts in the blob."""
        if base is None:
            base = self.blob.data_ptr()
        g = self.grid
        return tuple(base + o if o is not None else 0 for o in (g["o_sym"], g["o_scale"], g["o_offset"], g["o_table"]))

    def meta(self):
        return {"shape": list(self.shape), "stride": list(self.stride), "n": self.n, "rows": self.rows, "slices": self.slices, "offsets": list(self.offsets), "src": self.src, "tied": [n for n, _ in self.tied], "grid": self.grid}


class _Factor(_Entry):
    """A tensor of a LoRA. While the LoRA is active it is decoded together with the layer it
    belongs to (`CompressedModel.set_factors`); its compressed copy always stays in host memory."""

    __slots__ = ("raw", "view", "slot_view", "merge")
    MIN_NUMEL = 4096

    def __init__(self, t, merge=False):
        super().__init__()
        t = t.detach().cpu().contiguous()
        self.name, self.module, self.tied, self.dense, self.keep, self.pin = "", None, [], None, False, False
        self.view = self.slot_view = None  # decoded: for the running layer / for the unit being decoded
        self.merge = merge  # read by the weight transform only, not by a forward hook
        ok = t.numel() >= self.MIN_NUMEL and t.dtype in (torch.bfloat16, torch.float16, torch.float32) and _encode(self, t, 0, "cpu", grid=False)
        if ok and self.blob.numel() + self.exc_bytes() < t.numel() * t.element_size():
            self.host, self.raw = self.blob, None
        else:  # small, or genuine F32: kept as it is
            self.host, self.raw, self.blob, self.exc_idx, self.exc_val = None, t.clone(), None, None, None

    def set_weight(self, w):
        self.view = w

    def mods(self):
        return []

    def streams(self):
        """Whether it is decoded with its unit (else it stays decoded while active)."""
        return self.raw is None and self.dense is None

    def deactivate(self):
        self.blob, self.dense, self.view, self.slot_view = self.host, None, None, None

    def ram_bytes(self):
        return self.raw.numel() * self.raw.element_size() if self.raw is not None else self.host.numel() + self.exc_bytes()

    def vram_bytes(self):
        n = self.blob.numel() if self.blob is not None and self.blob.device.type != "cpu" else 0
        if self.dense is not None:
            n += self.dense.numel() * self.dense.element_size()
        if self.raw is not None and self.view is not None:
            n += self.view.numel() * self.view.element_size()
        return n


def _weight(m, dtypes):
    w = m._parameters.get("weight") if hasattr(m, "_parameters") else None
    # Tensor subclasses (quantized weights that report a float dtype) are not plain values.
    return w if type(w) in (torch.Tensor, nn.Parameter) and w.dtype in dtypes else None


def _narrow_f32(flat):
    """An F32 tensor (CPU, 1-D) as 16-bit symbols: ("f32_bf16" | "f32_f16", symbols as int16,
    exception indices (int64), exception values (int32 bits)), or None if too many values are
    neither BF16 nor FP16 values."""
    bits = flat.view(torch.int32)
    limit = int(flat.numel() * MAX_EXCEPTIONS)
    best = None
    bad = (bits & 0xFFFF) != 0
    nb = int(bad.sum())
    if nb <= limit:
        best = ("f32_bf16", nb, bad, lambda: (bits >> 16).to(torch.int16))
    if best is None or nb > 0:
        h = flat.to(torch.float16)
        badh = h.float().view(torch.int32) != bits
        nh = int(badh.sum())
        if nh <= limit and (best is None or nh < nb):
            best = ("f32_f16", nh, badh, lambda: h.view(torch.int16))
    if best is None:
        return None
    src, _, bad, syms = best
    idx = bad.nonzero().flatten()
    return src, syms().contiguous(), idx, bits[idx].clone()


def _targets(root, min_numel, exclude, dtypes):
    """[(name, module, [(name, module) sharing its weight])] in registration order."""
    seen, out = {}, []
    for name, m in root.named_modules(remove_duplicate=False):
        w = _weight(m, dtypes)
        if w is None or w.numel() < min_numel or any(e in name for e in exclude):
            continue
        if id(w) in seen:  # tied weight (e.g. embedding and LM head): one entry for all
            if all(t is not m for _, t in seen[id(w)][2]) and seen[id(w)][1] is not m:
                seen[id(w)][2].append((name, m))
            continue
        seen[id(w)] = (name, m, [])
        out.append(seen[id(w)])
    return out


def _dense(w):
    """True if `w` covers exactly `numel` consecutive storage elements (any dim order)."""
    expect = 1
    for size, stride in sorted(((sz, st) for sz, st in zip(w.shape, w.stride()) if sz != 1), key=lambda t: t[1]):
        if stride != expect:
            return False
        expect *= size
    return True


def _encode(e, w, gps, device, grid=True):
    """Encode weight `w` into `e`; False (nothing done) for an F32 weight with too many values
    that are neither BF16 nor FP16 values."""
    w = w.detach()
    if w.device.type != "cpu":
        w = w.cpu()
    # Keep dense non-contiguous layouts (e.g. channels_last): encode memory order, and the
    # decoded view gets the same strides (kernel selection in cuBLAS / cuDNN depends on them).
    if not _dense(w):
        w = w.contiguous()
    flat = w.as_strided((w.numel(),), (1,))
    e.exc_idx = e.exc_val = None
    if w.dtype == torch.float32:
        nar = _narrow_f32(flat)
        if nar is None:
            return False
        e.src, flat, idx, val = nar
        if idx.numel():
            e.exc_idx, e.exc_val = _hip.upload(idx, device), _hip.upload(val, device)
    else:
        e.src = {torch.bfloat16: "bf16", torch.float16: "f16", torch.int8: "i8"}[w.dtype]
    e.dtype = SRC_DTYPE[e.src]
    e.stride = tuple(w.stride())
    e.shape, e.n = tuple(w.shape), w.numel()
    e.grid = None
    if e.src == "i8":
        # rows = runs of 256 weights, slices = decoder warps
        blob, e.rows, e.slices, e.offsets = _C.encode_bytes(flat.data_ptr(), flat.numel(), gps)
        e.blob = _hip.upload(torch.frombuffer(bytearray(blob), dtype=torch.uint8), device)
        return True
    blob, e.rows, e.slices, e.offsets = _C.encode(flat.data_ptr(), flat.numel(), gps)
    # Pre-quantized BF16 weights (codes times shared scales): a grid is smaller than the
    # Huffman blob and decodes much faster. Row-major layouts only (the fit is per row).
    g = _C.grid_encode(flat.data_ptr(), list(e.shape)) if grid and e.src in ("bf16", "f32_bf16") and w.is_contiguous() and w.dim() >= 2 else None
    if g is not None:
        parts, gblob = {}, bytearray()
        for k in ("sym", "scale", "offset", "table"):
            if g[k] is None:
                parts["o_" + k] = None
                continue
            gblob += bytes(-len(gblob) % 256)
            parts["o_" + k] = len(gblob)
            gblob += g[k]
        gbytes = len(gblob) + len(g["exc_idx"]) * 3
        if gbytes < len(blob):
            e.grid = dict(parts, geom=list(g["geom"]), bits=g["bits"], code_min=g["code_min"], neg_zero=g["neg_zero"], kind=g["kind"])
            blob = bytes(gblob)
            if g["exc_idx"]:
                g_idx = (torch.frombuffer(bytearray(g["exc_idx"]), dtype=torch.int32).long() & 0xFFFFFFFF).to(device)
                g_val = torch.frombuffer(bytearray(g["exc_val"]), dtype=torch.int16)
                if e.src == "f32_bf16":
                    g_val = ((g_val.to(torch.int32) & 0xFFFF) << 16).to(device)
                else:
                    g_val = g_val.to(device)
                if e.exc_idx is None:
                    e.exc_idx, e.exc_val = g_idx, g_val
                else:
                    keep = ~torch.isin(g_idx, e.exc_idx)
                    e.exc_idx = torch.cat([e.exc_idx, g_idx[keep]])
                    e.exc_val = torch.cat([e.exc_val, g_val[keep]])
    e.blob = _hip.upload(torch.frombuffer(bytearray(blob), dtype=torch.uint8), device)
    return True


class CompressedModel:
    """Compressed weights of a module tree and the decode schedule (attached as `root._amafloat`).

    Streamed weights are decoded before every use into two scratch slots. With a VRAM budget
    (`set_budget`), some weights are instead decoded once and kept decoded (*resident*): they
    cost no decode time. Weights with the least compute per weight byte (measured on the
    first forward pass) become resident first, since their decode is the hardest to hide."""

    def __init__(self, root, entries, device, slots=2, prefetch=True, unit_elems=UNIT_ELEMS, block=64, side_grid=None, budget=None, offloaded=False, pin_large=True, host_streaming=False, pin_memory=True, disk_streaming=False, disk_cache=None, path=None):
        assert slots >= 2
        self.block, self.nslots, self.unit_elems = block, slots, unit_elems
        properties = torch.cuda.get_device_properties(device)
        _hip.setup()
        sms = properties.multi_processor_count
        self.side_grid = sms * int(os.environ.get("AMAF_SIDE_PER_SM", "0")) if side_grid is None else side_grid
        self.root, self.entries, self.device, self.prefetch = root, entries, torch.device(device), prefetch
        self.weight_transform = self.baker = None
        # AMAF_TIMING=1 logs the GPU time of each pass: [(start, decoded, patched) events]
        self.timing = [] if os.environ.get("AMAF_TIMING") == "1" else None
        self.factors, self.loose, self.parked = {}, [], []  # LoRA tensors, see `set_factors`
        self.loras = None  # the LoRAs of `load_lora`
        if host_streaming == "auto":
            compressed = sum(e.blob.numel() + e.exc_bytes() for e in entries)
            host_streaming = compressed + slots * self._slot_bytes([e.nbytes() for e in entries]) + (1 << 30) > properties.total_memory
        self.host_streaming = bool(host_streaming)
        self.pin_memory = pin_memory  # only used by host streaming
        self.host_buf = None
        # Host streaming of a file larger than the free host memory: read it again in every pass.
        self.disk = self.late = None
        if disk_streaming == "auto":
            ram = available_ram()
            disk_streaming = ram is not None and sum(e.blob.numel() for e in entries) + RESERVE > ram
        if disk_streaming and self.host_streaming:
            if path is None:
                raise ValueError("disk_streaming needs weights loaded from a file")
            self.disk = DiskReader(path, disk_cache, pin_memory)
        self.side = torch.cuda.Stream(self.device, priority=int(os.environ.get("AMAF_SIDE_PRIO", "0")))
        for e in entries:
            e.dense, e.keep, e.pin = None, False, False
            for m in e.mods():
                m._parameters.pop("weight", None)
        if pin_large and not self.host_streaming:
            self._pin_large()
        # Activation rows per weight row (≈ FLOPs per weight byte), recorded on the first pass.
        self.rows_seen, self.profiling, self.pending = {}, True, None
        self.hooks, self.units, self.scratch, self.staging, self.table = [], [], [], [], None
        self.root_hook = root.register_forward_hook(self._after_forward)
        self.on_gpu = False
        if offloaded or self.host_streaming:
            self.offload()
        if not offloaded:
            self.onload()
        if budget is not None:
            self.set_budget(budget)

    # --- layout ---------------------------------------------------------------------------

    def _slot_bytes(self, sizes):
        """Bytes of one scratch slot for streamed weights of these sizes (as `_build` sizes it)."""
        if not sizes:
            return 0
        return self._slot_bytes_from_stats(max(sizes), sum(sizes))

    def _slot_bytes_from_stats(self, largest, total):
        return min(max(2 * self.unit_elems, largest), max(largest, total // 8))

    def _pin_large(self):
        """Keep the largest weights decoded (*pinned*) when streaming them costs more VRAM
        (their share of the scratch slots) than their compression saves: e.g. a large tied
        embedding in a small model. Picks the size threshold with the least total VRAM."""
        by_size = sorted(((e.nbytes(), e.blob.numel() + e.exc_bytes(), e) for e in self.entries),
                         key=lambda item: -item[0])
        streamed_bytes = sum(size for size, _, _ in by_size)
        compressed_bytes = sum(compressed for _, compressed, _ in by_size)
        pinned_bytes = 0
        best, best_k = None, 0
        for k in range(len(by_size) + 1):
            # The suffix is sorted by descending decoded size, so its largest
            # entry and remaining totals determine the scratch cost in O(1).
            scratch = self._slot_bytes_from_stats(by_size[k][0], streamed_bytes) if k < len(by_size) else 0
            v = pinned_bytes + compressed_bytes + self.nslots * scratch
            if best is None or v < best:
                best, best_k = v, k
            if k < len(by_size):
                size, compressed, _ = by_size[k]
                pinned_bytes += size
                streamed_bytes -= size
                compressed_bytes -= compressed
        for _, _, e in by_size[:best_k]:
            e.pin = e.keep = True

    def _build(self):
        """(Re)build units, scratch slots, descriptors and hooks for the streamed entries."""
        for h in self.hooks:
            h.remove()
        self.hooks = []
        streamed = [e for e in self.entries if e.dense is None]
        # Units: consecutive entries (registration order ~ execution order) up to unit_elems
        # BF16 values (in bytes: F32 weights count double). Slots are byte buffers; `e.pos`
        # is a byte offset (a multiple of 512, so every dtype view is aligned).
        # Small models: units of at most 1/8 of the streamed bytes (but at least the largest
        # weight), so the two scratch slots do not outweigh what compression saves.
        # The LoRA tensors of a layer are decoded in the unit of the layer.
        groups = [[e] + [f for f in self.factors.get(e.name, ()) if f.streams()] for e in streamed]
        unit_bytes = self._slot_bytes([sum(e.nbytes() for e in g) for g in groups])
        self.units, cur, size = [], [], 0
        for g in groups:
            if cur and size + sum(e.nbytes() for e in g) > unit_bytes:
                self.units.append(cur)
                cur, size = [], 0
            for e in g:
                e.unit, e.idx, e.pos = len(self.units), len(cur), size
                cur.append(e)
                size += e.nbytes()
        if cur:
            self.units.append(cur)
        self.scratch, self.staging, self.table = [], [], None  # free the old slots before allocating new ones
        slots = self.nslots if self.units else 0
        self.slot_bytes = max((sum(e.nbytes() for e in u) for u in self.units), default=0)
        self.scratch = [torch.empty(self.slot_bytes, dtype=torch.uint8, device=self.device) for _ in range(slots)]
        # Host-resident entries use two bounded staging slots. Each compressed blob
        # starts at a 256-byte boundary, just as it would in a separate CUDA allocation.
        self.staging_offsets = []
        if self.host_streaming:
            staging_sizes = []
            for unit in self.units:
                offsets, size = [], 0
                for entry in unit:
                    size = (size + 255) // 256 * 256
                    offsets.append(size)
                    size += entry.blob.numel()
                self.staging_offsets.append(offsets)
                staging_sizes.append(size)
            staging_size = max(staging_sizes, default=0)
            self.staging = [torch.empty(staging_size, dtype=torch.uint8, device=self.device) for _ in range(slots)]
        # Descriptors for every (unit, slot), the weight views and the exception scatters.
        table, self.launch_args, self.views, self.fixups = bytearray(), [], [], []
        for unit_index, u in enumerate(self.units):
            args, views, fixups = [], [], []
            for s in range(slots):
                start, block0, nd, grids = len(table), 0, 0, []
                byte_table, byte_blocks = bytearray(), 0  # int8 weights: a kernel (launch) of their own
                out = self.scratch[s].data_ptr()
                for entry_index, e in enumerate(u):
                    blob_ptr = e.blob.data_ptr()
                    if self.host_streaming:
                        blob_ptr = self.staging[s].data_ptr() + self.staging_offsets[unit_index][entry_index]
                    if e.grid is not None:
                        grids.append((e, out + e.pos, blob_ptr))
                        continue
                    if e.src == "i8":
                        byte_table += self._desc(e, blob_ptr, out + e.pos, byte_blocks, e.fmt())
                        byte_blocks += self._blocks(e)
                        continue
                    table += self._desc(e, blob_ptr, out + e.pos, block0, e.fmt())
                    block0 += self._blocks(e)
                    nd += 1
                byte_start = len(table)
                table += byte_table
                args.append((start, nd, block0, grids, byte_start, len(byte_table) // _C.DESC_BYTES, byte_blocks))
                region = [self.scratch[s][e.pos : e.pos + e.nbytes()] for e in u]
                views.append([r.view(e.dtype).as_strided(e.shape, e.stride) for r, e in zip(region, u)])
                fixups.append([(r.view(torch.int32 if e.dtype == torch.float32 else torch.int16), *e.exc_for(e.dtype)) for r, e in zip(region, u) if e.exc_idx is not None])
            self.launch_args.append(args)
            self.views.append(views)
            self.fixups.append(fixups)
        if table:
            self.table = torch.frombuffer(table, dtype=torch.uint8).to(self.device)
            base = self.table.data_ptr()
            self.launch_args = [[(base + o, nd, b, g, base + bo, bnd, bb) for (o, nd, b, g, bo, bnd, bb) in a] for a in self.launch_args]
        # Schedule state.
        self.resident = [None] * slots  # unit held by each slot
        self.ready = [torch.cuda.Event() for _ in range(slots)]  # decode done (side stream)
        self.waited = [True] * slots
        self.free = [torch.cuda.Event() for _ in range(slots)]  # last reader done (compute stream)
        cur_stream = torch.cuda.current_stream(self.device)
        for ev in self.free + self.ready:
            ev.record(cur_stream)
        self.active, self.active_slot, self.next_of = None, None, {}
        self.late = None
        if self.disk is not None:
            self.disk.build([[e.file for e in u if e.file is not None] for u in self.units])
        for e in self.entries:
            if e.dense is not None:
                e.set_weight(e.dense.as_strided(e.shape, e.stride, 0))
            else:
                e.set_weight(self.views[e.unit][0][e.idx])
                for m in e.mods():
                    self.hooks.append(m.register_forward_pre_hook(self._pre_hook(e, m)))
        for u, views in zip(self.units, self.views):
            for e, v in zip(u, views[0]):
                if isinstance(e, _Factor):
                    e.set_weight(v)
        torch.cuda.synchronize(self.device)

    def _blocks(self, e):
        if e.src == "i8":
            return (e.slices * 32 + BYTE_BLOCK - 1) // BYTE_BLOCK
        return (e.slices * 32 * _C.HR + self.block - 1) // self.block

    @staticmethod
    def _desc(e, blob_ptr, out, block0, fmt):
        if e.src == "i8":
            lut, off, stream = e.offsets
            return _C.desc(blob_ptr, (lut, off, stream, 0), out, e.slices, e.rows, block0, fmt)
        return _C.desc(blob_ptr, tuple(e.offsets), out, e.slices, e.rows // _C.HR, block0, fmt)

    def _grid_launch(self, e, out, stream, dtype=None, blob_ptr=None):
        g = e.grid
        _C.grid_launch(*e.grid_parts(blob_ptr), out, e.n, tuple(g["geom"]), g["code_min"], g["neg_zero"], g["bits"], e.gfmt(dtype), stream.cuda_stream)

    def _decode_one(self, e, out, stream):
        """Decode entry `e` into `out` (its output dtype; its blob must be on the GPU)."""
        d = None
        if e.grid is not None:
            self._grid_launch(e, out.data_ptr(), stream, out.dtype)
        else:
            d = self._desc(e, e.blob.data_ptr(), out.data_ptr(), 0, FORMATS[(e.src, out.dtype)])
            d = torch.frombuffer(bytearray(d), dtype=torch.uint8).to(self.device)
            _C.launch(d.data_ptr(), 1, self._blocks(e), BYTE_BLOCK if e.src == "i8" else self.block, 0, stream.cuda_stream, e.src == "i8")
        if e.exc_idx is not None:
            idx, val = e.exc_for(out.dtype)
            with torch.cuda.stream(stream):
                out.view(torch.int32 if out.dtype == torch.float32 else torch.int16).index_copy_(0, _hip.upload(idx, self.device), _hip.upload(val, self.device))
        if self.weight_transform is not None and e.base is None and not isinstance(e, _Factor):
            with torch.cuda.stream(stream):
                self.weight_transform(e, out.as_strided(e.shape, e.stride))
        stream.synchronize()  # keeps `d` alive until the kernel has run

    def set_wrap(self, name, wrap):
        """Give the module of entry `name` `wrap(decoded)` as its `weight` instead of the decoded
        tensor itself, e.g. a quantized tensor object around int8 codes. `wrap` also gets meta
        tensors (while the weights are offloaded) and must not copy the data."""
        e = next(e for e in self.entries if e.name == name)
        e.wrap = wrap
        if not self.on_gpu:
            e.set_weight(torch.empty(e.shape, dtype=e.dtype, device="meta"))
        elif e.dense is not None:
            e.set_weight(e.dense.as_strided(e.shape, e.stride, 0))
        else:
            slot = self.active_slot if self.active == e.unit else 0
            e.set_weight(self.views[e.unit][slot][e.idx])

    def activate(self, name_or_entry):
        """Make sure an entry's weight is decoded, for code that reads `module.weight` without
        calling the module (forward pre-hooks do this for calls)."""
        e = name_or_entry
        if not isinstance(e, _Entry):
            e = next(x for x in self.entries if x.name == name_or_entry)
        if self.on_gpu and e.dense is None:
            self._activate(e.unit)

    def set_weight_transform(self, transform):
        """Apply an optional in-place transform to each decoded weight before use.

        A changed transform invalidates both streamed and resident decoded copies;
        the compressed source weights are always kept intact.
        """
        if transform is self.weight_transform:
            return
        was_on_gpu = self.on_gpu
        if was_on_gpu:
            self._release()
        self._unbake()
        for e in self.entries:
            e.dense = None
        self.weight_transform = transform
        if was_on_gpu:
            self.on_gpu = False
            self.onload()

    def bake(self, names, room):
        """Compress the weights changed by the current weight transform (`names`) again, in the
        background of the next passes, and then only decode them. The transform must give the same
        values every time. `room()`: bytes of host memory that may still be taken; the original
        weights are kept there. Ends with the transform. Not with host streaming."""
        if self.weight_transform is not None and not self.host_streaming:
            self.baker = Baker(self, names, room)

    def _unbake(self):
        """Back to the original weights; the model must be off the GPU (`_release`)."""
        if self.baker is not None:
            self.baker.close()
            self.baker = None
        for e in self.entries:
            restore(e)

    # --- LoRA tensors ---------------------------------------------------------------------

    def set_factors(self, by_entry, loose=(), parked=(), **change):
        """Choose the active LoRA tensors (`_Factor`). `by_entry` maps the name of a compressed
        weight to the tensors decoded together with it, `loose` ones belong to layers that are
        not compressed and stay decoded, `parked` ones are inactive but keep their compressed
        copy in VRAM. `transform=` also changes the weight transform; `stale=` then names the
        weights it gives other values than before."""
        was_on_gpu = self.on_gpu
        if was_on_gpu:
            self._release()
            self.on_gpu = False
        old = self._all_factors()
        self.factors, self.loose, self.parked = dict(by_entry), list(loose), list(parked)
        active = {id(f) for f in self._all_factors()} - {id(f) for f in self.parked}
        for f in old:
            if id(f) not in active:
                f.deactivate()
        if "transform" in change:
            self._unbake()
            self.weight_transform = change["transform"]
            for e in self.entries:
                if e.name in change["stale"]:
                    e.dense = None
        if was_on_gpu:
            self.onload()

    def _all_factors(self):
        return [f for fs in self.factors.values() for f in fs] + self.loose + self.parked

    def _load_factors(self, fs, stream, decode):
        """Bring active LoRA tensors to the GPU, decoded (`decode`) or compressed."""
        for f in fs:
            if f.raw is not None:
                if f.view is None:
                    f.view = f.slot_view = _hip.upload(f.raw, self.device)
            elif decode:
                if f.dense is None:
                    f.blob = _hip.upload(f.host, self.device)
                    f.dense = torch.empty(f.padded(), dtype=f.dtype, device=self.device)
                    self._decode_one(f, f.dense, stream)
                    f.blob = f.host
                f.view = f.slot_view = f.dense.as_strided(f.shape, f.stride, 0)
            else:
                f.dense = None
                if not self.host_streaming and f.blob.device.type == "cpu":
                    f.blob = _hip.upload(f.host, self.device, non_blocking=True)

    def _cost(self, e):
        """Extra VRAM of keeping `e` resident: its decoded copy minus the compressed blob."""
        return e.nbytes() if self.host_streaming else e.nbytes() - e.blob.numel()

    # --- budget ---------------------------------------------------------------------------

    def weights(self):
        """Immutable logical weight descriptions for integrations (no GPU layout fields)."""
        from .integration import _weight_info

        return tuple(_weight_info(e) for e in self.entries)

    def reset_weight(self, name):
        """Restore an offloaded weight's meta placeholder after an external model loader.

        Integrations may initialize layer types from a temporary weight, then return
        ownership of the weight to AmaFloat. Only valid while the model is offloaded.
        """
        if self.on_gpu:
            raise RuntimeError("reset_weight requires an offloaded model")
        e = next(e for e in self.entries if e.name == name)
        for m in e.mods():
            m._parameters.pop("weight", None)
        e.set_weight(torch.empty(e.shape, dtype=e.dtype, device="meta"))

    @property
    def baking(self):
        """Whether background recompression of transformed weights is active."""
        return self.baker is not None

    def profile_budget(self, nbytes=None, *, budget_factory=None):
        """Measure a pass with streamed weights, then apply a budget or budget callback.

        Repeated calls during an unfinished profile update its budget without
        discarding measurements. ``budget_factory`` runs after resident weights
        are released and returns the budget/callback, so a memory meter can capture
        the streamed baseline before the measured pass.
        """
        if (nbytes is None) == (budget_factory is None):
            raise ValueError("provide a budget or budget_factory")
        if not self.profiling:
            self.set_budget(0)
            self.rows_seen.clear()
            self.profiling = True
        self.set_budget(budget_factory() if budget_factory is not None else nbytes)

    def resident_bytes(self):
        """Extra VRAM of the resident weights chosen by the budget (pinned ones excluded)."""
        return sum(self._cost(e) for e in self.entries if e.dense is not None and not e.pin)

    def set_budget(self, nbytes):
        """Keep weights decoded within `nbytes` of extra VRAM (0 = stream everything;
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
            keep = e.pin or used + c <= nbytes  # pinned weights stay, outside the budget
            used += c if keep and not e.pin else 0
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
        self.hooks, self.units, self.scratch, self.staging, self.views, self.fixups, self.table = [], [], [], [], [], [], None
        if self.disk is not None:
            self.disk.reset()
        for e in self.entries:  # drop the views, so the memory behind them can be freed
            e.set_weight(torch.empty(e.shape, dtype=e.dtype, device="meta"))
        for f in self._all_factors():
            if f.streams():
                f.view = f.slot_view = None

    def offload(self, patched=True):
        """Free all VRAM held for the weights. Blobs loaded from a file go back to its mapping
        (memory the OS can reclaim), others to ordinary host memory; only host streaming pins
        them. The module cannot run until `onload()`. `patched=False`: drop the weights of `bake`
        as well, instead of moving those that fit to host memory."""
        if self.on_gpu:
            self._release()
        if not patched:
            self._unbake()
        for e in self.entries:
            if e.base is not None and e.blob.device.type != "cpu" and self.baker.room() < e.blob.numel():
                restore(e)
        for e in self.entries:
            e.dense = None
            if e.blob.device.type != "cpu":
                e.blob = e.host if e.host is not None else e.blob.to("cpu")
            if e.exc_idx is not None and e.exc_idx.device.type != "cpu":
                e.exc_idx, e.exc_val = e.exc_idx.cpu(), e.exc_val.cpu()
            e.set_weight(torch.empty(e.shape, dtype=e.dtype, device="meta"))
        for f in self._all_factors():
            f.deactivate()
        if self.host_streaming and self.pin_memory and self.host_buf is None and self.disk is None:
            self._pin_host()
        self.on_gpu = False

    def release_cache(self):
        """With disk streaming: give back the host memory that keeps weights between passes. The
        next pass reads them again. Call it when no pass follows soon."""
        if self.disk is not None and self.on_gpu:
            torch.cuda.synchronize(self.device)
            self.disk.sleep()

    def _pin_host(self):
        """Move the blobs into one page-locked buffer, for fast copies while streaming.
        Not `Tensor.pin_memory()`: PyTorch rounds every block up to a power of two and never
        gives freed blocks back. The buffer has its pages for itself: pinning heap memory would
        also pin its neighbours (suspected of breaking later copies on AMD GPUs, #45)."""
        offsets, size = [], 0
        for e in self.entries:
            offsets.append(size)
            size += (e.blob.numel() + 255) // 256 * 256
        buf, err = pinned(size)
        for e, o in zip(self.entries, offsets):
            view = buf[o : o + e.blob.numel()]
            view.copy_(e.blob)
            e.blob, e.host = view, None
        self.host_buf = buf
        if err:
            warnings.warn(f"AmaFloat: could not pin {size / 2**20:.0f} MiB of host memory ({err}); streaming will be slower")
            return
        weakref.finalize(self, _unregister, buf).atexit = False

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
        self._load_factors(self.loose, cs, True)
        self._load_factors(self.parked, cs, False)
        for e in self.entries:
            factors = self.factors.get(e.name, ())
            # A resident weight is patched once, so the tensors for that are not needed afterwards.
            merged = [f for f in factors if f.merge]
            if e.keep and e.dense is None:
                self._load_factors(merged, cs, True)
            elif not e.keep:
                self._load_factors(merged, cs, False)
            self._load_factors([f for f in factors if not f.merge], cs, e.keep)
            if e.keep:
                if e.dense is None:
                    blob = _hip.upload(e.blob, self.device, non_blocking=True)
                    e.blob, keep_cpu = blob, e.blob
                    e.dense = torch.empty(e.padded(), dtype=e.dtype, device=self.device)
                    if not self.host_streaming and e.exc_idx is not None and e.exc_idx.device != self.device:
                        e.exc_idx, e.exc_val = _hip.upload(e.exc_idx, self.device), _hip.upload(e.exc_val, self.device)
                    self._decode_one(e, e.dense, cs)
                    e.blob = keep_cpu if keep_cpu.device.type == "cpu" else e.host if e.host is not None else blob.to("cpu")
                for f in merged:
                    f.deactivate()
            elif not self.host_streaming and e.blob.device.type == "cpu":
                e.blob = _hip.upload(e.blob, self.device, non_blocking=True)
            if not self.host_streaming and e.exc_idx is not None and e.exc_idx.device.type == "cpu":
                e.exc_idx, e.exc_val = _hip.upload(e.exc_idx, self.device), _hip.upload(e.exc_val, self.device)
        self.on_gpu = True
        self._build()

    def set_dtype(self, dtype):
        """Decode BF16 weights into `dtype` (torch.bfloat16 or torch.float16) from now on: the
        layers then see weights already cast to their compute dtype, exactly as
        `weight.to(dtype)` gives. `dtype` may be a function of the module, for a dtype per
        layer. FP16 and F32 weights keep their own dtype."""
        new = [(dtype(e.module) if callable(dtype) else dtype) if e.src == "bf16" else e.dtype for e in self.entries]
        for e, d in zip(self.entries, new):
            if (e.src, d) not in FORMATS:
                raise ValueError(f"unsupported dtype {d} for {e.src} weights")
        if all(e.dtype == d for e, d in zip(self.entries, new)):
            return
        was_on_gpu = self.on_gpu
        if was_on_gpu:
            self._release()
        self._unbake()
        for e, d in zip(self.entries, new):
            if e.dtype != d:
                e.dense, e.dtype = None, d
            e.set_weight(torch.empty(e.shape, dtype=e.dtype, device="meta"))
        if was_on_gpu:
            self.on_gpu = False
            self.onload()

    def _after_forward(self, _m, _args, _out):
        if self.profiling:
            self.profiling = False
            if self.pending is not None:
                self.set_budget(self.pending)
        if self.timing:
            self._log_timing()
        if self.baker is not None:
            self.baker.after_pass(self)

    def _log_timing(self):
        torch.cuda.synchronize(self.device)
        decode, patch = (sum(t[i].elapsed_time(t[i + 1]) for t in self.timing) for i in (0, 1))
        baked = sum(e.base is not None for e in self.entries)
        logging.info(f"AmaFloat: decode {decode:.0f} ms, patches {patch:.0f} ms in {len(self.timing)} launches; {baked} layers with patches compressed in")
        self.timing.clear()

    def _mark(self, stream):
        ev = torch.cuda.Event(enable_timing=True)
        ev.record(stream)
        return ev

    # --- schedule -------------------------------------------------------------------------

    def _launch(self, u, slot, stream, grid=0):
        p, nd, blocks, grids, byte_p, byte_nd, byte_blocks = self.launch_args[u][slot]
        compute = torch.cuda.current_stream(self.device)
        start = None if self.timing is None else self._mark(stream)
        if self.host_streaming:
            read = iter(()) if self.disk is None else iter(self.disk.take(u))
            with torch.cuda.stream(stream):
                for e, offset in zip(self.units[u], self.staging_offsets[u]):
                    blob = e.blob if self.disk is None or e.file is None else next(read)
                    _hip.upload_into(self.staging[slot][offset : offset + e.blob.numel()], blob)
            if self.disk is not None:
                copied = torch.cuda.Event()
                copied.record(stream)
                self.disk.release(u, copied)
        if nd:
            _C.launch(p, nd, blocks, self.block, grid, stream.cuda_stream)
        if byte_nd:
            _C.launch(byte_p, byte_nd, byte_blocks, BYTE_BLOCK, grid, stream.cuda_stream, True)
        for e, out, blob_ptr in grids:
            self._grid_launch(e, out, stream, blob_ptr=blob_ptr)
        fix = self.fixups[u][slot]
        if fix:  # values off the grid / neither BF16 nor FP16 values: written over the decode
            with torch.cuda.stream(stream):
                for flat, idx, val in fix:
                    flat.index_copy_(0, _hip.upload(idx, self.device, non_blocking=True), _hip.upload(val, self.device, non_blocking=True))
        decoded = None if self.timing is None else self._mark(stream)
        if self.weight_transform is not None:
            pairs = list(zip(self.units[u], self.views[u][slot]))
            for f, view in pairs:
                if isinstance(f, _Factor):
                    f.slot_view = view
            with torch.cuda.stream(stream):
                for e, view in pairs:
                    if not isinstance(e, _Factor) and e.base is None:
                        self.weight_transform(e, view)
                        if self.baker is not None:
                            self.baker.capture(self, e, self.scratch[slot][e.pos : e.pos + e.nbytes()], compute)
        if self.timing is not None:
            self.timing.append((start, decoded, self._mark(stream)))

    def _set_views(self, u, slot):
        for e, v in zip(self.units[u], self.views[u][slot]):
            e.set_weight(v)

    def _activate(self, u):
        if u == self.active:  # fast path: the rest of the current unit
            if not self.waited[self.active_slot]:
                torch.cuda.current_stream(self.device).wait_event(self.ready[self.active_slot])
                self.waited[self.active_slot] = True
            if self.late is not None:
                self._prefetch(u)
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
        if self.disk is not None:
            self._read_ahead(u)
        if self.prefetch:
            self._prefetch(u)

    def _read_ahead(self, u):
        for _ in range(DISK_AHEAD):
            u = self.next_of.get(u, (u + 1) % len(self.units))  # first pass: a guess
            if u not in self.resident:
                self.disk.request(u)

    def _prefetch(self, u):
        """Decode the unit after the active unit `u` into the next slot."""
        self.late = None
        j = self.next_of.get(u)
        if j is None or j == u or j in self.resident:
            return
        if self.disk is not None and not self.disk.ready(j):
            self.late = j  # waiting here would hold up the active unit: try again at its next layer
            return
        s2 = (self.active_slot + 1) % len(self.scratch)
        self.side.wait_event(self.free[s2])
        self._launch(j, s2, self.side, self.side_grid)
        self.ready[s2].record(self.side)
        self.resident[s2], self.waited[s2] = j, False

    def _pre_hook(self, e, module):
        activate, u, key, rows = self._activate, e.unit, id(e), self.rows_seen
        conv = isinstance(module, nn.modules.conv._ConvNd)
        emb = isinstance(module, nn.Embedding)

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
        orig = sum(e.n * SRC_DTYPE[e.src].itemsize for e in self.entries)
        comp = sum(e.blob.numel() + e.exc_bytes() for e in self.entries)
        res = [e for e in self.entries if e.dense is not None]
        return {
            "layers": len(self.entries),
            "units": len(self.units),
            "sources": {s: sum(e.src == s for e in self.entries) for s in SRC_DTYPE if any(e.src == s for e in self.entries)},
            "exceptions": sum(0 if e.exc_idx is None else e.exc_idx.numel() for e in self.entries),
            "grid_layers": sum(e.grid is not None for e in self.entries),
            "grid_kinds": sorted({e.grid["kind"] for e in self.entries if e.grid is not None}),
            "orig_bytes": orig,
            "bf16_bytes": orig,  # older name
            "compressed_bytes": comp,
            "ratio": comp / orig if orig else 1.0,
            "scratch_bytes": sum(t.numel() for t in self.scratch),
            "staging_bytes": sum(t.numel() for t in self.staging),
            "host_streaming": self.host_streaming,
            "disk_streaming": self.disk is not None,
            "disk_cache_bytes": 0 if self.disk is None else self.disk.cached_bytes(),
            "disk_read_bytes": 0 if self.disk is None else self.disk.read_bytes,
            "resident_layers": len(res),
            "pinned_layers": sum(e.pin for e in self.entries),
            "resident_bytes": sum(e.nbytes() for e in res),
            "vram_bytes": sum(e.blob.numel() for e in self.entries if e.blob.device.type != "cpu")
            + sum(e.exc_bytes() for e in self.entries if e.exc_idx is not None and e.exc_idx.device.type != "cpu")
            + sum(f.vram_bytes() for f in self._all_factors())
            + sum(e.nbytes() for e in res) + sum(t.numel() for t in self.scratch + self.staging),
        }

    def remove(self):
        """Decode every weight back into a regular parameter of its original dtype and drop
        the hooks. Active LoRAs are dropped."""
        if self.loras is not None:
            self.loras.apply({})
        self.set_factors({})
        self.set_weight_transform(None)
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
            p = nn.Parameter(w if e.wrap is None else e.wrap(w), requires_grad=False)
            for m in e.mods():
                m.__dict__.pop("weight", None)
                m.weight = p
        del self.root._amafloat


def _attach(root, entries, device, **kw):
    if getattr(root, "_amafloat", None) is not None:
        raise RuntimeError("module is already compressed")
    cm = CompressedModel(root, entries, device, **kw)
    root._amafloat = cm
    return cm


def compress(module, device="cuda", min_numel=1 << 16, exclude=(), gps=0, offloaded=False, dtypes=(torch.bfloat16, torch.float16, torch.float32), grid=True, **kw):
    """Compress the `weight` of every submodule with at least `min_numel` values (Linear,
    Conv, ...): encoded on the CPU, stored on `device`, decoded before each use. BF16 and FP16
    weights always; F32 weights when their values are BF16 or FP16 values (bar at most 1%
    exceptions, kept aside and written back exactly), decoded into F32 so the model computes
    in its own precision. `dtypes` limits which weight dtypes are tried. `grid`: store
    pre-quantized BF16 weights (integer / FP8 / FP4 codes times shared scales, found
    automatically) as packed codes, decoded by a fast dequantizing kernel.
    Other parameters are left where they are (move the model with `.to()` as usual; the
    compressed weights do not move; use `offload()` / `onload()` of the returned
    CompressedModel). `offloaded=True` keeps them in host memory until `onload()`."""
    targets = _targets(module, min_numel, exclude, dtypes)
    return _compress(module, targets, lambda _, m: m._parameters["weight"], device, gps, offloaded, grid, kw)


def compress_from(module, sources, device="cuda", gps=0, offloaded=False, grid=True, **kw):
    """`compress` for weights that are not in `module` yet (e.g. it was built without them):
    `sources` maps a submodule name to a function returning its weight in host memory (BF16,
    FP16, F32, or the int8 codes of a quantized layer, see `CompressedModel.set_wrap`). The
    weights are fetched and encoded one at a time, so they are never all held uncompressed.
    A name whose F32 weight cannot be compressed is left out of the result's `entries`;
    load it into the module as usual."""
    mods = dict(module.named_modules(remove_duplicate=False))
    groups = {}  # modules sharing one parameter get one entry
    for name in sources:
        w = mods[name]._parameters.get("weight")
        groups.setdefault(id(w) if w is not None else name, (name, mods[name], []))
    for name, m in mods.items():
        w = m._parameters.get("weight")
        group = groups.get(id(w)) if w is not None else None
        if group and m is not group[1] and all(t is not m for _, t in group[2]):
            group[2].append((name, m))
    return _compress(module, groups.values(), lambda name, _: sources[name](), device, gps, offloaded, grid, kw)


def _compress(module, targets, weight_of, device, gps, offloaded, grid, kw):
    torch.cuda.init()
    entries = []
    for name, m, tied in targets:
        e = _Entry()
        e.name, e.module, e.tied = name, m, tied
        if not _encode(e, weight_of(name, m), gps, "cpu" if offloaded or kw.get("host_streaming") else device, grid):
            continue
        for t in e.mods():
            t._parameters["weight"] = None  # free the original copy as soon as possible
        entries.append(e)
    if not entries:
        raise ValueError("no weights to compress")
    return _attach(module, entries, device, offloaded=offloaded, **kw)


def set_budget(module, nbytes=None, reserve=1 << 30):
    """Let `module` keep weights decoded (no decode cost) within `nbytes` of extra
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
    if any(e.base is not None for e in cm.entries):  # patched weights are in place: save the original ones
        was_on_gpu = cm.on_gpu
        cm.offload(patched=False)
        if was_on_gpu:
            cm.onload()
    wname = lambda n: n + ("." if n else "") + "weight"
    names = {wname(n) for e in cm.entries for n in [e.name] + [t for t, _ in e.tied]}
    sd = {k: v.detach().contiguous() for k, v in module.state_dict().items() if k not in names}
    if cm.loras is not None:
        sd.update(cm.loras.originals())  # parameters that an active LoRA has changed
    meta = {}
    for e in cm.entries:
        sd[BLOB_PREFIX + e.name] = e.blob
        if e.exc_idx is not None:
            sd[EXC_IDX_PREFIX + e.name] = e.exc_idx
            sd[EXC_VAL_PREFIX + e.name] = e.exc_val
        meta[e.name] = e.meta()
    # Not in place: the weights may be mapped from the very file that is being replaced.
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        save_file(sd, tmp, metadata={META_KEY: json.dumps(meta)})
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def decode_host(path, name):
    """One compressed BF16 weight of a file written by `save`, decoded into host memory."""
    with TensorFile(path) as f:
        md = json.loads(f.metadata()[META_KEY])[name]
        if md.get("src", "bf16") != "bf16" or md.get("grid") or EXC_IDX_PREFIX + name in f.keys():
            raise ValueError(f"{name}: only plain BF16 weights can be decoded on the CPU")
        data = _C.decode_cpu(f.get_tensor(BLOB_PREFIX + name).numpy().tobytes(), md["n"], md["rows"], md["slices"], tuple(md["offsets"]))
    shape = tuple(md["shape"])
    stride = tuple(md.get("stride") or torch.empty(shape, device="meta").stride())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # read-only memory: not copied, the table may take gigabytes
        return torch.frombuffer(data, dtype=torch.bfloat16).as_strided(shape, stride)


def load(module, path, device="cuda", offloaded=False, state=True, disk_streaming="auto", exclude=(), **kw):
    """Load a file written by `save` into `module` (e.g. built on the meta device with
    `accelerate.init_empty_weights()`): uncompressed tensors are assigned, compressed weights
    go to `device`. `state=False`: only the compressed weights (load the rest yourself, after
    this call). `disk_streaming`: with host streaming, read the weights from the file in every
    pass instead of keeping them in host memory ("auto": if they do not fit there); `disk_cache`
    = bytes of them to keep in memory anyway (default: what is free). Compressed weights named in
    `exclude` are left alone, see `decode_host`. Returns the CompressedModel."""
    torch.cuda.init()
    with TensorFile(path) as f:
        meta = json.loads(f.metadata()[META_KEY])
        ours = (BLOB_PREFIX, EXC_IDX_PREFIX, EXC_VAL_PREFIX)
        rest = {k: f.get_tensor(k) for k in f.keys() if state and not k.startswith(ours)}
        blobs = {k[len(BLOB_PREFIX) :]: f.get_tensor(k) for k in f.keys() if k.startswith(BLOB_PREFIX)}
        exc = {k[len(EXC_IDX_PREFIX) :]: (f.get_tensor(k), f.get_tensor(EXC_VAL_PREFIX + k[len(EXC_IDX_PREFIX) :])) for k in f.keys() if k.startswith(EXC_IDX_PREFIX)}
    where = tensor_offsets(path)
    if missing := set(exclude) - meta.keys():
        raise ValueError(f"not in the file: {sorted(missing)}")
    meta = {name: md for name, md in meta.items() if name not in exclude}
    mods = dict(module.named_modules(remove_duplicate=False))
    entries = []
    for name, md in meta.items():
        e = _Entry()
        e.name, e.module = name, mods[name]
        e.tied = [(t, mods[t]) for t in md.get("tied", [])]
        e.shape, e.n, e.rows, e.slices, e.offsets = tuple(md["shape"]), md["n"], md["rows"], md["slices"], tuple(md["offsets"])
        e.stride = tuple(md.get("stride") or torch.empty(e.shape, device="meta").stride())
        e.src = md.get("src", "bf16")
        e.grid = md.get("grid")
        e.dtype = SRC_DTYPE[e.src]
        e.blob = blobs[name] if offloaded or kw.get("host_streaming") else _hip.upload(blobs[name], device)
        if e.blob is blobs[name] and e.blob.device.type == "cpu":
            e.host = e.blob
        e.file = where[BLOB_PREFIX + name]
        e.exc_idx = e.exc_val = None
        if name in exc:
            idx, val = exc[name]
            e.exc_idx, e.exc_val = (idx, val) if offloaded or kw.get("host_streaming") else (_hip.upload(idx, device), _hip.upload(val, device))
        # A placeholder, so lazy-init loaders do not allocate the missing weight.
        ph = nn.Parameter(torch.empty(e.shape, dtype=e.dtype, device="meta"), requires_grad=False)
        for m in e.mods():
            m._parameters["weight"] = ph
        entries.append(e)
    if state:
        missing, unexpected = module.load_state_dict(rest, strict=False, assign=True)
        compressed = {n + ("." if n else "") + "weight" for e in entries for n in [e.name] + [t for t, _ in e.tied]}
        missing = [k for k in missing if k not in compressed]
        if missing or unexpected:
            raise RuntimeError(f"state mismatch: missing {missing[:8]}, unexpected {unexpected[:8]}")
    return _attach(module, entries, device, offloaded=offloaded, disk_streaming=disk_streaming, path=str(path), **kw)
