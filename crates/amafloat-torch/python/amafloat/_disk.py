"""Compressed weights read from the drive on every pass, for models larger than host RAM."""

import ctypes
import json
import mmap
import os
import struct
import weakref
from concurrent.futures import ThreadPoolExecutor

import torch

from ._amaf import DTYPES
from ._bake import _unregister, pinned

PAGE = 4096  # alignment of O_DIRECT reads
CHUNK = 8 << 20
THREADS = 8
AHEAD = 3  # units read ahead of the one in use
RESERVE = 4 << 30  # host memory left to everything else


def _cgroup_room(root="/sys/fs/cgroup", own="/proc/self/cgroup"):
    """Memory left under the tightest cgroup v2 limit (container, systemd unit), or None without one."""
    try:
        with open(own) as f:
            path = next(line[3:].strip() for line in f if line.startswith("0::"))
    except (OSError, StopIteration):
        return None
    room = None
    parts = [p for p in path.split("/") if p]
    for n in range(len(parts), -1, -1):
        d = os.path.join(root, *parts[:n])
        try:
            with open(os.path.join(d, "memory.max")) as f:
                limit = int(f.read())  # "max": no limit
            with open(os.path.join(d, "memory.current")) as f:
                used = int(f.read())
            with open(os.path.join(d, "memory.stat")) as f:
                stat = dict(line.split() for line in f)
        except (OSError, ValueError):
            continue
        cache = int(stat.get("inactive_file", 0)) + int(stat.get("active_file", 0))  # given back when needed
        left = max(0, limit - used + cache)
        room = left if room is None else min(room, left)
    return room


def available_ram():
    """Host memory that can still be taken without swapping or hitting a cgroup limit, or None if unknown."""
    try:
        with open("/proc/meminfo") as f:
            free = next(int(line.split()[1]) << 10 for line in f if line.startswith("MemAvailable:"))
    except (OSError, StopIteration):
        return None
    room = _cgroup_room()
    return free if room is None else min(free, room)


class TensorFile:
    """Tensors of a safetensors file, each one mapped on its own (copy on write).

    `safe_open` maps the whole file writable, and Linux refuses that for a file larger than RAM
    and swap together, even if only a few tensors are read."""

    def __init__(self, path):
        self.file = open(path, "rb")
        (n,) = struct.unpack("<Q", self.file.read(8))
        self.header = json.loads(self.file.read(n))
        self.meta = self.header.pop("__metadata__", None) or {}
        self.start = 8 + n

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.file.close()  # the mappings stay

    def keys(self):
        return list(self.header)

    def metadata(self):
        return self.meta

    def shape(self, name):
        return self.header[name]["shape"]

    def dtype(self, name):
        return DTYPES[self.header[name]["dtype"]]

    def get_tensor(self, name):
        begin, end = self.header[name]["data_offsets"]
        shape, dtype = self.shape(name), self.dtype(name)
        if begin == end:
            return torch.empty(shape, dtype=dtype)
        offset, size = self.start + begin, end - begin
        if os.fstat(self.file.fileno()).st_size < offset + size:
            raise ValueError(f"{self.file.name} is truncated: {name} is not complete")
        if size < 1 << 16:  # not worth a mapping
            self.file.seek(offset)
            data, skip = bytearray(self.file.read(size)), 0
        else:
            skip = offset % mmap.ALLOCATIONGRANULARITY
            data = mmap.mmap(self.file.fileno(), skip + size, access=mmap.ACCESS_COPY, offset=offset - skip)
        return torch.frombuffer(data, dtype=dtype, count=size // dtype.itemsize, offset=skip).reshape(shape)


def tensor_offsets(path):
    """{tensor name: (offset in the file, bytes)} of a safetensors file."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return {k: (8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0]) for k, v in header.items()}


def _host(size, pin):
    if pin:
        return pinned(size)
    return torch.frombuffer(mmap.mmap(-1, size), dtype=torch.uint8), "not requested"


class _Job:
    __slots__ = ("buffer", "futures", "cached")

    def __init__(self, buffer, futures, cached):
        self.buffer, self.futures, self.cached = buffer, futures, cached

    def done(self):
        return all(f.done() for f in self.futures)

    def wait(self):
        for f in self.futures:
            f.result()


class DiskReader:
    """Reads the units of a `CompressedModel` ahead of their use into page-locked buffers.

    Units are used in the same order in every pass, so an LRU cache would always miss: instead a
    fixed set of units, spread evenly over the pass, stays in host memory after its first read.
    Reads bypass the page cache, which would otherwise fill up with weights to no use."""

    def __init__(self, path, cache=None, pin=True):
        if not hasattr(os, "preadv"):
            raise RuntimeError("reading the weights from the drive in every pass needs Linux")
        self.cache, self.pin = cache, pin
        self.direct = True
        try:
            self.fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        except (AttributeError, OSError):  # not on this system / file system
            self.direct = False
            self.fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        weakref.finalize(self, os.close, self.fd)
        self.pool = ThreadPoolExecutor(THREADS, "amafloat-disk")
        self.jobs, self.spare, self.layout, self.cached = {}, [], [], set()
        self.pins = []  # unregister the buffers; each one keeps its buffer alive until it has run
        self.units = self.asleep = None
        self.read_bytes = 0

    def build(self, units):
        """`units`: lists of (offset, bytes) in the file, one list per unit."""
        self.reset()
        self.units, self.asleep = units, False
        self.layout = []
        for extents in units:
            parts, size = [], 0
            for offset, nbytes in extents:
                lead = offset % PAGE
                span = (lead + nbytes + PAGE - 1) // PAGE * PAGE
                parts.append((offset - lead, size, lead, nbytes))
                size += span
            self.layout.append((parts, size))
        sizes = [size for _, size in self.layout]
        largest = max(sizes, default=0)
        if not largest:
            return
        room = self.cache
        if room is None:
            room = (available_ram() or 0) - RESERVE - (AHEAD + 1) * largest
        if room >= sum(sizes):
            self.cached = set(range(len(sizes)))
        else:
            count = max(0, room) * len(sizes) // sum(sizes)
            chosen, used = [i * len(sizes) // count for i in range(count)], 0
            for u in chosen:
                if used + sizes[u] <= room:
                    self.cached.add(u)
                    used += sizes[u]
        if len(self.cached) < len(sizes):
            self.spare = [(self._buffer(largest), None) for _ in range(AHEAD + 1)]

    def _buffer(self, size):
        buf, err = _host(size, self.pin)
        if not err:
            pin = weakref.finalize(self, _unregister, buf)
            pin.atexit = False
            self.pins.append(pin)
        return buf

    def reset(self):
        """Forget all buffers. No copy from them may be running."""
        for job in self.jobs.values():
            for f in job.futures:
                f.cancel()
            for f in job.futures:
                if not f.cancelled():
                    f.exception()
        for pin in self.pins:
            pin()
        self.jobs, self.spare, self.layout, self.cached, self.pins = {}, [], [], set(), []

    def sleep(self):
        """Like `reset`, but the next request makes the buffers anew, for the memory free by then."""
        if self.layout:
            self.reset()
            self.asleep = True

    def cached_bytes(self):
        return sum(self.layout[u][1] for u in self.cached)

    def _read(self, address, offset, nbytes, needed):
        view = memoryview((ctypes.c_ubyte * nbytes).from_address(address)).cast("B")
        got = 0
        while got < needed:  # the last page of the file is short
            n = os.preadv(self.fd, [view[got:]], offset + got)
            if n <= 0:
                raise OSError(f"unexpected end of the weights file at {offset + got}")
            got += n

    def request(self, u, wait=False):
        """Start reading unit `u`, if a buffer is free (`wait`: make one free)."""
        if u in self.jobs:
            return
        if self.asleep:
            self.build(self.units)
        parts, size = self.layout[u]
        cached = u in self.cached
        if cached:
            buf = self._buffer(size)
        else:
            i = next((i for i, (_, ev) in enumerate(self.spare) if ev is None or ev.query()), None)
            if i is None:
                if not wait:
                    return
                if self.spare:
                    i = 0
                    self.spare[0][1].synchronize()
                else:  # all hold units that were guessed wrong
                    old = next(k for k, j in self.jobs.items() if not j.cached)
                    job = self.jobs.pop(old)
                    job.wait()
                    self.spare.append((job.buffer, None))
                    i = 0
            buf, _ = self.spare.pop(i)
        futures, base = [], buf.data_ptr()
        for offset, start, lead, nbytes in parts:
            end = lead + nbytes
            for a in range(0, end, CHUNK):
                needed = min(CHUNK, end - a)
                span = (needed + PAGE - 1) // PAGE * PAGE
                futures.append(self.pool.submit(self._read, base + start + a, offset + a, span, needed))
        self.read_bytes += size
        self.jobs[u] = _Job(buf, futures, cached)

    def ready(self, u):
        return u in self.jobs and self.jobs[u].done()

    def take(self, u):
        """The blobs of unit `u` in host memory; waits for them. Then call `release`."""
        self.request(u, wait=True)
        job = self.jobs[u]
        job.wait()
        return [job.buffer[start + lead : start + lead + nbytes] for _, start, lead, nbytes in self.layout[u][0]]

    def release(self, u, event):
        """`event`: recorded after the last copy from the blobs of `take`."""
        if not self.jobs[u].cached:
            self.spare.append((self.jobs.pop(u).buffer, event))
