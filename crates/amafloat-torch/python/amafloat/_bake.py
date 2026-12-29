"""Patched weights (e.g. merged with a LoRA) compressed again in the background.

A weight transform runs after every decode, and merging a LoRA into int8 codes takes about ten
times as long as decoding them. So the first passes also copy the patched weights to the host,
where a thread encodes them; between two passes they replace the original ones in VRAM. From then
on they are only decoded, to the same bits. The original blobs wait in host memory."""
import mmap
import os
import queue
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import torch

from . import _amafloat as _C
from . import _hip

BUFFERS = 3
# Largest growth of a compressed weight worth the time saved, e.g. not for one that loses its grid.
MAX_GROWTH = 1.02


def _unregister(buf):
    torch.cuda.synchronize()  # no copy may still use it
    _hip.host_unregister(buf.data_ptr())


def pinned(size):
    """(host buffer of `size` bytes with pages of its own, error message or None if it is
    page-locked). The caller unregisters it."""
    size = max(1, (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE
    private = {} if os.name == "nt" else {"flags": mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS}
    buf = torch.frombuffer(mmap.mmap(-1, size, **private), dtype=torch.uint8)
    return buf, _hip.host_register(buf.data_ptr(), size)


class _Buffer:
    def __init__(self, size, pin):
        if pin:
            self.data, err = pinned(size)
            if not err:
                weakref.finalize(self, _unregister, self.data).atexit = False
        else:
            self.data = torch.empty(size, dtype=torch.uint8)
        self.event = torch.cuda.Event()


def _encode(buf, pool, nbytes, src, original, side):
    """Runs in the thread. (blob, rows, slices, offsets) and the `original` blob in host memory, or
    None if the weight compresses worse than before."""
    try:
        buf.event.synchronize()
        if src == "i8":
            blob, *geometry = _C.encode_bytes(buf.data.data_ptr(), nbytes, 0)
        else:
            blob, *geometry = _C.encode(buf.data.data_ptr(), nbytes // 2, 0)
    finally:
        pool.put(buf)
    if len(blob) > original.numel() * MAX_GROWTH:
        return None
    if original.device.type != "cpu":  # here and not between the passes, which would have to wait for it
        with torch.cuda.stream(side):
            original = original.cpu()
    return (torch.frombuffer(bytearray(blob), dtype=torch.uint8), *geometry), original


class Baker:
    """The work for one weight transform of `cm`. `names`: the entries it changes. `room()`: host
    memory that may still be taken, in bytes."""

    def __init__(self, cm, names, room):
        self.names, self.room = set(names), room
        self.rejected, self.jobs, self.captured = set(), {}, 0
        sizes = [e.n * e.dtype.itemsize for e in cm.entries if self._suits(cm, e)]
        self.total, self.largest = sum(sizes), max(sizes, default=0)
        self.pin, self.pool, self.thread = cm.pin_memory, None, None

    def _suits(self, cm, e):
        # Only weights decoded into the format they are stored in: BF16 rounded to FP16, say,
        # would compress worse.
        return e.name in self.names and e.fmt() == 0 and not any(f.merge for f in cm.factors.get(e.name, ()))

    def capture(self, cm, e, region, compute):
        """Copy the patched weight in `region` (bytes) to the host, on the current stream."""
        if e.base is not None or e.name in self.jobs or e.name in self.rejected or not self._suits(cm, e):
            return
        # Its new blob, and the original one unless that is mapped from a file.
        waiting = sum(2 * x.blob.numel() for x, _, _ in self.jobs.values())
        if self.room() < waiting + 2 * e.blob.numel():
            return
        if self.pool is None:
            self.pool, self.thread = queue.SimpleQueue(), ThreadPoolExecutor(1, "amafloat-bake")
            self.side = torch.cuda.Stream(cm.device)
            for _ in range(BUFFERS):
                self.pool.put(_Buffer(self.largest, self.pin))
        while True:
            try:
                buf = self.pool.get_nowait()
                break
            except queue.Empty:
                if compute.query():  # the GPU has caught up: do not keep it waiting, try in the next pass
                    return
                time.sleep(0.0005)
        nbytes = e.n * e.dtype.itemsize
        buf.data[:nbytes].copy_(region[:nbytes], non_blocking=True)
        buf.event.record(torch.cuda.current_stream(region.device))
        state = e.wrap.state() if hasattr(e.wrap, "state") else None
        self.jobs[e.name] = e, state, self.thread.submit(_encode, buf, self.pool, nbytes, e.src, e.blob if e.host is None else e.host, self.side)
        self.captured += nbytes

    def after_pass(self, cm):
        """Between two passes: put the weights encoded by now in place, in a few large batches."""
        captured, self.captured = self.captured, 0
        done = {}
        for name, (e, state, job) in list(self.jobs.items()):
            if job.done():
                if job.exception() is not None or job.result() is None:
                    self.rejected.add(name)
                    del self.jobs[name]
                else:
                    done[name] = e, state, job.result()
        last = not captured and len(done) == len(self.jobs)
        if done and (last or 4 * sum(e.n * e.dtype.itemsize for e, _, _ in done.values()) >= self.total):
            was_on_gpu = cm.on_gpu
            if was_on_gpu:
                cm._release()
                cm.on_gpu = False
            for name, (e, state, ((blob, rows, slices, offsets), original)) in done.items():
                e.base = (original, e.host, e.rows, e.slices, e.offsets, e.grid,
                          None if e.exc_idx is None else e.exc_idx.cpu(), None if e.exc_val is None else e.exc_val.cpu())
                e.blob, e.host, e.rows, e.slices, e.offsets, e.grid, e.exc_idx, e.exc_val = blob, None, rows, slices, offsets, None, None, None
                if state is not None:
                    e.wrap.keep(state)
                del self.jobs[name]
            if was_on_gpu:
                cm.onload()
        if last and self.thread is not None:  # nothing more to do: free the buffers
            self.close()

    def close(self):
        if self.thread is not None:
            self.thread.shutdown(wait=False, cancel_futures=True)
        self.pool = self.thread = None
        self.jobs = {}


def restore(e):
    """Give entry `e` its original weight back (in host memory). The model is not on the GPU."""
    if e.base is not None:
        e.blob, e.host, e.rows, e.slices, e.offsets, e.grid, e.exc_idx, e.exc_val = e.base
        e.base = e.dense = None
        if hasattr(e.wrap, "keep"):
            e.wrap.keep(None)
