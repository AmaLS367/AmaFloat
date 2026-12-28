"""AMD GPUs: find the HIP runtime PyTorch for ROCm has loaded, and HIPRTC, which compiles the decoder."""
import os
import re
import sys
import threading
from pathlib import Path

import torch

from . import _amafloat as _C


def _loaded_runtime():
    """Path of the HIP runtime in this process: streams and memory only work within the same one."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetModuleHandleW.restype, k.GetModuleHandleW.argtypes = wintypes.HMODULE, [wintypes.LPCWSTR]
        k.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
        for name in ("amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"):
            h = k.GetModuleHandleW(name)
            if h:
                buf = ctypes.create_unicode_buffer(32768)
                k.GetModuleFileNameW(h, buf, len(buf))
                return Path(buf.value)
        return None
    with open("/proc/self/maps") as f:
        for line in f:
            m = re.search(r"(/.*/libamdhip64\.so\S*)$", line.rstrip())
            if m:
                return Path(m[1])
    return None


def _find_rtc(runtime):
    pattern = re.compile(r"hiprtc\d*\.dll" if sys.platform == "win32" else r"libhiprtc\.so[.\d]*", re.I)
    dirs = [runtime.parent, Path(torch.__file__).parent / "lib"]
    for var in ("ROCM_PATH", "HIP_PATH"):
        if os.environ.get(var):
            dirs += [Path(os.environ[var]) / "lib", Path(os.environ[var]) / "bin"]
    dirs.append(Path("/opt/rocm/lib"))
    for d in dirs:
        found = sorted(p for p in d.iterdir() if pattern.fullmatch(p.name)) if d.is_dir() else []
        if found:
            return found[0]
    raise RuntimeError("AmaFloat: HIPRTC (libhiprtc), which compiles the decoder for AMD GPUs, was not found next to "
                       f"{runtime}; set ROCM_PATH to the ROCm folder")


_ready = False


def setup():
    """Decode with HIP if this PyTorch is a ROCm build. Call it once PyTorch has initialized the GPU."""
    global _ready
    if _ready or not getattr(torch.version, "hip", None):
        return
    runtime = _loaded_runtime()
    if runtime is None:
        raise RuntimeError("AmaFloat: PyTorch for ROCm has not loaded the HIP runtime (libamdhip64)")
    archs = [getattr(torch.cuda.get_device_properties(i), "gcnArchName", "") for i in range(torch.cuda.device_count())]
    _C.hip_init(str(runtime), str(_find_rtc(runtime)), archs)
    _ready = True


def host_register(ptr, size):
    """Page-lock host memory; returns an error message or None."""
    if getattr(torch.version, "hip", None):
        try:
            _C.hip_host_register(ptr, size)
        except RuntimeError as e:
            return str(e)
        return None
    err = int(torch.cuda.cudart().cudaHostRegister(ptr, size, 0))
    return f"CUDA error {err}" if err else None


def host_unregister(ptr):
    if getattr(torch.version, "hip", None):
        _C.hip_host_unregister(ptr)
    else:
        torch.cuda.cudart().cudaHostUnregister(ptr)


def _staged():
    return bool(getattr(torch.version, "hip", None))


CHUNK = 4 << 20
_lock = threading.Lock()
_rings = {}  # device index -> [next chunk, [(pinned buffer, event of its last copy)]]


def upload(t, device, non_blocking=False):
    """`t.to(device)`, and on AMD GPUs never straight from pageable memory: HIP pins its pages for
    writing, which turns those of a mapped file into private copies."""
    device = torch.device(device)
    if not _staged() or device.type != "cuda" or t.device.type != "cpu" or t.is_pinned():
        return t.to(device, non_blocking=non_blocking)
    out = torch.empty(t.shape, dtype=t.dtype, device=device)
    upload_into(out, t)
    return out


def upload_into(out, t):
    """`out.copy_(t, non_blocking=True)` on the current stream, see `upload`. `out` is contiguous
    and has the dtype of `t`."""
    if not _staged() or t.device.type != "cpu" or t.is_pinned():
        out.copy_(t, non_blocking=True)
        return
    src, dst = t.reshape(-1).view(torch.uint8), out.view(-1).view(torch.uint8)
    with _lock:
        ring = _rings.get(out.device.index)
        if ring is None:
            ring = _rings[out.device.index] = [0, [(torch.empty(CHUNK, dtype=torch.uint8, pin_memory=True), torch.cuda.Event()) for _ in range(4)]]
        stream = torch.cuda.current_stream(out.device)
        for a in range(0, src.numel(), CHUNK):
            buf, event = ring[1][ring[0]]
            ring[0] = (ring[0] + 1) % len(ring[1])
            event.synchronize()  # its last copy is done
            part = src[a : a + CHUNK]
            buf[: part.numel()].copy_(part)
            dst[a : a + CHUNK].copy_(buf[: part.numel()], non_blocking=True)
            event.record(stream)
