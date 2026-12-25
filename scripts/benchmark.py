#!/usr/bin/env python3
"""AmaFloat community benchmark: one command, one JSON file, one issue to paste it into.

    python3 scripts/benchmark.py                      # default model (Qwen3.5-0.8B), every suite this machine can run
    python3 scripts/benchmark.py --group auto         # auto-pick a model group sized for this GPU's VRAM & RAM
    python3 scripts/benchmark.py --list-groups        # show detected hardware, auto-picked group & parameters
    python3 scripts/benchmark.py --model models/qwen3.5-0.8B
    python3 scripts/benchmark.py --hf Qwen/Qwen3.5-4B --suite vulkan,codec

Suites (default: codec + cpu everywhere, + gpu when an NVIDIA GPU is visible, else + vulkan
when a Vulkan driver is installed):
  codec   .safetensors -> .amaf: size ratio, compress speed, bit-exact verify (pure Rust, any CPU)
  cpu     GEMV over every linear weight, plain BF16 vs AmaFloat (`amafloat bench`, any CPU)
  gpu     decode with the CUDA megakernel (`amafloat-run`): BF16 vs `--hz`, tok/s, VRAM,
          bit-exact logits; needs an NVIDIA GPU (sm_75+) and the CUDA toolkit to build
  vulkan  the same decode runs on the Vulkan backend (`--backend vulkan`, AMD / Intel / NVIDIA);
          needs a Vulkan 1.2 driver and `glslc` (shaderc / Vulkan SDK) to build

Only the Python standard library is used. Results go to bench-results/<name>.json and a
prefilled GitHub issue link is printed at the end.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/AmaLS367/AmaFloat"
DEFAULT_HF = "Qwen/Qwen3.5-0.8B"
SCHEMA = 1
SCHEMA_GROUP = 2
EXE = ".exe" if os.name == "nt" else ""
MODEL_FILES = re.compile(r"^(config\.json|generation_config\.json|tokenizer\.json|tokenizer_config\.json|"
                         r"chat_template\.jinja|special_tokens_map\.json|[^/]*\.safetensors(\.index\.json)?)$")

# Verified non-gated BF16 checkpoints compatible with AmaFloat (hidden_size <= 4096, K % 256 == 0).
CATALOG: dict[str, dict] = {
    "qwen3.5-0.8b": {
        "hf": "Qwen/Qwen3.5-0.8B",
        "bf16_vram_mib": 1700,
        "hz_vram_mib": 1300,
        "host_ram_gib": 4,
        "disk_gb": 1.7,
        "note": "default baseline (DeltaNet + Gated Attn)",
    },
    "lfm3-1.7b": {
        "hf": "LiquidAI/LFM3-1.7B",
        "bf16_vram_mib": 3500,
        "hz_vram_mib": 2500,
        "host_ram_gib": 6,
        "disk_gb": 3.5,
        "note": "4 GB BF16 vs --hz speedup",
    },
    "gemma-4-e2b": {
        "hf": "google/gemma-4-E2B-it",
        "bf16_vram_mib": 4700,
        "hz_vram_mib": 3300,
        "host_ram_gib": 12,
        "disk_gb": 10.2,
        "note": "4 GB --hz-only fit showcase",
    },
    "qwen3.5-4b": {
        "hf": "Qwen/Qwen3.5-4B",
        "bf16_vram_mib": 8800,
        "hz_vram_mib": 6200,
        "host_ram_gib": 12,
        "disk_gb": 8.5,
        "note": "8 GB --hz fit showcase",
    },
    "nanbeige4.3-3b": {
        "hf": "Nanbeige/Nanbeige4.3-3B",
        "bf16_vram_mib": 9000,
        "hz_vram_mib": 6800,
        "host_ram_gib": 12,
        "disk_gb": 8.3,
        "note": "looped layers (2x passes per token)",
    },
    "gemma-4-e4b": {
        "hf": "google/gemma-4-E4B-it",
        "bf16_vram_mib": 12500,
        "hz_vram_mib": 9800,
        "host_ram_gib": 16,
        "disk_gb": 15.0,
        "note": "12-16 GB BF16 vs --hz",
    },
    "qwen3-8b": {
        "hf": "Qwen/Qwen3-8B",
        "bf16_vram_mib": 16600,
        "hz_vram_mib": 11800,
        "host_ram_gib": 16,
        "disk_gb": 16.4,
        "note": "16 GB --hz-only fit showcase",
    },
    "qwen3.5-9b": {
        "hf": "Qwen/Qwen3.5-9B",
        "bf16_vram_mib": 19000,
        "hz_vram_mib": 12500,
        "host_ram_gib": 16,
        "disk_gb": 19.3,
        "note": "16 GB --hz-only showcase",
    },
}

GROUPS: dict[str, list[str]] = {
    "quick": ["qwen3.5-0.8b"],
    "4gb": ["qwen3.5-0.8b", "lfm3-1.7b", "gemma-4-e2b"],
    "8gb": ["qwen3.5-0.8b", "lfm3-1.7b", "qwen3.5-4b"],
    "12gb": ["qwen3.5-0.8b", "qwen3.5-4b", "gemma-4-e4b"],
    "16gb": ["qwen3.5-0.8b", "gemma-4-e4b", "qwen3.5-9b"],
}

OOM_RE = re.compile(r"out of memory|OUT_OF_(?:DEVICE_|HOST_)?MEMORY|CUDA_ERROR_OUT_OF_MEMORY", re.I)


# ---------------------------------------------------------------- helpers

def log(msg: str) -> None:
    print(f"[bench] {msg}", flush=True)


def sh(cmd: list[str], timeout: float | None = None, env: dict | None = None) -> tuple[int, str]:
    """Run, stream nothing, return (exit code, stdout+stderr)."""
    try:
        p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           errors="replace", timeout=timeout, env=env)
        return p.returncode, p.stdout
    except FileNotFoundError:
        return 127, f"{cmd[0]}: not found"
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return 124, out + f"\n(timed out after {timeout:.0f}s)"


def out_of(cmd: list[str], env: dict | None = None) -> str:
    code, out = sh(cmd, timeout=30, env=env)
    return out.strip() if code == 0 else ""


def tail(text: str, n: int = 15) -> str:
    return "\n".join(text.strip().splitlines()[-n:])


def format_exit_code(code: int) -> str:
    u = code & 0xFFFFFFFF
    if u == 0xC0000135:
        return f"exit code {code} (0x{u:08X}: STATUS_DLL_NOT_FOUND — missing DLL on PATH)"
    if os.name == "nt" and (code < 0 or code >= 0x80000000):
        return f"exit code {code} (0x{u:08X})"
    return f"exit code {code}"


def first_line(text: str) -> str:
    for line in (text or "").splitlines():
        s = line.strip()
        if s:
            return s
    return "unknown error"


def _env_key(env: dict[str, str], name: str) -> str:
    if os.name == "nt":
        target = name.casefold()
        for k in env:
            if k.casefold() == target:
                return k
    return name


def _prepend_path(env: dict[str, str], dirs: list[Path]) -> None:
    key = _env_key(env, "PATH")
    existing = [p for p in env.get(key, "").split(os.pathsep) if p]
    seen = {p.casefold() if os.name == "nt" else p for p in existing}
    add = []
    for d in dirs:
        if not d.is_dir():
            continue
        s = str(d)
        norm = s.casefold() if os.name == "nt" else s
        if norm not in seen:
            seen.add(norm)
            add.append(s)
    if add:
        env[key] = os.pathsep.join(add + existing)


def find_cuda_root() -> Path | None:
    nvcc_name = "nvcc" + EXE
    for var in ("CUDA_ROOT", "CUDA_PATH", "CUDA_HOME"):
        if val := os.environ.get(var):
            root = Path(val)
            if (root / "bin" / nvcc_name).is_file():
                return root
    if nvcc := shutil.which("nvcc"):
        return Path(nvcc).resolve().parent.parent
    if os.name == "nt":
        base = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
        if base.is_dir():
            def _ver_key(p: Path) -> tuple[int, ...]:
                return tuple(int(x) for x in re.findall(r"\d+", p.name))

            candidates = [p for p in base.iterdir() if p.is_dir() and p.name.startswith("v") and (p / "bin" / nvcc_name).is_file()]
            if candidates:
                candidates.sort(key=_ver_key, reverse=True)
                return candidates[0]
    else:
        for d in ("/usr/local/cuda", "/opt/cuda"):
            root = Path(d)
            if (root / "bin" / nvcc_name).is_file():
                return root
    return None


def find_vcvars64() -> Path | None:
    if os.name != "nt":
        return None
    for pf_var in ("ProgramFiles(x86)", "ProgramFiles"):
        if pf := os.environ.get(pf_var):
            vswhere = Path(pf) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
            if vswhere.is_file():
                inst = out_of([
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ])
                if inst:
                    vc = Path(inst.splitlines()[0].strip()) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                    if vc.is_file():
                        return vc
    for pf_var in ("ProgramFiles(x86)", "ProgramFiles"):
        if not (pf := os.environ.get(pf_var)):
            continue
        for year in ("2026", "2022", "2019"):
            for edition in ("BuildTools", "Community", "Professional", "Enterprise"):
                vc = Path(pf) / "Microsoft Visual Studio" / year / edition / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if vc.is_file():
                    return vc
    return None


def _load_vcvars(vcvars: Path, base_env: dict[str, str]) -> dict[str, str] | None:
    if os.name != "nt":
        return None
    try:
        p = subprocess.run(
            f'call "{vcvars}" >nul 2>&1 && set',
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            errors="replace",
            timeout=60,
            env=base_env,
        )
    except Exception:
        return None
    if p.returncode != 0:
        return None
    env = base_env.copy()
    for line in p.stdout.splitlines():
        if "=" not in line or line.startswith("="):
            continue
        k, v = line.split("=", 1)
        env[_env_key(env, k)] = v
    return env


def cuda_env(for_build: bool = False) -> dict[str, str] | None:
    if os.name != "nt":
        return None
    env = os.environ.copy()
    if for_build:
        path_val = env.get(_env_key(env, "PATH"), "")
        if not shutil.which("cl", path=path_val):
            if vcvars := find_vcvars64():
                log(f"gpu: loading MSVC environment from {vcvars}")
                if loaded := _load_vcvars(vcvars, env):
                    env = loaded
    if cuda := find_cuda_root():
        _prepend_path(env, [cuda / "bin" / "x64", cuda / "bin"])
        cp_key = _env_key(env, "CUDA_PATH")
        if not env.get(cp_key):
            env[cp_key] = str(cuda)
    if for_build:
        nv_key = _env_key(env, "NVCC_APPEND_FLAGS")
        cur = env.get(nv_key, "")
        if "/Zc:preprocessor" not in cur:
            env[nv_key] = f"{cur} -Xcompiler /Zc:preprocessor".strip()
    return env


def dir_bytes(paths) -> int:
    return sum(p.stat().st_size for p in paths)


def stats(xs: list[float]) -> dict:
    return {"mean": round(statistics.mean(xs), 3), "min": round(min(xs), 3), "max": round(max(xs), 3), "runs": len(xs)}


# ---------------------------------------------------------------- system info

def cpu_name() -> str:
    s = platform.system()
    if s == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.split(":")[0].strip() in ("model name", "Model", "Hardware"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
        m = re.search(r"Model name:\s*(.+)", out_of(["lscpu"]))
        if m:
            return m.group(1).strip()
    if s == "Darwin":
        return out_of(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()
    if s == "Windows":
        name = out_of(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"])
        if name:
            return name.splitlines()[0].strip()
    return platform.processor() or platform.machine()


def ram_gib() -> float | None:
    s = platform.system()
    try:
        if s == "Linux":
            m = re.search(r"MemTotal:\s+(\d+) kB", Path("/proc/meminfo").read_text())
            return round(int(m.group(1)) / 2**20, 1)
        if s == "Darwin":
            return round(int(out_of(["sysctl", "-n", "hw.memsize"])) / 2**30, 1)
        if s == "Windows":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("x", ctypes.c_ulonglong * 5)]
            st = MS()
            st.len = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return round(st.total / 2**30, 1)
    except Exception:
        pass
    return None


def gpu_info() -> dict | None:
    q = out_of(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,power.limit,compute_cap",
                "--format=csv,noheader,nounits"])
    if not q:
        return None
    f = [x.strip() for x in q.splitlines()[0].split(",")]
    head = out_of(["nvidia-smi"])
    m = re.search(r"CUDA (?:UMD |Driver )?Version:\s*([\d.]+)", head)
    nv = re.search(r"release ([\d.]+)", out_of(["nvcc", "--version"], env=cuda_env()))
    return {
        "name": f[0],
        "vram_mib": int(f[1]) if f[1].isdigit() else f[1],
        "driver": f[2],
        "power_limit_w": f[3] if len(f) > 3 and f[3] not in ("[N/A]", "N/A") else None,
        "compute_cap": f[4] if len(f) > 4 else None,
        "driver_cuda": m.group(1) if m else None,
        "toolkit_cuda": nv.group(1) if nv else None,
        "count": len(q.splitlines()),
    }


def needs_pascal_build(gpu: dict | None) -> bool:
    """GTX 10xx / P100: the default CUDA build does not run there (docs/older-gpus.md)."""
    try:
        return bool(gpu) and float(gpu["compute_cap"]) < 7 and "AMAF_PTX_ARCH" not in os.environ
    except (TypeError, ValueError):
        return False


def other_gpus() -> list[str]:
    """Display adapters from lspci (Linux) when nvidia-smi sees none."""
    if shutil.which("nvidia-smi") and out_of(["nvidia-smi", "-L"]):
        return []
    lines = out_of(["lspci"]).splitlines()
    return [l.split(": ", 1)[1] for l in lines if re.search(r"VGA|3D controller|Display", l) and ": " in l]


def vulkan_driver() -> bool:
    """A Vulkan loader with at least one driver (ICD) seems to be installed."""
    if out_of(["vulkaninfo", "--summary"]):
        return True
    if os.name == "nt":
        return (Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "vulkan-1.dll").exists()
    dirs = ["/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d", "/usr/local/share/vulkan/icd.d", "/usr/local/etc/vulkan/icd.d"]
    return any(Path(d).is_dir() and any(Path(d).glob("*.json")) for d in dirs)


def parse_vulkaninfo(text: str) -> list[dict]:
    """Parse `vulkaninfo` device blocks into [{index, name, type, vram_mib, budget_mib}]."""
    if not text:
        return []
    gpus: list[dict] = []
    cur: dict | None = None
    in_heaps = False
    heap_size: int | None = None
    heap_budget: int | None = None
    heap_dl = False

    def flush_heap() -> None:
        nonlocal heap_size, heap_budget, heap_dl
        if cur is not None and heap_dl and heap_size:
            mib = heap_size // (1 << 20)
            if mib > (cur["vram_mib"] or 0):
                cur["vram_mib"] = mib
                cur["budget_mib"] = (heap_budget // (1 << 20)) if heap_budget else None
        heap_size = None
        heap_budget = None
        heap_dl = False

    for raw in text.splitlines():
        line = raw.strip()
        if m := re.match(r"^GPU(\d+):$", line):
            flush_heap()
            in_heaps = False
            cur = {"index": int(m.group(1)), "name": None, "type": "other", "vram_mib": None, "budget_mib": None}
            gpus.append(cur)
            continue
        if cur is None:
            continue
        if m := re.match(r"^deviceName\s*=\s*(.+)$", line):
            cur["name"] = m.group(1).strip()
        elif m := re.match(r"^deviceType\s*=\s*(.+)$", line):
            dt_raw = m.group(1).strip()
            if "DISCRETE_GPU" in dt_raw:
                cur["type"] = "discrete"
            elif "INTEGRATED_GPU" in dt_raw:
                cur["type"] = "integrated"
            elif "CPU" in dt_raw:
                cur["type"] = "cpu"
        elif line.startswith("memoryHeaps:"):
            flush_heap()
            in_heaps = True
        elif in_heaps:
            if line.startswith("memoryTypes:") or line.startswith("VkPhysicalDevice"):
                flush_heap()
                in_heaps = False
            elif re.match(r"^memoryHeaps\[\d+\]:$", line):
                flush_heap()
            elif m := re.match(r"^size\s*=\s*(\d+)", line):
                heap_size = int(m.group(1))
            elif m := re.match(r"^budget\s*=\s*(\d+)", line):
                heap_budget = int(m.group(1))
            elif "MEMORY_HEAP_DEVICE_LOCAL_BIT" in line:
                heap_dl = True
    flush_heap()
    return [g for g in gpus if g["name"]]


def vulkan_gpus() -> list[dict]:
    return parse_vulkaninfo(out_of(["vulkaninfo"]))


def pick_vulkan_gpu(gpus: list[dict], index: int | None) -> dict | None:
    """Match Vulkan::new() device selection: explicit index, else first discrete, else non-CPU, else 0."""
    if not gpus:
        return None
    if index is not None:
        return next((g for g in gpus if g["index"] == index), None)
    return (
        next((g for g in gpus if g["type"] == "discrete"), None)
        or next((g for g in gpus if g["type"] != "cpu"), None)
        or gpus[0]
    )


def gpu_temp() -> float | None:
    t = out_of(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"])
    try:
        return float(t.splitlines()[0])
    except (ValueError, IndexError):
        return None


def system_info() -> dict:
    commit = out_of(["git", "-C", str(ROOT), "rev-parse", "--short=12", "HEAD"])
    dirty = bool(out_of(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"]))
    vkgpus = vulkan_gpus()
    return {
        "os": platform.platform(terse=True),
        "arch": platform.machine(),
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "ram_gib": ram_gib(),
        "gpu": gpu_info(),
        "other_gpus": other_gpus(),
        "vulkan_driver": vulkan_driver() or bool(vkgpus),
        "vulkan_gpus": vkgpus,
        "rustc": out_of(["rustc", "--version"]),
        "python": platform.python_version(),
        "amafloat_commit": (commit + ("-dirty" if dirty else "")) or None,
    }


def effective_gpu(sysi: dict, suites: set[str], vk_device: int | None) -> dict | None:
    """Active GPU descriptor for auto-tuning & group selection."""
    if "gpu" in suites and sysi.get("gpu"):
        g = sysi["gpu"]
        vram = g["vram_mib"] if isinstance(g.get("vram_mib"), int) else None
        try:
            plim = float(g["power_limit_w"]) if g.get("power_limit_w") else None
        except (ValueError, TypeError):
            plim = None
        laptop = "laptop" in g["name"].lower() or (plim is not None and plim <= 65.0)
        return {"backend": "cuda", "name": g["name"], "vram_mib": vram, "integrated": False, "laptop": laptop}
    if "vulkan" in suites:
        vg = pick_vulkan_gpu(sysi.get("vulkan_gpus") or [], vk_device)
        if vg:
            vram = vg["vram_mib"]
            integrated = vg["type"] == "integrated"
            ram = sysi.get("ram_gib")
            if integrated and vram and ram:
                vram = min(vram, int(ram * 1024 * 0.70))
            return {
                "backend": "vulkan",
                "name": vg["name"],
                "vram_mib": vram,
                "integrated": integrated,
                "laptop": integrated or "laptop" in vg["name"].lower(),
            }
    return None


def select_auto_group(vram_mib: int | None, ram_gib_val: float | None) -> tuple[str, list[str]]:
    """Select an appropriate model tier based on GPU VRAM and host RAM."""
    if vram_mib is None or vram_mib < 3500:
        tier, keys = "quick", list(GROUPS["quick"])
    elif vram_mib < 7500:
        tier, keys = "4gb", list(GROUPS["4gb"])
    elif vram_mib < 11500:
        tier, keys = "8gb", list(GROUPS["8gb"])
    elif vram_mib < 15000:
        tier, keys = "12gb", list(GROUPS["12gb"])
    else:
        tier, keys = "16gb", list(GROUPS["16gb"])

    if ram_gib_val is not None:
        keys = [k for k in keys if CATALOG[k]["host_ram_gib"] <= ram_gib_val]
    if not keys:
        keys = ["qwen3.5-0.8b"]
    return tier, keys


def select_all_fit(vram_mib: int | None, ram_gib_val: float | None) -> list[str]:
    """Select every catalog model whose `--hz` footprint fits in VRAM and host RAM."""
    keys = [
        k for k, m in CATALOG.items()
        if (vram_mib is None or m["hz_vram_mib"] <= int(vram_mib * 0.92))
        and (ram_gib_val is None or m["host_ram_gib"] <= ram_gib_val)
    ]
    return keys or ["qwen3.5-0.8b"]


def auto_params(egpu: dict | None, ram_gib_val: float | None, spec: dict | None, a) -> dict:
    """Compute per-model tokens, rounds, and ctx while respecting explicit CLI flags."""
    slow_igpu = bool(egpu and egpu.get("integrated") and (ram_gib_val is None or ram_gib_val <= 16.0))
    tokens = a.tokens if a.tokens is not None else (128 if slow_igpu else 400)
    rounds = a.rounds if a.rounds is not None else (2 if slow_igpu else 3)
    ctx = a.ctx
    if ctx is None and egpu and egpu.get("vram_mib") and spec and spec.get("hz_vram_mib"):
        if egpu["vram_mib"] - spec["hz_vram_mib"] < 600:
            ctx = 2048
    return {"tokens": tokens, "rounds": rounds, "ctx": ctx}


# ---------------------------------------------------------------- model

def hf_get(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "amafloat-benchmark"})
    tok = os.environ.get("HF_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    return urllib.request.urlopen(req, timeout=60)


def download(repo: str, dest: Path, revision: str = "main") -> None:
    ep = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    with hf_get(f"{ep}/api/models/{repo}/revision/{revision}?blobs=true") as r:
        info = json.load(r)
    files = [(s["rfilename"], s.get("size")) for s in info.get("siblings", []) if MODEL_FILES.match(s["rfilename"])]
    if not any(f.endswith(".safetensors") for f, _ in files):
        sys.exit(f"{repo}: no .safetensors files")
    dest.mkdir(parents=True, exist_ok=True)
    for name, size in files:
        p = dest / name
        if p.exists() and (size is None or p.stat().st_size == size):
            continue
        log(f"downloading {repo}/{name}" + (f" ({size / 1e9:.2f} GB)" if size else ""))
        tmp = p.with_suffix(p.suffix + ".part")
        with hf_get(f"{ep}/{repo}/resolve/{revision}/{urllib.parse.quote(name)}") as r, open(tmp, "wb") as f:
            done, last = 0, time.time()
            while chunk := r.read(1 << 22):
                f.write(chunk)
                done += len(chunk)
                if size and time.time() - last > 5:
                    log(f"  {done / size * 100:5.1f} %")
                    last = time.time()
        tmp.replace(p)


# WikiText-2 test as released (wikitext-2-raw-v1, 2016), the file llama.cpp scores too.
WIKITEXT2_URL = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
WIKITEXT2_SHA256 = "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"


def wikitext2() -> Path:
    """models/wikitext-2-raw/wiki.test.raw, downloaded once and checked by SHA-256."""
    import hashlib
    import io
    import zipfile

    p = ROOT / "models" / "wikitext-2-raw" / "wiki.test.raw"
    if not (p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == WIKITEXT2_SHA256):
        log(f"downloading WikiText-2 ({WIKITEXT2_URL})")
        with hf_get(WIKITEXT2_URL) as r:
            data = zipfile.ZipFile(io.BytesIO(r.read())).read("wikitext-2-raw/wiki.test.raw")
        if (h := hashlib.sha256(data).hexdigest()) != WIKITEXT2_SHA256:
            sys.exit(f"wiki.test.raw: SHA-256 {h}, expected {WIKITEXT2_SHA256}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return p


def find_existing_model_dir(hf_repo: str) -> Path | None:
    """Reuse an existing case-insensitive directory match under `models/` if present."""
    models_root = ROOT / "models"
    if not models_root.is_dir():
        return None
    target = hf_repo.split("/")[-1].lower()
    for d in models_root.iterdir():
        if d.is_dir() and d.name.lower() == target and any(d.glob("*.safetensors")):
            return d
    return None


def resolve_hf_model(repo: str, revision: str = "main") -> tuple[Path, str]:
    if existing := find_existing_model_dir(repo):
        return existing, repo
    dest = ROOT / "models" / repo.split("/")[-1].lower()
    download(repo, dest, revision)
    return dest, repo


def resolve_targets(a, egpu: dict | None, ram_gib_val: float | None) -> tuple[str | None, list[dict]]:
    """Return `(group_name, [{"kind": "local"|"hf", "path"|"repo": ..., "spec": ...}])`."""
    if a.model:
        targets = []
        for raw in a.model.split(","):
            p = Path(raw.strip()).expanduser().resolve()
            if not p.is_dir():
                sys.exit(f"--model {p}: not a directory")
            spec = CATALOG.get(p.name.lower())
            targets.append({"kind": "local", "path": p, "name": a.hf or p.name, "spec": spec})
        return (None if len(targets) == 1 else "custom"), targets

    if a.group:
        g = a.group.strip()
        vram = egpu["vram_mib"] if egpu else None
        if g == "auto":
            tier, keys = select_auto_group(vram, ram_gib_val)
            gname = f"auto:{tier}"
        elif g == "all-fit":
            keys = select_all_fit(vram, ram_gib_val)
            gname = "all-fit"
        elif g in GROUPS:
            keys = list(GROUPS[g])
            gname = g
        else:
            keys = [x.strip() for x in g.split(",") if x.strip()]
            gname = g if len(keys) > 1 else None
        targets = []
        for k in keys:
            kl = k.lower()
            if kl in CATALOG:
                spec = CATALOG[kl]
                targets.append({"kind": "hf", "repo": spec["hf"], "name": spec["hf"], "spec": spec})
            elif "/" in k:
                spec = next((m for m in CATALOG.values() if m["hf"].lower() == kl), None)
                targets.append({"kind": "hf", "repo": k, "name": k, "spec": spec})
            else:
                sys.exit(f"unknown model or group '{k}'. Run --list-groups to see valid names.")
        return gname, targets

    repos = [x.strip() for x in (a.hf or DEFAULT_HF).split(",") if x.strip()]
    targets = []
    for repo in repos:
        spec = next((m for m in CATALOG.values() if m["hf"].lower() == repo.lower()), None)
        targets.append({"kind": "hf", "repo": repo, "name": repo, "spec": spec})
    return (None if len(targets) == 1 else "custom"), targets


# ---------------------------------------------------------------- build

# The Vulkan-only build (no CUDA) goes to its own target dir: it does not replace the CUDA amafloat-run.
VK_TARGET = ROOT / "target" / "vulkan"


def cargo_build(args: list[str], what: str, target_dir: Path | None = None, env: dict | None = None) -> str | None:
    """Build; return None on success, else the error tail."""
    td = ["--target-dir", str(target_dir)] if target_dir else []
    log(f"building {what} (cargo build --release {' '.join(args + td)}) ...")
    code, out = sh(["cargo", "build", "--release", *args, *td], env=env)
    return None if code == 0 else (tail(out, 25) or f"{format_exit_code(code)} (no output)")


def binary(name: str, target_dir: Path | None = None) -> Path:
    return (target_dir or ROOT / "target") / "release" / (name + EXE)


def vulkan_devices() -> list[str]:
    """Vulkan devices in the engine's enumeration order (`gpu-bench list`: "index: name")."""
    out = out_of([str(binary("gpu-bench", VK_TARGET)), "list"])
    return [m.group(1) for l in out.splitlines() if (m := re.match(r"^\d+: (.+)$", l.strip()))]


# ---------------------------------------------------------------- suites

def suite_codec(model: Path, amaf_dir: Path) -> dict:
    st = sorted(model.glob("*.safetensors"))
    shutil.rmtree(amaf_dir, ignore_errors=True)
    log(f"codec: compressing {len(st)} file(s), {dir_bytes(st) / 1e9:.2f} GB ...")
    t = time.perf_counter()
    code, out = sh([str(binary("amafloat")), "compress", str(model), str(amaf_dir)])
    comp_s = time.perf_counter() - t
    if code:
        raise RuntimeError(f"amafloat compress failed ({format_exit_code(code)}):\n" + (tail(out) or "(no output)"))
    amaf = sorted(amaf_dir.glob("*.amaf"))
    verify_s, decoded = 0.0, 0
    for src in st:
        dst = amaf_dir / (src.stem + ".amaf")
        t = time.perf_counter()
        code, out = sh([str(binary("amafloat")), "verify", str(src), str(dst)])
        verify_s += time.perf_counter() - t
        if code or "OK:" not in out:
            raise RuntimeError(f"verify {src.name} failed ({format_exit_code(code)}):\n" + (tail(out) or "(no output)"))
        decoded += src.stat().st_size
    src_b, out_b = dir_bytes(st), dir_bytes(amaf)
    r = {
        "safetensors_bytes": src_b,
        "amaf_bytes": out_b,
        "ratio_pct": round(out_b / src_b * 100, 2),
        "compress_s": round(comp_s, 2),
        "compress_gbps": round(src_b / comp_s / 1e9, 3),
        "verify_s": round(verify_s, 2),
        "verify_gbps": round(decoded / verify_s / 1e9, 3),
        "bit_identical": True,
    }
    log(f"codec: {src_b / 1e6:.1f} MB -> {out_b / 1e6:.1f} MB ({r['ratio_pct']} %), verify OK")
    return r


def suite_cpu(model: Path, iters: int, threads: int | None) -> dict:
    log("cpu: GEMV pass BF16 vs AmaFloat (amafloat bench) ...")
    cmd = [str(binary("amafloat")), "bench", str(model), "--iters", str(iters)]
    if threads:
        cmd += ["--threads", str(threads)]
    code, out = sh(cmd)
    m = re.search(r"^BENCH_JSON (.+)$", out, re.M)
    if code or not m:
        raise RuntimeError(f"amafloat bench failed ({format_exit_code(code)}):\n" + (tail(out) or "(no output)"))
    j = json.loads(m.group(1))
    r = {
        "threads": j["threads"],
        "matrices": j["matrices"],
        "params_m": round(j["params"] / 1e6, 1),
        "skipped_params_m": round(j["skipped_params"] / 1e6, 1),
        "bf16_weights_mib": round(j["bf16_bytes"] / 2**20, 1),
        "amaf_weights_mib": round(j["amaf_bytes"] / 2**20, 1),
        "bf16_pass_ms": round(j["bf16_ms"], 3),
        "amaf_pass_ms": round(j["amaf_ms"], 3),
        "bf16_gbps": round(j["bf16_bytes"] / j["bf16_ms"] / 1e6, 2),
        "amaf_gbps": round(j["amaf_bytes"] / j["amaf_ms"] / 1e6, 2),
        "speedup_pct": round((j["bf16_ms"] / j["amaf_ms"] - 1) * 100, 1),
        "lossless": j["lossless"],
        "max_rel_diff": j["max_rel_diff"],
        "iters": j["iters"],
    }
    log(f"cpu: BF16 {r['bf16_pass_ms']} ms vs AmaFloat {r['amaf_pass_ms']} ms per pass ({r['speedup_pct']:+} %)")
    return r


def cool_down(target: float | None, limit: float = 180) -> None:
    if not target:
        return
    t0 = time.time()
    while (t := gpu_temp()) is not None and t > target and time.time() - t0 < limit:
        time.sleep(2)


def run_engine(model: Path, variant: dict, tokens: int, extra: list[str], exe: Path | None = None, env: dict | None = None) -> dict:
    cmd = [str(exe or binary("amafloat-run")), "--model", str(model), *variant["args"], *extra]
    code, out = sh(cmd + ["--max-tokens", str(tokens), "--ignore-eos"], timeout=1800, env=env)
    if code:
        if OOM_RE.search(out):
            return {"error": "out of memory (does not fit)", "exit_code": code, "oom": True}
        msg = tail(out, 8)
        ec = format_exit_code(code)
        err = f"{ec}: {msg}" if msg else f"{ec} (no output)"
        return {"error": err, "exit_code": code, "oom": False}
    r = {}
    if m := re.search(r"^vulkan: (.+?), GEMV weights", out, re.M):
        r["device"] = m.group(1)
    # On Windows (WDDM) nvidia-smi reports per-process memory as "[N/A]": parse load and VRAM separately,
    # and fall back to the whole GPU's used memory (total - free) so the BF16 vs --hz delta still works.
    if m := re.search(r"^load: ([\d.]+)s", out, re.M):
        r["load_s"] = float(m.group(1))
    if m := re.search(r"^load: .*VRAM: (\d+) MiB", out, re.M):
        r["vram_load_mib"] = int(m.group(1))
    if m := re.search(r"GEMV weights(?: in VRAM:)? ([\d.]+) MiB", out):
        r["gemv_weights_mib"] = float(m.group(1))
    if m := re.search(r"^decode : (\d+) tokens in [\d.]+s \(([\d.]+) tok/s", out, re.M):
        r["tokens"], r["tok_s"] = int(m.group(1)), float(m.group(2))
    if m := re.search(r"^prefill: (\d+) tokens in [\d.]+s \(([\d.]+) tok/s", out, re.M):
        r["prefill_tok_s"] = float(m.group(2))
    if m := re.search(r"^VRAM   : (\d+) MiB", out, re.M):
        r["vram_mib"] = int(m.group(1))
    elif m := re.search(r"^Vulkan : (\d+) MiB device-local memory in use", out, re.M):  # VK_EXT_memory_budget
        r["vram_mib"] = int(m.group(1))
    elif m := re.search(r"^VRAM   : .*free (\d+) / (\d+) MiB", out, re.M):
        r["vram_mib"], r["vram_whole_gpu"] = int(m.group(2)) - int(m.group(1)), True
    if m := re.search(r"max \|diff\| ([\d.]+), mean \|diff\| ([\d.]+), argmax \d+ vs \d+ \((\w+)\)", out):
        r["logits_max_diff"], r["argmax"] = float(m.group(1)), m.group(3).lower()
    if "tok_s" not in r:
        r["error"] = "could not parse amafloat-run output:\n" + tail(out, 8)
    return r


def suite_gpu(model: Path, amaf_dir: Path | None, a, work: Path, vulkan: bool = False, params: dict | None = None) -> dict:
    """BF16 vs --hz decode: the CUDA megakernel, or (vulkan) the Vulkan backend."""
    name = "vulkan" if vulkan else "gpu"
    exe = binary("amafloat-run", VK_TARGET) if vulkan else None
    tokens = (params or {}).get("tokens") or a.tokens or 400
    rounds = (params or {}).get("rounds") or a.rounds or 3
    ctx_val = (params or {}).get("ctx") if params is not None else a.ctx
    base = (["--backend", "vulkan"] + (["--device", str(a.vk_device)] if a.vk_device is not None else [])) if vulkan else []
    if a.kvz:
        base.append("--kvz")
    hz_args = base + ["--hz"] + (["--weights", str(amaf_dir)] if amaf_dir else [])
    variants = [
        {"key": "bf16", "label": "safetensors -> BF16", "args": base},
        {"key": "hz", "label": ".amaf -> --hz" if amaf_dir else "safetensors -> --hz", "args": hz_args},
    ]
    ctx = ["--ctx", str(ctx_val)] if ctx_val else []
    ref = work / f"logits_bf16_{name}.bin"
    ref.unlink(missing_ok=True)
    runs: dict[str, list[dict]] = {v["key"]: [] for v in variants}
    oom_skip: set[str] = set()
    run_env = None if vulkan else cuda_env(for_build=False)
    for rnd in range(rounds):
        for v in variants:
            if v["key"] in oom_skip:
                continue
            cool_down(a.cool_to)
            if v["key"] == "bf16":
                extra = ctx + (["--dump-logits", str(ref)] if rnd == 0 else [])
            else:
                extra = ctx + (["--ref-logits", str(ref)] if rnd == 0 and ref.exists() else [])
            log(f"{name}: round {rnd + 1}/{rounds}, {v['label']} ...")
            r = run_engine(model, v, tokens, extra, exe, env=run_env)
            runs[v["key"]].append(r)
            if "error" in r:
                log(f"{name}: {v['label']}: {first_line(r['error'])}")
                if r.get("oom") and rnd == 0:
                    oom_skip.add(v["key"])
    res = {"tokens": tokens, "rounds": rounds, "cool_to_c": a.cool_to, "ctx": ctx_val, "variants": {}}
    if vulkan:
        devs = vulkan_devices()
        res["devices"] = devs
        if dev := next((r["device"] for rs in runs.values() for r in rs if "device" in r), None):
            res["device"] = dev
    for v in variants:
        ok = [r for r in runs[v["key"]] if "error" not in r]
        d = {"label": v["label"]}
        if not ok:
            first_err = runs[v["key"]][0]
            d["error"] = first_err["error"]
            if "exit_code" in first_err:
                d["exit_code"] = first_err["exit_code"]
            if "oom" in first_err:
                d["oom"] = first_err["oom"]
        else:
            d["tok_s"] = stats([r["tok_s"] for r in ok])
            for k in ("load_s", "vram_mib", "gemv_weights_mib", "prefill_tok_s"):
                vals = [r[k] for r in ok if k in r]
                if vals:
                    d[k] = round(statistics.mean(vals), 2) if k in ("load_s", "prefill_tok_s") else max(vals)
            if any(r.get("vram_whole_gpu") for r in ok):
                d["vram_whole_gpu"] = True
            first = runs[v["key"]][0]
            if "logits_max_diff" in first:
                d["logits_vs_bf16"] = "identical" if first["logits_max_diff"] == 0 else \
                    f"max |diff| {first['logits_max_diff']}, argmax {first['argmax']}"
        res["variants"][v["key"]] = d
    b, h = res["variants"]["bf16"], res["variants"]["hz"]
    if "tok_s" in b and "tok_s" in h:
        res["speedup_pct"] = round((h["tok_s"]["mean"] / b["tok_s"]["mean"] - 1) * 100, 1)
    if "vram_mib" in b and "vram_mib" in h:
        res["vram_saved_mib"] = b["vram_mib"] - h["vram_mib"]
    if a.ppl:
        for v in variants:
            if "error" in res["variants"][v["key"]]:
                continue
            log(f"{name}: perplexity, {v['label']} ...")
            cmd = [str(exe or binary("amafloat-run")), "--model", str(model), *v["args"], *ctx,
                   "--ppl", str(Path(a.ppl).resolve()), "--ppl-tokens", str(a.ppl_tokens)]
            code, out = sh(cmd, timeout=3600, env=run_env)
            if m := re.search(r"perplexity over (\d+) tokens: ([\d.]+)", out):
                res["variants"][v["key"]]["ppl"] = float(m.group(2))
                res["ppl_tokens"] = int(m.group(1))
    return res


# ---------------------------------------------------------------- report

def _cell(value) -> str:
    """A value safe inside a Markdown table cell: `|` would start a new column, a newline end the row."""
    return " ".join(str(value).split()).replace("|", "\\|")


def _first_line(text: str) -> str:
    return _cell(first_line(text))


def _vram(v: dict) -> str:
    """Per-process VRAM, or the whole GPU's used memory (marked) where the driver hides per-process usage (WDDM)."""
    return f"{v.get('vram_mib', '?')} MiB" + (" (whole GPU)" if v.get("vram_whole_gpu") else "")


def _vram_delta(g: dict) -> str | None:
    """`--hz` minus BF16 VRAM, signed (negative = AmaFloat uses less); None when it was not measured."""
    saved = g.get("vram_saved_mib")
    return None if saved is None else f"{-saved:+} MiB".replace("-", "\u2212")


def markdown(res: dict) -> str:
    sysi, s = res["system"], res["suites"]
    lines = [f"**Model:** `{res['model']}` · **AmaFloat:** `{sysi['amafloat_commit']}`",
             f"**CPU:** {sysi['cpu']} ({sysi['logical_cpus']} threads, {sysi['ram_gib']} GiB) · **OS:** {sysi['os']}"]
    if g := sysi.get("gpu"):
        lines.append(f"**GPU:** {g['name']}, {g['vram_mib']} MiB, driver {g['driver']}, CUDA {g.get('driver_cuda')}"
                     + (f", power limit {g['power_limit_w']} W" if g.get("power_limit_w") else ""))
    elif sysi.get("other_gpus"):
        lines.append(f"**GPU:** {'; '.join(sysi['other_gpus'])} (no CUDA sm_75+ GPU: gpu suite not run"
                     + ("; vulkan suite below)" if "vulkan" in s else ")"))
    lines.append("")
    if c := s.get("codec"):
        if "error" in c:
            lines.append(f"- codec: **failed** — {_first_line(c['error'])}")
        else:
            lines.append(f"- codec: {c['safetensors_bytes'] / 1e6:.1f} MB → {c['amaf_bytes'] / 1e6:.1f} MB "
                         f"(**{c['ratio_pct']} %**), compress {c['compress_gbps']} GB/s, verify {c['verify_gbps']} GB/s, bit-identical")
    if c := s.get("cpu"):
        if "error" in c:
            lines.append(f"- cpu: **failed** — {_first_line(c['error'])}")
        else:
            lines.append(f"- cpu GEMV pass ({c['threads']} threads): BF16 {c['bf16_pass_ms']} ms ({c['bf16_gbps']} GB/s), "
                         f"AmaFloat {c['amaf_pass_ms']} ms ({c['amaf_gbps']} GB/s), **{c['speedup_pct']:+} %**; "
                         f"weights {c['bf16_weights_mib']} → {c['amaf_weights_mib']} MiB"
                         + (f" ({c['skipped_params_m']} M params with K % 256 != 0 not covered)" if c.get("skipped_params_m") else ""))
    for key in ("gpu", "vulkan"):
        if not (g := s.get(key)):
            continue
        if "error" in g:
            lines.append(f"- {key}: **skipped** — {_first_line(g['error'])}")
        else:
            if key == "vulkan":
                lines += ["", f"Vulkan backend on **{_cell(g.get('device', '?'))}**:"]
            lines += ["", "| Variant | Decode, tok/s | VRAM | GEMV weights | Load | Logits vs BF16 |" + (" PPL |" if res["args"].get("ppl") else ""),
                      "| :--- | :--- | ---: | ---: | ---: | :--- |" + (" ---: |" if res["args"].get("ppl") else "")]
            for v in g["variants"].values():
                if "error" in v:
                    lines.append(f"| {_cell(v['label'])} | {_first_line(v['error'])} | | | | |" + (" |" if res["args"].get("ppl") else ""))
                    continue
                t = v["tok_s"]
                lines.append(f"| {_cell(v['label'])} | {t['mean']:.1f} ({t['min']:.1f}–{t['max']:.1f}) | {_vram(v)} | "
                             f"{v.get('gemv_weights_mib', '?')} MiB | {v.get('load_s', '?')} s | {_cell(v.get('logits_vs_bf16', '—'))} |"
                             + (f" {v.get('ppl', '—')} |" if res["args"].get("ppl") else ""))
            if "speedup_pct" in g:
                vram = _vram_delta(g)
                lines.append(f"\n`--hz` vs BF16: **{g['speedup_pct']:+} %** decode, "
                             + (f"**{vram}** VRAM" if vram else "VRAM not measured")
                             + f" ({g['tokens']} tokens × {g['rounds']} rounds)")
    return "\n".join(lines)


def markdown_group(group_res: dict) -> str:
    sysi = group_res["system"]
    lines = [
        f"**Group:** `{group_res['group']}` ({len(group_res['models'])} models) · **AmaFloat:** `{sysi['amafloat_commit']}`",
        f"**CPU:** {sysi['cpu']} ({sysi['logical_cpus']} threads, {sysi['ram_gib']} GiB) · **OS:** {sysi['os']}",
        "",
        "| Model | Backend | BF16, tok/s | `--hz`, tok/s | Decode Δ | VRAM BF16 → `--hz` | Codec |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in group_res["models"]:
        s = m["suites"]
        codec = f"{s['codec']['ratio_pct']} %" if "codec" in s and "ratio_pct" in s["codec"] else "—"
        ran_gpu = False
        for key in ("gpu", "vulkan"):
            g = s.get(key)
            if not g or "error" in g:
                continue
            ran_gpu = True
            b, h = g["variants"].get("bf16", {}), g["variants"].get("hz", {})
            bt = f"{b['tok_s']['mean']:.1f}" if "tok_s" in b else _first_line(b.get("error", "—"))
            ht = f"{h['tok_s']['mean']:.1f}" if "tok_s" in h else _first_line(h.get("error", "—"))
            delta = _pct(g["speedup_pct"]) if "speedup_pct" in g else "—"
            bv = f"{b['vram_mib']} MiB" if "vram_mib" in b else "OOM" if (b.get("oom") or "out of memory" in b.get("error", "").lower()) else "—" if "error" in b else "?"
            hv = f"{h['vram_mib']} MiB" if "vram_mib" in h else "OOM" if (h.get("oom") or "out of memory" in h.get("error", "").lower()) else "—" if "error" in h else "?"
            lines.append(f"| `{_cell(m['model'])}` | {key} | {bt} | {ht} | {delta} | {bv} → {hv} | {codec} |")
        if not ran_gpu:
            c = s.get("cpu", {})
            cpu_info = f"CPU {_pct(c['speedup_pct'])}" if "speedup_pct" in c else "—"
            lines.append(f"| `{_cell(m['model'])}` | {cpu_info} | — | — | — | — | {codec} |")
    for m in group_res["models"]:
        lines += ["", "---", "", markdown(m)]
    return "\n".join(lines)


# ---------------------------------------------------------------- docs/community-benchmarks.md

def _short_cpu(name: str) -> str:
    name = re.sub(r"\((?:R|TM|tm|r)\)|\s+CPU\b|\s*@.*$|\b\d+(?:st|nd|rd|th) Gen\b", "", name)
    return re.sub(r"\s+", " ", name).strip()


def _short_os(os_name: str) -> str:
    return " ".join(os_name.split("-")[:2])


def _short_gpu(name: str) -> str:
    """lspci's adapter text, e.g. "Advanced Micro Devices, Inc. [AMD/ATI] Navi 23 [Radeon RX 6600] (rev c7)",
    as vendor + marketing name: "AMD Radeon RX 6600"."""
    name = re.sub(r"\s*\((?:rev|prog-if) [^)]*\)", "", name).strip()
    vendor = next((v for k, v in (("Advanced Micro Devices", "AMD"), ("AMD", "AMD"), ("Intel", "Intel"),
                                  ("NVIDIA", "NVIDIA"), ("Apple", "Apple")) if k in name), "")
    if brackets := re.findall(r"\[([^\]]+)\]", name):
        model = brackets[-1]
        return model if not vendor or model.startswith(vendor) else f"{vendor} {model}"
    return name


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _pct(x: float) -> str:
    return f"{x:+} %".replace("-", "\u2212")


def _failed(suite: dict) -> str | None:
    return f"**failed**: {_first_line(suite['error'])}" if "error" in suite else None


def doc_section(res: dict, number: int, issue: int | None = None, by: str | None = None) -> tuple[str, str]:
    """The overview row and the submission section for docs/community-benchmarks.md."""
    sysi, s = res["system"], res["suites"]
    gpu = sysi.get("gpu")
    cpu = _short_cpu(sysi["cpu"])
    others = sysi.get("other_gpus") or []
    anchor = f"{number}-{_slug(gpu['name'] if gpu else cpu)}"
    model = res["model"].split("/")[-1]
    commit = sysi["amafloat_commit"]
    source = f"[#{issue}]({REPO_URL}/issues/{issue})" if issue else "*ref*"
    run_link = f"[#{number}](#{anchor}) · {source}"
    who = (f"{by} in {source}" if by else source) if issue else "maintainer (*ref*, not a development machine)"

    g, c, k = s.get("gpu") or s.get("vulkan", {}), s.get("cpu", {}), s.get("codec", {})
    v = {} if "error" in g else g.get("variants", {})
    both = "tok_s" in v.get("bf16", {}) and "tok_s" in v.get("hz", {})
    hz_only = bool(v.get("bf16", {}).get("oom")) and "tok_s" in v.get("hz", {})  # BF16 does not fit, --hz does
    if both or hz_only:
        bf, hz = v["bf16"], v["hz"]
        gpu_tag = gpu["name"].replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "M") if gpu else _short_gpu(g.get("device", "Vulkan"))
        if gpu and gpu.get("vram_mib"):
            gpu_tag = f"{gpu_tag} {round(gpu['vram_mib'] / 1024)}G"
        spd = _pct(g["speedup_pct"]).replace(" %", "%") if "speedup_pct" in g else "—"
        vram_d = _vram_delta(g) or "—"
        logits = _cell(hz.get("logits_vs_bf16", "—"))
        row = f"| {_cell(gpu_tag)} | {_cell(model)} | {f"{bf['tok_s']['mean']:.1f}" if both else 'OOM'} | **{hz['tok_s']['mean']:.1f}** | {spd} | {vram_d} | {logits} | {run_link} |"
    elif c and "error" not in c:
        codec = "failed" if "error" in k else (f"{k['compress_gbps']} / {k['verify_gbps']} GB/s" if k else "—")
        row = (f"| {_cell(cpu)} ({sysi['logical_cpus']}T) | {_cell(model)} | {c['bf16_pass_ms']:.1f} ms ({c['bf16_gbps']} GB/s) | "
               f"{c['amaf_pass_ms']:.1f} ms ({c['amaf_gbps']} GB/s) | {_pct(c['speedup_pct']).replace(' %', '%')} | {codec} | {run_link} |")
    else:
        row = f"| {_cell(gpu['name'] if gpu else cpu)} | {_cell(model)} | failed / partial | — | — | — | — | {run_link} |"

    summary_parts = [f"<b>#{number} · {_cell(model)}</b>"]
    if hz_only:
        summary_parts.append(f"— BF16 out of memory, <code>--hz</code> <b>{v['hz']['tok_s']['mean']:.1f} tok/s</b>")
    elif both:
        bf, hz = v["bf16"], v["hz"]
        spd = _pct(g["speedup_pct"]).replace(" %", "%") if "speedup_pct" in g else ""
        vram_d = _vram_delta(g)
        summary_parts.append(f"— {bf['tok_s']['mean']:.1f} → <b>{hz['tok_s']['mean']:.1f} tok/s</b>"
                             + (f" ({spd})" if spd else "")
                             + (f", {vram_d} VRAM" if vram_d else ""))
    elif c and "error" not in c:
        summary_parts.append(f"— CPU GEMV {_pct(c['speedup_pct']).replace(' %', '%')}")
    summary_parts.append(f"· <code>{commit}</code> · {f'#{issue}' if issue else '<em>ref</em>'}")

    out = [f'<a id="{anchor}"></a>', "<details>", f"<summary>{' '.join(summary_parts)}</summary>", "",
           f"**Submitted by:** {who} · **Date:** {res['date'][:10]} · **AmaFloat:** `{commit}` · **Model:** {_cell(model)}"]

    for key, title in (("gpu", "#### 💻 GPU: decode, BF16 vs `--hz`"), ("vulkan", "#### 🌋 Vulkan: decode, BF16 vs `--hz`")):
        if not (g := s.get(key)):
            continue
        out += ["", title, ""]
        if key == "vulkan" and g.get("device"):
            out += [f"Device: {_cell(g['device'])} (`--backend vulkan`).", ""]
        if f := _failed(g):
            out.append(f)
        else:
            ppl = any("ppl" in v for v in g["variants"].values())
            prefill = any("prefill_tok_s" in v for v in g["variants"].values())
            out += [f"{g['tokens']} tokens × {g['rounds']} interleaved rounds"
                    + (f", cooled to {g['cool_to_c']:g} °C before each run" if g.get("cool_to_c") else "") + ".", "",
                    "| Variant | Decode, tok/s | VRAM | GEMV weights | Load |" + (" Prefill |" if prefill else "") + " Logits vs BF16 |" + (" PPL |" if ppl else ""),
                    "| :--- | :--- | ---: | ---: | ---: |" + (" ---: |" if prefill else "") + " :--- |" + (" ---: |" if ppl else "")]
            for v in g["variants"].values():
                label = _cell(v["label"]).replace(".amaf -> --hz", "`.amaf` → `--hz`").replace(" -> ", " → ")
                if "error" in v:
                    out.append(f"| {label} | **failed**: {_first_line(v['error'])} | | | |" + (" |" if prefill else "") + " |" + (" |" if ppl else ""))
                    continue
                t = v["tok_s"]
                pf_str = f" {v['prefill_tok_s']:.1f} tok/s |" if prefill and v.get("prefill_tok_s") is not None else (" — |" if prefill else "")
                out.append(f"| {label} | {t['mean']:.1f} ({t['min']:.1f}–{t['max']:.1f}) | {_vram(v)} | "
                           f"{v.get('gemv_weights_mib', '?')} MiB | {v.get('load_s', '?')} s |{pf_str} {_cell(v.get('logits_vs_bf16', '—'))} |"
                           + (f" {v.get('ppl', '—')} |" if ppl else ""))
            if "speedup_pct" in g:
                vram = _vram_delta(g)
                out.append(f"| **Δ** | **{_pct(g['speedup_pct']).replace(' %', '%')}** | {f'**{vram}**' if vram else '—'} | | |"
                           + (" |" if prefill else "") + " |" + (" |" if ppl else ""))
    if c:
        out += ["", "#### 🧮 CPU: GEMV pass", ""]
        if f := _failed(c):
            out.append(f)
        else:
            out += [f"{model}, {c['params_m']:g} M params, weights {c['bf16_weights_mib']:.0f} → {c['amaf_weights_mib']:.0f} MiB, "
                    f"{c['threads']} threads, median of {c['iters']} passes"
                    + (f"; {c['skipped_params_m']:g} M params with `K % 256 != 0` not covered" if c.get("skipped_params_m") else "") + ".", "",
                    "| Variant | Pass, ms | GB/s |", "| :--- | ---: | ---: |",
                    f"| BF16 | {c['bf16_pass_ms']} | {c['bf16_gbps']} |",
                    f"| AmaFloat | {c['amaf_pass_ms']} | {c['amaf_gbps']} |",
                    f"| **Δ** | **{_pct(c['speedup_pct']).replace(' %', '%')}** | |"]
    if k:
        out += ["", "#### 🗜️ Codec", ""]
        if f := _failed(k):
            out.append(f)
        else:
            out += ["| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |",
                    "| :--- | ---: | ---: | ---: | :--- |",
                    f"| {k['safetensors_bytes'] / 1e6:.1f} → {k['amaf_bytes'] / 1e6:.1f} MB | {k['ratio_pct']} % | "
                    f"{k['compress_gbps']} GB/s | {k['verify_gbps']} GB/s | {'yes' if k.get('bit_identical') else '**no**'} |"]
    out += ["", "</details>"]
    return row, "\n".join(out)


def print_doc_section(path: str, number: int, issue: int | None, by: str | None) -> None:
    text = sys.stdin.read() if path == "-" else Path(path).read_text()
    data = json.loads(text)
    items = data["models"] if data.get("schema") == SCHEMA_GROUP and "models" in data else [data]
    rows, sections = [], []
    for i, item in enumerate(items):
        row, section = doc_section(item, number + i, issue, by)
        rows.append(row)
        sections.append(section)
    print("<!-- overview row (Part 2 · Results) -->\n" + "\n".join(rows) + "\n\n<!-- section (append under Submissions) -->\n" + "\n\n".join(sections))


def issue_url(res: dict, md: str) -> str:
    sysi = res["system"]
    if res.get("schema") == SCHEMA_GROUP:
        vk = next((m["suites"].get("vulkan", {}).get("device") for m in res["models"] if m["suites"].get("vulkan", {}).get("device")), None)
        model_label = f"group:{res['group']} ({len(res['models'])} models)"
    else:
        vk = res["suites"].get("vulkan", {}).get("device")
        model_label = res["model"]
    gpu = sysi["gpu"]["name"] if sysi.get("gpu") else f"{vk} (Vulkan)" if vk else "CPU only"
    q = {
        "template": "benchmark.yml",
        "title": f"[bench] {model_label} on {gpu}",
        "model": model_label,
        "hardware": f"CPU: {sysi['cpu']}\nGPU: {gpu}\nOS: {sysi['os']}",
        "summary": md,
        "results": json.dumps(res, separators=(",", ":")),
    }
    url = f"{REPO_URL}/issues/new?" + urllib.parse.urlencode(q)
    if len(url) > 7500:  # GitHub refuses very long URLs: leave the JSON for the user to paste
        q["results"] = "(paste the contents of the JSON file here)"
        url = f"{REPO_URL}/issues/new?" + urllib.parse.urlencode(q)
    return url


# ---------------------------------------------------------------- main

def public_args(a) -> dict:
    """Options as run, without local paths (only file names)."""
    d = {k: v for k, v in vars(a).items() if v not in (None, False)}
    for k in ("model", "ppl", "out"):
        if k in d:
            d[k] = ",".join(Path(x.strip()).name for x in str(d[k]).split(",")) if k == "model" else Path(d[k]).name
    return d


def print_groups_info(sysi: dict, egpu: dict | None, suites: set[str], a) -> None:
    vram = egpu["vram_mib"] if egpu else None
    tier, auto_keys = select_auto_group(vram, sysi.get("ram_gib"))
    fit_keys = select_all_fit(vram, sysi.get("ram_gib"))
    print(f"CPU:     {sysi['cpu']} ({sysi['logical_cpus']} threads, {sysi['ram_gib']} GiB RAM)")
    if egpu:
        kind = "integrated" if egpu.get("integrated") else "discrete"
        print(f"GPU:     {egpu['name']} [{egpu['backend']}, {kind}, ~{vram or '?'} MiB usable VRAM]")
    else:
        print("GPU:     none (CPU/codec only)")
    print(f"Suites:  {', '.join(sorted(suites))}")
    print(f"Auto:    --group auto -> {tier}: {', '.join(auto_keys)}")
    print(f"All-fit: --group all-fit -> {', '.join(fit_keys)}")
    print("\nNamed groups:")
    for gname, keys in GROUPS.items():
        disk = sum(CATALOG[k]["disk_gb"] for k in keys)
        print(f"  {gname:<7s} ({disk:4.1f} GB disk): {', '.join(keys)}")
    print("\nCatalog models:")
    for k, m in CATALOG.items():
        p = auto_params(egpu, sysi.get("ram_gib"), m, a)
        ctx_str = f"ctx={p['ctx']}" if p["ctx"] else "ctx=4096"
        print(f"  {k:<15s} {m['hf']:<28s} BF16 ~{m['bf16_vram_mib']:5d} MiB | --hz ~{m['hz_vram_mib']:5d} MiB | "
              f"auto({p['tokens']} tok x {p['rounds']}, {ctx_str}) | {m['note']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="local model directory (or comma-separated directories)")
    ap.add_argument("--hf", default=None, help=f"Hugging Face repo to download (default {DEFAULT_HF}, or comma-separated)")
    ap.add_argument("--group", help="model group: auto, quick, 4gb, 8gb, 12gb, 16gb, all-fit, or comma-separated catalog keys/repos")
    ap.add_argument("--list-groups", action="store_true", help="show detected hardware, auto-picked group, and catalog models, then exit")
    ap.add_argument("--dry-run", action="store_true", help="print the planned models and auto-tuned parameters without downloading/running")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--suite", default="auto", help="comma list of codec,cpu,gpu,vulkan or 'auto' (default)")
    ap.add_argument("--vk-device", type=int, help="vulkan: device index (as `gpu-bench list`; default: the first discrete GPU)")
    ap.add_argument("--kvz", action="store_true", help="gpu/vulkan: also pass --kvz (lossless compressed KV cache)")
    ap.add_argument("--tokens", type=int, default=None, help="gpu: decoded tokens per run (default 400, or 128 on slow iGPUs)")
    ap.add_argument("--rounds", type=int, default=None, help="gpu: interleaved rounds per variant (default 3, or 2 on slow iGPUs)")
    ap.add_argument("--ctx", type=int, help="gpu: KV cache length (default 4096, auto-reduced to 2048 when VRAM is tight)")
    ap.add_argument("--cool-to", type=float, help="gpu: wait until the GPU is at most this hot (°C) before each run")
    ap.add_argument("--ppl", help="gpu: also measure perplexity: 'wikitext2' (WikiText-2 test, downloaded and checked) or a text file")
    ap.add_argument("--ppl-tokens", type=int, default=1024)
    ap.add_argument("--cpu-iters", type=int, default=10, help="cpu: timed passes per variant (default 10)")
    ap.add_argument("--threads", type=int, help="cpu: worker threads (default all)")
    ap.add_argument("--no-build", action="store_true", help="use the binaries already in target/release")
    ap.add_argument("--out", help="output JSON path (default bench-results/<model>-<device>-<time>.json)")
    doc = ap.add_argument_group("maintainers: turn a submitted JSON into a docs/community-benchmarks.md section (runs nothing)")
    doc.add_argument("--section", metavar="JSON", help="results JSON file, or - to read it from stdin")
    doc.add_argument("--number", type=int, default=1, help="submission number (default 1)")
    doc.add_argument("--issue", type=int, help="GitHub issue number with the submission")
    doc.add_argument("--by", help="who submitted it, e.g. @user")
    a = ap.parse_args()
    if a.ppl == "wikitext2":
        a.ppl = str(wikitext2())
    if a.section:
        print_doc_section(a.section, a.number, a.issue, a.by)
        return

    sysi = system_info()
    if a.suite == "auto":
        suites = {"codec", "cpu"} | ({"gpu"} if sysi["gpu"] and not needs_pascal_build(sysi["gpu"]) else {"vulkan"} if sysi["vulkan_driver"] else set())
    else:
        suites = set(a.suite.split(","))
    if bad := suites - {"codec", "cpu", "gpu", "vulkan"}:
        sys.exit(f"unknown suite(s): {', '.join(bad)}")

    egpu = effective_gpu(sysi, suites, a.vk_device)
    if a.list_groups:
        print_groups_info(sysi, egpu, suites, a)
        return

    group_name, targets = resolve_targets(a, egpu, sysi.get("ram_gib"))
    gname = sysi["gpu"]["name"] if sysi["gpu"] else "no CUDA GPU" + (f" ({'; '.join(sysi['other_gpus'])})" if sysi["other_gpus"] else "")
    log(f"CPU {sysi['cpu']} · GPU {gname} · suites {', '.join(sorted(suites))}")
    if not sysi["gpu"] and a.suite == "auto":
        log("gpu suite skipped: needs an NVIDIA GPU sm_75+ (Turing or newer) with the NVIDIA driver"
            + ("; running the vulkan suite instead" if "vulkan" in suites else ""))
    if a.suite == "auto" and needs_pascal_build(sysi["gpu"]):
        log("gpu suite skipped: this GPU needs a Pascal build (AMAF_PTX_ARCH=60 and CUDA 12, docs/older-gpus.md)"
            + ("; running the vulkan suite instead" if "vulkan" in suites else ""))
    if egpu and egpu.get("backend") == "cuda" and egpu.get("laptop") and a.cool_to is None and (suites & {"gpu"}):
        log("tip: laptop NVIDIA GPU detected; consider `--cool-to 55` to avoid thermal throttling across rounds")

    if a.dry_run:
        print(f"Group:   {group_name or 'single'}")
        print(f"Suites:  {', '.join(sorted(suites))}")
        for t in targets:
            p = auto_params(egpu, sysi.get("ram_gib"), t["spec"], a)
            src = str(t["path"]) if t["kind"] == "local" else t["repo"]
            disk = f" (~{t['spec']['disk_gb']} GB)" if t["spec"] and t["kind"] == "hf" else ""
            ctx_str = str(p["ctx"] or 4096)
            print(f"  - {t['name']}{disk}: {src} | tokens={p['tokens']} rounds={p['rounds']} ctx={ctx_str}")
        return

    if not a.no_build and not shutil.which("cargo"):
        sys.exit("cargo not found: install Rust from https://rustup.rs (then open a new shell), or pass --no-build")

    if not a.no_build and suites & {"codec", "cpu"}:
        if err := cargo_build(["-p", "amafloat-cli"], "amafloat"):
            sys.exit("build failed:\n" + err)
    gpu_build_err = None
    if "gpu" in suites and not a.no_build:
        gpu_build_err = cargo_build(["-p", "amafloat-engine", "--bin", "amafloat-run"], "amafloat-run (CUDA)", env=cuda_env(for_build=True))
    vk_build_err = None
    if "vulkan" in suites and not a.no_build:
        if not shutil.which("glslc"):
            vk_build_err = "glslc not found: install shaderc (Linux: package shaderc / glslc) or the Vulkan SDK"
        else:
            vk_build_err = cargo_build(["-p", "amafloat-engine", "--no-default-features", "--features", "vulkan", "--bin", "amafloat-run"],
                                       "amafloat-run (Vulkan)", VK_TARGET) \
                or cargo_build(["-p", "amafloat-gpu", "--bin", "gpu-bench"], "gpu-bench (Vulkan device list)", VK_TARGET)

    model_results: list[dict] = []
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    for idx, t in enumerate(targets):
        model, model_name = (t["path"], t["name"]) if t["kind"] == "local" else resolve_hf_model(t["repo"], a.revision)
        params = auto_params(egpu, sysi.get("ram_gib"), t["spec"], a)
        if len(targets) > 1:
            log(f"=== [{idx + 1}/{len(targets)}] {model_name} (tokens={params['tokens']}, rounds={params['rounds']}, ctx={params['ctx'] or 4096}) ===")
        work = ROOT / "bench-results" / "work" / model.name
        work.mkdir(parents=True, exist_ok=True)
        res = {"schema": SCHEMA, "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               "model": model_name, "args": public_args(a),
               "system": sysi, "suites": {}}

        amaf_dir = None
        if "codec" in suites:
            try:
                res["suites"]["codec"] = suite_codec(model, work / "amaf")
                amaf_dir = work / "amaf"
            except Exception as e:
                res["suites"]["codec"] = {"error": str(e)}
        if "cpu" in suites:
            try:
                res["suites"]["cpu"] = suite_cpu(model, a.cpu_iters, a.threads)
            except Exception as e:
                res["suites"]["cpu"] = {"error": str(e)}
        if "gpu" in suites:
            if gpu_build_err:
                res["suites"]["gpu"] = {"error": "amafloat-run did not build (CUDA toolkit missing?):\n" + gpu_build_err}
            elif not sysi["gpu"]:
                res["suites"]["gpu"] = {"error": "no NVIDIA GPU visible (nvidia-smi)"}
            else:
                try:
                    res["suites"]["gpu"] = suite_gpu(model, amaf_dir, a, work, params=params)
                except Exception as e:
                    res["suites"]["gpu"] = {"error": str(e)}
        if "vulkan" in suites:
            if vk_build_err:
                res["suites"]["vulkan"] = {"error": "the Vulkan amafloat-run did not build:\n" + vk_build_err}
            else:
                try:
                    res["suites"]["vulkan"] = suite_gpu(model, amaf_dir, a, work, vulkan=True, params=params)
                except Exception as e:
                    res["suites"]["vulkan"] = {"error": str(e)}
        model_results.append(res)

    first = model_results[0]
    vk_dev = next((m["suites"].get("vulkan", {}).get("device") for m in model_results if m["suites"].get("vulkan", {}).get("device")), None)
    dev = re.sub(r"[^a-z0-9]+", "-", (sysi["gpu"]["name"] if sysi["gpu"] else vk_dev or sysi["cpu"]).lower()).strip("-")

    if len(model_results) == 1:
        out_data = first
        out = Path(a.out) if a.out else ROOT / "bench-results" / f"{Path(first['model']).name.lower()}-{dev}-{stamp}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(out_data, indent=2, ensure_ascii=False) + "\n")
        md = markdown(out_data)
    else:
        for res in model_results:
            m_slug = re.sub(r"[^a-z0-9._-]+", "-", res["model"].split("/")[-1].lower()).strip("-")
            per_out = ROOT / "bench-results" / f"{m_slug}-{dev}-{stamp}.json"
            per_out.parent.mkdir(parents=True, exist_ok=True)
            per_out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
        g_slug = re.sub(r"[^a-z0-9._-]+", "-", (group_name or "group").lower()).strip("-")
        out_data = {
            "schema": SCHEMA_GROUP,
            "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "group": group_name or "custom",
            "args": public_args(a),
            "system": sysi,
            "models": model_results,
        }
        out = Path(a.out) if a.out else ROOT / "bench-results" / f"group-{g_slug}-{dev}-{stamp}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(out_data, indent=2, ensure_ascii=False) + "\n")
        md = markdown_group(out_data)

    print("\n" + "=" * 72 + "\n" + md + "\n" + "=" * 72)
    print(f"\nResults: {out}")
    print(f"Share them (prefilled issue form):\n{issue_url(out_data, md)}\n")
    if any("error" in v for m in model_results for v in m["suites"].values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
