#!/usr/bin/env python3
"""AmaFloat community benchmark: one command, one JSON file, one issue to paste it into.

    python3 scripts/benchmark.py                      # default model, every suite this machine can run
    python3 scripts/benchmark.py --model models/qwen3-0.6b
    python3 scripts/benchmark.py --hf Qwen/Qwen2.5-0.5B --suite codec,cpu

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
DEFAULT_HF = "Qwen/Qwen3-0.6B"
SCHEMA = 1
EXE = ".exe" if os.name == "nt" else ""
MODEL_FILES = re.compile(r"^(config\.json|generation_config\.json|tokenizer\.json|tokenizer_config\.json|"
                         r"chat_template\.jinja|special_tokens_map\.json|[^/]*\.safetensors(\.index\.json)?)$")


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


def out_of(cmd: list[str]) -> str:
    code, out = sh(cmd, timeout=30)
    return out.strip() if code == 0 else ""


def tail(text: str, n: int = 15) -> str:
    return "\n".join(text.strip().splitlines()[-n:])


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
    nv = re.search(r"release ([\d.]+)", out_of(["nvcc", "--version"]))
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


def gpu_temp() -> float | None:
    t = out_of(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"])
    try:
        return float(t.splitlines()[0])
    except (ValueError, IndexError):
        return None


def system_info() -> dict:
    commit = out_of(["git", "-C", str(ROOT), "rev-parse", "--short=12", "HEAD"])
    dirty = bool(out_of(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"]))
    return {
        "os": platform.platform(terse=True),
        "arch": platform.machine(),
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "ram_gib": ram_gib(),
        "gpu": gpu_info(),
        "other_gpus": other_gpus(),
        "vulkan_driver": vulkan_driver(),
        "rustc": out_of(["rustc", "--version"]),
        "python": platform.python_version(),
        "amafloat_commit": (commit + ("-dirty" if dirty else "")) or None,
    }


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


def resolve_model(a) -> tuple[Path, str]:
    if a.model:
        p = Path(a.model).expanduser().resolve()
        if not p.is_dir():
            sys.exit(f"--model {p}: not a directory")
        return p, a.hf or p.name
    dest = ROOT / "models" / a.hf.split("/")[-1].lower()
    download(a.hf, dest, a.revision)
    return dest, a.hf


# ---------------------------------------------------------------- build

# The Vulkan-only build (no CUDA) goes to its own target dir: it does not replace the CUDA amafloat-run.
VK_TARGET = ROOT / "target" / "vulkan"


def cargo_build(args: list[str], what: str, target_dir: Path | None = None) -> str | None:
    """Build; return None on success, else the error tail."""
    td = ["--target-dir", str(target_dir)] if target_dir else []
    log(f"building {what} (cargo build --release {' '.join(args + td)}) ...")
    code, out = sh(["cargo", "build", "--release", *args, *td])
    return None if code == 0 else tail(out, 25)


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
        raise RuntimeError("amafloat compress failed:\n" + tail(out))
    amaf = sorted(amaf_dir.glob("*.amaf"))
    verify_s, decoded = 0.0, 0
    for src in st:
        dst = amaf_dir / (src.stem + ".amaf")
        t = time.perf_counter()
        code, out = sh([str(binary("amafloat")), "verify", str(src), str(dst)])
        verify_s += time.perf_counter() - t
        if code or "OK:" not in out:
            raise RuntimeError(f"verify {src.name} failed:\n" + tail(out))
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
        raise RuntimeError("amafloat bench failed:\n" + tail(out))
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


def run_engine(model: Path, variant: dict, tokens: int, extra: list[str], exe: Path | None = None) -> dict:
    cmd = [str(exe or binary("amafloat-run")), "--model", str(model), *variant["args"], *extra]
    code, out = sh(cmd + ["--max-tokens", str(tokens), "--ignore-eos"], timeout=1800)
    if code:
        oom = re.search(r"out of memory|OUT_OF_MEMORY|CUDA_ERROR_OUT_OF_MEMORY", out, re.I)
        return {"error": "out of memory (does not fit)" if oom else tail(out, 8)}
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


def suite_gpu(model: Path, amaf_dir: Path | None, a, work: Path, vulkan: bool = False) -> dict:
    """BF16 vs --hz decode: the CUDA megakernel, or (vulkan) the Vulkan backend."""
    name = "vulkan" if vulkan else "gpu"
    exe = binary("amafloat-run", VK_TARGET) if vulkan else None
    base = (["--backend", "vulkan"] + (["--device", str(a.vk_device)] if a.vk_device is not None else [])) if vulkan else []
    hz_args = base + ["--hz"] + (["--weights", str(amaf_dir)] if amaf_dir else [])
    variants = [
        {"key": "bf16", "label": "safetensors -> BF16", "args": base},
        {"key": "hz", "label": ".amaf -> --hz" if amaf_dir else "safetensors -> --hz", "args": hz_args},
    ]
    ctx = ["--ctx", str(a.ctx)] if a.ctx else []
    ref = work / f"logits_bf16_{name}.bin"
    ref.unlink(missing_ok=True)
    runs: dict[str, list[dict]] = {v["key"]: [] for v in variants}
    for rnd in range(a.rounds):
        for v in variants:
            cool_down(a.cool_to)
            if v["key"] == "bf16":
                extra = ctx + (["--dump-logits", str(ref)] if rnd == 0 else [])
            else:
                extra = ctx + (["--ref-logits", str(ref)] if rnd == 0 and ref.exists() else [])
            log(f"{name}: round {rnd + 1}/{a.rounds}, {v['label']} ...")
            r = run_engine(model, v, a.tokens, extra, exe)
            runs[v["key"]].append(r)
            if "error" in r:
                log(f"{name}: {v['label']}: {r['error'].splitlines()[0]}")
    res = {"tokens": a.tokens, "rounds": a.rounds, "cool_to_c": a.cool_to, "ctx": a.ctx, "variants": {}}
    if vulkan:
        devs = vulkan_devices()
        res["devices"] = devs
        if dev := next((r["device"] for rs in runs.values() for r in rs if "device" in r), None):
            res["device"] = dev
    for v in variants:
        ok = [r for r in runs[v["key"]] if "error" not in r]
        d = {"label": v["label"]}
        if not ok:
            d["error"] = runs[v["key"]][0]["error"]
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
            code, out = sh(cmd, timeout=3600)
            if m := re.search(r"perplexity over (\d+) tokens: ([\d.]+)", out):
                res["variants"][v["key"]]["ppl"] = float(m.group(2))
                res["ppl_tokens"] = int(m.group(1))
    return res


# ---------------------------------------------------------------- report

def _cell(value) -> str:
    """A value safe inside a Markdown table cell: `|` would start a new column, a newline end the row."""
    return " ".join(str(value).split()).replace("|", "\\|")


def _first_line(text: str) -> str:
    return _cell(text.splitlines()[0] if text else text)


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
            lines.append(f"- codec: **failed** — {c['error'].splitlines()[0]}")
        else:
            lines.append(f"- codec: {c['safetensors_bytes'] / 1e6:.1f} MB → {c['amaf_bytes'] / 1e6:.1f} MB "
                         f"(**{c['ratio_pct']} %**), compress {c['compress_gbps']} GB/s, verify {c['verify_gbps']} GB/s, bit-identical")
    if c := s.get("cpu"):
        if "error" in c:
            lines.append(f"- cpu: **failed** — {c['error'].splitlines()[0]}")
        else:
            lines.append(f"- cpu GEMV pass ({c['threads']} threads): BF16 {c['bf16_pass_ms']} ms ({c['bf16_gbps']} GB/s), "
                         f"AmaFloat {c['amaf_pass_ms']} ms ({c['amaf_gbps']} GB/s), **{c['speedup_pct']:+} %**; "
                         f"weights {c['bf16_weights_mib']} → {c['amaf_weights_mib']} MiB"
                         + (f" ({c['skipped_params_m']} M params with K % 256 != 0 not covered)" if c.get("skipped_params_m") else ""))
    for key in ("gpu", "vulkan"):
        if not (g := s.get(key)):
            continue
        if "error" in g:
            lines.append(f"- {key}: **skipped** — {g['error'].splitlines()[0]}")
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
    if gpu:
        hardware = f"{gpu['name']} · {cpu}"
    elif (vk := s.get("vulkan", {})).get("device"):
        hardware = f"{vk['device']} (Vulkan) · {cpu}"
    elif others:  # an AMD / Intel / older NVIDIA adapter: present, but not one the CUDA suite can use
        hardware = f"{_short_gpu(others[0])} (no CUDA) · {cpu}"
    else:
        hardware = f"{cpu}, no GPU"
    hardware = _cell(hardware)
    anchor = f"{number}-{_slug(gpu['name'] if gpu else cpu)}"
    model = res["model"].split("/")[-1]
    commit = sysi["amafloat_commit"]
    source = f"[#{issue}]({REPO_URL}/issues/{issue})" if issue else "*ref*"
    who = (f"{by} in {source}" if by else source) if issue else "maintainer (*ref*, not a development machine)"

    g, c, k = s.get("gpu") or s.get("vulkan", {}), s.get("cpu", {}), s.get("codec", {})
    gpu_d = "failed" if "error" in g else (_pct(g["speedup_pct"]) if "speedup_pct" in g else "—")
    cpu_d = "failed" if "error" in c else (_pct(c["speedup_pct"]) if c else "—")
    codec = "failed" if "error" in k else (f"{k['compress_gbps']} / {k['verify_gbps']} GB/s" if k else "—")
    row = (f"| {number} | [{hardware}](#{anchor}) | {_cell(model)} | {', '.join(x for x in ('gpu', 'vulkan', 'cpu', 'codec') if x in s)} | "
           f"{gpu_d} | {cpu_d} | {codec} | `{commit}` | {source} |")

    out = [f'<a id="{anchor}"></a>', "", f"## {number} · {hardware}", "",
           f"**Submitted by:** {who} · **Date:** {res['date'][:10]} · **AmaFloat:** `{commit}` · **Model:** {_cell(model)}", "",
           "| | |", "| :--- | :--- |"]
    if gpu:
        out.append(f"| **GPU** | {gpu['name']}, {gpu['vram_mib']} MiB, `sm_{gpu['compute_cap'].replace('.', '')}`, "
                   f"driver {gpu['driver']}, CUDA {gpu.get('driver_cuda')}"
                   + (f", power limit {gpu['power_limit_w']} W" if gpu.get("power_limit_w") else "") + " |")
    out.append(f"| **CPU** | {cpu}, {sysi['logical_cpus']} threads |")
    out.append(f"| **RAM / OS** | {sysi['ram_gib']} GiB, {_short_os(sysi['os'])} |")
    if not gpu:
        out.append(f"| **GPU** | {_cell('; '.join(map(_short_gpu, others)))} (no CUDA `sm_75+` GPU, CUDA suite not run) |" if others
                   else "| **GPU** | none (GPU suite not run) |")

    for key, title in (("gpu", "### 💻 GPU: decode, BF16 vs `--hz`"), ("vulkan", "### 🌋 Vulkan: decode, BF16 vs `--hz`")):
        if not (g := s.get(key)):
            continue
        out += ["", title, ""]
        if key == "vulkan" and g.get("device"):
            out += [f"Device: {_cell(g['device'])} (`--backend vulkan`).", ""]
        if f := _failed(g):
            out.append(f)
        else:
            ppl = any("ppl" in v for v in g["variants"].values())
            out += [f"{g['tokens']} tokens × {g['rounds']} interleaved rounds"
                    + (f", cooled to {g['cool_to_c']:g} °C before each run" if g.get("cool_to_c") else "") + ".", "",
                    "| Variant | Decode, tok/s | VRAM | GEMV weights | Load | Logits vs BF16 |" + (" PPL |" if ppl else ""),
                    "| :--- | :--- | ---: | ---: | ---: | :--- |" + (" ---: |" if ppl else "")]
            for v in g["variants"].values():
                label = _cell(v["label"]).replace(".amaf -> --hz", "`.amaf` → `--hz`").replace(" -> ", " → ")
                if "error" in v:
                    out.append(f"| {label} | **failed**: {_first_line(v['error'])} | | | | |" + (" |" if ppl else ""))
                    continue
                t = v["tok_s"]
                out.append(f"| {label} | {t['mean']:.1f} ({t['min']:.1f}–{t['max']:.1f}) | {_vram(v)} | "
                           f"{v.get('gemv_weights_mib', '?')} MiB | {v.get('load_s', '?')} s | {_cell(v.get('logits_vs_bf16', '—'))} |"
                           + (f" {v.get('ppl', '—')} |" if ppl else ""))
            if "speedup_pct" in g:
                vram = _vram_delta(g)
                out.append(f"| **Δ** | **{_pct(g['speedup_pct'])}** | {f'**{vram}**' if vram else '—'} | | | |"
                           + (" |" if ppl else ""))
    if c:
        out += ["", "### 🧮 CPU: GEMV pass", ""]
        if f := _failed(c):
            out.append(f)
        else:
            out += [f"{model}, {c['params_m']:g} M params, weights {c['bf16_weights_mib']:.0f} → {c['amaf_weights_mib']:.0f} MiB, "
                    f"{c['threads']} threads, median of {c['iters']} passes"
                    + (f"; {c['skipped_params_m']:g} M params with `K % 256 != 0` not covered" if c.get("skipped_params_m") else "") + ".", "",
                    "| Variant | Pass, ms | GB/s |", "| :--- | ---: | ---: |",
                    f"| BF16 | {c['bf16_pass_ms']} | {c['bf16_gbps']} |",
                    f"| AmaFloat | {c['amaf_pass_ms']} | {c['amaf_gbps']} |",
                    f"| **Δ** | **{_pct(c['speedup_pct'])}** | |"]
    if k:
        out += ["", "### 🗜️ Codec", ""]
        if f := _failed(k):
            out.append(f)
        else:
            out += ["| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |",
                    "| :--- | ---: | ---: | ---: | :--- |",
                    f"| {k['safetensors_bytes'] / 1e6:.1f} → {k['amaf_bytes'] / 1e6:.1f} MB | {k['ratio_pct']} % | "
                    f"{k['compress_gbps']} GB/s | {k['verify_gbps']} GB/s | {'yes' if k.get('bit_identical') else '**no**'} |"]
    return row, "\n".join(out)


def print_doc_section(path: str, number: int, issue: int | None, by: str | None) -> None:
    text = sys.stdin.read() if path == "-" else Path(path).read_text()
    row, section = doc_section(json.loads(text), number, issue, by)
    print("<!-- overview row (Part 2 · Results) -->\n" + row + "\n\n<!-- section (append under Submissions) -->\n" + section)


def issue_url(res: dict, md: str) -> str:
    sysi = res["system"]
    vk = res["suites"].get("vulkan", {}).get("device")
    gpu = sysi["gpu"]["name"] if sysi.get("gpu") else f"{vk} (Vulkan)" if vk else "CPU only"
    q = {
        "template": "benchmark.yml",
        "title": f"[bench] {res['model']} on {gpu}",
        "model": res["model"],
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
            d[k] = Path(d[k]).name
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="local model directory (config.json, tokenizer.json, *.safetensors)")
    ap.add_argument("--hf", default=None, help=f"Hugging Face repo to download (default {DEFAULT_HF})")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--suite", default="auto", help="comma list of codec,cpu,gpu,vulkan or 'auto' (default)")
    ap.add_argument("--vk-device", type=int, help="vulkan: device index (as `gpu-bench list`; default: the first discrete GPU)")
    ap.add_argument("--tokens", type=int, default=400, help="gpu: decoded tokens per run (default 400)")
    ap.add_argument("--rounds", type=int, default=3, help="gpu: interleaved rounds per variant (default 3)")
    ap.add_argument("--ctx", type=int, help="gpu: KV cache length (engine default 4096)")
    ap.add_argument("--cool-to", type=float, help="gpu: wait until the GPU is at most this hot (°C) before each run")
    ap.add_argument("--ppl", help="gpu: also measure perplexity on this text file (e.g. WikiText-2 test)")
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
    if a.section:
        print_doc_section(a.section, a.number, a.issue, a.by)
        return
    if not a.model and not a.hf:
        a.hf = DEFAULT_HF

    sysi = system_info()
    if a.suite == "auto":
        suites = {"codec", "cpu"} | ({"gpu"} if sysi["gpu"] else {"vulkan"} if sysi["vulkan_driver"] else set())
    else:
        suites = set(a.suite.split(","))
    if bad := suites - {"codec", "cpu", "gpu", "vulkan"}:
        sys.exit(f"unknown suite(s): {', '.join(bad)}")
    gname = sysi["gpu"]["name"] if sysi["gpu"] else "no CUDA GPU" + (f" ({'; '.join(sysi['other_gpus'])})" if sysi["other_gpus"] else "")
    log(f"CPU {sysi['cpu']} · GPU {gname} · suites {', '.join(sorted(suites))}")
    if not sysi["gpu"] and a.suite == "auto":
        log("gpu suite skipped: needs an NVIDIA GPU sm_75+ (Turing or newer) with the NVIDIA driver"
            + ("; running the vulkan suite instead" if "vulkan" in suites else ""))

    if not a.no_build and not shutil.which("cargo"):
        sys.exit("cargo not found: install Rust from https://rustup.rs (then open a new shell), or pass --no-build")
    model, model_name = resolve_model(a)
    work = ROOT / "bench-results" / "work" / model.name
    work.mkdir(parents=True, exist_ok=True)
    res = {"schema": SCHEMA, "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "model": model_name, "args": public_args(a),
           "system": sysi, "suites": {}}

    if not a.no_build and suites & {"codec", "cpu"}:
        if err := cargo_build(["-p", "amafloat-cli"], "amafloat"):
            sys.exit("build failed:\n" + err)
    gpu_build_err = None
    if "gpu" in suites and not a.no_build:
        gpu_build_err = cargo_build(["-p", "amafloat-engine", "--bin", "amafloat-run"], "amafloat-run (CUDA)")
    vk_build_err = None
    if "vulkan" in suites and not a.no_build:
        if not shutil.which("glslc"):
            vk_build_err = "glslc not found: install shaderc (Linux: package shaderc / glslc) or the Vulkan SDK"
        else:
            vk_build_err = cargo_build(["-p", "amafloat-engine", "--no-default-features", "--features", "vulkan", "--bin", "amafloat-run"],
                                       "amafloat-run (Vulkan)", VK_TARGET) \
                or cargo_build(["-p", "amafloat-gpu", "--bin", "gpu-bench"], "gpu-bench (Vulkan device list)", VK_TARGET)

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
                res["suites"]["gpu"] = suite_gpu(model, amaf_dir, a, work)
            except Exception as e:
                res["suites"]["gpu"] = {"error": str(e)}

    if "vulkan" in suites:
        if vk_build_err:
            res["suites"]["vulkan"] = {"error": "the Vulkan amafloat-run did not build:\n" + vk_build_err}
        else:
            try:
                res["suites"]["vulkan"] = suite_gpu(model, amaf_dir, a, work, vulkan=True)
            except Exception as e:
                res["suites"]["vulkan"] = {"error": str(e)}

    vk_dev = res["suites"].get("vulkan", {}).get("device")
    dev = re.sub(r"[^a-z0-9]+", "-", (sysi["gpu"]["name"] if sysi["gpu"] else vk_dev or sysi["cpu"]).lower()).strip("-")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(a.out) if a.out else ROOT / "bench-results" / f"{model.name}-{dev}-{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")

    md = markdown(res)
    print("\n" + "=" * 72 + "\n" + md + "\n" + "=" * 72)
    print(f"\nResults: {out}")
    print(f"Share them (prefilled issue form):\n{issue_url(res, md)}\n")
    if any("error" in v for v in res["suites"].values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
