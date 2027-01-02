#!/usr/bin/env python3
"""Auto-configure and launch Qwen4 MoE with AmaFloat for the current hardware."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

MIB = 1024 * 1024
# SSD mode: KV caches larger than this go to host RAM; the least VRAM for experts the engine takes.
KV_HOST_MIB = 192
MIN_SSD_VRAM_MIB = 104


@dataclass
class GpuInfo:
    index: int
    name: str
    total_mib: int
    free_mib: int


@dataclass
class ModelDims:
    model_type: str
    nl: int
    n_attn: int
    n_lin: int
    h: int
    v: int
    ne: int
    topk: int
    im: int
    si: int
    nh: int
    nkv: int
    hd: int
    di: int
    ratio: int
    nk: int
    nv: int
    dk: int
    dv: int
    hc_count: int
    hc_lowrank: int


@dataclass
class MemEstimate:
    embed_mib: float
    head_mib: float
    shared_mib: float
    experts_mib: float
    kv_mib: float


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def detect_cuda_gpus() -> list[GpuInfo]:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return []
    try:
        out = subprocess.check_output(
            [
                nvidia_smi,
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    gpus: list[GpuInfo] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            gpus.append(
                GpuInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    total_mib=int(float(parts[2])),
                    free_mib=int(float(parts[3])),
                )
            )
        except ValueError:
            continue
    return gpus


def detect_host_ram_mib() -> tuple[int, int]:
    """Return (total_mib, available_mib)."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        vals: dict[str, int] = {}
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if ":" not in line:
                    continue
                k, rest = line.split(":", 1)
                tok = rest.strip().split()[0]
                vals[k] = int(tok)
        except (OSError, ValueError, IndexError):
            vals = {}
        total_kb = vals.get("MemTotal", 0)
        avail_kb = vals.get("MemAvailable", vals.get("MemFree", 0))
        if total_kb > 0:
            return total_kb // 1024, avail_kb // 1024

    if platform.system() == "Darwin":
        try:
            total_b = int(
                subprocess.check_output(
                    ["sysctl", "-n", "hw.memsize"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=5,
                ).strip()
            )
            total_mib = total_b // MIB
            avail_mib = _darwin_avail_mib(total_mib)
            return total_mib, avail_mib
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

    return 0, 0


def _darwin_avail_mib(total_mib: int) -> int:
    try:
        out = subprocess.check_output(["vm_stat"], stderr=subprocess.DEVNULL, text=True, timeout=5)
        page_size = 4096
        reclaimable = 0
        for line in out.splitlines():
            if "page size of" in line:
                for tok in line.split():
                    if tok.isdigit():
                        page_size = int(tok)
                        break
            elif any(line.startswith(k) for k in ("Pages free:", "Pages inactive:", "Pages speculative:")):
                num = line.split(":", 1)[1].strip().rstrip(".")
                if num.isdigit():
                    reclaimable += int(num)
        if reclaimable > 0:
            return min(total_mib, (reclaimable * page_size) // MIB)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return int(total_mib * 0.75)


def select_backend(requested: str, gpus: list[GpuInfo]) -> str:
    if requested != "auto":
        return requested
    if gpus:
        return "cuda"
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "metal"
    if shutil.which("vulkaninfo") or Path("/dev/dri").exists():
        return "vulkan"
    return "cpu"


def find_default_model(root: Path) -> Path | None:
    models_dir = root / "models"
    preferred = models_dir / "qwen4-35b-a3b-amaf"
    if (preferred / "config.json").is_file():
        return preferred
    if models_dir.is_dir():
        for entry in sorted(models_dir.iterdir()):
            if entry.is_dir() and entry.name.lower().startswith("qwen4") and (entry / "config.json").is_file():
                return entry
    return None


def find_default_experts(model_dir: Path) -> Path:
    name = model_dir.name
    lower = name.lower()
    stem = name
    for suffix in ("-amafloat", "-amaf"):
        if lower.endswith(suffix):
            stem = name[: -len(suffix)]
            break
    candidate = model_dir.parent / f"{stem}.experts"
    fallback = model_dir.parent / f"{name}.experts"
    if candidate.exists() or stem != name:
        return candidate
    return fallback


def has_amaf_only(model_dir: Path) -> bool:
    has_amaf = any(model_dir.glob("*.amaf"))
    has_st = any(model_dir.glob("*.safetensors"))
    return has_amaf and not has_st


def load_model_dims(model_dir: Path) -> ModelDims:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json not found in {model_dir}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    top_type = str(raw.get("model_type", ""))
    cfg = raw.get("text_config", raw)
    model_type = str(cfg.get("model_type", top_type))
    if "qwen4" not in top_type.lower() and "qwen4" not in model_type.lower():
        print(f"warning: model_type '{top_type or model_type}' does not look like qwen4", file=sys.stderr)

    nl = int(cfg["num_hidden_layers"])
    layer_types = cfg.get("layer_types")
    if isinstance(layer_types, list) and len(layer_types) == nl:
        n_attn = sum(1 for t in layer_types if t != "linear_attention")
    else:
        interval = int(cfg.get("full_attention_interval", 4))
        n_attn = nl // max(1, interval)
    n_lin = nl - n_attn

    im = int(cfg["moe_intermediate_size"])
    return ModelDims(
        model_type=top_type or model_type,
        nl=nl,
        n_attn=n_attn,
        n_lin=n_lin,
        h=int(cfg["hidden_size"]),
        v=int(cfg["vocab_size"]),
        ne=int(cfg["num_experts"]),
        topk=int(cfg.get("num_experts_per_tok", 8)),
        im=im,
        si=int(cfg.get("shared_expert_intermediate_size", im)),
        nh=int(cfg["num_attention_heads"]),
        nkv=int(cfg["num_key_value_heads"]),
        hd=int(cfg["head_dim"]),
        di=int(cfg.get("indexer_head_dim", 128)),
        ratio=int(cfg.get("indexer_compress_ratio", 4)),
        nk=int(cfg.get("linear_num_key_heads", 16)),
        nv=int(cfg.get("linear_num_value_heads", 32)),
        dk=int(cfg.get("linear_key_head_dim", 128)),
        dv=int(cfg.get("linear_value_head_dim", 128)),
        hc_count=int(cfg.get("hc_count", 4)),
        hc_lowrank=int(cfg.get("hc_lowrank", 256)),
    )


def estimate_kv_mib(d: ModelDims, ctx: int, kvz: bool) -> float:
    maxt = ((ctx + d.ratio - 1) // d.ratio) * d.ratio
    if kvz:
        kvb = d.nkv * maxt * (d.hd * 3 // 2 + 8)
    else:
        kvb = d.nkv * maxt * d.hd * 2
    return d.n_attn * 2 * kvb / MIB + index_mib(d, ctx)


def index_mib(d: ModelDims, ctx: int) -> float:
    """The attention index: a key per `ratio` tokens, in VRAM even with --kv-host (SSD mode)."""
    return d.n_attn * d.di * 2 * -(-ctx // d.ratio) / MIB


def estimate_memory(d: ModelDims, hz: bool, ctx: int, kvz: bool) -> MemEstimate:
    hz_factor = 0.73 if hz else 1.0
    embed_mib = (d.v * d.h * 2) / MIB
    head_mib = (d.v * d.h * 2 * hz_factor) / MIB
    experts_mib = (d.nl * d.ne * 3 * d.h * d.im * 2 * hz_factor) / MIB
    kv_mib = estimate_kv_mib(d, ctx, kvz)

    lin_w = d.n_lin * ((2 * d.nk * d.dk + 2 * d.nv * d.dv + 2 * d.nv) * d.h + d.nv * d.dv * d.h) * 2 * hz_factor
    attn_w = d.n_attn * ((d.nh * 2 * d.hd + 2 * d.nkv * d.hd + d.nh * d.hd + 4 * d.di + d.di) * d.h) * 2 * hz_factor
    sh_exp_w = d.nl * (3 * d.h * d.si) * 2 * hz_factor
    misc_w = d.nl * (d.ne * d.h + d.hc_count * d.hc_lowrank * d.h) * 2 * hz_factor
    delta_state = d.n_lin * d.nv * d.dk * d.dv * 4
    cuda_overhead = (128 if d.nl <= 8 else 380) * MIB
    shared_mib = (lin_w + attn_w + sh_exp_w + misc_w + delta_state + cuda_overhead) / MIB
    return MemEstimate(
        embed_mib=embed_mib,
        head_mib=head_mib,
        shared_mib=shared_mib,
        experts_mib=experts_mib,
        kv_mib=kv_mib,
    )


def round_down(value: int, step: int) -> int:
    if step <= 0 or value <= 0:
        return 0
    return (value // step) * step


def free_disk_mib(path: Path) -> int | None:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free // MIB
    except OSError:
        return None


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(
        description="Auto-configure and run Qwen4 MoE with AmaFloat based on available hardware.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Extra arguments (optionally after '--') are forwarded directly to\n"
            "amafloat-run or amafloat-serve. For amafloat-run, --no-chat disables the\n"
            "automatic --chat for prompts (explicit --chat takes precedence).\n\n"
            "Examples:\n"
            "  ./scripts/run_qwen4.py\n"
            "  ./scripts/run_qwen4.py --dry-run\n"
            "  ./scripts/run_qwen4.py -- --prompt 'Explain MoE routing'\n"
            "  ./scripts/run_qwen4.py --serve --ctx 16384 -- --port 8080\n"
        ),
    )
    p.add_argument("--model", type=Path, help="Model directory (default: auto-detect under models/qwen4*)")
    p.add_argument("--weights", type=Path, nargs="+", help="Weight files or directory (auto-set for .amaf dirs)")
    p.add_argument("--experts", type=Path, help="Path to .experts file for SSD streaming")
    p.add_argument("--mode", choices=("auto", "ram", "ssd"), default="auto", help="Expert placement mode")
    p.add_argument("--serve", action="store_true", help="Launch amafloat-serve instead of amafloat-run")
    p.add_argument("--ctx", type=int, default=4096, help="Context length (default: 4096)")
    p.add_argument("--bf16", action="store_true", help="Disable --hz (use uncompressed BF16 weights)")

    kvz_group = p.add_mutually_exclusive_group()
    kvz_group.add_argument("--kvz", dest="kvz", action="store_true", default=None, help="Enable lossless KVZ cache")
    kvz_group.add_argument("--no-kvz", dest="kvz", action="store_false", help="Disable KVZ cache")

    spec_group = p.add_mutually_exclusive_group()
    spec_group.add_argument("--spec", dest="spec", action="store_true", default=None, help="Enable speculative decoding")
    spec_group.add_argument("--no-spec", dest="spec", action="store_false", help="Disable speculative decoding")

    p.add_argument("--dflash", type=Path, help="Optional DFlash 2 draft model directory")
    p.add_argument("--ssd-ram", type=int, help="Override AMAF_Q4_SSD_RAM in MiB")
    p.add_argument("--ssd-vram", type=int, help="Override AMAF_Q4_SSD_VRAM in MiB")
    p.add_argument("--backend", choices=("auto", "cuda", "vulkan", "metal", "cpu"), default="auto", help="Backend")
    p.add_argument("--bin", dest="binary", type=Path, help="Path to amafloat-run / amafloat-serve binary")
    p.add_argument("--no-build", action="store_true", help="Do not run cargo build if binary is missing")
    p.add_argument("--dry-run", action="store_true", help="Print detected config and command without running")

    p.add_argument("--sim-vram", type=str, help="Simulated free VRAM per CUDA GPU in MiB (comma-separated)")
    p.add_argument("--sim-ram", type=int, help="Simulated available host RAM in MiB")
    p.add_argument("--sim-ram-total", type=int, help="Simulated total host RAM in MiB")

    args, extra = p.parse_known_args(argv)
    if extra and extra[0] == "--":
        extra = extra[1:]
    return args, extra


def flag_present(args_list: list[str], *flags: str) -> bool:
    for item in args_list:
        for flag in flags:
            if item == flag or item.startswith(flag + "="):
                return True
    return False


def build_command(
    bin_name: str,
    backend: str,
) -> list[str]:
    cmd = ["cargo", "build", "--release", "-p", "amafloat-engine", "--bin", bin_name]
    if backend == "vulkan":
        cmd += ["--no-default-features", "--features", "vulkan"]
    elif backend == "metal":
        cmd += ["--no-default-features", "--features", "metal"]
    elif backend == "cpu":
        cmd += ["--no-default-features"]
    return cmd


def main(argv: list[str] | None = None) -> int:
    args, extra = parse_args(sys.argv[1:] if argv is None else argv)
    root = repo_root()

    model_dir = args.model or find_default_model(root)
    if model_dir is None:
        print("error: could not find a Qwen4 model under models/; pass --model PATH", file=sys.stderr)
        return 1
    model_dir = model_dir.expanduser()
    if not model_dir.is_dir():
        print(f"error: model directory does not exist: {model_dir}", file=sys.stderr)
        return 1

    dims = load_model_dims(model_dir)
    experts_path = (args.experts or find_default_experts(model_dir)).expanduser()

    # Hardware detection (with optional simulation overrides)
    if args.sim_vram is not None:
        gpus: list[GpuInfo] = []
        for idx, tok in enumerate(args.sim_vram.split(",")):
            tok = tok.strip()
            if not tok:
                continue
            free_m = int(tok)
            gpus.append(GpuInfo(index=idx, name=f"Simulated CUDA GPU {idx}", total_mib=free_m + 313, free_mib=free_m))
    else:
        gpus = detect_cuda_gpus()

    ram_total_mib, ram_avail_mib = detect_host_ram_mib()
    if args.sim_ram is not None:
        ram_avail_mib = args.sim_ram
        ram_total_mib = args.sim_ram_total if args.sim_ram_total is not None else max(args.sim_ram, int(args.sim_ram * 1.35))
    elif args.sim_ram_total is not None:
        ram_total_mib = args.sim_ram_total

    backend = select_backend(args.backend, gpus)
    hz = not args.bf16
    bin_name = "amafloat-serve" if args.serve else "amafloat-run"
    bin_path = args.binary.expanduser() if args.binary else root / "target" / "release" / bin_name

    cli_flags: list[str] = ["--model", str(model_dir)]
    if args.weights:
        cli_flags += ["--weights", *(str(w) for w in args.weights)]
    elif has_amaf_only(model_dir):
        cli_flags += ["--weights", str(model_dir)]

    env_overrides: dict[str, str] = {}
    notes: list[str] = []
    mode_label = backend

    if backend == "cuda":
        if not gpus:
            print("warning: no CUDA GPU detected via nvidia-smi; continuing with conservative 4096 MiB assumption", file=sys.stderr)
            gpus = [GpuInfo(index=0, name="Unknown CUDA GPU", total_mib=4096, free_mib=3584)]

        gpu0 = gpus[0]
        # `est.shared_mib` already includes ~380 MiB of CUDA context + scratch buffers,
        # so the extra VRAM safety reserve only needs to cover runtime spikes.
        vram_reserve_mib = 96 if gpu0.total_mib <= 6144 else 1024

        if args.dflash is not None:
            if args.kvz is True:
                notes.append("--dflash requires --kvz off; disabling --kvz")
            use_kvz = False
        elif args.kvz is not None:
            use_kvz = args.kvz
        else:
            use_kvz = gpu0.total_mib <= 8192 or args.ctx >= 8192

        est = estimate_memory(dims, hz=hz, ctx=args.ctx, kvz=use_kvz)
        experts_needed = est.experts_mib * 1.04

        # Host RAM budget (leave OS headroom without double-reserving).
        ram_reserve_mib = max(1536, min(4096, int(ram_total_mib * 0.13))) if ram_total_mib > 0 else 2048

        # Decide VRAM placement for embed / lm_head / kv on GPU 0.
        # First check with embed/head/kv all in VRAM.
        embed_host = False
        head_host = False
        kv_host = False

        base_all = est.shared_mib + est.embed_mib + est.head_mib + est.kv_mib
        if base_all + vram_reserve_mib > gpu0.free_mib:
            embed_host = True
            base_no_embed = est.shared_mib + est.head_mib + est.kv_mib
            if base_no_embed + vram_reserve_mib > gpu0.free_mib:
                head_host = True
                base_no_head = est.shared_mib + est.kv_mib
                if base_no_head + vram_reserve_mib > gpu0.free_mib:
                    kv_host = True

        # Helper to compute active GPU 0 base VRAM and usable host RAM for given flags.
        def calc_budgets(eh: bool, hh: bool, kh: bool) -> tuple[int, int]:
            base_vram = est.shared_mib + (0.0 if eh else est.embed_mib) + (0.0 if hh else est.head_mib) + (0.0 if kh else est.kv_mib)
            vram_exp = max(0, int(gpu0.free_mib - base_vram - vram_reserve_mib))
            host_extra = (est.head_mib if hh else 0.0) + (est.kv_mib if kh else 0.0)
            usable = max(0, int(ram_avail_mib - ram_reserve_mib - host_extra))
            return vram_exp, usable

        vram_for_experts, usable_ram = calc_budgets(embed_host, head_host, kv_host)

        # Sum expert VRAM across all GPUs if multi-GPU might be needed.
        # For non-0 GPUs, approximate their shared-weight share roughly proportionally.
        def total_multi_gpu_expert_vram() -> int:
            if len(gpus) < 2:
                return vram_for_experts
            per_stage_shared = est.shared_mib / len(gpus) + 256.0
            total = 0
            for idx, g in enumerate(gpus):
                r = 448 if g.total_mib <= 6144 else 1024
                if idx == 0:
                    stage_base = per_stage_shared + (0.0 if embed_host else est.embed_mib) + est.kv_mib / len(gpus)
                elif idx == len(gpus) - 1:
                    stage_base = per_stage_shared + (0.0 if head_host else est.head_mib) + est.kv_mib / len(gpus)
                else:
                    stage_base = per_stage_shared + est.kv_mib / len(gpus)
                total += max(0, int(g.free_mib - stage_base - r))
            return total

        multi_gpu = False
        chosen_mode = args.mode
        if chosen_mode == "auto":
            if vram_for_experts + usable_ram >= experts_needed:
                chosen_mode = "ram"
            elif len(gpus) >= 2 and args.dflash is None and total_multi_gpu_expert_vram() + usable_ram >= experts_needed:
                chosen_mode = "ram"
                multi_gpu = True
            else:
                chosen_mode = "ssd"
        elif chosen_mode == "ram" and len(gpus) >= 2 and args.dflash is None and vram_for_experts + usable_ram < experts_needed:
            if total_multi_gpu_expert_vram() + usable_ram >= experts_needed:
                multi_gpu = True

        # In SSD mode, keep lm_head in VRAM whenever it fits: offloading lm_head
        # (~708 MiB) over PCIe every token costs ~2.5-3 tok/s, far more than the
        # extra AMAF_Q4_SSD_VRAM slots it frees. Only offload embed_tokens (one row/token).
        if chosen_mode == "ssd" and gpu0.total_mib <= 6144 and not embed_host:
            embed_host = True
            vram_for_experts, usable_ram = calc_budgets(embed_host, head_host, kv_host)
        # Long contexts: the KV cache goes to host RAM before lm_head does. A token reads only the
        # rows it attends to (about 2000 tokens), lm_head it reads whole.
        if chosen_mode == "ssd" and est.kv_mib > KV_HOST_MIB:
            kv_host = True
            in_vram = index_mib(dims, args.ctx) + 64  # and buffers for the rows in use
            head_host = est.shared_mib + est.head_mib + in_vram + vram_reserve_mib + MIN_SSD_VRAM_MIB > gpu0.free_mib
            vram_for_experts, usable_ram = calc_budgets(embed_host, head_host, kv_host)
            vram_for_experts = max(0, int(vram_for_experts - in_vram))
        if head_host:
            notes.append(
                "warning: offloading lm_head to host RAM (AMAF_Q4_HEAD_HOST=1) because VRAM is too tight; "
                "this reads lm_head over PCIe every token and significantly reduces decode speed"
            )

        if hz:
            cli_flags.append("--hz")
        if use_kvz:
            cli_flags.append("--kvz")
        cli_flags += ["--ctx", str(args.ctx)]
        if kv_host:
            cli_flags.append("--kv-host")

        if embed_host:
            env_overrides["AMAF_Q4_EMBED_HOST"] = "1"
        if head_host:
            env_overrides["AMAF_Q4_HEAD_HOST"] = "1"

        use_spec = False
        if chosen_mode == "ram":
            if multi_gpu:
                mode_label = f"cuda ram+vram ({len(gpus)} GPUs)"
                gpu_ids = ",".join(str(g.index) for g in gpus)
                cli_flags += ["--gpus", gpu_ids, "--expert-cache", "--reserve", str(vram_reserve_mib)]
                if args.spec is True:
                    notes.append("--spec is not supported with --gpus; disabling --spec")
            else:
                mode_label = "cuda ram+vram (1 GPU)"
                if vram_for_experts >= 256:
                    cli_flags += ["--expert-cache", "--reserve", str(vram_reserve_mib)]
                else:
                    cli_flags += ["--reserve", str(vram_reserve_mib)]
                if args.dflash is not None:
                    cli_flags += ["--dflash", str(args.dflash)]
                    use_spec = True
                    notes.append("--dflash implies --spec")
                elif args.spec is not False:
                    cli_flags.append("--spec")
                    use_spec = True
            if vram_for_experts + usable_ram < experts_needed and not multi_gpu:
                notes.append(
                    f"warning: experts (~{est.experts_mib:.0f} MiB) exceed estimated VRAM+RAM budget "
                    f"({vram_for_experts + usable_ram} MiB); may hit swap or OOM"
                )
        else:
            mode_label = "cuda ssd-streaming (1 GPU)"
            env_overrides["AMAF_Q4_SSD"] = str(experts_path)

            if args.ssd_ram is not None:
                ssd_ram_mib = max(64, args.ssd_ram)
            else:
                cap = min(usable_ram, int(ram_total_mib * 0.55), int(est.experts_mib)) if ram_total_mib > 0 else int(est.experts_mib)
                if est.experts_mib < 512:
                    ssd_ram_mib = max(64, int(est.experts_mib))
                else:
                    ssd_ram_mib = max(512, round_down(cap, 256))
            env_overrides["AMAF_Q4_SSD_RAM"] = str(ssd_ram_mib)

            if args.ssd_vram is not None:
                ssd_vram_mib = max(0, args.ssd_vram)
            else:
                ssd_vram_mib = round_down(vram_for_experts, 32) if vram_for_experts >= 128 else 0
            if ssd_vram_mib > 0:
                env_overrides["AMAF_Q4_SSD_VRAM"] = str(ssd_vram_mib)

            if args.spec is True:
                notes.append("--spec is not supported with AMAF_Q4_SSD; skipping --spec")
            if args.dflash is not None:
                notes.append("--dflash is not supported with AMAF_Q4_SSD; skipping --dflash")
            if not experts_path.exists():
                disk_free = free_disk_mib(experts_path)
                if disk_free is not None and disk_free < est.experts_mib * 1.05:
                    notes.append(
                        f"warning: {experts_path} does not exist yet and free disk space "
                        f"({disk_free} MiB) < needed (~{int(est.experts_mib * 1.05)} MiB)"
                    )
                else:
                    notes.append(f"{experts_path} will be created automatically on first run")
            if not flag_present(extra, "--reserve"):
                cli_flags += ["--reserve", str(vram_reserve_mib)]

        # Respect existing AMAF_* env vars from the caller.
        for key in list(env_overrides):
            if key in os.environ:
                notes.append(f"keeping existing env {key}={os.environ[key]} (auto wanted {env_overrides[key]})")
                env_overrides[key] = os.environ[key]

    elif backend in ("vulkan", "metal"):
        mode_label = backend
        cli_flags += ["--backend", backend]
        if hz:
            cli_flags.append("--hz")
        cli_flags += ["--ctx", str(args.ctx)]
        cli_flags.append("--expert-cache")

        if args.dflash is not None and backend == "metal":
            notes.append("--dflash is not supported on Metal; skipping --dflash")
            dflash = None
        else:
            dflash = args.dflash

        # vkq4.rs: --spec and --kvz cannot be combined on Vulkan.
        if dflash is not None:
            if args.kvz is True:
                notes.append("--dflash requires --kvz off; disabling --kvz")
            use_kvz = False
            cli_flags += ["--dflash", str(dflash)]
        elif args.kvz is True:
            use_kvz = True
            cli_flags.append("--kvz")
            if args.spec is True:
                notes.append(f"--spec cannot be combined with --kvz on {backend}; skipping --spec")
        elif args.kvz is False:
            use_kvz = False
            if args.spec is not False:
                cli_flags.append("--spec")
        elif args.ctx >= 16384:
            use_kvz = True
            cli_flags.append("--kvz")
        else:
            use_kvz = False
            if args.spec is not False:
                cli_flags.append("--spec")

        est = estimate_memory(dims, hz=hz, ctx=args.ctx, kvz=use_kvz)
        if args.mode == "ssd":
            notes.append(f"SSD streaming is CUDA-only; running {backend} with experts in RAM")
        if ram_total_mib > 0 and ram_avail_mib < est.experts_mib:
            notes.append(
                f"warning: available RAM ({ram_avail_mib} MiB) < experts (~{est.experts_mib:.0f} MiB); "
                f"SSD streaming is CUDA-only"
            )
    else:
        mode_label = "cpu (candle reference)"
        cli_flags += ["--engine", "candle", "--cpu", "--ctx", str(args.ctx)]
        est = estimate_memory(dims, hz=False, ctx=args.ctx, kvz=False)
        notes.append("warning: no GPU backend selected; falling back to slow CPU reference engine")

    # Forward extra args and sensible defaults for amafloat-run
    forwarded = list(extra)
    if not args.serve:
        no_chat = "--no-chat" in forwarded
        if no_chat:
            forwarded = [arg for arg in forwarded if arg != "--no-chat"]
        non_interactive = ("--interactive", "--prompt", "--ppl", "--dump-logits", "--ref-logits", "--profile")
        if not flag_present(forwarded, *non_interactive):
            forwarded.append("--interactive")
        elif flag_present(forwarded, "--prompt") and not no_chat and not flag_present(forwarded, "--chat"):
            forwarded.append("--chat")

    full_cmd = [str(bin_path), *cli_flags, *forwarded]

    # Print summary
    print("=== AmaFloat Qwen4 Auto-Launcher ===")
    print(f"model    : {model_dir} ({dims.model_type}, {dims.nl}L, {dims.ne}E top-{dims.topk}, ctx={args.ctx})")
    print(f"mode     : {mode_label}")
    if backend == "cuda":
        gpu_desc = ", ".join(f"[{g.index}] {g.name} ({g.free_mib}/{g.total_mib} MiB free)" for g in gpus)
        print(f"gpus     : {gpu_desc}")
    if ram_total_mib > 0:
        print(f"host RAM : {ram_avail_mib} / {ram_total_mib} MiB available")
    print(
        f"estimate : shared={est.shared_mib:.0f} MiB, embed={est.embed_mib:.0f} MiB, "
        f"head={est.head_mib:.0f} MiB, kv={est.kv_mib:.0f} MiB, experts={est.experts_mib:.0f} MiB "
        f"({'hz' if hz else 'bf16'})"
    )
    if env_overrides:
        print("env      : " + " ".join(f"{k}={shlex.quote(v)}" for k, v in env_overrides.items()))
    print("command  : " + " ".join(shlex.quote(c) for c in full_cmd))
    for note in notes:
        print(f"note     : {note}")

    if args.dry_run:
        return 0

    if not bin_path.is_file():
        if args.no_build or args.binary is not None:
            print(f"error: binary not found: {bin_path}", file=sys.stderr)
            return 1
        bcmd = build_command(bin_name, backend)
        print("building : " + " ".join(shlex.quote(c) for c in bcmd))
        res = subprocess.run(bcmd, cwd=root)
        if res.returncode != 0:
            return res.returncode

    env = os.environ.copy()
    env.update(env_overrides)
    try:
        os.execvpe(full_cmd[0], full_cmd, env)
    except OSError as e:
        print(f"error: failed to exec {full_cmd[0]}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
