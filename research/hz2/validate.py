"""Single-GPU HZ v1/v2 validation. Only time runs without trace downloads."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import time


def sample():
    raw = subprocess.check_output([
        "nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,clocks.mem",
        "--format=csv,noheader,nounits"], text=True)
    if len(raw.splitlines()) != 1:
        raise RuntimeError("Use one physical GPU for this protocol")
    values = list(map(float, raw.split(",")))
    if len(values) != 3 or not all(map(math.isfinite, values)):
        raise RuntimeError(f"invalid GPU telemetry {raw!r}")
    return values


def metrics(text):
    patterns = {
        "load_s": r"^load: ([\d.]+)s",
        "weights_mib": r"^GEMV weights in VRAM: ([\d.]+)",
        "prefill": r"^prefill: .*?\(([\d.]+) tok/s",
        "decode": r"^decode : .*?\(([\d.]+) tok/s",
        "vram_mib": r"^VRAM +: ([\d.]+) MiB",
    }
    return {k: float(re.search(p, text, re.M)[1]) for k, p in patterns.items()}


def summary(pairs):
    rng = random.Random(3050)
    for key in pairs[0][0]:
        a, b = zip(*[(x[key], y[key]) for x, y in pairs])
        changes = [100 * (y / x - 1) for x, y in zip(a, b)]
        boot = sorted(statistics.mean(rng.choices(changes, k=len(changes))) for _ in range(10000))
        print(f"{key}: {statistics.mean(a):.3f} -> {statistics.mean(b):.3f}, "
              f"paired {statistics.mean(changes):+.3f}% (95% bootstrap {boot[250]:+.3f}..{boot[9749]:+.3f}%)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--require-packed", action="store_true")
    p.add_argument("--require-sandwich", action="store_true")
    p.add_argument("--runner", default="target/release/amafloat-run")
    p.add_argument("--pairs", type=int, default=12)
    p.add_argument("--start", type=int, default=55)
    p.add_argument("--ceiling", type=int, default=78)
    p.add_argument("--anchors", action="store_true")
    p.add_argument("--kvz", action="store_true")
    p.add_argument("--require-split", action="store_true")
    p.add_argument("--require-anyk", action="store_true")
    args = p.parse_args()
    if args.pairs < 4 or args.pairs % 2:
        p.error("use an even number of pairs >= 4")
    sample()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "gpu.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
    configs = {k: v for k, v in os.environ.items() if k.startswith("AMAF_HZ") and k not in ("AMAF_HZ2", "AMAF_HZ2_ANCHORS")}
    (args.out / "config.json").write_text(json.dumps([vars(args), configs], default=str))
    config = json.loads((Path(args.model) / "config.json").read_text())
    vocab = config.get("text_config", config)["vocab_size"]
    short = "The capital of France is"
    long = "A lossless code preserves every bit. " * 128

    def run(name, version, prompt, trace, start=args.start):
        env = dict(os.environ, AMAF_HZ_STATS="1", AMAF_HZ2=str(version-1),
                   AMAF_HZ2_ANCHORS=str(int(args.anchors and version == 2)))
        env.pop("AMAF_MEGA_PTX", None)
        env["AMAF_PREFILL"] = "1"
        cmd = [args.runner, "--model", args.model, "--hz", "--ctx", "4096",
               "--prompt", prompt, "--max-tokens", "17" if trace else "401", "--ignore-eos"]
        if args.weights:
            cmd.extend(["--weights", str(args.weights)])
        if args.kvz:
            cmd.append("--kvz")
        binary = args.out / f"{name}.bin"
        if trace:
            cmd.extend(["--dump-trace", str(binary)])
        deadline = time.monotonic() + 300
        while (first := sample())[0] > start:
            if time.monotonic() > deadline:
                raise RuntimeError("GPU failed to cool within five minutes")
            time.sleep(2 if first[0] - start < 2 else 6)
        samples = [first]
        log = args.out / f"{name}.log"
        with log.open("w") as dst:
            with subprocess.Popen(cmd, env=env, stdout=dst, stderr=subprocess.STDOUT) as proc:
                while proc.poll() is None:
                    time.sleep(0.5)
                    samples.append(sample())
                if proc.returncode:
                    raise RuntimeError(f"runner failed, see {log}")
        text = log.read_text()
        if not re.search(rf"^mega_hz{'2' if version == 2 else ''}(?:_\w+)?: shared bytes", text, re.M):
            raise RuntimeError(f"unexpected kernel, see {log}")
        kernel = re.search(r"^mega_hz\w*", text, re.M)[0]
        if kernel.endswith("_kvz") != args.kvz or "batched prefill off" in text:
            raise RuntimeError(f"unexpected KVZ or prefill fallback, see {log}")
        if args.require_packed and "_pk" not in kernel:
            raise RuntimeError("packed SwiGLU was not exercised")
        if args.require_sandwich and "_sw" not in kernel:
            raise RuntimeError("sandwich kernel was not exercised")
        if args.require_split and not re.search(r"split_ops=[1-9]", text):
            raise RuntimeError("no split operation")
        if args.require_anyk and not re.search(r"^mega_hz2?_anyk", text, re.M):
            raise RuntimeError("native K kernel was not exercised")
        if args.anchors and version == 2 and "HZ2 packed anchors:" not in text:
            raise RuntimeError("compact anchors were not exercised")
        result = {"samples_C_SM_MHz_MEM_MHz": samples}
        if trace:
            data = binary.read_bytes()
            if len(data) != 17 * (vocab + 1) * 4:
                raise RuntimeError("invalid trace")
            result["sha256"] = hashlib.sha256(data).hexdigest()
        else:
            result["metrics"] = metrics(text)
        (args.out / f"{name}.json").write_text(json.dumps(result))
        if max(s[0] for s in samples) > args.ceiling:
            raise RuntimeError(f"{name} exceeded thermal ceiling")
        return result

    for i, prompt in enumerate([short, long]):
        a, b = [run(f"trace{i}-v{v}", v, prompt, True) for v in (1, 2)]
        if a["sha256"] != b["sha256"]:
            raise RuntimeError(f"token/logit mismatch for prompt {i}")
    pairs = []
    for i in range(args.pairs):
        runs = {}
        start = args.start
        for v in ((1, 2) if i % 2 == 0 else (2, 1)):
            runs[v] = run(f"pair{i:02}-v{v}", v, long, False, start)
            start = min(start, runs[v]["samples_C_SM_MHz_MEM_MHz"][0][0] + 2)
        a, b = runs[1], runs[2]
        if abs(a["samples_C_SM_MHz_MEM_MHz"][0][0] - b["samples_C_SM_MHz_MEM_MHz"][0][0]) > 2:
            raise RuntimeError(f"pair {i} starts differ by >2 C")
        pairs.append((a["metrics"], b["metrics"]))
    summary(pairs)


if __name__ == "__main__":
    main()
