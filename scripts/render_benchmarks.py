#!/usr/bin/env python3
"""Render the benchmark charts in docs/assets/ from docs/assets/benchmarks.json.

Python 3 standard library only. Run: python3 scripts/render_benchmarks.py
Every chart is written twice, *-light.svg and *-dark.svg, for GitHub's two themes.
The numbers are also written out as tables in the docs; update both together.
This script runs no benchmarks.

    python3 scripts/render_benchmarks.py --check

changes nothing and fails (exit 1) when a committed SVG differs from what the JSON renders to, or
when a number in the JSON is missing from the doc whose tables it charts. CI runs it on every push.
"""
import json
import re
import sys
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"
DATA = ASSETS / "benchmarks.json"

THEMES = {
    "light": dict(text="#1f2328", muted="#59636e", grid="#d1d9e0", base="#8c959f", hz="#0f9d8a"),
    "dark": dict(text="#e6edf3", muted="#9198a1", grid="#30363d", base="#768390", hz="#19b6a2"),
}
WIDTH = 1440
# Which doc's tables hold the numbers of each dataset in benchmarks.json.
DOCS = {"rtx3050": "model-benchmarks.md", "t4": "model-benchmarks.md",
        "qwen4": "model-benchmarks.md", "eightbit": "varbit-and-8bit.md",
        "diffusion": "diffusion.md", "rtx5080": "community-benchmarks.md",
        "oldgpu": "older-gpus.md", "qwen4laptop": "big-models-laptop.md",
        "speech": "speech.md"}
OUTPUT = {}  # file name -> SVG text, filled by Chart.save


class Chart:
    def __init__(self, theme, title, subtitle, height):
        self.c = THEMES[theme]
        self.height = height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
            f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>'
            f'<desc id="desc">{escape(subtitle)}. All axes start at zero; exact values are printed beside the bars.</desc>',
            '<g font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Noto Sans, Helvetica, Arial, sans-serif">',
        ]
        self.text(30, 40, title, 28, bold=True)
        self.text(30, 70, subtitle, 19, color=self.c["muted"])

    def text(self, x, y, value, size=19, color=None, bold=False, anchor="start"):
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color or self.c["text"]}" '
            f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    def panel(self, x, title, rows, limit, ticks, label_w=200, width=400, step=64, y=160, card=None):
        """rows: [(name, [(value or None, label, is_hz), ...]), ...]; card: (value, name) of a dashed line."""
        self.text(x, y - 38, title, 22, bold=True)
        left = x + label_w
        bottom = y + len(rows) * step - 10
        for tick in ticks:
            tx = left + tick / limit * width
            self.parts.append(f'<line x1="{tx:.1f}" y1="{y - 12}" x2="{tx:.1f}" y2="{bottom}" stroke="{self.c["grid"]}"/>')
            self.text(tx, bottom + 24, f"{tick:,}".replace(",", " "), 17, color=self.c["muted"], anchor="middle")
        if card:
            tx = left + card[0] / limit * width
            self.parts.append(f'<line x1="{tx:.1f}" y1="{y - 12}" x2="{tx:.1f}" y2="{bottom}" stroke="{self.c["text"]}" stroke-width="2" stroke-dasharray="6 5"/>')
            self.text(tx, y - 17, card[1], 17, bold=True, anchor="middle")
        for i, (name, series) in enumerate(rows):
            yy = y + i * step
            bar_h = 20 if len(series) > 1 else 24
            self.text(left - 14, yy + (25 if len(series) > 1 else 18), name, 19, anchor="end")
            for j, (value, label, is_hz) in enumerate(series):
                by = yy + j * 27
                if value is None:
                    self.text(left + 8, by + 16, label, 18, color=self.c["muted"])
                    continue
                assert 0 <= value <= limit, (name, value, limit)
                w = value / limit * width
                color = self.c["hz"] if is_hz else self.c["base"]
                self.parts.append(f'<rect x="{left}" y="{by}" width="{w:.2f}" height="{bar_h}" rx="3" fill="{color}"/>')
                if card:  # inside the bar, clear of the dashed line
                    self.text(left + w - 8, by + bar_h - 4, label, 17, color="#ffffff", bold=True, anchor="end")
                else:
                    self.text(left + w + 8, by + bar_h - 4, label, 18, bold=is_hz)

    def save(self, name):
        self.parts.append("</g></svg>")
        content = "\n".join(self.parts) + "\n"
        ET.fromstring(content)  # well-formed
        OUTPUT[name] = content


def fmt(v, d):
    return f"{v:,.{d}f}".replace(",", " ")


def render(theme):
    data = json.loads(DATA.read_text())
    sfx = f"-{theme}.svg"

    rtx = data["rtx3050"]
    def pair(a, b, d, missing):
        return [(r["model"], [(r[a], fmt(r[a], d) if r[a] is not None else missing, False),
                              (r[b], fmt(r[b], d), True)]) for r in rtx]
    c = Chart(theme, "RTX 3050 Laptop 4 GB · BF16 vs AmaFloat --hz",
              "batch 1 · greedy · 400 tokens · mean of 3 interleaved rounds · gray: BF16 · teal: --hz", 585)
    c.panel(30, "Total VRAM, MiB · lower is better", pair("bf16_vram", "hz_vram", 0, "BF16 does not fit"),
            4000, [0, 1000, 2000, 3000, 4000])
    c.panel(750, "Decode, tok/s · higher is better", pair("bf16_tps", "hz_tps", 1, "BF16 does not fit"),
            220, [0, 50, 100, 150, 200])
    c.save("rtx-3050-benchmarks" + sfx)

    t4 = data["t4"]
    c = Chart(theme, "Tesla T4 16 GB · 7–9B models with AmaFloat --hz",
              "15360 MiB on the card · the BF16 runs of all three models run out of memory", 380)
    c.panel(30, "Total VRAM, MiB", [(r["model"], [(r["hz_vram"], fmt(r["hz_vram"], 0), True)]) for r in t4],
            16000, [0, 4000, 8000, 12000, 16000], step=56)
    c.panel(750, "Decode, tok/s", [(r["model"], [(r["hz_tps"], fmt(r["hz_tps"], 1), True)]) for r in t4],
            20, [0, 5, 10, 15, 20], step=56)
    c.save("t4-benchmarks" + sfx)

    q4 = data["qwen4"]
    c = Chart(theme, "Qwen4-35B-A3B on an L40S · routed experts split between VRAM and host RAM",
              "batch 1 · greedy · 400 tokens · gray: BF16 · teal: --hz · “5090 budget” = 24000 MiB for experts", 430)
    c.panel(30, "Experts in host RAM, MiB · lower is better",
            [(r["variant"], [(r["host_ram"], fmt(r["host_ram"], 0), r["hz"])]) for r in q4],
            50000, [0, 25000, 50000], label_w=270, width=330, step=56)
    c.panel(750, "Decode, tok/s · higher is better",
            [(r["variant"], [(r["tps"], fmt(r["tps"], 1), r["hz"])]) for r in q4],
            50, [0, 10, 20, 30, 40, 50], label_w=270, width=330, step=56)
    c.save("qwen4-benchmarks" + sfx)

    lap = data["qwen4laptop"]
    c = Chart(theme, "Qwen4-35B-A3B on an RTX 3050 Laptop 4 GB · experts streamed from the SSD",
              "--hz · context 1024 · 8000 MiB of RAM for experts · each step adds to the one above", 470)
    c.panel(30, "Decode, tok/s · higher is better",
            [(r["stage"], [(r["tps"], fmt(r["tps"], 2), True)]) for r in lap],
            8, [0, 2, 4, 6, 8], label_w=300, width=1000, step=52)
    c.save("qwen4-laptop-benchmarks" + sfx)

    eb = data["eightbit"]
    c = Chart(theme, "Qwen3.5-0.8B on an RTX 3050 · BF16, FP8 and INT8, plain vs --hz",
              "greedy · 64 tokens · BF16: megakernel, 8-bit: per-op graph · gray: plain · teal: AmaFloat --hz", 530)
    c.panel(30, "GEMV weights in VRAM, MiB · lower is better",
            [(r["mode"], [(r["gemv"], fmt(r["gemv"], 1), r["hz"])]) for r in eb],
            1600, [0, 400, 800, 1200, 1600], label_w=200, width=400, step=56)
    c.panel(750, "Decode, tok/s · higher is better",
            [(r["mode"], [(r["tps"], fmt(r["tps"], 2), r["hz"])]) for r in eb],
            200, [0, 50, 100, 150, 200], label_w=200, width=400, step=56)
    c.save("8bit-benchmarks" + sfx)

    df = data["diffusion"]
    def dpair(a, b):
        return [(r["model"], [(r[a], fmt(r[a], 0), False), (r[b], fmt(r[b], 0), True)]) for r in df]
    c = Chart(theme, "Diffusion models on an RTX 3050 4 GB · BF16 vs AmaFloat",
              "bit-identical latents · gray: BF16 · teal: AmaFloat, fully compressed", 330)
    c.panel(30, "Denoiser weights in VRAM, MiB · lower is better", dpair("bf16_weights", "amaf_weights"),
            4000, [0, 1000, 2000, 3000, 4000], label_w=250, width=380)
    c.panel(750, "Peak VRAM while generating, MiB · lower is better", dpair("bf16_peak", "amaf_peak"),
            4000, [0, 1000, 2000, 3000, 4000], label_w=250, width=380)
    c.save("diffusion-benchmarks" + sfx)

    sp = data["speech"]
    def spair(a, b, d):
        return [(r["model"], [(r[a], fmt(r[a], d) if r[a] is not None else "BF16 does not fit", False),
                              (r[b], fmt(r[b], d), True)]) for r in sp]
    c = Chart(theme, "Qwen3-TTS on an RTX 3050 Laptop 4 GB · BF16 vs AmaFloat --hz",
              "text to speech through amafloat-serve · gray: BF16 · teal: --hz", 330)
    c.panel(30, "Weights in VRAM, MiB · lower is better", spair("bf16_weights", "hz_weights", 0),
            3000, [0, 1500, 3000])
    c.panel(750, "Speed, × real time (line: real time) · higher is better", spair("bf16_speed", "hz_speed", 1),
            4, [0, 1])
    c.save("speech-benchmarks" + sfx)

    r50 = data["rtx5080"]
    c = Chart(theme, "RTX 5080 16 GB (community) · BF16 vs AmaFloat --hz (4B–9B)",
              "Windows 11 · batch 1 · greedy · 400 tokens · gray: BF16 · teal: --hz · 8B–9B BF16 spills to host RAM", 585)
    c.panel(30, "Total VRAM, MiB · lower is better",
            [(r["model"], [(r["bf16_vram"], f"{fmt(r['bf16_vram'], 0)} (spills)" if r["spills"] else fmt(r["bf16_vram"], 0), False),
                           (r["hz_vram"], fmt(r["hz_vram"], 0), True)]) for r in r50],
            18000, [0, 4000, 8000, 12000, 16000], label_w=190, width=350)
    c.panel(750, "Decode, tok/s · higher is better",
            [(r["model"], [(r["bf16_tps"], fmt(r["bf16_tps"], 1), False),
                           (r["hz_tps"], f"{fmt(r['hz_tps'], 1)} ({r['delta']})", True)]) for r in r50],
            160, [0, 40, 80, 120, 160], label_w=190, width=360)
    c.save("rtx-5080-benchmarks" + sfx)

    old = data["oldgpu"]
    def opair(card):
        return [(r["model"], [(r["bf16_vram"], fmt(r["bf16_vram"], 0), False), (r["hz_vram"], fmt(r["hz_vram"], 0), True)])
                for r in old if r["card"] == card]
    c = Chart(theme, "What fits on an older card · BF16 vs AmaFloat --hz",
              "total VRAM, MiB · lower is better · gray: BF16 · teal: --hz · measured on an RTX 3050 and a T4", 400)
    c.panel(30, "GTX 1060 3 GB", opair("3 GB"), 4000, [0, 1000, 2000, 3000, 4000], width=390, card=(3072, "3 GB"))
    c.panel(750, "GTX 1070 / 1080 8 GB", opair("8 GB"), 10000, [0, 2500, 5000, 7500, 10000], width=390, card=(8192, "8 GB"))
    c.save("older-gpus-vram" + sfx)


def missing_from_docs(data):
    """Numbers of benchmarks.json, as written there, that the matching doc does not contain."""
    problems = []
    for key, doc in DOCS.items():
        text = (ROOT / "docs" / doc).read_text()
        for record in data[key]:
            for field, value in record.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                if not re.search(rf"(?<![\d.]){re.escape(repr(value))}0*(?![\d.])", text):
                    problems.append(f"docs/{doc}: {key} {record.get('model') or record.get('variant') or record.get('mode') or record.get('stage')}"
                                    f" {field} = {value!r} is not in the tables")
    return problems


def main(check):
    data = json.loads(DATA.read_text())
    for theme in THEMES:
        render(theme)
    if not check:
        ASSETS.mkdir(parents=True, exist_ok=True)
        for name, content in OUTPUT.items():
            (ASSETS / name).write_text(content)
        print(f"Rendered {len(OUTPUT)} charts into docs/assets/.")
        return 0
    problems = [f"docs/assets/{name} is stale: run python3 scripts/render_benchmarks.py"
                for name, content in OUTPUT.items()
                if not (ASSETS / name).exists() or (ASSETS / name).read_text() != content]
    problems += missing_from_docs(data)
    for p in problems:
        print(p, file=sys.stderr)
    print(f"{len(problems)} problem(s)" if problems else f"{len(OUTPUT)} charts and the doc tables match benchmarks.json")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv[1:]))
