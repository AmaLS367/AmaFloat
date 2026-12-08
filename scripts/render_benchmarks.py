#!/usr/bin/env python3
"""Render the RTX 3050 benchmark SVG from the Markdown summary tables.

Python 3 standard library only. Run from any directory:
    python3 scripts/render_benchmarks.py
The Markdown tables are the source of truth; no benchmark is run here.
"""
from pathlib import Path
from html import escape
import re
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / 'docs/model-benchmarks.md'
OUT = ROOT / 'docs/assets/rtx-3050-benchmarks.svg'

def table(text, header):
    body = text.split(header + '\n', 1)[1].split('\n\n', 1)[0]
    result = []
    for line in body.splitlines()[1:]:
        cells = [c.strip().replace('**', '') for c in line.strip('|').split('|')]
        if cells[1] in ('does not fit', '—'):
            continue  # No fabricated baseline for Gemma.
        result.append((cells[0], float(cells[1]), float(cells[2])))
    return result

def render():
    text = DOC.read_text()
    memory = table(text, '| Model | BF16 · MiB | `--hz` · MiB | Saved · MiB |')
    speed = table(text, '| Model | BF16 · tok/s | `--hz` · tok/s | Change |')
    assert len(memory) == len(speed) == 5
    assert [r[0] for r in memory] == [r[0] for r in speed]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="1190" viewBox="0 0 1440 1190" role="img" aria-labelledby="title desc">',
           '<title id="title">AmaFloat — RTX 3050 Laptop benchmarks</title>',
           '<desc id="desc">Original BF16 versus AmaFloat --hz. Two independent linear, zero-based charts: total GPU memory in MiB and decode throughput in tokens per second. Exact values appear beside every bar. Five models with measured BF16 baselines; Gemma excluded because BF16 does not fit.</desc>',
           '<rect width="1440" height="1190" fill="#0d1117"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif">']
    def label(x, y, value, size=17, color='#e6edf3', weight='400', anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')
    label(52, 65, 'AmaFloat · RTX 3050 Laptop', 36, weight='700')
    label(52, 103, '4 GB VRAM · batch 1 · greedy decode · 400 tokens', 19, '#919cab')
    for x, color, name in [(52, '#7d8794', 'Original BF16'), (280, '#19b6a2', 'AmaFloat --hz')]:
        svg.append(f'<rect x="{x}" y="133" width="22" height="14" rx="3" fill="{color}"/>')
        label(x+32, 146, name, 17)
    def panel(top, title, subtitle, rows, limit, step, unit, decimals):
        label(52, top, title, 25, weight='700')
        label(52, top+29, subtitle, 16, '#919cab')
        left=272; plot=1030; y0=top+66; bottom=y0+5*66
        for tick in range(0, limit+1, step):
            x=left+tick/limit*plot
            svg.append(f'<line x1="{x}" y1="{y0-12}" x2="{x}" y2="{bottom-7}" stroke="#27303b" stroke-width="1"/>')
            label(x, bottom+23, tick, 15, '#919cab', anchor='middle')
        for i,(name,bf,hz) in enumerate(rows):
            y=y0+i*66
            label(left-18,y+25,name,17,anchor='end')
            for j,(value,color) in enumerate([(bf,'#7d8794'),(hz,'#19b6a2')]):
                width=value/limit*plot
                assert 0 < width < plot
                svg.append(f'<rect data-model="{escape(name)}" data-value="{value}" x="{left}" y="{y+j*25}" width="{width:.5f}" height="19" rx="2" fill="{color}"/>')
                label(left+width+9,y+j*25+15,f'{value:.{decimals}f}',16)
        label(left+plot,bottom+49,unit,15,'#919cab',anchor='end')
    panel(211,'Total GPU memory','Lower is better · total VRAM, not weight memory alone',memory,3800,500,'MiB',0)
    panel(694,'Decode throughput','Higher is better · mean of 3 interleaved rounds',speed,220,50,'tokens/s',1)
    svg.append('<line x1="52" y1="1140" x2="1388" y2="1140" stroke="#27303b"/>')
    label(52,1170,'Measured on this configuration; not a universal speedup. Gemma: see separate fit and host-RAM notes.',15,'#919cab')
    svg.append('</g></svg>')
    output='\n'.join(svg)+'\n'
    ET.fromstring(output)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(output)
    print(f'Wrote {OUT}: 20 data bars, exact values from {DOC.name}')

if __name__ == '__main__':
    render()
