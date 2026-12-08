#!/usr/bin/env python3
"""Generate compact benchmark SVGs from docs/benchmark-details.md.

Python 3 standard library only. Run: python3 scripts/render_benchmarks.py
Tables are the source of truth. This script does not run benchmarks.
"""
from pathlib import Path
from html import escape
import re
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'docs/benchmark-details.md'
ASSETS = ROOT / 'docs/assets'
BF, HZ = '#7d8794', '#19b6a2'

def table(text, header):
    body = text.split(header+'\n',1)[1].split('\n\n',1)[0]
    return [[c.strip().replace('**','') for c in line.strip('|').split('|')]
            for line in body.splitlines()[1:] if line.startswith('|')]

def number(value):
    return float(re.search(r'\d+(?:\.\d+)?',value).group())

class Chart:
    def __init__(self,title,subtitle,height):
        self.parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="{height}" viewBox="0 0 1440 {height}" role="img" aria-labelledby="title desc">',
                    f'<title id="title">{escape(title)}</title><desc id="desc">{escape(subtitle)}. All axes start at zero. Exact values appear beside bars.</desc>',
                    f'<rect width="1440" height="{height}" fill="#0d1117"/>',
                    '<g font-family="DejaVu Sans, Arial, sans-serif">']
        self.text(30,40,title,26,bold=True)
        self.text(30,69,subtitle,17,color='#a3adba')
    def text(self,x,y,value,size=17,color='#e6edf3',bold=False,anchor='start'):
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(value))}</text>')
    def rect(self,x,y,w,h,color,**attrs):
        extra=' '.join(f'{k.replace("_","-")}="{escape(str(v))}"' for k,v in attrs.items())
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w:.6f}" height="{h}" rx="2" fill="{color}" {extra}/>')
    def panel(self,x,title,rows,limit,ticks,step=55,y=145):
        self.text(x,y-35,title,20,bold=True)
        left=x+202; width=390; bottom=y+len(rows)*step
        for tick in ticks:
            tx=left+tick/limit*width
            self.parts.append(f'<line x1="{tx}" y1="{y-11}" x2="{tx}" y2="{bottom-7}" stroke="#27303b"/>')
            self.text(tx,bottom+17,tick,15,color='#a3adba',anchor='middle')
        for i,(name,series) in enumerate(rows):
            yy=y+i*step
            self.text(left-14,yy+22,name,17,anchor='end')
            for j,(value,label,color) in enumerate(series):
                assert 0<=value<=limit
                w=value/limit*width
                self.rect(left,yy+j*23,w,17,color,data_value=value,data_limit=limit,data_plot_width=width)
                self.text(left+w+7,yy+j*23+14,label,16)
    def save(self,name,footer,height):
        self.text(30,height-19,footer,16,color='#a3adba')
        self.parts+=['</g></svg>']
        content='\n'.join(self.parts)+'\n'
        ET.fromstring(content)
        ASSETS.mkdir(parents=True,exist_ok=True)
        (ASSETS/name).write_text(content)

def render():
    text=SOURCE.read_text()
    memory=table(text,'| Model | BF16 · MiB | `--hz` · MiB | Saved · MiB |')
    speed=table(text,'| Model | BF16 · tok/s | `--hz` · tok/s | Change |')
    def paired(rows,decimals):
        return [(r[0],[(number(r[1]),f'{number(r[1]):.{decimals}f}',BF),(number(r[2]),f'{number(r[2]):.{decimals}f}',HZ)]) for r in rows if re.match(r'^\d',r[1])]
    c=Chart('RTX 3050 Laptop · BF16 vs AmaFloat','4 GB · batch 1 · greedy · 400 tokens · gray: BF16 · teal: AmaFloat --hz',480)
    c.panel(28,'Total GPU memory · MiB · lower is better',paired(memory,0),4000,[0,1000,2000,3000,4000])
    c.panel(740,'Decode · tokens/s · higher is better',paired(speed,1),220,[0,50,100,150,200])
    c.save('rtx-3050-benchmarks.svg','Three interleaved rounds. Five measured BF16 baselines; Gemma fit and host-RAM notes are in the report.',480)
    t4=table(text,'| Model | BF16 | `--hz` · total MiB | `--hz` · tok/s |')
    def single(col):
        return [(r[0].replace('-Instruct',''),[(number(r[col]),str(number(r[col])).removesuffix('.0'),HZ)]) for r in t4]
    c=Chart('Tesla T4 · AmaFloat capacity results','15360 MiB available · BF16 runs do not fit · no BF16 speedup implied',350)
    c.panel(28,'Total GPU memory · MiB',single(2),15000,[0,5000,10000,15000],step=48)
    c.panel(740,'Decode · tokens/s',single(3),20,[0,5,10,15,20],step=48)
    c.save('t4-benchmarks.svg','7B and 8B: three runs. 9B: one run. Small-model T4 slowdown and load-time caveats remain in the report.',350)
    disk=table(text,'| Model | `.safetensors` | `.amaf` | Ratio | `verify` decode |')
    large=table(text,'| Model | `.safetensors` · GB | `.amaf` · GB | Space remaining |')
    def diskrows(rows,large=False):
        return [(r[0].replace('-Instruct',''),[(100,r[1]+(' GB' if large else ''),BF),(number(r[3]),r[2]+(' GB' if large else ''),HZ)]) for r in rows]
    c=Chart('Checkpoint storage · about 33% smaller','Each original file = 100% · gray: original · teal: AmaFloat · labels show exact file sizes',540)
    c.panel(28,'Smaller checkpoints · % of original',diskrows(disk),140,[0,25,50,75,100],step=55)
    c.panel(740,'Larger checkpoints · % of original',diskrows(large,True),140,[0,25,50,75,100],step=55)
    c.save('checkpoint-sizes.svg','Bars are normalized per checkpoint, not absolute sizes. AmaFloat uses 67.0–67.7% of original space. Byte-verified.',540)
    print('Rendered 3 compact SVG charts from benchmark-details.md.')

if __name__=='__main__':
    render()
