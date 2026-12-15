# Parse gemv-bench hgc logs (gpu_hi.txt, gpu_e8.txt, gpu_hi_m2.txt) -> gpu_rows.json, then summarise with duckdb.
import re, json, os, subprocess
D = os.environ.get('AMAF_CTX_DIR', os.path.expanduser('~/.cache/amaf-ctx'))
H = re.compile(r'(\S+)\s+(\d+)x(\d+)\s+huff ratio\s+([\d.]+)% \(codes ([\d.]+) b/w, payload ([\d.]+)%\)')
C = re.compile(r'B=(\d+)\s+books=(\d+)\s+ratio\s+([\d.]+)% \(codes ([\d.]+) b/w, ids ([\d.]+) b/w, payload ([\d.]+)%\)\s+'
               r'bf16\s+([\d.]+)\s+huff\s+([\d.]+)\s+cb\s+([\d.]+) us\s+cb/huff x([\d.]+)\s+mism (\d+)')
rows = []
for run in ('hi', 'e8', 'hi_m2'):
    cur = model = None
    for l in open(f'{D}/gpu_{run}.txt'):
        if l.startswith('###'): model = l.split()[1]; continue
        if m := H.match(l):
            cur = dict(run=run, model=model, t=m[1], rows_=int(m[2]), kdim=int(m[3]), hr=float(m[4]), hpay=float(m[6])); continue
        if (m := C.search(l)) and cur:
            rows.append(dict(cur, B=int(m[1]), books=int(m[2]), r=float(m[3]), pay=float(m[6]), bf=float(m[7]), hu=float(m[8]), cb=float(m[9]), mism=int(m[11])))
json.dump(rows, open(f'{D}/gpu_rows.json', 'w'))
print(len(rows), 'configs, mismatches:', sum(r['mism'] for r in rows))
subprocess.run(['duckdb', '-c', f"""
create table g as select * from '{D}/gpu_rows.json';
select run, B, books, round(sum((hr-r)*rows_*kdim)/sum(rows_*kdim),3) d_ratio_pt, round(sum((hpay-pay)*rows_*kdim)/sum(rows_*kdim),3) d_payload_pt,
  round(sum(hu)/sum(cb),3) speed_vs_huff, round(sum(bf)/sum(cb),3) speed_vs_bf16 from g group by all order by run, B, books;
select run, round(sum((hr-hpay)*rows_*kdim)/sum(rows_*kdim),2) padding_pt, round(sum(bf)/sum(hu),3) huff_vs_bf16
from (select distinct run, model, t, rows_, kdim, hr, hpay, avg(bf) over w bf, avg(hu) over w hu from g window w as (partition by run, model, t)) group by run;
"""])
