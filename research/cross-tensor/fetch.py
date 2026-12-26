"""Fetch single tensors of a Hugging Face model by ranges into one safetensors file.
usage: fetch.py repo out.safetensors tensor..."""
import sys, json, struct, urllib.request as u
repo, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
url = lambda f: f"https://huggingface.co/{repo}/resolve/main/{f}"
def get(f, a, b): return u.urlopen(u.Request(url(f), headers={"Range": f"bytes={a}-{b-1}"})).read()
where = json.load(u.urlopen(url("model.safetensors.index.json")))["weight_map"]
head, data, at = {}, [], 0
for n in names:
    f = where[n]; k = struct.unpack("<Q", get(f, 0, 8))[0]; t = json.loads(get(f, 8, 8 + k))[n]
    a, b = t["data_offsets"]; data.append(get(f, 8 + k + a, 8 + k + b)); assert len(data[-1]) == b - a
    head[n] = {"dtype": t["dtype"], "shape": t["shape"], "data_offsets": [at, at + b - a]}; at += b - a
h = json.dumps(head).encode(); open(out, "wb").write(struct.pack("<Q", len(h)) + h + b"".join(data))
