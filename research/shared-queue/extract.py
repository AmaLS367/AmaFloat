"""GEMV matrices (fused as the megakernel fuses them) of a safetensors model -> OUT/NAME.bin: int32 n, k, then n x k bf16.
python extract.py MODEL.safetensors OUT PREFIX LAYER,LAYER,... [embed]"""
import json, struct, sys
import numpy as np
path, out, pre, layers = sys.argv[1:5]
with open(path, "rb") as f:
    hl = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(hl))
mm = np.memmap(path, np.uint8, "r", 8 + hl)
def save(name, parts):
    shapes = [hdr[p] for p in parts]
    assert all(s["dtype"] == "BF16" for s in shapes)
    with open(f"{out}/{name}.bin", "wb") as f:
        f.write(struct.pack("<ii", sum(s["shape"][0] for s in shapes), shapes[0]["shape"][1]))
        for s in shapes: a, b = s["data_offsets"]; f.write(mm[a:b])
for l in map(int, layers.split(",")):
    p = f"{pre}layers.{l}."
    if p + "self_attn.q_proj.weight" in hdr:
        save(f"L{l:02}_a_qkv", [p + f"self_attn.{x}_proj.weight" for x in "qkv"]); save(f"L{l:02}_b_o", [p + "self_attn.o_proj.weight"])
    save(f"L{l:02}_c_gateup", [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"]); save(f"L{l:02}_d_down", [p + "mlp.down_proj.weight"])
if "embed" in sys.argv: save("embed", [pre + "embed_tokens.weight"])
