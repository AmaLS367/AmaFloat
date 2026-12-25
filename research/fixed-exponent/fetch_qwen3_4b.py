import json,struct,urllib.request as u
U="https://huggingface.co/Qwen/Qwen3-4B/resolve/main/model-00001-of-00003.safetensors"
def g(a,b): return u.urlopen(u.Request(U,headers={"Range":f"bytes={a}-{b-1}"}),timeout=60).read()
n=struct.unpack("<Q",g(0,8))[0]; h=json.loads(g(8,8+n)); p="model.layers.9."
for name,parts in {"a_qkv":[f"self_attn.{x}_proj" for x in "qkv"],"b_o":["self_attn.o_proj"],"c_gateup":["mlp.gate_proj","mlp.up_proj"]}.items():
    s=[h[p+x+".weight"] for x in parts]; assert all(t["dtype"]=="BF16" for t in s)
    with open(f"m4/L09_{name}.bin","wb") as f:
        f.write(struct.pack("<ii",sum(t["shape"][0] for t in s),s[0]["shape"][1]))
        for t in s: a,b=t["data_offsets"]; d=g(8+n+a,8+n+b); assert len(d)==b-a; f.write(d)
