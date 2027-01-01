# 🧩 LoRA and other modifications of compressed models

🌐 **English** · [Русский](i18n/ru/modifications.md) · [简体中文](i18n/zh-CN/modifications.md) · [日本語](i18n/ja/modifications.md) · [한국어](i18n/ko/modifications.md) · [Español](i18n/es/modifications.md) · [Português (Brasil)](i18n/pt-BR/modifications.md) · [Français](i18n/fr/modifications.md) · [Deutsch](i18n/de/modifications.md) · [Italiano](i18n/it/modifications.md) · [Türkçe](i18n/tr/modifications.md)

[Quick start](#quick-start) · [What is supported](#what-is-supported) · [Merge or overlay?](#merge-or-overlay) · [Combining](#combining) · [Results](#results) · [Python and Rust](#python-and-rust) · [What is refused](#what-is-refused) · [Under the hood](#under-the-hood)

Apply a LoRA, a DoRA or a Heretic edit **directly to an `.amaf` model**. AmaFloat decodes one tensor at a time, changes it in
float32 on the GPU, rounds it back to its own dtype and codes it again. The model is never unpacked, the original files are only
read, and every weight the modification does not touch keeps its exact bits.

> [!TIP]
> **In one line:** `amafloat mod merge model/ new-model/ -m my-lora` writes a new model;
> `amafloat mod overlay model/ my-overlay/ -m my-lora` keeps the change beside it, in the size of the LoRA.

<a id="quick-start"></a>

## 🚀 Quick start

```bash
# What would change, does it fit, how much disk does a merge need? Writes nothing.
amafloat mod info ./qwen3-amaf -m ./my-lora

# A new .amaf model
amafloat mod merge ./qwen3-amaf ./qwen3-styled -m ./my-lora@0.8

# Or an overlay: the model stays as it is
amafloat mod overlay ./qwen3-amaf ./styled -m ./my-lora@0.8
amafloat run ./qwen3-amaf --overlay ./styled      # serve and benchmark take it too

# Change an overlay later
amafloat mod list ./styled
amafloat mod set ./styled my-lora --scale 0.5     # or --off, --on
```

A modification is written `[KIND:]PATH[@SCALE]`. The path is a file or a directory such as PEFT saves. The scale is 1 by default: the
modification as published.

<a id="what-is-supported"></a>

## 📋 What is supported

| Modification | Recognized by itself | Files | Checked against |
| :--- | :---: | :--- | :--- |
| **LoRA** | yes | PEFT, diffusers, kohya / ComfyUI key names | PEFT 0.22: same bits |
| **rsLoRA** | yes (`use_rslora`) | PEFT | PEFT 0.22: same bits |
| **DoRA** | yes | PEFT (`lora_magnitude_vector`), `dora_scale` | PEFT 0.22: BF16 the same bits, FP16 at most 1 unit in the last place |
| **IA³** | yes | PEFT | PEFT 0.22: same bits |
| **Heretic** | yes | `edit_basis.safetensors` | The publisher's `apply_edit_basis.py` on Qwen4-35B-A3B ([results](#results)) |
| **Delta** | no: `delta:PATH` | Tensors to add, under the model's names (also `.diff`, `.diff_b`) | Direct arithmetic |
| **Replacement** | no: `replace:PATH` | New values, under the model's names, any dtype if it is the model's | Byte for byte |

All of them read `.safetensors`, and `.amaf` files too.

- 🧱 **Layers:** linear, embedding and convolution layers, GPT-2 `Conv1D` (`fan_in_fan_out`), trained biases, `modules_to_save`,
  `rank_pattern` and `alpha_pattern`.
- 🧠 **MoE:** an adapter for a whole stack of experts (PEFT `target_parameters`), and one for a single expert
  (`experts.17.down_proj`) even when the model stores all experts in one tensor, or its gate and up projections fused.
- 🖼️ **Any model:** the tensor names and shapes decide, not the architecture. Text models match their multimodal
  versions (`model.layers…` and `model.language_model.layers…`), and diffusion prefixes are known.
- 🔢 **Dtypes:** BF16, FP16 and F32 weights. Quantized weights can only be replaced.

<a id="merge-or-overlay"></a>

## ⚖️ Merge or overlay?

| | Merge | Overlay |
| :--- | :--- | :--- |
| Result | A new `.amaf` model | A small directory with the modification files |
| Disk | Every shard with a changed tensor, whole; the others are hard links | The size of the modifications |
| Inference | As any model | The same speed and the same bits as the merged model |
| Loading | As any model | The edits are computed at each load |
| Works in | Everything that reads `.amaf` | `run`, `serve`, `benchmark` and `amafloat.AmafFile` |

> [!NOTE]
> **Hard links:** shards without changes are the same file on disk under two names. Delete either model freely; do not edit the
> files in place. `--copy` makes separate copies.

> [!NOTE]
> **Experts from the SSD** ([Qwen4 on a laptop](big-models-laptop.md#qwen4)): the first run with an overlay writes the changed experts to
> `<expert file>.overlay`, once per overlay and scale. The next overlay replaces that file.

An overlay remembers which model it was made for and refuses another one, also of the same shape. Merge an overlay with
`amafloat mod merge model/ out/ --overlay ./styled`.

<a id="combining"></a>

## 🔗 Combining

Repeat `-m`. The modifications apply **in the order given**, each to what the ones before left, and the result is rounded once at
the end.

```bash
amafloat mod merge ./model ./out -m heretic/edit_basis.safetensors -m ./style-lora@0.6 -m delta:fix.safetensors@-1
```

**What the scale means:** a LoRA, a delta and the strengths of a Heretic edit are multiplied by it. IA³ factors go from 1 to their value. For
DoRA and a replacement it is the share of the way from the old weight to the new one. At 0 nothing changes.

<a id="results"></a>

## 📊 Results

**Qwen4-35B-A3B Heretic**, on a laptop with an RTX 3050 4 GB, 16 GB of RAM and an NVMe SSD: 52 of 1466 tensors change, 14.4 GB of BF16
weights in 17 of 33 shards.

| | Merge | Overlay |
| :--- | ---: | ---: |
| Time to create | 68.9 s (19.9 s of it reading the result back) | under 0.1 s |
| New data on disk | 37 GB: 17 shards are written whole, 9.7 GB of them changed; 16 are hard links | 0.7 MB, and 9.8 GB of changed experts once they stream from the SSD |
| Peak RAM (anonymous) | 1.1 GB | – |
| VRAM for the edit | 384 MiB | 384 MiB |
| Load with experts from the SSD | – | 46 s, the first time 89 s; the base model 34 s |
| Decode with experts from the SSD | – | 6.97 and 6.99 tok/s; the base model 6.88 and 6.94 |

**Against the publisher's script** on three shards (1.23 billion changed weights): 99.967 % of the BF16 values are the same. The rest is rounding:

| Compared with exact (float64) arithmetic, a sample of one layer's experts | Values rounded the other way |
| :--- | ---: |
| **AmaFloat, CPU and CUDA** | **0.0013 %** |
| `apply_edit_basis.py` on CUDA | 0.0051 % |
| `apply_edit_basis.py` on the CPU | 0.0338 % |

**Reading the numbers**

- 🎯 **The script does not repeat its own bits either:** its CPU and CUDA results differ in 0.035 % of the values.
- 🔒 **Nothing else moves.** The 1414 other tensors keep their coded bytes, and the source files were compared before and after.
- ⚡ **The edit itself runs at 1.4 GB/s** on the RTX 3050. Half of a merge is coding the new weights and writing them.
- 🚀 **No price at inference:** an overlay changes the weights as they load, so the kernels run as before. On synthetic models of six
  families the logits of an overlay equal those of the merged model bit for bit.

<a id="python-and-rust"></a>

## 🐍 Python and Rust

```python
import amafloat   # amafloat-torch

amafloat.merge("model-amaf", "styled", [("style-lora", 0.8), "delta:fix.safetensors"])

amafloat.create_overlay("model-amaf", "overlay", ["style-lora@0.8"])
f = amafloat.AmafFile("model-amaf/model.amaf", overlay="overlay")
f.tensor("model.norm.weight")          # decoded, with the overlay applied
```

For one shard of a larger model pass `model=<directory>`: modifications are checked against all of its tensors.
To switch LoRAs of a running diffusion pipeline, use [`amafloat.load_lora`](diffusion.md).

```rust
use amafloat_mods::{Device, Executor, Limits, MergeOptions, ModSpec, Model, Plan, Registry, merge};

let model = Model::open("model-amaf".as_ref())?;
let plan = Plan::new(&model.space, &[ModSpec::new("style-lora").scale(0.8)], &Registry::default())?;
let exec = Executor::new(Device::Auto, Limits::default())?;
merge(&model, &plan, "styled".as_ref(), &exec, &MergeOptions::default(), |line| println!("{line}"))?;
```

**A format of your own** implements `Format`: it reads its file and describes the change in a few operations (add a low-rank product,
project, keep or set norms, scale lines, add, replace, blend), or brings an operation of its own. Pass it with
`Registry::default().with(MyFormat)`. The codec and the GPU code do not change.

<a id="what-is-refused"></a>

## 🚫 What is refused

Nothing is skipped silently. AmaFloat stops, names the tensors and leaves no partial output when:

- a key of the file has no place in the model, or may mean several tensors;
- a shape, a rank or a config field does not fit;
- a weight would become infinite or NaN;
- the disk does not have room for the result.

Not supported: LoHa, LoKr, OFT, VeRA, trainable tokens, LoCon with a middle tensor, adapters initialized with PiSSA, OLoRA, CorDA,
LoftQ or LoRA-GA (they also change the base weights), layer replication, and pickle files (`adapter_model.bin`). An overlay cannot change
Gemma 4's per-layer embedding table, which is read from its file row by row: merge instead.

> [!IMPORTANT]
> An adapter does not record the weights it was trained on. Names, shapes and the configuration are checked, and the base model's
> name is shown, but a LoRA for another fine-tune of the same architecture fits as well.

<a id="under-the-hood"></a>

## 🔍 Under the hood

- **Merge** copies the coded bytes of unchanged tensors as they are, into a file that gets its name only when complete, and then reads the result back:
  changed tensors have to decode to what was computed, the others have to be the same bytes. `--no-verify` skips this.
- **Memory:** a tensor is edited in blocks that fit the free VRAM (`--vram` sets a limit). Without a CUDA build, a GPU or enough VRAM
  the CPU does the same work (`--device cpu`).
- **CPU and CUDA give the same bits.** The order and precision of every sum are fixed, so a merge on one machine equals an overlay on another.
- **CUDA** needs a source build: `cargo build --release -p amafloat-cli --features cuda`. The `amafloat` wheels edit on the CPU, `amafloat-torch` on either.
- `python scripts/verify_mods.py` repeats the comparison with PEFT.
