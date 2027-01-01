# 🕰️ Old GPU, full-precision weights: GTX 10xx, P100 and friends

🌐 **English** · [Русский](i18n/ru/older-gpus.md) · [简体中文](i18n/zh-CN/older-gpus.md) · [日本語](i18n/ja/older-gpus.md) · [한국어](i18n/ko/older-gpus.md) · [Español](i18n/es/older-gpus.md) · [Português (Brasil)](i18n/pt-BR/older-gpus.md) · [Français](i18n/fr/older-gpus.md) · [Deutsch](i18n/de/older-gpus.md) · [Italiano](i18n/it/older-gpus.md) · [Türkçe](i18n/tr/older-gpus.md)

**Your GTX 1060 is not done yet.** On a card with 3, 6 or 8 GB, a third less VRAM is the difference between
*out of memory* and a model that runs. AmaFloat gives you that third back **without quantizing anything**: the weights
stay losslessly compressed on the GPU, and the answers are the same as BF16, bit for bit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/older-gpus-vram-dark.svg">
  <img src="assets/older-gpus-vram-light.svg" alt="Total VRAM of BF16 and AmaFloat --hz against the size of the card: LFM3-1.7B fits a 3 GB card and Phi-3.5-mini an 8 GB card only with --hz" width="900">
</picture>

**Start:** [Find your card](#find-your-card) · [What fits](#what-fits) · [Two-minute start](#vulkan) · [CUDA on Pascal](#cuda) · [Fermi, with OpenGL](#opengl)

**Then:** [Report your card](#report) · [Troubleshooting](#troubleshooting) · [ComfyUI](#comfyui) · [Under the hood](#under-the-hood)

> [!IMPORTANT]
> ✅ **It runs on a real GTX 1080.** A community report on Linux ([#52](https://github.com/AmaLS367/AmaFloat/issues/52)) found the same text with BF16, `--hz` and `--spec`, and fast prompt processing works too. Still open: Windows, the P100, and ComfyUI on these cards. Got one? [Four commands](#report) help the next owner.

---

<a id="find-your-card"></a>

## 🔍 Find your card

| Your GPU | Family | ⚡ CUDA megakernel | 🌋 Vulkan |
| :--- | :--- | :--- | :--- |
| **GTX 16xx, RTX 20xx and newer**, T4 | Turing+ · `sm_75+` | ✅ [normal build](serving.md#2-build) | ✅ `pip install amafloat` |
| **Titan V, V100** | Volta · `sm_70` | 🧪 normal build with CUDA 12 | 🧪 try it |
| **GTX 1050 – 1080 Ti**, Titan Xp, P4, P40, P100 | Pascal · `sm_60` / `sm_61` | ✅ [**Pascal build**](#cuda) | 🧪 try it |
| **GTX 750 Ti, 9xx** | Maxwell · `sm_5x` | — | 🧪 try it |
| **GTX 6xx / 7xx**, GT 730 (GK208) | Kepler · `sm_3x` | — | 🎲 [if the driver allows](#vulkan) |
| **GTX 4xx / 5xx**, GT 730 (GF108) | Fermi · `sm_2x` | — | — no Vulkan driver, but ✅ [**OpenGL**](#opengl) |

✅ measured · 🧪 should work, nobody has reported a run yet · 🎲 a long shot

Yes, the GT 730 is there twice: two different chips were sold under one name. To see which family you have:

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv     # 6.1 means sm_61, Pascal
```

<a id="what-fits"></a>

## 🎒 What fits

| Your card | Model | BF16 | AmaFloat `--hz` | |
| :--- | :--- | ---: | ---: | :--- |
| **2–3 GB** · GTX 1050, 1060 3 GB | Qwen3-0.6B | 1672 MiB | **1320 MiB** | room for a longer chat |
| | Qwen3.5-0.8B | 1640 MiB | **1192 MiB** | room for a longer chat |
| **3 GB** · GTX 1060 3 GB | **LFM3-1.7B** | 3496 MiB ❌ | **2440 MiB** ✅ | **only with AmaFloat** |
| **4–6 GB** · GTX 1050 Ti, 1060 6 GB | **Gemma 4 E2B** | 4384 MiB for the weights alone | **3144 MiB** ✅ | on 4 GB **only with AmaFloat** |
| **8 GB** · GTX 1070, 1080 | Phi-4-mini | 8050 MiB, to the brim | **5938 MiB** ✅ | 2 GB to spare |
| | **Phi-3.5-mini** | 9042 MiB ❌ | **6930 MiB** ✅ | **only with AmaFloat** |
| **16 GB** · P100 | **Qwen2.5-7B** | out of memory | **10344 MiB** ✅ | **only with AmaFloat** |

**Reading the numbers**

- 💾 **The savings travel with you.** The weights are exactly the same size on any GPU, so these totals, measured on an
  RTX 3050 and a T4, are a good guide for your card. Leave some room for a desktop on the same GPU.
- 🏎️ **An old card is not a slow one here.** Decoding is mostly about memory speed, and a GTX 1060 6 GB has
  **192 GB/s** on paper, on par with the RTX 3050 Laptop (~172 GB/s measured) we benchmark on.
- ⚖️ ***Honest boundary:*** unpacking the weights also takes compute, and Pascal has less of it. On some GPUs `--hz` is slower
  than BF16 when both fit. A GTX 1080 limited to 130 W runs LFM3-1.7B at **69.7 tok/s** with `--hz` against 62.5 as BF16, and Qwen3-0.6B at 139.9 against 143.2, or **273 with `--hz --spec`** ([#52](https://github.com/AmaLS367/AmaFloat/issues/52)).

<a id="vulkan"></a>

## 🌋 Two-minute start: Vulkan

No Rust, no CUDA toolkit, nothing to compile. **Try this one first:**

```bash
pip install amafloat
amafloat doctor                  # does it see your card?
amafloat run Qwen/Qwen3-0.6B     # chat
```

<details>
<summary><b>On something older than Pascal? Check the driver first</b></summary>

AmaFloat needs Vulkan 1.2 with these features set to `true`, and subgroups of 32:

```bash
vulkaninfo | grep -E 'deviceName|apiVersion|shaderInt64|bufferDeviceAddress |scalarBlockLayout|storageBuffer16BitAccess|subgroupSize '
```

`vulkaninfo` comes with the `vulkan-tools` package on Linux.

</details>

<a id="cuda"></a>

## ⚡ Full power: the CUDA megakernel on Pascal

Want `--mtp` and the megakernel? NVIDIA dropped Pascal from CUDA 13, but **CUDA 12 still builds for it**, and so do we.

**You need:** [Rust](https://rustup.rs), a CUDA **12.4–12.9** toolkit and an NVIDIA driver that supports it (the 580
series is the last one for Pascal).

### 🐧 Linux

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
AMAF_PTX_ARCH=60 CUDA_COMPUTE_CAP=70 CUDARC_CUDA_VERSION=12060 \
  cargo build --release -p amafloat-cli -p amafloat-engine
```

That is for CUDA 12.6. With 12.4 write `12040`, with 12.8 `12080`. Toolkit in an unusual place? Add `CUDA_ROOT=/path/to/cuda`.

<a id="windows"></a>

### 🪟 Windows

**Install first:**

- 🧰 [Visual Studio 2022 Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) with **Desktop development with C++**
- 🦀 [Rust](https://rustup.rs), [Git](https://git-scm.com) and Python
- 🟩 [CUDA Toolkit 12.6](https://developer.nvidia.com/cuda-toolkit-archive), **not 13**. Pick *Custom* and untick the driver if yours is newer

Then open **x64 Native Tools Command Prompt for VS 2022** from the Start menu (not PowerShell):

```bat
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat

set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
set "CUDA_ROOT=%CUDA_PATH%"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "NVCC_APPEND_FLAGS=-allow-unsupported-compiler"
set "AMAF_PTX_ARCH=60"
set "CUDA_COMPUTE_CAP=70"
set "CUDARC_CUDA_VERSION=12060"

nvcc --version
cargo build --release -p amafloat-cli -p amafloat-engine
```

`nvcc --version` should say 12.6. The first build takes a while, so put the kettle on. ☕

> [!NOTE]
> 🧪 **Double pioneer territory.** Neither this build nor the megakernel on Windows + Pascal has been tried yet. The megakernel
> needs a *cooperative launch*, and we do not know if the Windows driver allows it on these cards. If it refuses,
> [tell us](#report). The [Vulkan engine](#vulkan) does not need it.

> [!TIP]
> **Keep this build for Pascal.** It runs on newer cards too, just slower: by about 5 % on an RTX 3050 (Qwen3-0.6B `--hz`) and
> 16–18 % with `--spec`. They deserve the [normal build](serving.md#2-build).

<details>
<summary><b>No Rust on that old PC? Build on another one with Docker</b></summary>

```bash
scripts/build_colab.sh --pascal      # → target/colab-pascal/amafloat-<commit>-pascal.tar.gz
```

Copy the archive over and unpack it. The old PC needs only its driver and the CUDA 12 libraries, no compiler.

</details>

<a id="opengl"></a>

## 🧟 No Vulkan, no CUDA? OpenGL

We used to write "time to rest" next to Fermi here. Then a **GT 730 2 GB** (GF108, a chip from 2010) ran
SmolLM2-135M in full BF16 precision at **18 tok/s**, with the open-source driver that comes with Linux.

The OpenGL engine needs **Linux and OpenGL 4.3**. No toolkit, no proprietary driver, no shader compiler:

```bash
cargo build --release -p amafloat-engine --no-default-features --features opengl --bin amafloat-run --bin amafloat-serve

hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir models/smollm2-135m
target/release/amafloat-run --backend opengl --model models/smollm2-135m --chat --prompt "Why is the sky blue?"
```

| GT 730 (GF108, 2 GB DDR3, nouveau), SmolLM2-135M-Instruct | Prompt | Decode |
| :--- | ---: | ---: |
| Short chat (16 tokens in) | 46 tok/s | **17.8 tok/s** |
| Long prompt (713 tokens in) | 45 tok/s | **13.4 tok/s** |

**Reading the numbers**

- 🐌 **The card was not even at full speed.** nouveau leaves it at 405 MHz of its 700, and we did not change that.
- 🧩 **What it runs:** Llama-like models with BF16 weights (Llama, SmolLM2, Mistral, Qwen2, Qwen3), from `.safetensors` or
  `.amaf`, in `amafloat-run` and `amafloat-serve`.
- ⚖️ ***Honest boundary:*** the weights lie **uncompressed** in VRAM. There is no `--hz`, `--kvz` or speculative decoding here:
  `.amaf` saves disk space only. On anything that has Vulkan, take [Vulkan](#vulkan).
- 🎯 **Checked against the CPU:** over 32 steps on the real model the logits differ by at most 0.38, and the most likely token changes
  only where two were nearly tied. The same tests pass on an RTX 3050 and an Intel UHD.

Several GPUs? Choose one with `--device N`. `AMAF_GL_PROFILE=1` shows where the time goes.

<a id="report"></a>

## 🏁 Report your card: four commands

```bash
pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

P="$(printf 'The history of computing began long before electronics. %.0s' {1..30})"
run() { target/release/amafloat-run --model models/qwen3-0.6b --ctx 1024 --max-tokens 100 --ignore-eos --prompt "$P" "$@"; }

nvidia-smi
run                        # 1️⃣ plain BF16
run --hz                   # 2️⃣ compressed weights
run --hz --spec            # 3️⃣ compressed + speculative decoding
AMAF_PREFILL=0 run --hz    # 4️⃣ the prompt token by token
```

<details>
<summary><b>🪟 The same on Windows</b></summary>

In the Command Prompt window you built in:

```bat
pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

set "P=The history of computing began long before electronics. People used tables, gears and looms to calculate. Then came relays, vacuum tubes and transistors, and every step made machines smaller and faster."
set "R=target\release\amafloat-run --model models/qwen3-0.6b --ctx 1024 --max-tokens 100 --ignore-eos"

nvidia-smi
%R% --prompt "%P%"
%R% --prompt "%P%" --hz
%R% --prompt "%P%" --hz --spec
set "AMAF_PREFILL=0"
%R% --prompt "%P%" --hz
```

</details>

- 🎯 **1, 2 and 3 print the same text?** That is lossless at work, and your GTX moves from 🧪 to ✅.
- 🔁 **4 differs by a word or two?** Fine: it adds the same numbers in another order.
- 🚨 **Nonsense, or two identical runs that disagree?** You found a real Pascal bug. We want that one most of all.

**[📬 Open an issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose)** with the whole output, whether it flew or crashed.
Both move this page forward.

<a id="troubleshooting"></a>

## 🛠️ Troubleshooting

<details>
<summary><b>If something goes wrong</b></summary>

| Message | Fix |
| :--- | :--- |
| `... is sm_61, this build needs sm_75+` | That is the normal build. Rebuild with `AMAF_PTX_ARCH=60` and CUDA 12. |
| `nvcc cannot target sm_60, use a CUDA 12 toolkit` | `nvcc` comes from CUDA 13. Point `CUDA_ROOT` at a CUDA 12 toolkit. |
| `the NVIDIA driver is older than the CUDA toolkit` | Update the driver (up to the 580 series) or take an older CUDA 12. |
| `batched prefill off (...)` | Answers stay correct, long prompts are just slower. Please tell us: we want to know if Pascal does this. |
| `--dflash` stops with a cuBLAS error | Same cause. `--spec` does not need it. |
| `need ... shared bytes per block, device limit ...` | This model's MLP is too wide for the card in BF16. Try `--hz`: it packs that input into half the space. |
| `NOT_SUPPORTED` at the first run on Windows | The driver may not allow cooperative launches on this card. Use [Vulkan](#vulkan) and please report it. |
| `--engine candle` fails | Expected, it needs `sm_70`. The default engine is the fast one anyway. |

</details>

<a id="comfyui"></a>

## 🎨 ComfyUI on a GTX 10xx

Pictures too: `amafloat-torch` wheels **from 0.2.1** are compiled for `sm_60`, so one wheel covers everything from Pascal up.
PyTorch itself must still support your card, so pick its CUDA 12.6 build. Nobody has reported ComfyUI on Pascal yet.

👉 [Install the nodes](../comfyui/README.md#-install)

<a id="under-the-hood"></a>

## 🔬 Under the hood: what Pascal needed

- 🚦 **A new traffic light.** The megakernel is one long GPU program whose blocks wait for each other after every step. Newer GPUs
  have special instructions for that; on Pascal, memory fences and an atomic counter do the job.
- 🧠 **Caches that do not talk to each other.** On Pascal, one core's L1 cache does not notice what another core has just written, so
  a block could quietly read an old value and answer nonsense. The Pascal build reads such data from the shared L2. The
  weights never change, so they keep the fast path.
- 🧮 **Trust, but verify.** Fast prompt processing leans on a BF16 matrix product from cuBLAS. On Pascal the engine tries a tiny one
  first and checks the answer; if it is wrong or missing, prompts go token by token.
- 🤖 **It stays working.** CI compiles and assembles every kernel for `sm_60`, so a change for new GPUs cannot silently
  break the build for old ones.
