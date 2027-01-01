🌐 [English](../../../docs/diffusion.md) · [Русский](../ru/diffusion.md) · [简体中文](../zh-CN/diffusion.md) · **日本語** · [한국어](../ko/diffusion.md) · [Español](../es/diffusion.md) · [Português (Brasil)](../pt-BR/diffusion.md) · [Français](../fr/diffusion.md) · [Deutsch](../de/diffusion.md) · [Italiano](../it/diffusion.md) · [Türkçe](../tr/diffusion.md)

[概要](README.md) · [コマンドライン](cli.md) · [サーバー](serving.md) · **拡散モデル** · [ComfyUI](comfyui.md) · [古い GPU](older-gpus.md) · [隠れた量子化](hidden-quantization.md) · [任意ビット幅と 8 ビット](varbit-and-8bit.md) · [モデルのベンチマーク](model-benchmarks.md) · [コミュニティのベンチマーク](community-benchmarks.md)

> このページは翻訳です。[英語の原文](../../diffusion.md)と食い違う場合は、原文が正となります。

---

# 🎨 拡散モデル：diffusers と ComfyUI

AmaFloat は画像・動画拡散モデルの重みを**ハフマン符号化のまま、BF16 サイズの約 2/3 で VRAM に置き**、各層グループを実行直前にデコードします。デコードは正確なので、生成される潜在表現と画像は **BF16 とビット単位で同一**です。任意の PyTorch モデルで動き、DiT、UNet、動画モデルにアーキテクチャ別のコードは不要です。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB：diffusers の SANA 600M と ComfyUI の Wan2.1 1.3B における、デノイザー重みの VRAM と生成中のピーク VRAM、BF16 と AmaFloat の比較" width="900">
</picture>

**第 1 部 · 使う:** [diffusers](#diffusers) · [ComfyUI](#comfyui) · [VRAM 予算](#vram-budget) · [LoRA](#lora)

**第 2 部 · 結果:** [SANA 600M](#sana-600m) · [ComfyUI での Wan2.1 1.3B](#wan21-13b-in-comfyui) · [速度と VRAM 予算](#speed-vs-vram-budget)

**第 3 部 · 内部の仕組み:** [仕組み](#how-it-works) · [ComfyUI との統合](#comfyui-integration) · [時間の内訳](#where-the-time-goes) · [制限事項](#limitations) · [再現手順](#reproduce)

> [!TIP]
> **ひとことで:** diffusers では `amafloat.compress(pipe.transformer)`、ComfyUI では *Load Diffusion Model* の後に **AmaFloat Compress Model** ノードを 1 つ。同じ画像のまま、4 GB カードで **VRAM が −280 ～ −896 MiB**。メモリに空きがあれば、VRAM 予算で BF16 の速度を取り戻せます。

---

# 🚀 第 1 部 · 使う

<a id="diffusers"></a>

## 🧨 diffusers

Windows と Linux x86-64（glibc 2.28+）向けのビルド済み wheel、NVIDIA ドライバー 550 以降、コンパイル不要。PyTorch は CUDA ビルド、AMD GPU では ROCm ビルドが必要です（実験的。RX 7900 XTX でテスト済み、[ユーザーにより](community-benchmarks.md#comfyui-results) RX 9070 XT でも確認。[#45](https://github.com/AmaLS367/AmaFloat/issues/45) を参照）：

```bash
pip install amafloat-torch torch diffusers transformers accelerate
```

<details>
<summary><b>ソースからビルドする</b></summary>

パッケージは [`crates/amafloat-torch`](../../../crates/amafloat-torch) にあり、maturin でビルドします（Rust と `nvcc`、CUDA 12 または 13 が必要）：

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin torch diffusers transformers accelerate
cd crates/amafloat-torch && maturin develop --release
```

</details>

```python
import torch, amafloat
from diffusers import SanaPipeline

pipe = SanaPipeline.from_pretrained("Efficient-Large-Model/Sana_600M_1024px_diffusers",
                                    variant="fp16", torch_dtype=torch.bfloat16)
amafloat.compress(pipe.transformer)   # encodes on the CPU, compressed weights go to the GPU
pipe.to("cuda")                       # the rest of the model (norms, biases, VAE, ...)
image = pipe("a cat").images[0]       # bit-identical to the BF16 pipeline
```

一度保存すれば、次からは BF16 の重みをまったく作らずに読み込めます：

```python
amafloat.save(pipe.transformer, "transformer.amaf.safetensors")   # compressed + every other tensor
# later: build the model on the meta device, then
amafloat.load(model, "transformer.amaf.safetensors")
```

| 呼び出し | 内容 |
| :--- | :--- |
| `compress(module, min_numel=65536, exclude=(), offloaded=False, dtypes=(bf16, f16, f32), grid=True, pin_large=True, budget=None)` | `min_numel` 個以上の値を持つすべてのサブモジュールの `weight` を圧縮します（`Linear`、`Conv1d/2d/3d`、`Embedding` など）：BF16、FP16、および BF16/FP16 の値を格納した F32 の重み（例外 ≤1%、F32 に直接デコード）。共有重みは 1 つのエントリを共有し、`grid` は量子化済みの重みをパックします（`int`/`FP8`/`FP4` のコード + スケール、[hidden-quantization.md](hidden-quantization.md) を参照）。`pin_large` は、最大級の重みを逐次デコードすると節約分より多くの VRAM を使う場合に、デコード済みのまま保持します。 |
| `set_budget(module, nbytes=None, reserve=1 << 30)` | VRAM 予算の範囲で層をデコード済みのまま保持します。[後述](#vram-budget)。 |
| `save(module, path)` / `load(module, path)` | 圧縮された重みとその他すべてを収めた 1 つの `.safetensors` ファイル。 |
| `cm.offload()` / `cm.onload()` | 圧縮された重みをホスト RAM に移し、また戻します。`offload()` はその VRAM をすべて解放します。`offloaded=True` でファイルから読み込んだ重みは、OS が回収できるファイルのマッピングに戻ります。 |
| `cm.set_dtype(torch.float16)` | FP16 で計算するパイプライン向けに、`weight.to(torch.float16)` とまったく同じ丸めで直接 FP16 にデコードします。層ごとに dtype を決める、モジュールを引数に取る関数も渡せます。 |

`cm` は `compress` / `load` が返す `CompressedModel` です（`module._amafloat` でも参照可）。推論専用なので、`torch.no_grad()` の下で実行してください。

<a id="comfyui"></a>

## 🧩 ComfyUI

ノードは [`comfyui/`](../../../comfyui) にあり、カテゴリは **AmaFloat** です。インストール、ワークフロー、設定、LoRA は**[図解ガイド](comfyui.md)**で説明しています。

<img src="../../assets/comfyui/compress.webp" alt="Load Checkpoint と KSampler の間に AmaFloat Compress Model ノードを置いた ComfyUI のワークフロー" width="900">

| ノード | |
| :--- | :--- |
| 🗜️ **AmaFloat Compress Model** | `MODEL` → `MODEL`。*Load Diffusion Model*（BF16 のチェックポイント、`weight_dtype` は default）の直後に置きます。CPU で数秒のうちに符号化します。 |
| 💾 **AmaFloat Save Compressed Model** | `models/diffusion_models/<name>.amaf.safetensors` を書き出します。 |
| 📂 **AmaFloat Load Compressed Model** | そのファイルを読み込みます。BF16 の重みは RAM にも VRAM にも一切現れません。 |
| 🎨 **AmaFloat LoRA** | 圧縮されたままの LoRA を適用します。複数つなげて組み合わせられます。[LoRA](#lora) を参照。 |

ComfyUI フォルダーでコマンド 1 つでインストールします（NVIDIA ドライバー 550+、コンパイル不要）：

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

Windows ポータブル版、更新、トラブルシューティング：[comfyui/README.md](comfyui.md#-install)。

圧縮された重みは ComfyUI のモデル管理に従います。ComfyUI がモデルをロードすると GPU に移り、アンロードすると、たとえばテキストエンコーダーや VAE の場所を空けるためにホスト RAM に戻ります。

<a id="vram-budget"></a>

## 🎚️ VRAM 予算

圧縮でモデルが収まり、空き VRAM で速度を取り戻します。予算内の層は一度だけデコードしてそのまま保持する（*resident*）ため、デコードの手間はまったくかかりません：

```python
amafloat.set_budget(pipe.transformer)              # all free VRAM, minus 1 GiB for activations
amafloat.set_budget(pipe.transformer, 256 << 20)   # at most 256 MiB more than fully compressed
amafloat.set_budget(pipe.transformer, 0)           # fully compressed again
```

ComfyUI では、ノードの `budget_mb` 入力がこれに当たります：`0` = 完全に圧縮、`-1` = 最初のサンプリングステップ後の空きから `reserve_mb` を引いた量。

- 🎯 重み 1 バイトあたりの計算量が最も少ない層から優先します（最初の順伝播で測定。例：プロンプトに対するクロスアテンションの K/V）：それらのデコードが最も隠しにくいためです。
- 🔁 予算はいつでも変更でき、出力はビット単位で同一のままです。
- ⚡ 予算を最大にすると、モデルは BF16 の速度で、BF16 と同じメモリを使って動きます。4 GB カードで、`set_budget()` を使った SANA の全パイプラインは 285 層すべてを常駐させ、1 画像あたり 7.28 s です。BF16 は 7.24 s で、実行ごとのばらつきの範囲内です。

<a id="lora"></a>

## 🎨 LoRA

圧縮した 1 つのモデルに好きなだけ LoRA を読み込み、画像ごとに有効なものを選べます：

```python
amafloat.load_lora(pipe.transformer, "style.safetensors", "style", pipeline=pipe)
amafloat.load_lora(pipe.transformer, "lcm.safetensors", "lcm", pipeline=pipe)
amafloat.set_loras(pipe.transformer, {"style": 0.8, "lcm": 1.0})   # both at once
amafloat.set_loras(pipe.transformer, {"style": 0.5})               # one of them, weaker
amafloat.set_loras(pipe.transformer, {})                           # the base model, bit for bit
amafloat.loras(pipe.transformer)                                   # strength, layers, RAM and VRAM of each
amafloat.unload_lora(pipe.transformer, "lcm")
```

- 💾 **LoRA も可逆で圧縮されます。** 無効なものは RAM で待機し、VRAM を使いません。有効なものは圧縮されたまま VRAM に置かれ、その層と一緒にデコードされます。`keep="vram"` で、無効なものも GPU に残せます。
- ➕ **通常の LoRA は層の横で実行されます**（`Wx + s·B(Ax)`）：ベースの重みには触れません。
- 🔀 **DoRA、LoHa、LoKr、重みの差分**は、各重みをデコードした後に統合します。
- 🔑 `pipeline=` を使うと、diffusers が他の学習ツールのキー名を変換します。PEFT は不要です。どこにも一致しないキーは、黙って飛ばさずに報告します。
- ✂️ `dtype=torch.bfloat16` は、FP16 または F32 の LoRA を先に丸めます。非可逆ですが、メモリは少なくて済みます。

| 公開されている 6 つの LoRA | 形式 | 圧縮後のサイズ |
| :--- | :--- | ---: |
| Z-Image（2 つのスタイル）、FLUX.1 realism | BF16 | 71 % |
| Wan2.1 14B の蒸留、ランク 4 | BF16 | 78 % |
| LCM SD 1.5、SDXL cereal box | FP16 | 86-87 % |

各ファイルの先頭 40 MB で測定（FLUX.1 は全体）。

SANA 600M、1024 px、RTX 3050、224 のアテンション射影すべてに対するランク 32 の LoRA（ファイルで 31.5 MiB、RAM で 22.8 MiB）：

| 有効な LoRA | ステップ | VRAM |
| :--- | ---: | ---: |
| 0 | 365 ms | |
| 1 | 393 ms (+7 %) | +23 MiB |
| 3 | 407 ms (+10 %) | +69 MiB |

- 最も高くつくのは最初の LoRA です：有効なものはすべて、層の出力に対する 1 回のパスでまとめて加算されます。
- 有効な組の変更は約 20 ms、強度だけの変更なら何も再構築しません。
- 1 組の LoRA がバッチ全体に適用されます。

LoRA や DoRA などの変更を `.amaf` ファイルに恒久的に書き込むには、[変更ガイド](../../modifications.md)を参照してください。

---

# 📊 第 2 部 · 結果

すべて **RTX 3050 Laptop GPU**（4 GB、sm_86、40 W）、PyTorch 2.14.1 + CUDA 13.0 で測定。

<a id="sana-600m"></a>

## 🖼️ SANA 600M · diffusers

[SANA 600M 1024px](https://hf.co/Efficient-Large-Model/Sana_600M_1024px_diffusers)、diffusers 0.43.0、1024×1024、20 ステップ、CFG、seed 42。

📦 **すぐにダウンロードできます:** [Sana-600M-1024px-AmaFloat](https://huggingface.co/AmaLS367/Sana-600M-1024px-AmaFloat)、0.81 GB。

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| 最終的な潜在表現 | `f38b0fb58a80e1a3…` | `f38b0fb58a80e1a3…` | ✅ **同一**（最大絶対差 0.0） |
| デコード後の PNG | | | ✅ **バイト単位で同一** |
| VRAM 内の transformer の重み（285 層） | 1124 MiB | **835 MiB** | 圧縮後 68.6 % + 作業領域 63 MiB |
| ロード後の割り当て（transformer + VAE） | 1735 MiB | **1453 MiB** | −282 MiB |
| ノイズ除去中のピーク | 1815 MiB | **1535 MiB** | −280 MiB |
| VAE デコードを含むピーク、タイル分割なし | 3416 MiB | **3136 MiB** | −280 MiB |
| 1 画像あたりのノイズ除去時間 | 7.19 s | 7.50 s | +4.3 % |
| ロード（`from_pretrained` + compress + `.to`） | 0.75 s | 1.41 s | +0.66 s、CPU での符号化 |

transformer のステップのみ（CFG、バッチ 2）、ms、交互 3 ラウンドの平均：

| 解像度 | BF16 | AmaFloat | BF16 比 |
| :--- | ---: | ---: | ---: |
| 512² | 101.2 | 112.9 | +11.6 % |
| 1024² | 348.8 | 356.4 | +2.2 % |
| 2048² | 1352.2 | 1361.5 | **+0.7 %** |

**数値の読み方**

- ✅ **同じ画像。** デコーダーがすべての重みを正確に復元するため、パイプライン全体が BF16 のパイプラインと同じになります：潜在表現も PNG のバイト列も同じです。
- 💾 **1.1 GB のデノイザーで −280 MiB。** 圧縮した層は BF16 サイズの 68.6 % です。
- 📈 **画像が大きいほどデコードは割安になります。** transformer 全体のデコードは、どの解像度でもステップあたり約 13 ms ですが、計算量は画素数とともに増えます：512² で +11.6 %、2048² で +0.7 %。ステップあたり数千トークンを扱う動画モデルは割安な側にあります。

<a id="wan21-13b-in-comfyui"></a>

## 🎬 ComfyUI での Wan2.1 1.3B

既定の動的 VRAM を使う ComfyUI 0.48.0、[`wan2.1_t2v_1.3B_bf16.safetensors`](https://hf.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged)、テキストから動画、480×320、17 フレーム、10 ステップ、CFG 5、euler。

📦 **すぐにダウンロードできます:** [Wan2.1-T2V-1.3B-AmaFloat](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat)、1.95 GB。

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| 潜在表現 | `361fad6c…` | `361fad6c…` | ✅ **同一** |
| VRAM 内のデノイザーの重み（307 層） | 2704 MiB | **1922 MiB** | 圧縮後 68.8 % + 作業領域 |
| **サンプリング中のピーク VRAM**（`nvidia-smi`） | 3370 MiB | **2474 MiB** | **−896 MiB** |
| transformer のステップ、ms（12 回の平均） | 1829.6 | 1873.2 | +2.4 % |
| … `budget_mb = 768` の場合 | | 1847.6 | +1.0 % |

次の場合もビット単位で同一です：*Save* → *Load Compressed Model*、`budget_mb = -1`、旧来のモデルパッチャー（`--disable-dynamic-vram --bf16-unet`、潜在表現はどちらも `4755b2fb…`）。

**数値の読み方**

- 💾 **4 GB カードで 900 MiB 近くが空き**、これは全体の 4 分の 1 です。より長いクリップ、より高い解像度、あるいはモデルと並べて VAE を置く余裕ができます。
- ⚖️ 完全圧縮時は**ステップあたり +2.4 %**、768 MiB の予算で +1.0 %。
- 🏎️ **BF16 が入らないときは BF16 より高速です。** 旧来のパッチャーでは BF16 モデルが活性値と一緒に収まらず、ComfyUI が一部をホスト RAM に置きます。その場合 AmaFloat は**ステップあたり 1.77 s で、対する側は 1.91 s**、ピークも 508 MiB 低くなります（2474 対 2982 MiB）。
- 🧠 **ComfyUI はこの種の GPU でこのモデルを FP16 で計算します。** AmaFloat は ComfyUI 自身の変換とまったく同じ丸めで直接 FP16 にデコードするため、ステップごとの余分な変換はなく、結果はビット単位で同一のままです。

<a id="speed-vs-vram-budget"></a>

## 🎚️ 速度と VRAM 予算

SANA 600M、transformer のステップ、ms、交互 3 ラウンドの平均。*重み* = 圧縮層の VRAM：圧縮 + 常駐 + 作業領域。ここでは BF16 の基準で `requires_grad` をオフにしているため（AmaFloat と同じ matmul のパス）、差は上の表より少し大きくなります。

| 予算 | 常駐する層（512² / 1024²） | 重み | 512² | 1024² |
| :--- | :--- | ---: | ---: | ---: |
| BF16 | — | 1124 MiB | 102.2 | 359.3 |
| 0（完全圧縮） | 0 / 0 | **835 MiB** | 114.1 (+11.7 %) | 371.9 (+3.5 %) |
| 64 MiB | 18 / 66 | 899 MiB | 112.6 (+10.2 %) | 370.6 (+3.1 %) |
| 128 MiB | 37 / 82 | 963 MiB | 109.9 (+7.5 %) | 369.1 (+2.7 %) |
| 256 MiB | 163 / 162 | 1088 MiB | 105.2 (+3.0 %) | 364.2 (+1.4 %) |
| すべて | 285 / 285 | 1124 MiB | **102.2 (+0.0 %)** | **361.5 (+0.6 %)** |

ステップ時間は、常駐させたバイト数にほぼ比例して短くなります：メモリ律速の GPU では、どこで実行してもデコードの代償はメモリ転送として現れます。この直線上で、お使いのカードに合う点を選んでください。

---

# 🔧 第 3 部 · 内部の仕組み

<a id="how-it-works"></a>

## ⚙️ 仕組み

1. **符号化は CPU で 1 回だけ。** 大きな BF16 重みは 256 値の行になるようパディングし、AmaFloat の GEMV パスと同じレイアウトで格納します：上位バイト（符号と指数の上位 7 ビット）はテンソルごとにハフマン符号化し、下位バイトはそのままです。小さな重み（< 65536 値）は BF16 のままです。
2. **層のグループごとにデコード。** 連続する層を最大 16 M 値の*ユニット*にまとめます。forward の前フックが、1 回のカーネル起動でユニットを 2 つの作業スロットのどちらかにデコードします（[`kernels/flat.cu`](../../../crates/amafloat-torch/kernels/flat.cu)）：ハフマンストリームごとに 1 スレッド、warp が行グループごとに連続 512 バイトを書き込みます。RTX 3050 で BF16 を **~93 GB/s** で書き出し、同じテンソルの単純な `copy_` より高速です。
3. **別ストリームで先読み。** ユニット *i* が一方のスロットで計算している間に、ユニット *i + 1* をもう一方にデコードします。ユニットの順序は最初の順伝播で学習します。64 スレッドのデコードブロックは、同じ SM 上で cuBLAS の GEMM ブロックと並んで収まります。
4. **元と同じレイアウト。** デコード後のビューは元のストライドを保つため（cuBLAS と cuDNN はストライドでカーネルを選びます）、どの GEMM も畳み込みも BF16 モデルとまったく同じように実行されます。

<a id="comfyui-integration"></a>

## 🧩 ComfyUI との統合

- 🔌 **ComfyUI の重みローダーの外で動作。** 圧縮した層は、`comfy.ops` と同じように forward で重みとバイアスを入力の dtype に変換する、普通の `torch.nn` モジュールになります。そのため ComfyUI の動的 VRAM ローダーは、これらの重みをステージングも変換もしません。バイアスとその他のパラメータは引き続きその管理下にあります。
- 🎯 **ComfyUI の dtype にデコード。** 各層を、ComfyUI が変換するはずの dtype（`weight_comfy_model_dtype`）に直接デコードします：ComfyUI が FP16 で計算する場合はほとんどの層が FP16、残りは BF16 です。カーネルの FP16 出力は最近接偶数への丸めで、NaN を除く 65 280 個の BF16 値すべてで `weight.to(torch.float16)` と照合済みです。
- 🔄 **モデルとともにロード・アンロード。** `ModelPatcher` の `ON_LOAD` / `ON_DETACH` コールバックが、圧縮された重みを GPU に移し、また戻します。アンロードすると VRAM がすべて解放されます（Wan2.1 1.3B で 2.2 GB → 17 MB）。
- 📏 **実測による自動予算。** `budget_mb = -1` は最初のサンプリングステップの後に決まります：空き VRAM から、そのステップで測った作業メモリと `reserve_mb` を引いた値です。

<a id="where-the-time-goes"></a>

## ⏱️ 時間の内訳

デノイザーは演算律速（重み 1 つあたり数千トークン）なので、重みを圧縮しても GEMM は速くなりません。BF16 はステップごとに各重みを 1 回読みますが、AmaFloat は圧縮コピーの読み取りとデコード結果の書き込みも行い、重みのバイト数の約 1.7× になります。別ストリームで一部は隠せますが、すべてではありません：

- Wan2.1 1.3B では、1.9 s のステップのうちデコードカーネルが 31 ms を占めます。デコーダーとメモリ帯域を分け合う間、GEMM は ~3 % 長くかかり、計算ストリームはステップあたり ~30 ms デコードを待ちます。
- SANA では transformer 全体のデコードがステップあたり 13.2 ms なので、解像度が上がるほどその割合は下がります。

3050 で試したこと：

| 方法 | 1024² のステップ、BF16 比 |
| :--- | ---: |
| 計算ストリームでデコード、256 スレッドのブロック | +2.6 % |
| 別ストリームで先読み、256 スレッドのブロック | +1.9 ～ +2.3 % |
| **別ストリームで先読み、64 スレッドのブロック（既定）** | **+1.6 ～ +2.5 %** |
| 別ストリームのデコードを SM あたり 1 / 2 / 4 ブロックに制限 | +8.4 / +5.1 / +3.4 % |

- バックグラウンドのデコードを SM あたり数ブロックに制限すると完了が遅れ、計算ストリームが待たされます。
- 別ストリームの優先度を上げても違いはありませんでした。
- diffusers のパラメータは `requires_grad=True` なので、BF16 では `torch.matmul` が 3 次元（3-D）入力を余分なコピーで折りたたみます。AmaFloat のデコード済みビューは勾配を必要とせず、これを省けます（SANA でステップあたり ~4 ms）。上の diffusers の表にはこの効果が含まれています。

<a id="limitations"></a>

## ⚠️ 制限事項

- 🔤 **重みの形式。** 本来の `BF16` と `FP16` の重みは必ず圧縮します。`BF16` または `FP16` の値を格納した `F32` の重み（例外 ≤1%）は直接 `F32` にデコードし、本物の `F32` の重みには手を付けません。ComfyUI では `int8_tensorwise` の層も圧縮しますが、その他の量子化ファイルは対象外です。量子化済みのグリッドには、行優先で連続したテンソルが必要です。
- 🧩 **ComfyUI の旧来のパッチャー**（`--disable-dynamic-vram`）は、FP16 で計算する GPU では BF16 のチェックポイントをロード時に FP16 に変換します。その場合は `--bf16-unet` を付けて起動してください。既定の動的 VRAM モードでは何も必要ありません。
- 🩹 **ComfyUI 自身の LoRA ローダー:** 圧縮ノードまたは圧縮モデルのローダーノードの後に適用してください。ComfyUI のパッチ計算は、統合された QKV のスライスを含め、デコードされた個々の重みに対して行われます。実験的な bypass ローダーは、重み行列全体を対象とするアダプターに対応します。形状を変えるパッチと共有重みのパッチには追加の対応が必要です。圧縮チェックポイントの保存ではベースの重みを格納します。
- 🐍 **`torch.compile` / CUDA graph は非対応**：デコードのスケジュールは Python の forward フックで動きます。
- 🧪 **推論専用**（`torch.no_grad()`）。

今後：より大きな GPU での FLUX.1、Wan2.1 14B、SD3.5、本来のテキストエンコーダーを使った Wan2.1 1.3B。

### ローダーとアダプターの API

独自の統合では、`_model` やチェックポイントのエンコード定数をインポートせず、`amafloat.integration` を使います。`cm.weights()` は不変の `WeightInfo`（名前、モジュール、形状、元と出力の dtype、共有重み）を返します。`CompressedCheckpoint(path).empty_state()` はモデル判定用の meta テンソルを提供し、`.state()` は通常のテンソルを読みます。圧縮された重みは `amafloat.load` が保持します。

デコード済み重みのコールバックを `weight_transform` で包むと、スケジューラーのエントリではなく `WeightInfo` を受け取れます。`LoraFactor`、`LoraBranch`、`add_lora_branches` は、`cm.set_factors` を通じてレイヤーと一緒にデコードされる因子に対応します。`cm.profile_budget(callback)` は 1 パスを計測してそのメモリ予算を適用し、`cm.baking` は再圧縮の状況を確認し、`cm.reset_weight(name)` はモデルローダーの後でオフロード用プレースホルダーを復元します。統合固有のフックやクローン状態は統合側で保持してください。ComfyUI ノードとその AmaFloat wheel の両方がこの API を含む必要があり、ノードだけを入れても古い wheel は更新されません。

パス前の基準値を取るメモリ計測には `cm.profile_budget(budget_factory=make_meter)` を使います。AmaFloat は `make_meter` を呼ぶ前に常駐重みを解放し、パス後に返された予算コールバックを評価します。

<a id="reproduce"></a>

## 🔁 再現手順

SANA、全パイプライン（[`scripts/diffusion_bench.py`](../../../scripts/diffusion_bench.py)）：

```bash
python scripts/diffusion_bench.py embed   --model models/sana-600m-1024 --out out/diff  # text encoder once, on the CPU
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode bf16
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode amaf  # --budget auto | MiB
python scripts/diffusion_bench.py compare --out out/diff                                     # latents identical?
```

測定方法：

- プロンプトの埋め込みは一度だけ計算するため、GPU 上にあるのはデノイザーと VAE だけです：SANA の 2.6B の Gemma 2 テキストエンコーダーは、それらと並べて 4 GB には入りません。Wan の実行では条件付けがランダムです（11 GB の UMT5-XXL エンコーダーがテスト機のディスクに入らなかったため）。ノイズ除去ステップのコストには影響しません。
- 毎回の実行前に GPU を ≤ 55 °C まで冷まし、BF16 と AmaFloat を交互に実行します。ノート PC の GPU は温度上昇により 12 ステップで ~5 % 遅くなるため、Wan のステップ時間は、冷えた GPU からの連続 12 ステップを両者同じ順序で測ったものです。
- SANA のチェックポイントは、fp16 版を BF16 として読み込んだものです：基準は BF16 のパイプラインです。

LoRAs ([`scripts/bench_lora.py`](../../../scripts/bench_lora.py)):

```bash
python scripts/bench_lora.py models/sana-600m-1024/transformer
```

---

⬅️ [サーバー](serving.md) · [🌐 すべての言語](../README.md) · [ComfyUI](comfyui.md) ➡️
