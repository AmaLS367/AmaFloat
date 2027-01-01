🌐 [English](../../../docs/older-gpus.md) · [Русский](../ru/older-gpus.md) · [简体中文](../zh-CN/older-gpus.md) · **日本語** · [한국어](../ko/older-gpus.md) · [Español](../es/older-gpus.md) · [Português (Brasil)](../pt-BR/older-gpus.md) · [Français](../fr/older-gpus.md) · [Deutsch](../de/older-gpus.md) · [Italiano](../it/older-gpus.md) · [Türkçe](../tr/older-gpus.md)

[概要](README.md) · [コマンドライン](cli.md) · [サーバー](serving.md) · [拡散モデル](diffusion.md) · [ComfyUI](comfyui.md) · **古い GPU** · [隠れた量子化](hidden-quantization.md) · [任意ビット幅と 8 ビット](varbit-and-8bit.md) · [モデルのベンチマーク](model-benchmarks.md) · [コミュニティのベンチマーク](community-benchmarks.md)

> このページは翻訳です。[英語の原文](../../older-gpus.md)と食い違う場合は、原文が正となります。

---

# 🕰️ 古い GPU、フル精度の重み：GTX 10xx、P100 とその仲間たち

**あなたの GTX 1060 はまだ終わっていません。** 3、6、8 GB のカードでは、VRAM が 3 分の 1 減るかどうかが、*out of memory* とモデルが動くことの分かれ目です。AmaFloat は**何も量子化せずに**その 3 分の 1 を取り戻します：重みは GPU 上で可逆圧縮されたまま、回答は BF16 とビット単位で同じです。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/older-gpus-vram-dark.svg">
  <img src="../../assets/older-gpus-vram-light.svg" alt="BF16 と AmaFloat --hz の合計 VRAM とカードの容量の比較：LFM3-1.7B が 3 GB カードに、Phi-3.5-mini が 8 GB カードに入るのは --hz だけ" width="900">
</picture>

**はじめに:** [カードを探す](#find-your-card) · [何が入るか](#what-fits) · [2 分で開始](#vulkan) · [Pascal での CUDA](#cuda) · [Fermi を OpenGL で](#opengl)

**次に:** [カードの結果を報告する](#report) · [トラブルシューティング](#troubleshooting) · [ComfyUI](#comfyui) · [内部の仕組み](#under-the-hood)

> [!IMPORTANT]
> ✅ **実際の GTX 1080 で動きました。** Linux でのコミュニティ報告（[#52](https://github.com/AmaLS367/AmaFloat/issues/52)）では、BF16、`--hz`、`--spec` のテキストが同一で、高速なプロンプト処理も動作しました。Windows、P100、これらのカードでの ComfyUI は未確認です。お持ちですか？ [4 つのコマンド](#report)が次の人の助けになります。

---

<a id="find-your-card"></a>

## 🔍 カードを探す

| お使いの GPU | ファミリー | ⚡ CUDA メガカーネル | 🌋 Vulkan |
| :--- | :--- | :--- | :--- |
| **GTX 16xx、RTX 20xx 以降**、T4 | Turing+ · `sm_75+` | ✅ [通常のビルド](serving.md#2-build) | ✅ `pip install amafloat` |
| **Titan V、V100** | Volta · `sm_70` | 🧪 CUDA 12 での通常のビルド | 🧪 お試しを |
| **GTX 1050 – 1080 Ti**, Titan Xp, P4, P40, P100 | Pascal · `sm_60` / `sm_61` | ✅ [**Pascal ビルド**](#cuda) | 🧪 お試しを |
| **GTX 750 Ti, 9xx** | Maxwell · `sm_5x` | — | 🧪 お試しを |
| **GTX 6xx / 7xx**, GT 730 (GK208) | Kepler · `sm_3x` | — | 🎲 [ドライバー次第](#vulkan) |
| **GTX 4xx / 5xx**, GT 730 (GF108) | Fermi · `sm_2x` | — | — Vulkan ドライバーなし、ただし ✅ [**OpenGL**](#opengl) |

✅ 測定済み · 🧪 動くはずだが、まだ報告なし · 🎲 望み薄

はい、GT 730 は 2 回出てきます。異なる 2 種類のチップが同じ名前で売られていました。どちらの世代かを調べるには：

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv     # 6.1 means sm_61, Pascal
```

<a id="what-fits"></a>

## 🎒 何が入るか

| お使いのカード | モデル | BF16 | AmaFloat `--hz` | |
| :--- | :--- | ---: | ---: | :--- |
| **2–3 GB** · GTX 1050, 1060 3 GB | Qwen3-0.6B | 1672 MiB | **1320 MiB** | より長いチャットの余裕あり |
| | Qwen3.5-0.8B | 1640 MiB | **1192 MiB** | より長いチャットの余裕あり |
| **3 GB** · GTX 1060 3 GB | **LFM3-1.7B** | 3496 MiB ❌ | **2440 MiB** ✅ | **AmaFloat でのみ可** |
| **4–6 GB** · GTX 1050 Ti, 1060 6 GB | **Gemma 4 E2B** | 重みだけで 4384 MiB | **3144 MiB** ✅ | 4 GB では **AmaFloat でのみ可** |
| **8 GB** · GTX 1070, 1080 | Phi-4-mini | 8050 MiB、ぎりぎり | **5938 MiB** ✅ | 2 GB の余裕 |
| | **Phi-3.5-mini** | 9042 MiB ❌ | **6930 MiB** ✅ | **AmaFloat でのみ可** |
| **16 GB** · P100 | **Qwen2.5-7B** | メモリ不足 | **10344 MiB** ✅ | **AmaFloat でのみ可** |

**数値の読み方**

- 💾 **節約量はどの GPU でも同じです。** 重みのサイズはどの GPU でもまったく同じなので、RTX 3050 と T4 で測ったこれらの合計は、お使いのカードでも良い目安になります。同じ GPU でデスクトップを表示している場合は、少し余裕を残してください。
- 🏎️ **ここでは、古いカード = 遅いカードではありません。** デコードを主に左右するのはメモリ速度で、GTX 1060 6 GB の公称値は **192 GB/s**、ベンチマークに使っている RTX 3050 Laptop（実測 ~172 GB/s）と同等です。
- ⚖️ ***正直な限界:*** 重みの展開には演算も必要で、Pascal はその能力が低めです。GPU によっては、両方が入る場合に `--hz` が BF16 より遅くなります。130 W に制限した GTX 1080 では、LFM3-1.7B が `--hz` で **69.7 tok/s**（BF16 は 62.5）、Qwen3-0.6B が 139.9（BF16 は 143.2）、`--hz --spec` で **273** です（[#52](https://github.com/AmaLS367/AmaFloat/issues/52)）。

<a id="vulkan"></a>

## 🌋 2 分で開始：Vulkan

Rust も CUDA ツールキットもコンパイルも不要です。**まずこちらを試してください：**

```bash
pip install amafloat
amafloat doctor                  # does it see your card?
amafloat run Qwen/Qwen3-0.6B     # chat
```

<details>
<summary><b>Pascal より古いカードですか？先にドライバーを確認</b></summary>

AmaFloat には、次の機能が `true` で、サブグループが 32 の Vulkan 1.2 が必要です：

```bash
vulkaninfo | grep -E 'deviceName|apiVersion|shaderInt64|bufferDeviceAddress |scalarBlockLayout|storageBuffer16BitAccess|subgroupSize '
```

Linux では `vulkaninfo` は `vulkan-tools` パッケージに含まれます。

</details>

<a id="cuda"></a>

## ⚡ フルパワー：Pascal での CUDA メガカーネル

`--mtp` とメガカーネルを使いたいですか？NVIDIA は CUDA 13 で Pascal を外しましたが、**CUDA 12 ならまだビルドでき**、私たちも対応しています。

**必要なもの:** [Rust](https://rustup.rs)、CUDA **12.4–12.9** ツールキット、それに対応する NVIDIA ドライバー（Pascal に対応するのは 580 系が最後）。

### 🐧 Linux

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
AMAF_PTX_ARCH=60 CUDA_COMPUTE_CAP=70 CUDARC_CUDA_VERSION=12060 \
  cargo build --release -p amafloat-cli -p amafloat-engine
```

これは CUDA 12.6 の場合です。12.4 なら `12040`、12.8 なら `12080` と書きます。ツールキットが特殊な場所にある場合は `CUDA_ROOT=/path/to/cuda` を加えてください。

<a id="windows"></a>

### 🪟 Windows

**先にインストールするもの:**

- 🧰 [Visual Studio 2022 Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe)（**Desktop development with C++** を含む）
- 🦀 [Rust](https://rustup.rs)、[Git](https://git-scm.com)、Python
- 🟩 [CUDA Toolkit 12.6](https://developer.nvidia.com/cuda-toolkit-archive)、**13 ではなく**。*Custom* を選び、お使いのドライバーのほうが新しければドライバーのチェックを外します

次に、スタートメニューから **x64 Native Tools Command Prompt for VS 2022** を開きます（PowerShell ではありません）：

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

`nvcc --version` が 12.6 と表示するはずです。初回のビルドには時間がかかるので、お湯でも沸かしましょう。☕

> [!NOTE]
> 🧪 **二重の未踏地帯。** このビルドも、Windows + Pascal でのメガカーネルも、まだ誰も試していません。メガカーネルには *cooperative launch* が必要ですが、これらのカードで Windows ドライバーが許可するかは分かりません。拒否されたら[お知らせください](#report)。[Vulkan エンジン](#vulkan)には不要です。

> [!TIP]
> **このビルドは Pascal 専用にしてください。** 新しいカードでも動きますが低速です：RTX 3050 で約 5 %（Qwen3-0.6B `--hz`）、`--spec` では 16–18 % 遅くなります。新しいカードには[通常のビルド](serving.md#2-build)がふさわしいです。

<details>
<summary><b>古い PC に Rust がありませんか？別の PC で Docker を使ってビルド</b></summary>

```bash
scripts/build_colab.sh --pascal      # → target/colab-pascal/amafloat-<commit>-pascal.tar.gz
```

アーカイブをコピーして展開します。古い PC に必要なのはドライバーと CUDA 12 のライブラリだけで、コンパイラは不要です。

</details>

<a id="opengl"></a>

## 🧟 Vulkan も CUDA もない？ OpenGL があります

以前ここには Fermi について「そろそろ引退」と書いていました。ところが **GT 730 2 GB**（GF108、2010 年のチップ）が、
Linux に付属するオープンソースドライバーで、SmolLM2-135M をフル BF16 精度の **18 tok/s** で動かしました。

OpenGL エンジンに必要なのは **Linux と OpenGL 4.3** だけです。ツールキットも、プロプライエタリドライバーも、シェーダーコンパイラーも不要です：

```bash
cargo build --release -p amafloat-engine --no-default-features --features opengl --bin amafloat-run --bin amafloat-serve

hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir models/smollm2-135m
target/release/amafloat-run --backend opengl --model models/smollm2-135m --chat --prompt "Why is the sky blue?"
```

| GT 730 (GF108, 2 GB DDR3, nouveau), SmolLM2-135M-Instruct | プロンプト | 生成 |
| :--- | ---: | ---: |
| 短いチャット（入力 16 トークン） | 46 tok/s | **17.8 tok/s** |
| 長いプロンプト（入力 713 トークン） | 45 tok/s | **13.4 tok/s** |

**数字の読み方**

- 🐌 **カードは全速ですらありませんでした。** nouveau は 700 MHz のところを 405 MHz のままにしていて、私たちも変えていません。
- 🧩 **動くもの:** BF16 重みの Llama 系モデル（Llama、SmolLM2、Mistral、Qwen2、Qwen3）。`.safetensors` または
  `.amaf` から、`amafloat-run` と `amafloat-serve` で。
- ⚖️ ***正直な限界:*** 重みは VRAM に**非圧縮**で置かれます。`--hz`、`--kvz`、投機的デコードはありません：
  `.amaf` が節約するのはディスク容量だけです。Vulkan があるなら [Vulkan](#vulkan) を使ってください。
- 🎯 **CPU と照合済み:** 実モデルで 32 ステップ実行したとき、logits の差は最大 0.38 で、最有力トークンが変わるのは
  2 つがほぼ同点の場合だけです。同じテストは RTX 3050 と Intel UHD でも通ります。

GPU が複数ある場合は `--device N` で選びます。`AMAF_GL_PROFILE=1` で時間の内訳が分かります。

<a id="report"></a>

## 🏁 カードの結果を報告する：4 つのコマンド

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
<summary><b>🪟 Windows で同じことをする</b></summary>

ビルドに使ったコマンドプロンプトのウィンドウで：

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

- 🎯 **1、2、3 が同じテキストを表示しましたか？** それが可逆圧縮の効果です。あなたの GTX は 🧪 から ✅ に変わります。
- 🔁 **4 だけ 1、2 語違いますか？** 問題ありません：同じ数を別の順序で足しているためです。
- 🚨 **意味不明な出力、または同じ実行を 2 回して結果が違いますか？** 本物の Pascal のバグです。私たちが最も欲しい報告です。

成功でも失敗でも、出力全体を添えて **[📬 issue を作成](https://github.com/AmaLS367/AmaFloat/issues/new/choose)** してください。どちらもこのページの前進につながります。

<a id="troubleshooting"></a>

## 🛠️ トラブルシューティング

<details>
<summary><b>うまくいかないとき</b></summary>

| メッセージ | 対処 |
| :--- | :--- |
| `... is sm_61, this build needs sm_75+` | 通常のビルドです。`AMAF_PTX_ARCH=60` と CUDA 12 でビルドし直してください。 |
| `nvcc cannot target sm_60, use a CUDA 12 toolkit` | `nvcc` が CUDA 13 のものです。`CUDA_ROOT` を CUDA 12 のツールキットに向けてください。 |
| `the NVIDIA driver is older than the CUDA toolkit` | ドライバーを更新するか（580 系まで）、より古い CUDA 12 を使ってください。 |
| `batched prefill off (...)` | 回答は正しいままで、長いプロンプトが遅くなるだけです。ぜひお知らせください：Pascal でこうなるのかを知りたいのです。 |
| `--dflash` が cuBLAS のエラーで停止する | 原因は同じです。`--spec` には不要です。 |
| `need ... shared bytes per block, device limit ...` | このモデルの MLP は、BF16 ではこのカードに対して幅が広すぎます。`--hz` を試してください：その入力を半分の容量に詰めます。 |
| Windows での初回実行時の `NOT_SUPPORTED` | ドライバーがこのカードで cooperative launch を許可していない可能性があります。[Vulkan](#vulkan) を使い、ぜひ報告してください。 |
| `--engine candle` が失敗する | 想定どおりです。`sm_70` が必要です。いずれにせよ既定のエンジンのほうが高速です。 |

</details>

<a id="comfyui"></a>

## 🎨 GTX 10xx での ComfyUI

画像も生成できます：`amafloat-torch` の wheel は **0.2.1 以降** `sm_60` 向けにコンパイルされているため、1 つの wheel で Pascal 以降すべてに対応します。PyTorch 自体もお使いのカードに対応している必要があるので、その CUDA 12.6 ビルドを選んでください。Pascal での ComfyUI の報告はまだありません。

👉 [ノードをインストール](comfyui.md#-install)

<a id="under-the-hood"></a>

## 🔬 内部の仕組み：Pascal に必要だったこと

- 🚦 **新しい信号機。** メガカーネルは 1 つの長い GPU プログラムで、各ブロックがステップごとに互いを待ちます。新しい GPU には専用の命令がありますが、Pascal ではメモリフェンスとアトミックカウンターがその役目を果たします。
- 🧠 **互いに話さないキャッシュ。** Pascal では、あるコアの L1 キャッシュは別のコアが書いたばかりの内容に気づきません。そのためブロックが黙って古い値を読み、でたらめな回答を出すことがありました。Pascal ビルドは、そうしたデータを共有の L2 から読みます。重みは変わらないので、高速な経路のままです。
- 🧮 **信頼せよ、されど検証せよ。** 高速なプロンプト処理は cuBLAS の BF16 行列積に頼っています。Pascal では、エンジンがまず小さな積を試して答えを確認し、誤りや欠落があれば、プロンプトをトークンごとに処理します。
- 🤖 **動き続けます。** CI がすべてのカーネルを `sm_60` 向けにコンパイル・アセンブルするため、新しい GPU 向けの変更が古い GPU 用のビルドを気づかれずに壊すことはありません。

---

⬅️ [ComfyUI](comfyui.md) · [🌐 すべての言語](../README.md) · [隠れた量子化](hidden-quantization.md) ➡️
