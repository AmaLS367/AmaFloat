🌐 [English](../../../README.md) · [Русский](../ru/README.md) · [简体中文](../zh-CN/README.md) · **日本語** · [한국어](../ko/README.md) · [Español](../es/README.md) · [Português (Brasil)](../pt-BR/README.md) · [Français](../fr/README.md) · [Deutsch](../de/README.md) · [Italiano](../it/README.md) · [Türkçe](../tr/README.md)

**概要** · [コマンドライン](cli.md) · [サーバー](serving.md) · [拡散モデル](diffusion.md) · [ComfyUI](comfyui.md) · [古い GPU](older-gpus.md) · [隠れた量子化](hidden-quantization.md) · [任意ビット幅と 8 ビット](varbit-and-8bit.md) · [モデルのベンチマーク](model-benchmarks.md) · [コミュニティのベンチマーク](community-benchmarks.md)

> このページは翻訳です。[英語の原文](../../../README.md)と食い違う場合は、原文が正となります。

---

<p align="center">
  <img src="../../readme/amafloat-avatar.webp" width="260" height="260" alt="AmaFloat プロジェクトのエンブレム">
</p>

<h1 align="center">AmaFloat</h1>

<p align="center"><strong>BF16 重みの可逆圧縮と推論ランタイム：重みはビット単位で正確、VRAM は ~33% 削減、デコードは高速化</strong></p>

<p align="center">
  <a href="https://github.com/AmaLS367/AmaFloat/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/AmaLS367/AmaFloat/ci.yml?branch=master&style=flat-square&logo=githubactions&logoColor=white&label=CI" alt="CI"></a>
  <a href="https://pypi.org/project/amafloat/"><img src="https://img.shields.io/badge/PyPI-pip%20install%20amafloat-3775A9?style=flat-square&logo=pypi&logoColor=white" alt="PyPI"></a>
  <a href="https://github.com/AmaLS367/AmaFloat"><img src="https://img.shields.io/badge/Rust-2024%20Edition-000000?style=flat-square&logo=rust&logoColor=white" alt="Rust"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/CUDA-sm__75%2B-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA sm_75+"></a>
  <a href="#vulkan-engine"><img src="https://img.shields.io/badge/Vulkan-1.2-AC162C?style=flat-square&logo=vulkan&logoColor=white" alt="Vulkan 1.2"></a>
  <a href="#metal-engine"><img src="https://img.shields.io/badge/Metal-3%20(Apple%20Silicon)-000000?style=flat-square&logo=apple&logoColor=white" alt="Metal 3"></a>
  <a href="#cpu-benchmarks"><img src="https://img.shields.io/badge/CPU-x86__64%2FARM64-0EA5E9?style=flat-square" alt="CPU"></a>
  <a href="#mistralrs"><img src="https://img.shields.io/badge/mistral.rs---isq%20amaf-38BDF8?style=flat-square" alt="mistral.rs ISQ amaf"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Precision-Lossless%20BF16-4F46E5?style=flat-square" alt="Lossless BF16"></a>
  <a href="../../../LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0 License"></a>
</p>

<p align="center">
  <a href="https://hf.co/collections/AmaLS367/amafloat"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Ready--to--run%20.amaf%20models-FFD21E?style=for-the-badge" alt="AmaFloat models on Hugging Face"></a>
  <a href="https://modelscope.ai/profile/AmaLs367"><img src="https://img.shields.io/badge/ModelScope-Ready--to--run%20.amaf%20models-624AFF?style=for-the-badge" alt="AmaFloat models on ModelScope"></a>
  <br>
  <sub>SmolLM2 · Qwen2.5 / 3 / 3.5 / 4 · LFM3 · Gemma 4 · Phi-3.5 / 4-mini · Nanbeige 4.3 · SenseNova-Loop · Dory 2.0 · Muse Glimmer 1.5 — 4 GB のノート PC から、16 GB の T4 で動く Qwen3.5-9B、Qwen4-35B-A3B、Muse Glimmer 1.5 30B まで</sub>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_colab.ipynb"><img src="https://img.shields.io/badge/Colab-Run%20on%20a%20free%20T4-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
  <a href="https://kaggle.com/kernels/welcome?src=https://github.com/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_kaggle.ipynb"><img src="https://img.shields.io/badge/Kaggle-Run%20on%20a%20free%20T4-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Open in Kaggle"></a>
  <br>
  <sub>ブラウザで試す：Colab のビルド済み CUDA アーカイブを使い、無料の T4 で BF16 と <code>--hz</code> を比較</sub>
</p>

<p align="center">
  <a href="#quick-start">クイックスタート</a> ·
  <a href="#benchmarks">ベンチマーク</a> ·
  <a href="#speculative-decoding">投機的デコードと MTP</a> ·
  <a href="#bit-split">Bit-Split</a> ·
  <a href="#qwen4-moe">Qwen4 MoE</a> ·
  <a href="#variants">モデルのバリアント</a> ·
  <a href="#diffusion">拡散モデルと ComfyUI</a> ·
  <a href="#speech">音声</a> ·
  <a href="#vulkan-engine">Vulkan &amp; Metal</a> ·
  <a href="#mistralrs">mistral.rs</a> ·
  <a href="serving.md">サーバー</a> ·
  <a href="older-gpus.md">古い GPU</a> ·
  <a href="#how-it-works">仕組み</a> ·
  <a href="#roadmap">ロードマップ</a>
</p>

**AmaFloat** は、BF16 の LLM と拡散モデルのための可逆圧縮コーデック兼マルチバックエンド推論ランタイムです。純粋な Rust、CUDA、Vulkan、Metal で書かれています。**出力はビット単位で同一、VRAM は ~33% 削減、デコードは高速化**。

各 BF16 重みには、一律 16 ビットではなく、指数部が実際に必要とするビット数だけを割り当てます。重みはハフマン符号化されたまま VRAM に置かれ、GEMV カーネル内のレジスタでその場でデコードされます。キャリブレーションデータは不要、パープレキシティの劣化はゼロ、量子化誤差もゼロです。

- 🎯 **ビット単位で正確な可逆 BF16（サイズ ~67%）。** `.amaf` で重みを BF16 サイズの **66.9–67.7%** に圧縮します（テンソルごとに CRC-32。ファイルは v3 で、[隠れた量子化](hidden-quantization.md)、ベースモデルとの差分、パックされた量子化重みに必要な場合のみ v4–v6）。往復後は **SHA-256 がビット単位で一致**し、パープレキシティの劣化もキャリブレーション用データセットも不要です。
- 🚀 **デコードが速くなり、入らなかったモデルもフルスピードで動きます。**
  - **RTX 5080 16 GB:** VRAM に収まる 4B–7B モデルで **+16.8% ～ +27.2%** 高速（`Qwen3-4B` `108.5 → 131.2`、`Gemma 4 E4B` `83.7 → 97.8`、`Mistral-7B-v0.2` `65.7 → 83.6 tok/s`、**2.0–3.7 GiB** 節約）。8B–9B モデルでは、重みをあふれさせずすべて VRAM に保つことで **×15.0 ～ ×27.1**（`Llama-3.1-8B` `5.3 → 79.4`、`Qwen3-8B` `2.6 → 70.6`、`Qwen3.5-9B` `3.0 → 71.1 tok/s`）。
  - **RTX 3050 4 GB:** **Gemma 4 E2B** が `3144 MiB` で可逆のまま **42.5 tok/s** で動作します（BF16 は重みだけで `4384 MiB` 必要で、入りません）。**LFM3-1.7B** はメガカーネルで **+23.3%** 高速になり（`47.2 → 58.2 tok/s`）、`mistral.rs` では 24 層すべてを GPU に置くことで **×16.7** 高速になります。
  - *正直な限界:* 非常に高速な GPU や ALU の弱い GPU では、0.6B の極小モデルは ALU 律速になることがあります（`+15.9%` RTX 3050、`+2.0%` RTX 4080M、`−8.3%` RTX 5080、`−34.8%` RTX 2050、`~−10%` T4）。大きく高速化するのは 1.7B 以上のモデル、または VRAM に余裕がない場合です。
- ⚡ **可逆の高速化スタック一式。** **投機的デコード（`--spec` / `--mtp`）** は **×2.5–×2.7** に達し（Qwen3.5-0.8B のコード編集で `102 → 277 tok/s`、出力はバイト単位で同一）、**可逆 KV キャッシュ（`--kvz`）** は KV の VRAM を **0.77–0.81×** に減らし、**MoE エキスパートキャッシュ（`--expert-cache`）** は 114 GB の **Qwen4-35B-A3B** を 32 GB の GPU 予算で **57.1 tok/s**（**×2.6**）で動かします。
- 🎨 **`diffusers` と ComfyUI でビット単位に同一の拡散推論。** そのまま組み込める `amafloat-torch` は、SANA 600M で **−280 MiB**（2048² でステップ `+0.7%`）、4 GB カードの Wan2.1 1.3B でピーク VRAM を **−896 MiB** 節約し、適応的な VRAM 予算（`set_budget`）も備えます。
- 🗣️ **4 GB のノート PC で音声合成。** Qwen3-TTS が `amafloat-tts` または OpenAI の音声 API で 10 言語を話します。BF16 が収まらない環境で 1.7B モデルが**実時間の 1.8 倍**で動きます（[詳細](#speech)）。
- 🌐 **1 行でインストール、幅広いエコシステム。** `pip install amafloat`（Windows と Linux の Vulkan）、可搬な CUDA メガカーネル（`sm_75+`）、Apple Silicon 向け Metal 3、OpenAI / Ollama / Anthropic API サーバー（`amafloat serve`）、`mistral.rs --isq amaf`、そして純粋な Rust の `.amaf` コーデック（`amafloat-core`、ML/GPU 依存なし）。

---

<a id="quick-start"></a>

## 🚀 クイックスタート

[PyPI から AmaFloat をインストール](https://pypi.org/project/amafloat/)して、ターミナルでチャットを始めましょう。PyPI の wheel には **Windows x64** と **Linux x86-64 (glibc 2.39+)** 向けの **Vulkan** エンジンが含まれます。Rust コンパイラも CUDA ツールキットも不要で、Vulkan 対応の GPU ドライバーと `curl` だけで動きます。

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

例のモデルは、**互換性のある任意の Hugging Face モデル ID、ショートカット（`amafloat models`）、ローカルディレクトリ**に置き換えられます。Hub から初めて実行するとき、AmaFloat は既製の `.amaf` 重みがあればそれをダウンロードし、なければ BF16 の `.safetensors` をダウンロードして、シャードごとに可逆圧縮しながらローカルキャッシュ（`~/.amafloat/models`）に保存します。

メッセージを入力して Enter を押します。`/clear` で新しい会話を開始し、`/exit` で終了します。

### OpenAI / Ollama / Anthropic API サーバーを起動する

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

任意の OpenAI クライアントの接続先を `http://127.0.0.1:8080/v1` にしてください（同じサーバーが Ollama の `/api/chat` と Anthropic の `/v1/messages` にも対応します）。

> [!TIP]
> **CUDA メガカーネル（`--mtp`、`--offload`、`--bit-split`、複数 GPU、NVIDIA での最大スループット）を使いたい場合は、** `cargo build --release -p amafloat-cli -p amafloat-engine` でソースからビルドします。[ソースからのビルド](cli.md#source-builds)を参照してください。
>
> 🕰️ **GTX 1060 などの古いカードをお持ちですか？** 何が入り、どう動かすかはこちら：[古い GPU、フル精度の重み](older-gpus.md)。
>
> 🧟 **Fermi でも動きます。** 2010 年の GT 730（Vulkan も CUDA もなし）が、フル精度の BF16 重みのまま 18 tok/s で会話します：[OpenGL バックエンド](older-gpus.md#opengl)。
>
> **[CLI パッケージガイド](cli.md)** · [スタンドアロン ZIP のダウンロード](https://github.com/AmaLS367/AmaFloat/releases/latest) · [サーバーとクライアントのガイド](serving.md) · [vLLM](vllm.md) · [音声合成](speech.md) · [拡散モデルと ComfyUI](diffusion.md) · [隠れた量子化](hidden-quantization.md)

---

### 対応バックエンド

| バックエンド | 状態 | 備考 |
| :--- | :--- | :--- |
| **CUDA** (`sm_75+`) | ✅ 対応 | 常駐メガカーネル（`amafloat-run` / `amafloat-serve`）、投機的デコード（`--spec` / `--mtp` / `--dflash`。`--spec` / `--dflash` は Vulkan でも利用可）、`mistral.rs --isq amaf`。`sm_75` PTX により、1 つのビルドが Turing 以降のすべての NVIDIA GPU で動きます（T4、A10/A10G、A100、L4、H100、B200、RTX 20xx–50xx）。`sm_70` の V100 は CUDA 12 で未検証です。**Pascal**（GTX 10xx、P100）には専用ビルドがあります：[CUDA 12 での `sm_60`](older-gpus.md)、🧪 該当 GPU ではまだ実行していません。 |
| **Vulkan** (`1.2`) | ✅ 対応 | `pip install amafloat` とスタンドアロン ZIP の基盤です（`--backend vulkan`、AMD・Intel・NVIDIA）。Llama 系、LFM3、Nanbeige、Phi-3/3.5/4-mini、Qwen3.5、SenseNova-Loop、Gemma 4、Muse Glimmer 1.5、エキスパートをホスト可視メモリに置く Qwen4 MoE に対応し、BF16、`--hz`、`--kvz`、バッチプリフィル、スナップショットが使えます（[詳細](#vulkan-engine)）。 |
| **Metal** (`Metal 3`) | ✅ 対応 | Apple Silicon（`--backend metal`）：同じエンジンと生成された MSL カーネル（`ops.comp` → SPIR-V → MSL）で、Vulkan のすべてのモデルとオプションに対応（[詳細](#metal-engine)）。M3 Max では BF16 と `--hz` の logits が一致します（[#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50)）。速度は未チューニングです。 |
| **OpenGL** (`4.3`) | ✅ 対応 | Linux、`--backend opengl`、ソースビルド：Vulkan も現行の CUDA も使えない GPU 向け。BF16 の Llama 系モデル（`--hz` なし）。Fermi 世代の GT 730 が SmolLM2-135M を 18 tok/s で実行します（[ガイド](older-gpus.md#opengl)）。新規で、非常に古い GPU 向けです。 |
| **CPU** | ✅ 対応 | `mistral.rs --cpu --dtype bf16 --isq amaf`（共有の `HgemvLayout` により RAM を ~46% 削減）、`amafloat-run --engine candle --cpu`、`amafloat bench`。 |
| **PyTorch / ComfyUI** | ✅ 対応 | `amafloat-torch`（`crates/amafloat-torch`、`import amafloat`）と、`diffusers` / Wan2.1 / SANA 向けの [`comfyui/`](../../../comfyui) ノード（[詳細](#diffusion)）。 |

---

<a id="benchmarks"></a>

## 📊 ベンチマーク

特に断りのない限り、メンテナーの GPU 測定は **NVIDIA GeForce RTX 3050 Laptop GPU（4 GB、`sm_86`、実測ピーク ~172 GB/s、電力上限 40 W）** で行いました。

> [!TIP]
> **自分のマシンで測定する:** `python3 scripts/benchmark.py` を実行し（コマンド 1 つ、GPU でも CPU のみでも可）、結果を共有してください。コミュニティの全提出結果：[docs/community-benchmarks.md](community-benchmarks.md)。
>
> **別のモデルが必要ですか？** [圧縮やベンチマークをリクエスト](https://github.com/AmaLS367/AmaFloat/issues/new?template=model_request.yml)できます。モデル名を入力するだけです。

### RTX 5080 16 GB（4B–9B）：VRAM 内で高速、BF16 があふれると ×15–×27

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="RTX 5080 16 GB のコミュニティベンチマーク：Qwen3-4B、Gemma-4-E4B-it、Mistral-7B-v0.2、Llama-3.1-8B、Qwen3-8B、Qwen3.5-9B の合計 VRAM とデコード速度、BF16 と AmaFloat --hz の比較" width="900">
</picture>

バッチ 1 の貪欲デコード、400 トークン、Windows 11（[コミュニティの実行 #4–#9](community-benchmarks.md#rtx-5080-4b-9b)）：

| モデル | BF16 デコード | `--hz` デコード | 高速化 | VRAM Δ | BF16 とのロジット比較 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3-4B-Instruct-2507** | `108.5 tok/s` | **`131.2 tok/s`** | **+21.0%** | `−2080 MiB` | 同一 |
| **Gemma-4-E4B-it** | `83.7 tok/s` | **`97.8 tok/s`** | **+16.8%** | `−2142 MiB` | 同一 |
| **Mistral-7B-Instruct-v0.2** | `65.7 tok/s` | **`83.6 tok/s`** | **+27.2%** | `−3808 MiB` | `\|diff\|` ≤ 0.094 |
| **Llama-3.1-8B-Instruct** | `5.3 tok/s` *（あふれ）* | **`79.4 tok/s`** | **×15.0** | `−2838 MiB` | `\|diff\|` ≤ 0.109 |
| **Qwen3-8B** | `2.6 tok/s` *（あふれ）* | **`70.6 tok/s`** | **×27.1** | `−2541 MiB` | `\|diff\|` ≤ 0.188 |
| **Qwen3.5-9B** | `3.0 tok/s` *（あふれ）* | **`71.1 tok/s`** | **×23.4** | `−2160 MiB` | `\|diff\|` ≤ 0.125 |

### 重みの可逆圧縮（`.safetensors` → `.amaf`）

<p align="center">
  <img src="../../readme/compression.webp" width="960" alt="BF16 の .safetensors 重みを .amaf に圧縮：Qwen3.5-0.8B 1.747 → 1.177 GB、LFM3-1.7B 3.458 → 2.325 GB、往復後も SHA-256 がビット単位で一致">
</p>

| モデル | BF16 サイズ | `.amaf` サイズ | 比率 | 往復検証 |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3.5-0.8B** | `1.747 GB` | `1.177 GB` | **67.4 %** | ビット単位で同一（SHA-256） |
| **LFM3-1.7B** | `3.458 GB` | `2.325 GB` | **67.2 %** | ビット単位で同一 |

ディスク圧縮の全表（最大は **Qwen4-35B-A3B**：`113.647 → 76.309 GB`、**67.1%**。**Muse Glimmer 1.5 30B**：`59.553 → 40.126 GB`、**67.4%**）：[docs/model-benchmarks.md#size-on-disk](model-benchmarks.md#size-on-disk)。

> [!TIP]
> **8 ビット（`FP8` / `INT8`）、任意のビット幅（`1..=64`）、隠れた量子化**：`.amaf` は `.safetensors` のすべての dtype を扱い（`FP8 E4M3` で `~82.6%`、`INT8` で `~88.3–89.0%`、テンソルごとに CRC-32。[docs/varbit-and-8bit.md](varbit-and-8bit.md) を参照）、逆量子化されたグリッド（`int2`–`int8`、`FP8 E4M3`、`FP4 E2M1`）や F32 に格納された BF16 重みを自動検出します（完全に量子化されたチェックポイントで `57–71%` 節約。[docs/hidden-quantization.md](hidden-quantization.md) を参照）。新しい符号化が不要なファイルは v3 のままです。

<a id="mistralrs"></a>

### `mistral.rs` でのエンドツーエンド（`--features cuda`、`flash-attn` なし）

`IsqType::AmaFloat`（`--isq amaf`）として統合されています。線形射影と共有された埋め込みを圧縮し、互換性のない形状や dtype では自動的に `UnquantLinear` に切り替わります。

#### Qwen3.5-0.8B（`ISQ AmaFloat x187`、スキップ 0、CUDA Graphs 有効）

<p align="center">
  <img src="../../readme/mistral-qwen.webp" width="960" alt="mistral.rs での Qwen3.5-0.8B：VRAM が 512 MiB 減り、空きが 420 MiB 増え、KV キャッシュのコンテキストは 2.2–2.6 倍、デコードは 6.8% 高速">
</p>

| 指標 | 通常の BF16（`--dtype bf16`） | AmaFloat（`--dtype bf16 --isq amaf`） | 差 |
| :--- | :--- | :--- | :--- |
| **VRAM 使用量（起動時）** | `2031 MiB` | `1519 MiB` | **−512 MiB** |
| **起動後の空き VRAM（`run`）** | `1751 MiB` | `2171 MiB` | **+420 MiB** |
| **KV キャッシュの自動予算** | `48 MiB`（`4,096` tok） | `107–127 MiB`（`9,056–10,784` tok） | **コンテキスト ×2.2–2.6** |
| **デコード（`bench`、128 tok @ d4、3 回）** | `100.0 ± 0.1 T/s` (`10.00 ms/tok`) | `106.8 ± 0.1 T/s` (`9.36 ms/tok`) | **+6.8 % 高速** |
| **プリフィル / TTFT（`bench`、64 tok）** | `21.07 ms` (`3037.4 T/s`) | `39.84 ms` (`1606.4 T/s`) | +18.77 ms（一時展開） |
| **プリフィル / TTFT（`bench`、256 tok）** | `58.53 ms` (`4374.3 T/s`) | `76.94 ms` (`3327.2 T/s`) | +18.41 ms（一時展開） |

#### LFM3-1.7B（BF16 で `3.3 GB`：4 GB VRAM に収める実例）

<p align="center">
  <img src="../../readme/mistral-lfm3.webp" width="960" alt="4 GB GPU での LFM3-1.7B：BF16 は 24 層中 6 層を CPU にオフロードし、AmaFloat は 24 層すべてを GPU に保ち、デコードは 16.7 倍高速">
</p>

| 指標 | 通常の BF16（`--dtype bf16`） | AmaFloat（`--dtype bf16 --isq amaf -n 0:24`） | 差 |
| :--- | :--- | :--- | :--- |
| **4 GB GPU に 100% 収まる（24/24 層）** | **いいえ**（`3439 MiB`、KV 用の残り `0 MiB`） | **はい**（`ISQ AmaFloat x154`、24 層すべて GPU） | **4 GB に収まる** |
| **VRAM 使用量（24 層を GPU に配置）** | `3439 MiB` | `2415 MiB` | **−1024 MiB** |
| **起動後の空き VRAM** | `0 MiB`（全層 GPU では起動不可） | `1345 MiB`（KV `16 MiB` / コンテキスト `512` 込み） | **+1345 MiB** |
| **動作する層の配置** | `18 GPU + 6 CPU`（自動オフロード） | `24 GPU + 0 CPU` | **CPU オフロードなし** |
| **デコード（`bench`、64 tok @ d4、2 回）** | `3.1 ± 0.0 T/s` (`321.90 ms/tok`) | `51.7 ± 0.1 T/s` (`19.35 ms/tok`) | **×16.7 高速** |
| **プリフィル / TTFT（`bench`、64 tok）** | `506.95 ms` (`126.2 T/s`) | `82.16 ms` (`779.0 T/s`) | **×6.2 高速** |
| **プリフィル / TTFT（`bench`、256 tok）** | `1052.17 ms` (`243.4 T/s`) | `140.03 ms` (`1828.2 T/s`) | **×7.5 高速** |

> [!NOTE]
> **`mistral.rs` での精度**：`dequantize_w()`、`M > 1` の cuBLAS matmul、`embedding_forward` は、`mistralrs-quant` の CUDA テストで BF16 と**ビット単位で同一**であることを確認済みです。事実を問う貪欲デコードは単語単位で一致します。長い貪欲な続きが分岐しうるのはロジットがほぼ同点のときだけで、`hgemv` と `UnquantLinear` の `gemv`/cuBLAS で BF16 FMA の加算順序が異なるためです。

<a id="cpu-benchmarks"></a>

#### CPU（`mistral.rs --cpu --dtype bf16`、Intel Core i5-11400H 上の Qwen3.5-0.8B、6C/12T）

<p align="center">
  <img src="../../readme/cpu.webp" width="960" alt="CPU での Qwen3.5-0.8B：RAM は 46% 減、デコード速度は同じ">
</p>

`mistralrs bench --cpu --dtype bf16 --prompt-len 64 --gen-len 32` で測定（`ISQ AmaFloat x187`）。メモリは `/proc/<pid>/status` から取得（`--prompt-len 16 --gen-len 16`）。エンドツーエンドの `mistral.rs --cpu` では、デコード速度を保ったまま定常時の RAM が **~46%** 減ります。一方、単体の `amafloat bench` では、その場でのデコードは速度と引き換えです：メモリ帯域律速の AVX2+FMA ベクトル化 BF16 GEMV に対して `−79%` ～ `−84%` となる代わりに、重みは `~31%` 小さくなります（[コミュニティの CPU 結果](community-benchmarks.md#cpu-results)を参照）。

| 指標 | 通常の BF16（`--dtype bf16`） | AmaFloat（`--dtype bf16 --isq amaf`） | 差 |
| :--- | :--- | :--- | :--- |
| **定常時の RSS（ロード後 / bench）** | `3.3–3.4 GiB` | `1.78–1.87 GiB` | **−1.5 GiB (~−46 %)** |
| **ロード時のピーク RSS（`VmHWM`、一時的）** | `~3.88 GiB` | `~3.92 GiB` | ISQ 符号化中の一時的な値 |
| **TTFT / プリフィル（`bench`、64 tok）** | `54.3 ± 4.8 T/s` (`1188 ms`) | `40.7 ± 1.1 T/s` (`1575 ms`) | ~25 % 低速（一時展開） |
| **デコード（`bench`、32 tok @ d4）** | `1.5 ± 0.1 T/s` (`648 ms/tok`) | `1.5 ± 0.0 T/s` (`656 ms/tok`) | デコード速度は同じ |

<a id="megakernel"></a>

### 単体の常駐メガカーネル（`amafloat-run --hz`）

<p align="center">
  <img src="../../readme/megakernel.webp" width="960" alt="ハフマン符号化された重みを使う単体メガカーネルの以前のベンチマーク"><br>
  <em>以前の実行です。下の表は <a href="model-benchmarks.md#rtx-3050">RTX 3050 ベンチマークスイート</a>の結果です。</em>
</p>

Qwen3.5-0.8B のデコード、バッチ 1、BF16、RTX 3050 Laptop 4 GB（実測ピーク ~172 GB/s）：

| エンジン | tok/s | ms/token | BF16 のメモリ帯域上限に対する割合 |
| :--- | :--- | :--- | :--- |
| candle リファレンス | `58.1` | `17.2` | 51 % |
| 演算ごとの CUDA カーネル + CUDA graph | `93.6` | `10.7` | 82 % |
| 常駐メガカーネル（`amafloat-run` の既定） | `101.9` | `9.81` | 89 % |
| **メガカーネル、VRAM 内のハフマン符号化重み（`--hz`）** | **`121.2`** | **`8.25`** | **BF16 の帯域上限を超過** |

- **帯域上限（roofline）**：トークンあたり 1.505 GB の重み読み取り / 172 GB/s = 8.75 ms。DeltaNet の状態がトークンあたり ~36 MB の `f32` 読み書きを加えます（計 8.96 ms、メガカーネルはその 91% に到達）。3 ラウンド交互 × 400 トークンの平均、2026-12-18。
- **ビット単位の正確さと VRAM（`--hz`）**：ロジットと 400 トークンの貪欲テキストは BF16 とビット単位で同一。VRAM は `1640 → 1192 MiB`（既定の HZ2 レイアウトで行列は `1434 → 989 MiB`）、**デコード速度は +19.0%**（[ベンチマークスイート](model-benchmarks.md#rtx-3050)では `101.9 vs 121.3 tok/s`）。
- **WikiText-2 のパープレキシティ**（`wiki.test.raw`、2047 トークン）：メガカーネル `12.6243`、`--hz` `12.6243`、演算ごと `12.6377`、candle `12.6363`（[model-benchmarks.md](model-benchmarks.md#rtx-3050) の `10.8164` は最初の 1023 トークンを評価したもの）。

---

### 対応モデル（CUDA、Vulkan、Metal）

1 つのエンジンが主要なオープンウェイトのアーキテクチャをすべて動かします。BF16、`--hz`（VRAM 内で圧縮）、`--kvz`（圧縮 KV キャッシュ）、バッチプリフィルに対応し、ロジットは BF16 とビット単位で同一です（Dory 2.0：CUDA で `--hz` とバッチプリフィルに対応、`--kvz` は未対応）：

| ファミリー | `model_type` | 主なアーキテクチャの特徴 | 測定のハイライト |
| :--- | :--- | :--- | :--- |
| **Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon** | `llama`, `mistral`, `qwen2`, `qwen3`, `k2_horizon` | RMSNorm（グループ化 RMSNorm を含む）、GQA、RoPE（`default` / `linear` / `llama3`）、任意の q/k/v バイアスと q/k 正規化、スライディングウィンドウ、SwiGLU、`K % 256 ≠ 0` にネイティブ対応 | **RTX 3050:** Qwen3-0.6B `126.9 → 147.1 tok/s (+15.9%, −352 MiB)`、Qwen2.5-0.5B `153.0 → 174.3 (+13.9%, −288 MiB)`、SmolLM2-360M `195.5 → 201.9 (+3.3%, −192 MiB)`<br>**T4 16 GB:** Qwen2.5-7B（`10344 MiB`）と Qwen3-8B（`11528 MiB`）が可逆のまま収まります |
| **Qwen3.5** | `qwen3_5*` | Gated DeltaNet とゲート付きアテンションのハイブリッド、任意の MTP ヘッド（`--mtp`） | **RTX 3050:** `101.9 → 121.3 tok/s (+19.0%, −448 MiB)`<br>**RTX 5080:** Qwen3.5-9B `3.0 → 71.1 tok/s (×23.4)` |
| **SenseNova-Loop** | `sensenova_loop` | Qwen3.5 の層のうち一定範囲をトークンごとに 2 回実行（重みは共有、キャッシュは回ごとに独立）、ハイパーコネクションで混合される 2 本の残差ストリーム、YaRN RoPE、任意の MTP ヘッド（`--mtp`） | **T4 16 GB:** [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) が `12754 MiB` で `8.3 tok/s`（BF16 は入りません）。64 ステップ中 64 ステップでモデル公式コードと同じ貪欲トークン |
| **Dory 2.0** | `dory2` | ループ型ハイブリッド：単一ブロックの 52 層のうち 24 層をトークンごとに最大 4 回実行（重みは共有、状態は回ごとに独立）。Gated DeltaProduct、アテンション、ReLU² MLP のブロック、回ごとの変調。CUDA の単一 GPU のみ。`--kvz` と投機的デコードは未対応 | **T4 16 GB:** [Dory2.0-4B](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat) `8242 → 6066 MiB`、ロジットはビット単位で同一（`13.9 → 10.7 tok/s`） |
| **LFM3** | `lfm3` | ゲート付き短畳み込み（幅 ≤ 8）、ヘッドごとのシグモイドアテンションゲート、部分回転 / スライディング層、サンドイッチ正規化 | **RTX 3050:** LFM3-1.7B `47.2 → 58.2 tok/s (+23.3%)`, VRAM `3496 → 2440 MiB` |
| **Gemma 4（密）** | `gemma4` | GeGLU、サンドイッチ正規化、q/k/v RMSNorm、スライディング（`head_dim 256`）とグローバル（`head_dim 512`、比例 RoPE）、共有 KV、ピン留めしたホスト RAM 上の層別入力、ロジットのソフトキャップ | **RTX 3050 4 GB:** **Gemma-4-E2B-it** が `3144 MiB` で `42.5 tok/s`（BF16 は重みに `4384 MiB` 必要で入りません）<br>**RTX 5080:** **Gemma-4-E4B-it** `83.7 → 97.8 tok/s (+16.8%)` |
| **Phi-3 / Phi-3.5 / Phi-4-mini** | `phi3` | 統合された `qkv_proj` / `gate_up_proj`、部分回転、LongRoPE（short / long 係数）、`head_dim 96` | **T4:** Phi-4-mini `8050 → 5938 MiB`、Phi-3.5-mini `9042 → 6930 MiB`、ロジットはビット単位で同一 |
| **Nanbeige 4.3** | `nanbeige` | ループする Llama 層（トークンごとに `num_loops` 回、重みは共有、KV キャッシュは回ごと） | **T4:** Nanbeige4.3-3B `8914 → 6706 MiB`（`−2.2 GB`）、ロジットはビット単位で同一 |
| **Qwen4 MoE** | `qwen4_moe*` | 40 層（DeltaNet + QSA スパースアテンション）、4 本のハイパーコネクションストリーム、ルーティングされる 256 エキスパート（top 8）、n-gram 埋め込み | **L40S（32 GB 予算）:** **Qwen4-35B-A3B** が `--expert-cache` で `57.1 tok/s`（静的配置に対し **×2.6**） |
| **Muse Glimmer 1.5** | `muse_glimmer` | 密な 52 層（スライディングウィンドウ RoPE + グローバル NoPE、3:1）、チャネルごとのシグモイドアテンションゲート、重みなし q/k 正規化、`(1 + w)` サンドイッチ正規化、正規化された埋め込み、hidden 6656、ロジット乗数 + ソフトキャップ | **L40S 48 GB:** **Muse-Glimmer-1.5-30B** が `38551 MiB` で `17.6 tok/s`（BF16 は `54747 MiB` 必要で入りません）<br>**A100 80 GB:** BF16 `25.8` に対し `--hz` `24.7 tok/s`、`−16064 MiB` |

RTX 3050、T4、L40S の全数値の一覧：[docs/model-benchmarks.md](model-benchmarks.md)。

<details>
<summary><strong>メガカーネルの実装詳細と現在の制限</strong></summary>

- **ストリームレイアウト v2（HZ2、既定）と `L2::128B` プリフェッチ**：CUDA メガカーネルは行をペアでデコードし（同じ領域の順方向 + 逆方向、高さはペアごと）、`sm_75+` では `L2::128B` プリフェッチヒントを使います（`HZ_L2B=0` で無効）。v1（`AMAF_HZ2=0`）と比べて重みは ~2% 縮み（Qwen3-0.6B `802.5 → 785.8 MiB`、Qwen3.5-0.8B `1006.4 → 988.6 MiB`、Gemma 4 E2B `2959.3 → 2924.7 MiB`）、ロードは ~9% 速く、ロジットはビット単位で同一です。T4 の Qwen3-4B `--hz` では `L2::128B` が DRAM 読み取りを `7.87 → 7.49 GB/tok` に減らしました（`26.3 → 26.8 tok/s`）。[research/hz2/README.md](../../../research/hz2/README.md) を参照。
- **`K % 256 ≠ 0` のネイティブ対応**（SmolLM2 hidden 960、Qwen2.5 hidden 896）：`HgemvLayout` は 8 値のチャンクに連番を振り、レーンを回転させるため、ゼロパディングを格納しません（`mega_hz_anyk`）。エンジンはデコードウィンドウを見積もり、ネイティブかゼロパディングかの K を選びます（`AMAF_HZ_KPAD=0/1` で強制）。Qwen2.5-0.5B はネイティブになり（以前のパディング対ネイティブの比較：`147.7 → 158.2 tok/s`、`870 → 806 MiB`。現在のスイート：`174.3 tok/s`、`776 MiB`）、SmolLM2 はパディングのままです。
- **空きブロックを使うデコード時アテンション**：ヘッド数がメガカーネルのブロック数より少ない場合、各ヘッドのキーを複数のブロックに分割します。分割数は `--kvz` の有無で同じです（加算の丸めがこれに依存するため）。コンテキスト ~3.6k の Qwen3-0.6B：`13.5 → 11.0 ms/token`。
- **未対応**：Gemma 4 MoE / `attention_k_eq_v` 系、64 / 96 / 128 / 256 以外の `head_dim`（Gemma 4 のグローバルアテンションは 512 も可）、Llama 系モデルの `yarn` RoPE、`hidden_size > 4096`、8 ビット重み、Llama 系モデルの `--no-mega`。

</details>

---

<a id="speculative-decoding"></a>

## ⚡ 投機的デコード（`--spec`）と MTP（`--mtp`）

CUDA メガカーネルには **T トークン検証パス（`SPEC_T = 4`）** があり、Llama 系、Qwen3.5、SenseNova-Loop、LFM3、Gemma 4、Phi-3/4、Nanbeige、Muse Glimmer、Qwen4 MoE（BF16、`--hz`、`--kvz`、split-K）に対応します。各 GEMV はすべての候補トークンに対して重みを 1 回だけ読み取りまたはデコードし、デコード時とまったく同じ加算順序を保ちます。そのため**貪欲な出力は通常のデコードとバイト単位で同一**です。`amafloat-serve` は**サンプリングするリクエスト**でも投機的デコードを行います。各トークンは正確な logits からサンプリングされ、ドラフトは実際に引かれたトークンと一致した場合だけ採用されるため、同じ seed なら同じテキストになります。

- **`--spec`（プロンプトルックアップ）**：現在のコンテキストから n-gram でオーバーヘッドなしにドラフトを作り、受理率が低いときは EMA で自動的に控えます。Dory 2.0 を除くすべての対応モデルで使えます。
- **`--mtp`（マルチトークン予測、Qwen3.5 と SenseNova-Loop）**：モデル内蔵の `mtp.*` ヘッドを読み込み（`--spec` を含む。BF16 と `--hz` に対応、`--kvz` は不可）、自由文、要約、コードで複数トークンの続きをドラフトします。
- **`--dflash <dir>`（DFlash 2 ドラフトモデル）**：CUDA または `--backend vulkan` 上で、[DFlash 2](https://github.com/z-lab/dflash) ブロック拡散ドラフター（例：[Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2)、`.amaf` または `.safetensors`）を Llama 系、Muse Glimmer、Qwen4 のターゲットと並べて動かします（例：[Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)、[Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)。この 2 つは 1 GPU。ドラフトモデルはターゲット自身の埋め込みと `lm_head` を使い、`--hz` では行列の大部分が CUDA 上で圧縮されたままです）。メガカーネルからターゲットの隠れ状態を読み、7 トークンのブロックをドラフトし、そのうち 3 つを 4 トークン検証が確認します（`--spec` を含む。BF16 と `--hz` に対応、`--kvz` は不可）。
- **`--assistant <dir>`（Gemma 4 アシスタント）**: Google の小型ドラフトモデル（[E2B](https://huggingface.co/google/gemma-4-E2B-it-assistant)、[E4B](https://huggingface.co/google/gemma-4-E4B-it-assistant)）を 1 基の CUDA GPU で Gemma 4 と併用します。ターゲット自身の KV キャッシュを参照し、ドラフト 1 回は約 0.4 ms で、その確信度によって 1 ステップで 0、1、3 個のどれを検証するかが決まります（`--spec` を含む。BF16 と `--hz` に対応し、`--kvz` と `--bit-split` は非対応）。

**RTX 3050 Laptop (4 GB)** で測定、貪欲デコード、**出力はバイト単位で同一**：

| モデルとモード | ワークロード | ベースライン | 投機的デコード | 高速化 |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | コード編集 | `127 tok/s` | **`226 tok/s`** | **×1.78** |
| **Qwen3-0.6B** (`BF16 --spec`) | 繰り返しのリスト | `127 tok/s` | **`345 tok/s`** | **×2.71** |
| **Qwen3-0.6B** (`--hz --spec`) | コード編集 / 繰り返しのリスト | `147 / 149 tok/s` | **`194 / 304 tok/s`** | **×1.33 / ×2.03** |
| **Qwen3.5-0.8B** (`BF16 --spec`) | コード編集 | `102 tok/s` | **`277 tok/s`** | **×2.72** |
| **Qwen3.5-0.8B** (`--hz --spec`) | コード編集 | `121 tok/s` | **`246 tok/s`** | **×2.04** |
| **Qwen3.5-0.8B**（`BF16 --mtp`、400 tok） | 物語 / 要約 / コード / コード編集 | `102 tok/s` | **`129 / 133 / 189 / 253 tok/s`** | **×1.27 – ×2.49** |
| **Qwen3.5-0.8B**（`--hz --mtp`、400 tok） | 物語 / 要約 / コード / コード編集 | `121 tok/s` | `116 / 121 /` **`171 / 229 tok/s`** | **最大 ×1.90** |
| **Gemma-4-E2B-it** (`--hz --assistant`, 256 tok) | 物語 / 説明 / コード | `42 / 42 / 43 tok/s` | **`44 / 55 / 59 tok/s`** | **×1.05 – ×1.37** |

同じ GPU で `amafloat-serve` を通した**サンプリングリクエスト**（`top_p 0.95`、最大 300 トークン、各 1 回、**投機なしと同じテキスト**）：

| モデルと方式 | タスク | `T = 0` | `T = 0.7` | `T = 1.0` |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (`BF16 --mtp`) | 物語 | `101 → 139 tok/s` (×1.37) | `95 → 106` (×1.12) | `83 → 87` (×1.05) |
| | コード | `101 → 202` (×2.00) | `96 → 161` (**×1.68**) | `93 → 136` (**×1.47**) |
| | コード修正 | `100 → 241` (×2.41) | `96 → 212` (**×2.21**) | `94 → 177` (**×1.88**) |
| **Qwen3.5-0.8B** (`--hz --mtp`) | 物語 | `122 → 118` (×0.97) | `114 → 103` (×0.90) | `98 → 89` (×0.91) |
| | コード | `121 → 180` (×1.48) | `115 → 149` (×1.30) | `111 → 129` (×1.16) |
| | コード修正 | `119 → 214` (×1.79) | `115 → 194` (**×1.69**) | `112 → 163` (**×1.45**) |
| **Qwen3-0.6B** (`BF16 --spec`) | 物語 | `122 → 118` (×0.97) | `118 → 111` (×0.95) | `114 → 110` (×0.96) |
| | コード | `122 → 144` (×1.18) | `118 → 133` (×1.13) | `117 → 143` (×1.23) |
| | コード修正 | `121 → 279` (×2.30) | `117 → 244` (**×2.09**) | `117 → 259` (**×2.21**) |

**T4 上の Nanbeige4.3-3B**（`.amaf`、400 トークン）。プロンプトルックアップと DFlash 2 をそれぞれ通常のデコードと比較：

| ターゲット | ワークロード | 通常 | `--spec`（プロンプトルックアップ） | `--dflash`（DFlash 2） |
| :--- | :--- | ---: | ---: | ---: |
| **BF16** | チャット / コード / 数学 | `18.7 / 18.7 / 18.6 tok/s` | `19.0 / 24.3 / 23.4 tok/s` (×1.01 – ×1.30) | **`24.7 / 33.4 / 35.3 tok/s`** (**×1.32 – ×1.90**) |
| **`--hz`** | チャット / コード / 数学 | `16.2 / 16.1 / 16.1 tok/s` | `15.5 / 20.3 / 19.2 tok/s` (×0.96 – ×1.26) | **`20.1 / 28.5 / 28.8 tok/s`** (**×1.24 – ×1.79**) |

詳細、サイクルごとのコスト、8 トークン検証の実験：[Nanbeige4.3-3B と DFlash 2](model-benchmarks.md#nanbeige-dflash2)。

```bash
amafloat-run --model models/qwen3.5-0.8B --hz --mtp --chat --prompt "Refactor this function..."
amafloat-serve --model models/qwen3.5-0.8B --hz --mtp   # 貪欲法とサンプリングの API リクエスト
amafloat-run --model models/nanbeige4.3-3b --dflash models/nanbeige4.3-3b-dflash2 --chat --prompt "Write a parser..."
```

---

<a id="bit-split"></a>

## ✂️ 重みの VRAM は半分以下、出力はそのまま（`--bit-split`）

`--bit-split` は各重みの上位ビットだけを VRAM に置き（**BF16 サイズの 43–44 %**）、残りのビットをホスト RAM に移します。VRAM 内の切り詰めたモデルが次のトークンをドラフトし、正確なモデルがそのすべてを 1 回で検査します。どのトークンも正確な重みから得られるため、貪欲な出力は通常の実行と**ビット単位で同一**です。

```bash
amafloat run ./models/my-model --bit-split     # CUDA build
amafloat serve ./models/my-model --bit-split   # API server
amafloat run ./models/my-model --bit-split grid   # 34 % of the BF16 size, slower
```

| RTX 3050 Laptop 4 GB | モード | VRAM 内の重み | ピーク VRAM | デコード | ビット単位で同一 |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Qwen3-0.6B** | BF16 | `1137 MiB` | `1750 MiB` | `122.1 tok/s` | ✅ |
| | `--hz` | `786 MiB` | `1430 MiB` | `142.4 tok/s` | ✅ |
| | **`--bit-split`** | **`502 MiB`** | **`1206 MiB`** | **`80.7 tok/s`** | ✅ |
| | `--hz --offload 11` (PCIe) | `558 MiB` | `1206 MiB` | `36.3 tok/s` | ✅ |
| | `--hz --offload 11` (CPU) | `558 MiB` | `1206 MiB` | `53.4 tok/s` | ❌ |
| **Gemma 4 E2B** | BF16 | `4384 MiB` | 入らない | — | — |
| | `--hz` | `2925 MiB` | `3350 MiB` | `42.4 tok/s` | ✅ |
| | **`--bit-split`** | **`1895 MiB`** | **`2328 MiB`** | **`24.5 tok/s`** | ✅ |
| | `--hz --offload 6` (PCIe) | `2416 MiB` | `2998 MiB` | `13.7 tok/s` | ✅ |
| | `--hz --offload 6` (CPU) | `2416 MiB` | `2998 MiB` | `21.6 tok/s` | ❌ |
| **Gemma 4 E4B** | BF16 | `8859 MiB` | 入らない | — | — |
| | **`--bit-split grid`** | **`3002 MiB`** | **`3439 MiB`** | **`10.4 tok/s`** | ✅ |

- **数値の読み方:** ピーク VRAM が同じなら、Qwen3-0.6B のデコードは PCIe 経由の `--offload` より **×2.2 高速**です。バスを 1 往復するごとに最大 12 トークンを検査できるからです。これらのプロンプトではドラフトの 77–97 % が正解でした。外れて失うのは時間だけで、正確さは失われません。
- **使いどころ:** `--hz` でもモデルが入らないとき。入るなら `--hz` のほうが高速です。
- **さらに VRAM を減らす:** `--bit-split grid` は重みの粗いグリッドだけを VRAM に置き、**BF16 サイズの 34 %**（`grid-small`：30–31 %）で、出力は同じく正確です。Qwen3-0.6B はピーク `1126 MiB`、65 tok/s、Gemma 4 E2B は `1930 MiB`、21 tok/s です。同じ実行での `--bit-split` より 15–18 % 遅く、ホスト RAM は 40 % 多く使います（[数値](cli.md#smaller-still---bit-split-grid)）。
- **💎 4 GB ノート PC で Gemma 4 E4B:** 8.7 GiB の BF16 重みが `--bit-split grid` により 10.4 tok/s で動きます。ページロックされたホスト RAM は 3.0 GiB です（[数値](cli.md#smaller-still---bit-split-grid)）。
- **代償:** ビットを移すだけで、圧縮率が上がるわけではありません。ホスト RAM には重みあたり半バイトがページロックされて置かれます：Qwen3-0.6B で `284 MiB`、Gemma 4 E2B で `1.1 GiB`。プロンプト処理は BF16 の約 1.4× の時間がかかります。
- **API サーバーで:** サンプリング、構造化出力、ツール呼び出し、logprobs が使え、同じシードなら BF16 サーバーと同じ回答になります。ドラフトはリクエストのサンプラーのコピーで推測します：Qwen3-0.6B は貪欲で 80 tok/s、温度 0.6 で 59–69、1.0 で 45。
- **対象範囲:** CUDA GPU 1 台、同時に 1 リクエスト、すべての密モデル：アテンションのみのモデル、LFM3、Qwen3.5、そしてループ型の Nanbeige、SenseNova-Loop、Dory 2.0。Qwen4 MoE には代わりに `--expert-cache` があります。T4 での Dory 2.0 4B の重みは、`grid` で 7666 ではなく 2665 MiB です（[数値](cli.md#bit-split-recurrent)）。未対応の組み合わせはエラーで停止します。詳細：[docs/cli.md](cli.md#half-the-vram-for-the-weights---bit-split)。

<details>
<summary><strong><code>--bit-split</code> の仕組み</strong></summary>

- **VRAM 内:** 符号、指数、仮数 7 ビットのうち上位 3 ビット。符号と指数の上位ビットは `--hz` と同様にハフマン符号化されます。ドラフトは欠けたビットをその範囲の中央値で補います。
- **ホスト RAM 内:** 仮数の下位 4 ビット。検査時にチャンク単位で GPU に送られ、VRAM 内のビットと結合されて元の BF16 重みとなり、使用後に破棄されます。
- **構造上、正確:** 検査は通常の実行と同じ加算順序で BF16 カーネルを使うため、トークンだけでなくロジットもビット単位で一致します。
- **確認済み:** BF16 の全ビットパターンが分割後も復元されること。実モデル 5 つと、ドラフトが多く棄却される合成モデルで、トークンと全ロジットを比較しました。Gemma 4 E2B は BF16 重みが入らないため `--hz` と比較しました。Gemma 4 E4B は基準の実行と比較していませんが、同じコードを使います。

</details>

---

<a id="qwen4-moe"></a>

## 🧩 民生用ハードウェアで大規模 MoE：Qwen4-35B-A3B

**Qwen4-35B-A3B**（40 層、ルーティングされる 256 エキスパートの top-8、n-gram 埋め込み）は **BF16 で 114 GB**（ディスク上の `.amaf` は `76.3 GB`）です。AmaFloat は共有層を VRAM に置き、層ごとに有効な 8 エキスパートだけをホスト RAM から PCIe 経由で読み込みます。**`--hz`** ではルーティングエキスパートを **73%** に圧縮し（`61440 → 44920 MiB`）、32 GB の GPU 予算（`--expert-vram 24000`）でホスト RAM を **17 GiB** 減らし、デコードを **+45%** 高速化します（`15.3 → 22.3 tok/s`）。

**`--expert-cache`** を加えると、エキスパート用の VRAM 予算が、DMA で更新される動的なホットエキスパートキャッシュになります。エキスパート選択の **89.8%** が VRAM に当たり、出力を変えずにデコードは **`57.1 tok/s`（×2.6）** に達します。CUDA では各エキスパートは VRAM かホスト RAM のどちらかに 1 つだけ保持されます。この予算でのホスト RAM は `44920 MiB` ではなく **`22217 MiB`** で、速度の代償は約 2% です。全エキスパートをホスト RAM に置けば、モデルはわずか **`4129 MiB` の VRAM** で動きます（`12.6 tok/s`）。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="L40S での Qwen4-35B-A3B：BF16 と --hz のエキスパート配置ごとの、ルーティングエキスパートが使うホスト RAM とデコード速度" width="900">
</picture>

配置とプリフィルの全ベンチマーク：[docs/model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram)。

### 💻 同じモデルを 4 GB のノート PC で

**RTX 3050 4 GB と RAM 16 GB** では、エキスパートを NVMe SSD からストリーミングし、よく使うものを RAM と VRAM にキャッシュし、次の層の分を先読みします。量子化なしで**約 7 tok/s** です(ソースからの CUDA ビルド)。

```bash
python3 scripts/run_qwen4.py   # GPU と RAM に合わせて設定を選びます
```

しくみ・測定値・制限: [docs/i18n/ja/qwen4-laptop.md](qwen4-laptop.md).

### 🎬 同じノート PC で音声付き動画

**MiniMax H3 pruned** と 32B テキストエンコーダー（**BF16 で 91.7 GB**）が、ComfyUI で 5 秒の音声付き動画（960×544）を**約 11 分**で生成します。量子化なし、4 ステップの turbo LoRA を使用、重みは SSD から読み込みます。ワークフローと測定値（英語）: [docs/big-models-laptop.md](big-models-laptop.md#minimax-h3).

---

<a id="kvz"></a>

## 🗜️ 可逆 KV キャッシュ（`--kvz`）

`--kvz` は K と V のキャッシュ行をその場で**ビット単位で正確に**圧縮します（1 行あたり `2 × head_dim` ではなく `1.5 × head_dim + 8` バイト → KV の VRAM は **0.77–0.81×**、Muse Glimmer では 0.84×）。まれな外れ値には必要に応じて増えるオーバーフロープールを使います。**CUDA、Vulkan、Metal** で、Llama 系、LFM3、Qwen3.5、SenseNova-Loop、Gemma 4、Muse Glimmer、Qwen4 に対応します（Dory 2.0 は不可）。

| モデル | コンテキスト | KV キャッシュ（BF16 → `--kvz`） | 比率 | デコードへの影響 | オーバーフロープール |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-8B** (`--hz`, T4) | `8192` | `1152 → 909 MiB` | **0.79×** | `+0.9%` (`76.79 → 77.51 ms/tok`) | `0.67 MiB` |
| **Qwen2.5-7B** (`--hz`, T4) | `8192` | `448 → 356 MiB` | **0.80×** | `+0.4%` (`70.91 → 71.17 ms/tok`) | `0.03 MiB` |
| **Qwen3.5-9B** (`--hz`, T4) | `8192` | `256 → 198 MiB` | **0.77×** | `+1.6%` (`75.25 → 76.42 ms/tok`) | `0.01 MiB` |
| **SenseNova-Loop-9B** (`--hz`, T4) | `8192` | `448 → 347 MiB` | **0.77×** | — | `0 MiB` |
| **Llama-3.2-3B** (T4) | `8192` | `896 → 705 MiB` | **0.79×** | `+2.9%` (`30.93 → 31.81 ms/tok`) | `0 MiB` |
| **Qwen3-0.6B** (RTX 3050) | `4096` | `448 → 354 MiB` | **0.79×** | `10.66 → 12.15 ms/tok`（コンテキスト ~3.9k） | `0.28 MiB` |
| **Gemma 4 E2B** (`--hz`, RTX 3050) | `4096` | `72 → 57 MiB` | **0.80×** | `+0.0%`（`27.18 → 27.19 ms/tok`、コンテキスト ~3.9k） | `0.05 MiB` |

<details>
<summary><strong><code>--kvz</code> の仕組みとモデル別の詳細</strong></summary>

- 各行は、値ごとに符号 + 仮数の 1 バイトと、行内の最大指数に対する 4 ビットの指数コードを格納し、さらに最大 3 個のエスケープ指数を含む 8 バイトのヘッダーを持ちます。エスケープがそれより多い行は、必要に応じて増えるオーバーフロープールにそのまま入ります（容量が足りなくなったプリフィルのチャンクは拡張後に再実行されます）。
- バッチプリフィルが書き込むキャッシュは BF16 とビット単位で同一です。デコード時のアテンションは、GQA のクエリヘッド 2 つごとに各 K/V 行を 1 回だけ取得・デコードし、キーをブロック間で分割します。0.3.0 以降は `--kvz` の有無で分割が同じなので、ロジットはビット単位で同一です。それ以前は加算順序が異なることがありました（`|ΔPPL| ≤ 0.2%`）。
- RTX 3050 でコンテキスト `8192` のとき、Qwen3.5-0.8B（`head_dim 256`、`0.77×`）は `96 → 74 MiB` に減り、~6.7k トークンでのデコードは `12.66 → 11.15 ms/tok` になります（KVZ はキーを空きブロックに分割します）。Qwen4 では（`--kv-host` 使用時も）QSA が選択された KVZ 行だけを書き込み・デコードします。

</details>

---

<a id="cachez"></a>

## 💬 圧縮された会話キャッシュ（`--cachez`）

`amafloat-serve` は以前のチャットをホスト RAM に保持するため、戻ったときのプリフィルが不要です。`--cachez` はそれを**ビット単位で正確に、約 ⅔ の容量で**保存します。`--cache-ram` には 1.5× のチャットが入り、復元したチャットは同じトークンとロジットで続きます。会話キャッシュを持つすべてのエンジン（CUDA、Vulkan、Metal）で、KV 行と再帰状態（Gated DeltaNet、短畳み込み）を圧縮します。

| RTX 3050 Laptop, i5-11400H | キャッシュされたチャット | チャットあたりの RAM（通常 → `--cachez`） | 比率 | デコード | チャット切り替えの追加時間 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5-0.8B**（DeltaNet + アテンション） | `1.0k tokens` | `32.2 → 22.4 MiB` | **0.70×** | `100.1 → 100.1 tok/s` | `+0.02 s` |
| | `2.7k tokens` | `52.5 → 35.0 MiB` | **0.67×** | `97.9 → 97.9 tok/s` | `+0.03 s` |
| **Qwen3-0.6B**（アテンションのみ） | `1.0k tokens` | `115 → 75 MiB` | **0.65×** | `112.9 → 112.8 tok/s` | `+0.06 s` |
| | `2.7k tokens` | `305 → 197 MiB` | **0.64×** | `98.0 → 95.0 tok/s` | `+0.12 s` |

- **圧縮の内訳:** KV 行は **0.65×**、Gated DeltaNet の状態（Qwen3.5-0.8B ではどんなに短いチャットでも 18 MiB）は **0.73–0.74×** になります。
- **代償:** 保存したチャットは低優先度のスレッドがバックグラウンドで圧縮し、完了前でも復元できます。チャットに戻るときに待つのは展開だけです。切り替え直後、前のチャットを圧縮している最初の 0.5 秒ほどは、デコードが最大 3 % 遅くなることがあります（表はちょうどその部分、48 トークンを示しています）。圧縮が終わるまで、最大 2 つの保存チャットが `--cache-ram` とは別に元のサイズのまま場所を取ります。
- **`--kvz` との併用:** 両方を同時に使えるので、進行中のチャットは VRAM が、保存したチャットは RAM が減ります。`--kvz` の行は通常の行として保存され、復元時に再び符号化されます。Qwen3.5-0.8B で 1.0k–2.7k トークンのチャットに戻る時間は、両方を使って 0.10–0.13 s です。
- **確認済み:** 保存 → 圧縮 → 復元後のすべての状態の SHA-256 と、途中に 10 回の追い出しを挟んだ Qwen3.5-0.8B の 200 トークンの貪欲実行の全ロジット。BF16 と `--hz`、`--kvz` の有無の両方で確認しました。

<details>
<summary><strong><code>--cachez</code> の仕組み</strong></summary>

- **KV 行:** チャネル平均に対する指数、そのチャネルの通常の符号に対する符号、仮数の最上位ビットを rANS で符号化します。コンテキストはチャネルの分布の形です。残りの仮数 6 ビットは乱数に見えるため、そのまま格納します。
- **DeltaNet の状態:** 状態は外積の減衰和で、層によっては低ランクに近くなります。128 × 128 の各行列は、量子化した低ランク因子と各値までの正確な整数距離、または行と列のスケールから予測した指数のうち、小さいほうで格納します。
- **安全性:** すべての断片に CRC-32 が付きます。一致しなければ、サーバーはそのエントリを破棄してプロンプトを再実行します。
- **VRAM では使いません:** 進行中の状態は圧縮しません。固定サイズの形式では 1.5 GB のモデルで約 2 MiB しか節約できず、カーネルは状態をその場で更新するため、収まらなかった値は復元できなくなります。

</details>

---

<a id="variants"></a>

## 🧬 モデルのバリアント（`--base`、`--variant`）

モデルを編集したコピー（abliteration などの低ランク編集）は、ディスクではほぼ無料、VRAM でもモデルのごく一部しか使いません。どちらも**ビット単位で正確**です。差分から派生元の `.safetensors` をバイト単位で復元できます。

```bash
# On disk: only the difference from the base model
amafloat compress --base base/model.safetensors derived/model.safetensors derived.amaf
amafloat decompress derived.amaf restored.safetensors --base base/model.safetensors

# In VRAM: serve both, the request's "model" picks one
amafloat-serve --model base --hz --variant heretic=derived.amaf
```

| LFM3-1.7B + LFM3-1.7B-heretic | バリアントなし | バリアントあり |
| :--- | ---: | ---: |
| ディスク上の 2 つ目のモデル | `3.458 GB` | **`17.2 MB`** |
| 両方の重みの VRAM（`--hz`） | `4500 MiB`（4 GB に入らない） | **`2805 MiB`** |
| デコード、RTX 3050 | `58.5 tok/s` | `58.2 tok/s` |

- **ディスク:** ベースと等しいテンソルは参照になり、編集された行列はランク 1 の因子ペアと重みごとの正確な補正として格納されます。ここでは 286 テンソルのうち 242 が同一、44 が差分で、符号化には 13 s かかります。
- **VRAM:** 同一のテンソルは 1 回だけ読み込まれ、編集された行列だけが独自の圧縮コピーを持ちます。カーネルは変わらず、バリアントの出力は派生モデルを単独で実行した場合と等しくなります。

> [!NOTE]
> 差分が有効なのは、編集が低ランクの場合です。通常のファインチューニングは各重みを独立に変えるため、`compress --base` はそれらのテンソルを通常どおり格納します。`--variant` は CUDA メガカーネル上の LFM3 用で、`--kvz`、`--spec`、`--parallel`、`--gpus` とは併用できません。

---

## 🧩 圧縮モデルへの LoRA・DoRA・Heretic（`amafloat mod`）

LoRA、rsLoRA、DoRA、IA³、Heretic、差分や置換の重みを、`.amaf` モデルを展開せずに適用できます。新しいモデルへの
マージ、またはモデルの横に置くオーバーレイです。

```bash
amafloat mod merge ./model ./model-styled -m ./my-lora@0.8
amafloat mod overlay ./model ./styled -m ./my-lora@0.8 && amafloat run ./model --overlay ./styled
```

変更が触れない重みはビットがそのまま保たれ、オーバーレイはマージと同じビットになります。
ガイドと測定値：[docs/modifications.md](modifications.md)。

---

<a id="diffusion"></a>

## 🎨 拡散モデル：`diffusers` と ComfyUI

**`amafloat-torch`** は、PyTorch の任意の `Linear`、`Conv`、`Embedding` 層の BF16 重みをハフマン符号化のまま VRAM に置き（BF16 の ~69%）、別の CUDA ストリームで実行直前に各グループを先読み・デコードします。**潜在表現はビット単位、PNG はバイト単位で同一**です。空き VRAM があるときは、**`set_budget()`** で最もよく使う層を BF16 にデコードしたまま保持できます。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB：diffusers の SANA 600M と ComfyUI の Wan2.1 1.3B における、デノイザー重みの VRAM と生成中のピーク VRAM、BF16 と AmaFloat の比較" width="900">
</picture>

| ワークロード（RTX 3050 4 GB） | デノイザーの VRAM | ピーク VRAM | ステップのオーバーヘッド | BF16 との出力比較 |
| :--- | ---: | ---: | ---: | :--- |
| **SANA 600M** (`diffusers`, 1024²) | `1124 → 835 MiB` | `1815 → 1535 MiB` (**−280 MiB**) | `+2.2%`（2048² で `+0.7%`） | **PNG がバイト単位で同一** |
| **Wan2.1 1.3B** (`ComfyUI`, 480×320×17f) | `2704 → 1922 MiB` | `3370 → 2474 MiB` (**−896 MiB**) | `+2.4%`（768 MiB の予算で `+1.0%`） | **潜在表現がビット単位で同一** |

```python
import amafloat
amafloat.compress(pipe.transformer)   # one line: Huffman-coded weights in VRAM, bit-identical output
amafloat.set_budget(pipe.transformer) # optional: fill free VRAM with resident BF16 layers for full speed
```

`diffusers` API 全体、`save`/`load`、ComfyUI ノード、速度と予算の曲線：[docs/diffusion.md](diffusion.md) と [comfyui/README.md](comfyui.md)。

<sub>🎨 複数の LoRA を同時に使えます。可逆圧縮で保存され、無効なものは VRAM を使いません：<a href="diffusion.md#lora">Multi-LoRA</a>（<code>amafloat-torch</code> 0.3.0 以降）。</sub>

### ComfyUI ノードをインストールする

ComfyUI フォルダーでコマンドを 1 つ実行するだけで、コンパイルは不要です（[Windows ポータブル版](comfyui.md#-install)、[図解ガイド](comfyui.md)）：

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

### ComfyUI 向けコミュニティチェックポイント

[GavChap](https://github.com/GavChap) が OpenMOSS-Team の [MOSS Image Base](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_base_bf16.amaf.safetensors) と [MOSS Image SFT](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_sft_bf16.amaf.safetensors) を AmaFloat に変換しました。各チェックポイントは 10.16 GB から 7.00 GB になりました（31.18% 縮小）。

GavChap のテストでは、SFT は LoRA の有無にかかわらず BF16 の基準とピクセル単位で同一の画像を生成しました。セットアップ手順と検証の詳細は[モデルカード](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat)を参照してください。

---

<a id="speech"></a>

## 🗣️ 音声合成：Qwen3-TTS

**`amafloat-tts`** と `amafloat-serve` の **`/v1/audio/speech`** は [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts) で 10 言語を話し、4 GB のノート PC で実時間より速く動きます。重みは VRAM 内でハフマン符号化されたままです。**1.7B モデルは BF16 では 4 GB に収まりませんが、圧縮すると実時間の 1.8 倍の速さで動きます。**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="RTX 3050 4 GB: Qwen3-TTS の VRAM 内の重みと速度、BF16 と AmaFloat" width="900">
</picture>

| モデル（RTX 3050 4 GB） | VRAM 内の重み | 速度、実時間比 | 最初の音声 | BF16 との出力比較 |
| :--- | ---: | ---: | ---: | :--- |
| **[0.6B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-CustomVoice-AmaFloat)**, 用意された 9 つの声 | `1056 → 725 MiB` (**−31%**) | `2.5 → 2.8` | `279 → 261 ms` | **音声はバイト単位で同一** |
| **[1.7B VoiceDesign](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat)**, 説明文から作る声 | BF16 は収まらない → `1982 MiB` | `1.8` | `414 ms` | **音声はバイト単位で同一** (T4) |

ほかに、同じ 9 種類の声と話し方の指示に対応した [1.7B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-CustomVoice-AmaFloat)、**短い録音から声をコピーする** [0.6B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-Base-AmaFloat) と [1.7B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-Base-AmaFloat)（`--ref-audio`）もあります。

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --features cuda
hf download AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat --local-dir models/tts
./target/release/amafloat-tts --model models/tts --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

[🔊 モデルページで聴く](https://huggingface.co/collections/AmaLS367/amafloat-voice-6b3627ab8edf9a7e5fc6233a) · 声、サーバーのオプション、オリジナルとの比較: [docs/speech.md](speech.md)

<sub><code>pip install -U amafloat</code>（0.4.0 以降）で、Windows と Linux に Vulkan 版の <code>amafloat-tts</code> が入ります。Linux の NVIDIA では <a href="https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz"><code>amafloat-colab.tar.gz</code></a> の CUDA 版のほうが高速です（CUDA 13 のライブラリが必要）。</sub>

---

<a id="vulkan-engine"></a>

## 🌐 クロスプラットフォームのバックエンド：Vulkan と Metal

### Vulkan エンジン（`amafloat-run --backend vulkan` / `pip install amafloat`）

高速エンジンの演算リストを **AMD、Intel、NVIDIA** の GPU で実行します。BF16 と `--hz` で GEMV の加算順序が同じなので、ロジットはビット単位で同一です。Llama 系、LFM3、Nanbeige、Phi-3/3.5/4-mini、Qwen3.5、SenseNova-Loop、Gemma 4（密）、Muse Glimmer 1.5、Qwen4 MoE（`--expert-vram`、`--expert-cache`、`--kv-host`）に対応し、`--kvz`、バッチプリフィル、会話スナップショットも使えます。

| モデル（RTX 3050 Laptop、Vulkan） | BF16 デコード | `--hz` デコード | バッチプリフィル（`~2.3k` tok） | CPU リファレンス比（200 ステップ） |
| :--- | ---: | ---: | ---: | :--- |
| **Qwen3-0.6B** | `112 tok/s` | **`116 tok/s`** | `806 / 770 tok/s` (**×6.1 / ×5.9**) | max \|Δlogit\| 0.56 |
| **Qwen3.5-0.8B** | `93 tok/s` | **`97 tok/s`** | `1220 / 1134 tok/s` (**×8.9 / ×8.2**) | max \|Δlogit\| 0.38 |
| **Gemma 4 E2B**（`--hz` のみ） | — | **`35 tok/s`** | `353 tok/s` (**×8.8**) | max \|Δlogit\| 0.94（CUDA 比） |
| **Qwen4 MoE**（6 層のテスト） | — | — | `3611 tok/s` (**×4.7**) | max \|Δlogit\| 0.60 |

```bash
cargo build --release -p amafloat-engine --no-default-features --features vulkan --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --backend vulkan --hz --chat --prompt "Hi"
target/release/vk-check --model models/qwen3-0.6b --chat --both   # compare against CPU reference
```

<details>
<summary><strong>Vulkan エンジンの技術詳細とデバイス要件</strong></summary>

- **実行モデル**：トークンの各演算が 1 回の compute dispatch になります（`shaders/ops.comp` がバッファデバイスアドレス経由で演算表を読みます）。dispatch 間にバリアを挟んでコマンドバッファに 1 度だけ記録します。RTX 3050 では、バリアによって演算間で GPU が遊ぶため、CUDA メガカーネルのほうが高速です（Qwen3-0.6B、BF16/`--hz` で `127/147` 対 `112/116`）。
- **バッチプリフィル**：プロンプトは最大 256 トークンのチャンクで処理します（`AMAF_VK_PF_SECS`、`AMAF_VK_PF_MB`、16 トークンから始まり自動フォールバックを伴う遅延バッファ拡張、16 エントリの LRU グラフキャッシュ、`AMAF_VK_PREFILL=0` で無効）。Intel UHD (TGL) ではプリフィルが `10 → 28 tok/s` に高速化します（534 トークン）。バッチ処理したプロンプトは 1 トークンずつの場合と丸め方が異なります。BF16 ではバッチ用の VRAM が残らず `--hz` では残る場合、logits が異なることがあります。両方で `AMAF_VK_PREFILL=0` にするとビット単位で一致します。
- **`--kvz` とスナップショット**：KVZ はビット単位で同一です（`Gemma 4 E2B`、`--ctx 2048`：KV `36 → 27.6 MiB`。`Qwen3-0.6B`、300 トークン：オーバーフロー 109 KB）。スナップショットは全モデルで、`--kvz` 使用時も動作します。
- **要件**：バッファデバイスアドレス、スカラーブロックレイアウト、16 ビットストレージ、`shaderInt64`、サブグループサイズ 32 を備えた Vulkan 1.2（wave64 は 32 レーンのクラスター 2 つとして動作）。ビルドには `glslc` が必要です（`GLSLC=path`）。`lavapipe` は非対応です。AMD では動作しますが未調整です。Strix Halo の報告は [#25](https://github.com/AmaLS367/AmaFloat/issues/25)、Radeon RX 9070 は [#48](https://github.com/AmaLS367/AmaFloat/issues/48)。Intel UHD (TGL) は正しく動作します（Gemma 4 E2B で `0.2 tok/s`）。
- **検証**：`AMAF_REQUIRE_VULKAN=1` / `scripts/check.sh --vulkan`（`.github/workflows/vulkan-hw.yml` にも同じ内容があります）。

</details>

<a id="metal-engine"></a>

### Metal エンジン（`amafloat-run --backend metal`）

> [!NOTE]
> Mac なしで開発しました。生成した MSL 3.0 は CPU エミュレーターでテストし、Metal のホストコードは `aarch64-apple-darwin` 向けにコンパイルしています。実機での最初の実行（M3 Max、Qwen3-0.6B と Qwen3-8B）では BF16 と `--hz` の logits が一致しました。`--hz` は重みのメモリを 28–30% 節約しますが、デコード速度は BF16 の 35–42% です（[結果](../../community-benchmarks.md#12-apple-m3-max)）。ベンチマークとチューニングを歓迎します！

`amafloat-gpu` の `device.rs` API を介して、まったく同じ Rust エンジン（`vkfast.rs`、`vkq4.rs`、`vkprefill.rs`）を共有し、`ops.comp` はビルド時にコンパイルされます（`glslc` → `spirv-cross --force-temporary` → MSL 3.0）。ユニファイドメモリの Apple Silicon では、すべてのバッファが共有ストレージを使います（Qwen4 のエキスパート、`--kv-host`、プリフィルの作業領域がゼロコピー）。Vulkan のすべてのモデルとフラグに対応します（`--hz`、`--kvz`、バッチプリフィル、スナップショット、`amafloat-serve`）。

| Metal パスの検証（CPU の MSL エミュレーター） | リファレンス比（teacher forcing） | BF16 と `--hz` | KVZ と通常の KV |
| :--- | :--- | :---: | :---: |
| **Qwen3-0.6B** | max \|Δlogit\| 0.28（CPU リファレンス）、貪欲は同一 | ビット単位で同一 | ビット単位で同一 |
| **Qwen3.5-0.8B** | max \|Δlogit\| 0.47、貪欲は同一 | ビット単位で同一 | ビット単位で同一 |
| **Gemma 4 E2B** `--hz` | max \|Δlogit\| 0.63（CUDA メガカーネル比） | — | — |
| **Qwen4 MoE**（6 層のテスト） | max \|Δlogit\| 0.06 (Vulkan: 0.06) | ビット単位で同一 | — |
| **2 層の合成スイート**（Qwen3、LFM3、Nanbeige、Phi-3、Qwen4） | 完全な `cargo test` スイート（`KVZ`、`--kv-host`、`--expert-cache`、プリフィルのフォールバック、スナップショット） | ✅ | ✅ |

```bash
# On macOS (needs `brew install shaderc spirv-cross`):
cargo build --release -p amafloat-engine --no-default-features --features metal --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --hz --chat --prompt "Hi"   # metal is default on macOS without CUDA
```

<details>
<summary><strong>Metal エミュレーターと macOS ビルドの注意点</strong></summary>

- Apple GPU の threadgroup メモリは 32 KB です（bf16 でステージングする行列入力は `K` = 15360 まで。Muse Glimmer 30B の MLP のようなより幅の広い入力はデバイスメモリにステージングします）。`AMAF_MTL_CORES` は推定された GPU コア数を上書きし、`AMAF_MTL_U64=1` は 64 ビットストリームのビルドを選びます。
- Linux での CPU エミュレーター検査：`AMAF_TEST_BACKEND=metal cargo test --release -p amafloat-engine --no-default-features --features metal-emu --test vulkan_synthetic`。

</details>

<a id="vulkan-metal"></a>

### 単体の GPU カーネル（`amafloat-gpu`）

`mistral.rs` 用のカーネル一式（`hgemv` + バイアス、`dequant_bf16`、`gather_rows`）と 8 ビットの `hgemv8`（`LB = 8 / 10 / 12`）を、Vulkan compute（GLSL → SPIR-V）と Metal（MSL）で実装し、`reference.rs` とビット単位で一致します。

`gpu-bench`（Vulkan、RTX 3050 Laptop、Qwen3.5-0.8B の層 0 の行列、ハフマンと通常の BF16）：

| 行列 | BF16 | ハフマン（Vulkan） | Vulkan での高速化 | CUDA (`gemv-bench hg`) |
| :--- | ---: | ---: | ---: | ---: |
| `mlp.gate_up` 7168×1024 | `92.0 us` | `98.1 us`（`--gps 32` で `71.5 us`） | x0.94–1.26 | x1.29 |
| `mlp.down` 1024×3584 | `46.3 us` | `37.2 us` | x1.24 | x1.26 |
| `delta.in_proj` 8192×1024 | `102.5 us` | `81.2 us` | x1.26 | x1.28 |
| `delta.out_proj` 1024×2048 | `27.6 us` | `23.8 us` | x1.16 | x1.17 |
| `lm_head` 248320×1024 | `3027 us` | `2165–2266 us` | **x1.34–1.40** | x1.31 |

<details>
<summary><strong><code>amafloat-gpu</code> のコマンドとハードウェアの注意点</strong></summary>

```bash
cargo run --release -p amafloat-gpu --bin gpu-bench -- list                      # Vulkan devices
cargo run --release -p amafloat-gpu --bin gpu-bench -- --device 1 all           # check + benchmark
cargo run --release -p amafloat-gpu --bin gpu-bench -- --backend metal all      # on macOS
cd crates/amafloat-gpu && tools/metal-emu/run.sh ../../models/qwen3.5-0.8B      # MSL on the CPU
```

- RTX 3050（FTZ レプリカ）と Intel UHD (TGL) iGPU（`DenormPreserve`）でビット単位の正確さを確認済みです。Intel UHD では SIMD32 のレジスタスピル（333 回）のため、BF16 より ~10× 遅くなります。
- 8 ビット（`LB = 10`、FP8 / INT8 の既定）：Vulkan では通常の 8 ビット比 x0.58–0.62（`LB = 12` では x0.45）、CUDA では x0.67–0.79。`AMAF_VK_STATS=1` でパイプライン統計を表示します。

</details>

---

<a id="how-it-works"></a>

## ⚙️ 仕組み

各 BF16 値は、**上位の 8 ビットバイト**（符号 + 指数 8 ビットのうち上位 7 ビット。学習済みネットワークでは分布が大きく偏る）と、**下位の 8 ビットバイト**（指数の最後の 1 ビット + 仮数 7 ビット。エントロピーはほぼ一様）で構成されます。

```
BF16 weight [16 bits] ──┬──► High byte (sign + exp[7:1])   ──► Canonical Huffman (len ≤ 8, 256-entry LUT)
                        └──► Low byte  (exp[0] + mantissa) ──► Stored raw (natural row-major order)
```

`mistral.rs`（`AmaFloatLayer`）では、重みは VRAM 内で圧縮されたままで、演算の種類ごとに振り分けられます：

```
                   ┌── M == 1 (Decode) ─────► amafloat_hgemv (register Huffman decode + FMA + bias)
AmaFloatLayer ─────┼── M > 1  (Prefill) ────► amafloat_dequant_bf16 (temp BF16) ─► cuBLAS matmul ─► drop
                   └── Embedding lookup ────► amafloat_gather_rows (O(1) slice, warp-per-row decode)
```

<details>
<summary><strong>技術詳細：GPU レイアウト、レジスタでのデコード、バッチプリフィル、投機的検証</strong></summary>

- **レイアウト（`crates/amafloat-core/src/hgemv.rs` &amp; `hgemv2.rs`）**：上位バイトは正準ハフマン符号（`≤ 8` ビット → 共有メモリ内の 256 エントリの LUT）、下位バイトはそのまま。行は `R = 4` ずつグループ化され、グループはスライスにまとめられ、レーンごとに 4 本の独立したビットストリームが、読み取りをまとめられるようワード列に並びます。HZ2（CUDA メガカーネルの既定）は順方向と逆方向のストリームをペアにし、高さをペアごとに持ち、`L2::128B` プリフェッチヒントを使います。
- **デコードループとスケジューリング**：64 ビット左詰めのレジスタバッファを 1 ワード先まで補充します。FMA は `dot8` の評価順序を保ちます。メガカーネルの warp はアトミックな作業キューからスライスを取り、グリッドバリアの前に最初のスライスを L2 に載せておきます。
- **ランダムな行アクセス（埋め込み）**：メガカーネルでは 4 グループごとにビットオフセットを保持し（~3.8 MB）、`mistral.rs`（`amafloat_gather_rows`）では O(1) のスライスシークと行ごとに 1 warp のデコードを使い、追加の VRAM は不要です。
- **レジスタ / 電力**：`128` レジスタ、SM あたり `2` ブロック、スピル `0`。40 W の RTX 3050 Laptop では、デコーダーは ALU 律速です（BF16 の `~1560 MHz` に対し `~1360 MHz`）。
- **バッチプリフィル**：トークンごとの演算表を `AMAF_PREFILL_T`（512。1 回デコードした行列を `--hz` では 2 チャンク、1 回コピーした行列を `--offload` では 4 チャンクで使う）のチャンクで処理します。GEMV は `pf_stage` → `pf_dequant` → cuBLAS GEMM → `pf_finish` になり、`sm_80+` では FlashAttention-2 方式のテンソルコアアテンション（`fattn.cu`）を使います。
- **投機的検証（`SPEC_T = 4`）**：4 つの候補トークンに対して各重みを 1 回だけデコードし、加算順序はデコード時とまったく同じです。DeltaNet / 畳み込みリングは受理された状態をスナップショットから復元するため、貪欲な出力はバイト単位で同一のままです。
- **マイクロベンチマーク**：`gemv-bench hg` はハフマンと BF16 を単独で比較します（RTX 3050 で `x1.17–1.31`）。`-DHZ_TRACE` を付けた `--profile` はブロックごとのタイムラインを出力します。

</details>

---

<a id="architecture"></a>

## 🏗️ アーキテクチャとリポジトリ構成

| コンポーネント | 役割 |
| :--- | :--- |
| [`crates/amafloat-core`](../../../crates/amafloat-core) | 純粋な Rust（ML/GPU 依存なし）のハフマン、varbit（`1..=64` ビット）、隠れた量子化グリッドのコーデック（`rowint.rs`）、`.amaf` コンテナ（v3–v6、v1 と v2 も読み取り可。テンソルごとに CRC-32）、safetensors リーダー、エントロピー統計、GPU レイアウト（`hgemv.rs`、`hgemv2.rs`）、rayon による CPU の GEMV / 逆量子化 / 行の収集（`cpu.rs`） |
| [`crates/amafloat-cli`](../../../crates/amafloat-cli) | `amafloat` CLI：`run`、`serve`、`benchmark`、`pull`、`models`、`list`、`doctor`、`analyze`、`compress`、`decompress`、`verify`、`check`、`info`、`bench`、`scan`、`mod`（[ガイド](cli.md)） |
| [`crates/amafloat-mods`](../../../crates/amafloat-mods) | `.amaf` モデルの重み変更（LoRA、DoRA、IA³、Heretic、差分、置換）：CPU と CUDA でのマージとオーバーレイ（[docs](modifications.md)） |
| [`crates/amafloat-scan`](../../../crates/amafloat-scan) | `amafloat scan` の背後にあるパターンスキャナー：`.gguf`、`.safetensors`、`.amaf` モデルから圧縮可能な構造を見つけ、バイト単位で見積もります（[ドキュメント](cli.md#pattern-scan)） |
| [`crates/amafloat-engine`](../../../crates/amafloat-engine) | CUDA の常駐メガカーネル（`fast.rs`、`fast_q4.rs`、`mega.cu`、`--spec`/`--mtp`、`--kvz`、バッチプリフィル）、Vulkan と Metal のエンジン（`vkfast.rs`、`vkq4.rs`、`vkprefill.rs`）、candle のリファレンス（`qwen35.rs`、`llama.rs`、`qwen4.rs`）、`amafloat-run`、OpenAI/Ollama/Anthropic 対応の `amafloat-serve`、`gemv-bench`、`vk-check` |
| [`crates/amafloat-gpu`](../../../crates/amafloat-gpu) | Vulkan（`amafloat.comp`、`vulkan.rs`）と Metal（`amafloat.metal`、`metal.rs`）のカーネル（BF16 / 8 ビット GEMV、逆量子化、収集）、`device.rs` の背後にある統一エンジンカーネル（`ops.comp` → SPIR-V / MSL）、CPU レプリカ（`reference.rs`）、`gpu-bench`、MSL の CPU エミュレーター（`tools/metal-emu`、`emu.rs`） |
| [`crates/amafloat-cuda`](../../../crates/amafloat-cuda) | CLI と PyTorch アダプターが共有する CUDA のブロック／辞書デコーダー、VRAM 計測、式の探索。Python と PyTorch なしでビルドできます |
| [`crates/amafloat-torch`](../../../crates/amafloat-torch) | PyTorch / `diffusers` 用パッケージ **`amafloat-torch`**（`import amafloat`。PyPI の CLI パッケージ `amafloat` とは別物）：VRAM 内のハフマン符号化 BF16/FP16/F32 重みと、パックされた量子化済みグリッド重みをグループごとにデコードします（`kernels/flat.cu`）。別ストリームでの先読み、重み共有、`pin_large`、`save` / `load`、`set_budget`、[`comfyui/`](../../../comfyui) の ComfyUI ノードを備えます（[docs/diffusion.md](diffusion.md)、[docs/hidden-quantization.md](hidden-quantization.md)） |
| `mistralrs-quant` への統合 | `AmaFloatLayer`（`QuantMethod`）、`IsqType::AmaFloat`（`--isq amaf`）、CUDA カーネル（`amafloat_hgemv`、`amafloat_dequant_bf16`、`amafloat_gather_rows`）、`amafloat_core::cpu` 経由の CPU パス、`UnquantLinear` へのフォールバック |

---

<a id="roadmap"></a>

## 🗺️ ロードマップ

### ⚡ 速度

BF16 のデコードがすでにメモリ帯域で頭打ちになる環境では、`--hz` は BF16 より明確に速いはずです。CUDA 以外ではまだそうなっていません。Huffman デコーダーが律速だからです。以下のすべてで出力はビット単位で同一に保ちます。

- [ ] デコーダーのベンチマーク：複数の GEMV カーネル変種を短いコマンド 1 つで計測（AMD と Apple の GPU を持つテスター向け）
- [ ] Metal の `--hz` デコード：M3 Max で BF16 の 32–42% の速度（[#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50), [#51](https://github.com/AmaLS367/AmaFloat/issues/51)）。まず 64 ビットストリーム（`AMAF_MTL_U64=1`）、次にカーネルごとのプロファイル
- [ ] Muse Glimmer 30B の Metal での BF16 デコード：M3 Max で 128 トークンにわたり 2.0 tok/s、llama.cpp は約 7.1（[#51](https://github.com/AmaLS367/AmaFloat/issues/51)）。まず幅の広い GEMV 入力をデバイスメモリから読むコストを計測する：小さいモデルで有無を比較（`AMAF_VK_XCAP`）
- [ ] Metal、大きなモデルの長時間実行：同じモデルが 16 トークンでは 4.1 tok/s、128 トークンでは 2.0。原因を調べる（メモリ圧迫、発熱、あるいは当方のコード）
- [ ] AMD の Vulkan `--hz` デコード：RX 9070 の Qwen3-4B / 8B で BF16 比わずか +3.5% / +4.1%（[#48](https://github.com/AmaLS367/AmaFloat/issues/48)）、Strix Halo の Qwen4-35B-A3B は 13.9 tok/s（[#25](https://github.com/AmaLS367/AmaFloat/issues/25)）。`op_gemv_hz` の SGPR スピル（64 ビット除算）は解消済み。実機で再計測する
- [ ] `--hz` を使う極小モデル：RX 9070 の Qwen3.5-0.8B で −20.9%、M3 Max の Qwen3-0.6B で −57.9%
- [ ] Metal の prefill：GEMM に SIMD-group 行列命令を使う（M3 Max の Qwen3-8B BF16 は 241 tok/s、llama.cpp はより長いプロンプトで 827。Muse Glimmer 30B は 177 トークンで 5–24 tok/s、実行ごとにばらつく）
- [ ] Vulkan の prefill：cooperative matrix の GEMM と prefill 用 attention カーネル
- [ ] `--hz` の prefill：現在はチャンクごとに各行列をまず BF16 にデコードしている（RX 9070 の Qwen3-4B で −8% から −30%）
- [ ] `--hz` の読み込み時間：起動のたびに重みを再圧縮せず、GPU レイアウトを `.amaf` に保存する（RX 9070 の Qwen3-8B：12.4 秒、BF16 は 5.1 秒）

### 次の予定

- [ ] basalt / strata エンジンのサポート
- [ ] Vulkan：密モデル向けの `--offload`
- [ ] Windows：実機の PC で TUI と ComfyUI インストーラーを確認

### 今後

- [ ] 拡散モデル：FLUX.1 / Wan 14B / SD3.5 のベンチマーク（幅の広いモデルでの LoRA 速度を含む）
- [ ] Qwen4 のブロック単位の `.amaf` 読み出しを超える圧縮 n-gram テーブル：汎用ワークロード向けの高速な O(1) 参照

### `--bit-split` の展開

- [ ] RAM より大きい MoE：使用頻度の低いエキスパートの正確なビットを SSD に置く
- [ ] `--offload` との併用：grid の一部の層もホスト RAM に置き、4 GB で 7–8B の密モデルを動かす
- [ ] `--kvz` との併用で、同じ VRAM でより長いコンテキスト
- [ ] `.amaf` からの Gemma 4：層ごとの埋め込みを行単位で読む
- [ ] `--gpus`
- [ ] Vulkan と Metal

### ハードウェア待ち

- [ ] Metal：`--parallel` 向けの複数トークン GEMV

### 研究

- [ ] 重みごとのエントロピーを超えて、他の行から重みを予測する

### 実験

作って計測してみるアイデアであり、約束ではありません。同じ出力でより速くなった場合のみ残します。

- 🧪 `--bit-split`：Huffman 符号を使わない素の 5–6 ビット重みによるドラフト。ドラフトは時間の半分以上を占め、メモリ帯域ではなくデコードで律速される
- 🧪 `--bit-split`：重み 1 パスで 4 トークンではなく 8 トークンを検証し、長いドラフトが得になるようにする

<details>
<summary><strong>達成済みのマイルストーン（19 件）</strong></summary>

- [x] コーデックとコンテナ：`.safetensors` ↔ `.amaf`（テンソルごとの CRC-32、`1..=64` の任意ビット幅、8 ビットの `FP8`/`INT8` GEMV、隠れた量子化 `rowint` / `f32_wide`）、CPU リファレンス（`amafloat-core`）
- [x] PyPI の `amafloat` CLI（`pip install amafloat`）と GitHub Release のスタンドアロン ZIP。`run`、`serve`、`benchmark`、`pull`、`doctor` とコーデックツールを収録
- [x] 高速な BF16 常駐 CUDA メガカーネル（帯域上限の ~90%）と、VRAM 内でハフマンデコードする `--hz`（HZ2 のペアストリーム + `L2::128B` プリフェッチ）
- [x] `HgemvLayout` での `K % 256 ≠ 0` のネイティブ対応（ゼロパディングなし）
- [x] アーキテクチャ：Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon、Qwen3.5（DeltaNet + ゲート付きアテンション）、LFM3、Gemma 4（密）、Phi-3 / Phi-3.5 / Phi-4-mini、Nanbeige 4.3（ループ層）、Dory 2.0（ループ層、CUDA）、Qwen4-35B-A3B MoE（`--expert-cache`、`--kv-host`）、Muse Glimmer 1.5 30B
- [x] 投機的デコード（Dory 2.0 を除く全メガカーネルモデルでの `--spec` プロンプトルックアップ）、Qwen3.5 と SenseNova-Loop の MTP ヘッド（`--mtp`）、DFlash 2 ドラフトモデル（`--dflash`、Nanbeige4.3-3B で ×1.24–×1.90）。出力はバイト単位で同一
- [x] `amafloat-serve` の同時リクエストのバッチ処理（`--parallel`、1 ステップに最大 4 リクエスト、logits はビット単位で一致。CUDA と Vulkan で Qwen4 MoE を含む全モデル。`--kvz` とも併用でき、CUDA では `--bit-split` とも併用可能）
- [x] CUDA メガカーネル、`serve`、`benchmark` での複数 GPU への層分割（`--gpus 0,1`、`--gpu-layers` で不均等分割）
- [x] 密モデルの CPU/RAM への層オフロード（`--offload`）：PCIe 経由でビット単位に同一、または CPU で計算。CUDA メガカーネル
- [x] ビット分割された重み（[`--bit-split`](#bit-split)）：BF16 重みサイズの 43–44 % を VRAM に（`grid` で 34 %）、残りのビットをホスト RAM に配置。貪欲な出力はビット単位で同一、すべての密モデルに対応。CUDA メガカーネル
- [x] バッチプリフィル（cuBLAS GEMM + `sm_80+` の FlashAttention-2 方式テンソルコアカーネル）
- [x] CUDA、Vulkan、Metal での可逆圧縮 KV キャッシュ（`--kvz`）
- [x] OpenAI / Ollama / Anthropic サーバー（`amafloat-serve`）：ストリーミング、ツール呼び出し、構造化出力（`llguidance`）、logprobs、`n`、会話キャッシュ（`--cachez`：可逆圧縮）
- [x] `mistral.rs` への統合（CUDA と CPU での `--isq amaf`）
- [x] Vulkan バックエンド（`amafloat-run` / `amafloat-serve --backend vulkan` + `amafloat-gpu` カーネル）：バッチプリフィル（×4.7–×8.9）、`--kvz`、スナップショット、Qwen4 MoE
- [x] Metal バックエンド（`--backend metal`）：MSL 3.0 のカーネルとエンジンを CPU エミュレーションと `aarch64-apple-darwin` ビルドで検証済み
- [x] OpenGL バックエンド（`--backend opengl`、Linux）：Vulkan のない GPU で BF16 の Llama 系モデル、Fermi の GT 730 でテスト済み
- [x] 拡散モデル（`amafloat-torch` + ComfyUI ノード）：SANA 600M（`−280 MiB`）、Wan2.1 1.3B（`−896 MiB`）、`set_budget` による VRAM ハイブリッド
- [x] GPU 不要の CI：rustfmt、clippy `-D warnings`、テスト、`--engine mock` による SDK 検証、コンテナでの CUDA PTX ビルド

</details>

---

<a id="contributing"></a>

## 🤝 コントリビュート

バグ報告、お手元のハードウェアでのベンチマーク（特に Apple Silicon と AMD GPU）、新しいアーキテクチャを歓迎します。[CONTRIBUTING.md](../../../CONTRIBUTING.md) を参照してください。`scripts/check.sh` は CI と同じ内容を GPU なしで実行します。変更履歴：[CHANGELOG.md](../../../CHANGELOG.md)。

---

<a id="prior-art"></a>

## 📚 先行研究とライセンス

| プロジェクト | 関係 |
| :--- | :--- |
| **DFloat11** | LLM 向けのエントロピー符号化による可逆重み圧縮 |
| **[NWC](https://github.com/parda21/NWC)** | ニューラルネットワークの重み圧縮 |
| **[nf12](https://github.com/dphnAI/nf12)** | 浮動小数点重みの可逆 / 準可逆圧縮 |
| **[ZipServ](https://github.com/HPMLL/ZipServ_ASPLOS26)** | LLM サービング向けの高速な GPU 展開 |
| **[q12h](https://github.com/wcarsond/q12h)** | 重みと FlashAttention の KV キャッシュ向けの固定ストライド可逆 bf16（Q12KV）。AmaFloat の可逆 KV キャッシュ圧縮の着想元 |
| **[mistral.rs](https://github.com/EricLBuehler/mistral.rs)** | `--isq amaf` 統合を収録する高性能な Rust 製 LLM 推論エンジン |

[Apache-2.0](../../../LICENSE) ライセンスで提供されます。

---

[🌐 すべての言語](../README.md) · [コマンドライン](cli.md) ➡️
