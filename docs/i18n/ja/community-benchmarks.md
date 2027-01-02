🌐 [English](../../../docs/community-benchmarks.md) · [Русский](../ru/community-benchmarks.md) · [简体中文](../zh-CN/community-benchmarks.md) · **日本語** · [한국어](../ko/community-benchmarks.md) · [Español](../es/community-benchmarks.md) · [Português (Brasil)](../pt-BR/community-benchmarks.md) · [Français](../fr/community-benchmarks.md) · [Deutsch](../de/community-benchmarks.md) · [Italiano](../it/community-benchmarks.md) · [Türkçe](../tr/community-benchmarks.md)

[概要](README.md) · [コマンドライン](cli.md) · [サーバー](serving.md) · [拡散モデル](diffusion.md) · [ComfyUI](comfyui.md) · [古い GPU](older-gpus.md) · [隠れた量子化](hidden-quantization.md) · [任意ビット幅と 8 ビット](varbit-and-8bit.md) · [モデルのベンチマーク](model-benchmarks.md) · **コミュニティのベンチマーク**

> このページは翻訳です。[英語の原文](../../community-benchmarks.md)と食い違う場合は、原文が正となります。

---

# 🌍 コミュニティのベンチマーク

コミュニティの測定結果とメンテナーの参考実行です。[ComfyUI の報告](#comfyui-results)を除き、独立した結果はすべて [`scripts/benchmark.py`](../../../scripts/benchmark.py) と、完全な JSON を添付した[ベンチマーク issue](https://github.com/AmaLS367/AmaFloat/issues/new?template=benchmark.yml) から得ています。メンテナーによる厳選した実行：[model-benchmarks.md](model-benchmarks.md)。

[結果](#results) · [RTX 5080 のグラフ](#rtx-5080-4b-9b) · [GPU の表](#gpu-results) · [CPU とコーデック](#cpu-results) · [ComfyUI](#comfyui-results) · [提出結果](#submissions) · [実行方法](#run-it) · [オプション](#options) · [測定方法](#what-is-measured)

> [!TIP]
> **自分のマシンで測定する:** `python3 scripts/benchmark.py` を実行し（コマンド 1 つ、GPU でも CPU のみでも可）、表示されたリンクから提出してください。[実行方法](#run-it)を参照。

---

<a id="results"></a>

# 📊 結果

<a id="rtx-5080-4b-9b"></a>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="RTX 5080 16 GB のコミュニティベンチマーク：Qwen3-4B、Gemma-4-E4B-it、Mistral-7B-v0.2、Llama-3.1-8B、Qwen3-8B、Qwen3.5-9B の合計 VRAM とデコード速度、BF16 と AmaFloat --hz の比較" width="900">
</picture>

- **VRAM に収まる 4B–7B モデル（RTX 5080 16 GB）:** `--hz` はデコードを **+16.8% ～ +27.2%** 高速化し（`Qwen3-4B` +21.0%、`Gemma 4 E4B` +16.8%、`Mistral-7B-v0.2` +27.2%）、VRAM を **2.0–3.7 GiB** 節約します。
- **16 GB カードでの 8B–9B モデル:** Windows WDDM では BF16 の重みと KV キャッシュがホスト RAM にあふれます（`2.6–5.3 tok/s`）。`--hz` はすべてを VRAM に収め、**70.6–79.4 tok/s** を出します（**×15.0 ～ ×27.1** 高速）。
- **16 GB で 19 GB のモデル:** `SenseNova-Loop-9B` は BF16 ではロードできませんが（メモリ不足）、`--hz` なら **41.4 tok/s** で動きます（[#11](#11-nvidia-geforce-rtx-5080)）。
- **0.6B の極小モデルと CPU:** `Qwen3-0.6B` では、高速な GPU や ALU の弱い GPU で、カーネルとハフマンの固定コストが支配的になります（基準の RTX 3050 で `+15.9%`、RTX 4080 Laptop で `+2.0%`、RTX 5080 で `−8.3%`、RTX 2050 で `−34.8%`）。CPU の GEMV では、AmaFloat は速度（`−69% to −84%`）と引き換えに RAM を `~31%` 節約します。すべての実行で、ビット単位で同一の `.amaf` 圧縮（BF16 サイズの `66.9–67.7%`。重複した `lm_head` を 1 回だけ保存する場合は `53.6%`）を検証しました。
- **RX 9070 16 GB の Vulkan:** `--hz` は `Qwen3-4B`（+4.8%）と `Qwen3-8B`（+6.0%）で BF16 よりわずかに速く、VRAM は 2.1–4.4 GiB 少なく、極小の `Qwen3.5-0.8B` では 13.5% 遅くなります。
- **Apple M3 Max、Metal エンジン初の実機実行:** BF16 と `--hz` の logits は一致。`--hz` は重みのメモリを 28–30% 削減しますが、デコード速度は BF16 の 35–42% です。Metal カーネルはまだ調整していません。

<a id="gpu-results"></a>

## 💻 GPU デコード（BF16 と `--hz`）

モデルと GPU が同じ行同士だけを比較してください。`×N` は、Windows WDDM で BF16 がホスト RAM にあふれ、`--hz` は VRAM に収まる実行です。`OOM` は BF16 がまったくロードできない実行です。

| GPU | モデル | BF16 tok/s | `--hz` tok/s | 高速化 | VRAM Δ | ロジット | 実行 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| RTX 5080 16G | Qwen3-0.6B | 520.6 | 477.6 | −8.3% | −149 MiB | 同一 | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| RTX 5080 16G | Qwen3-4B-Instruct-2507 | 108.5 | **131.2** | **+21.0%** | −2080 MiB | 同一 | [#6](#6-nvidia-geforce-rtx-5080) · [#17](https://github.com/AmaLS367/AmaFloat/issues/17) |
| RTX 5080 16G | gemma-4-E4B-it | 83.7 | **97.8** | **+16.8%** | −2142 MiB | 同一 | [#5](#5-nvidia-geforce-rtx-5080) · [#16](https://github.com/AmaLS367/AmaFloat/issues/16) |
| RTX 5080 16G | Mistral-7B-Instruct-v0.2 | 65.7 | **83.6** | **+27.2%** | −3808 MiB | `\|diff\|` ≤ 0.094 | [#7](#7-nvidia-geforce-rtx-5080) · [#18](https://github.com/AmaLS367/AmaFloat/issues/18) |
| RTX 5080 16G | Llama-3.1-8B-Instruct | 5.3 *（あふれ）* | **79.4** | **×15.0** | −2838 MiB | `\|diff\|` ≤ 0.109 | [#9](#9-nvidia-geforce-rtx-5080) · [#20](https://github.com/AmaLS367/AmaFloat/issues/20) |
| RTX 5080 16G | Qwen3-8B | 2.6 *（あふれ）* | **70.6** | **×27.1** | −2541 MiB | `\|diff\|` ≤ 0.188 | [#8](#8-nvidia-geforce-rtx-5080) · [#19](https://github.com/AmaLS367/AmaFloat/issues/19) |
| RTX 5080 16G | Qwen3.5-9B | 3.0 *（あふれ）* | **71.1** | **×23.4** | −2160 MiB | `\|diff\|` ≤ 0.125 | [#4](#4-nvidia-geforce-rtx-5080) · [#15](https://github.com/AmaLS367/AmaFloat/issues/15) |
| RTX 5080 16G | SenseNova-Loop-9B | OOM | **41.4** | — | — | — | [#11](#11-nvidia-geforce-rtx-5080) · [#36](https://github.com/AmaLS367/AmaFloat/issues/36) |
| RTX 4080M 12G | Qwen3-0.6B | 267.1 | **272.4** | +2.0% | −256 MiB | 同一 | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| RX 9070 16G (Vulkan) | Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | −384 MiB | 一致 | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-4B-Instruct-2507 | 69.6 | **72.9** | **+4.8%** | −2190 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | gemma-4-E4B-it | 57.7 | **58.3** | **+1.1%** | −2564 MiB | 一致 | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Llama-3.1-8B-Instruct | 39.2 | **41.4** | **+5.7%** | −4525 MiB | 一致 | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-8B | 38.3 | **40.6** | **+6.0%** | −4517 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| M3 Max 40-core (Metal) | Qwen3-0.6B | 209.1 | 88.1 | −57.9% | −313 MiB *(重み)* | 一致 | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| M3 Max 40-core (Metal) | Qwen3-8B | 22.8 | 8.1 | −64.7% | −4731 MiB *(重み)* | 一致 | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |
| RTX 2050 4G | Qwen3-0.6B | 43.9 | 28.6 | −34.8% | −320 MiB | 同一 | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |

<a id="cpu-results"></a>

## 🧮 CPU の GEMV と 🗜️ コーデック

14 件の提出はすべて、ビット単位で同一の `.amaf` 検証に合格しました（BF16 サイズの `66.85–67.68%`。モデルごとのコーデック速度は各提出結果を参照、Qwen3-0.6B は重複した `lm_head` を 1 回だけ保存するため `53.57%`）。なお `amafloat bench` の比較対象は AVX2+FMA / NEON でベクトル化した BF16 の GEMV カーネル（メモリ律速）です。一方、エンドツーエンドの `mistral.rs --cpu` は BF16 と同じデコード速度で、定常時の RAM を ~46% 減らします（[README](README.md#cpu-benchmarks)）。

| CPU | モデル | BF16 | AmaFloat | Δ | コーデック（圧縮 / 検証） | 実行 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| Intel Core i7-3770（8T、AVX2 なし） | Qwen3-0.6B | 79.2 ms (15.1 GB/s) | 448.7 ms (1.8 GB/s) | −82% | 1.11 / 2.15 GB/s | [#1](#1-intel-core-i7-3770) · *ref* |
| Intel Core i7-12650H (16T) | Qwen3-0.6B | 24.2 ms (49.2 GB/s) | 151.4 ms (5.4 GB/s) | −84% | 0.426 / 1.854 GB/s | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |
| AMD Ryzen 7 5700X3D (16T) | Qwen3-0.6B | 33.0 ms (36.1 GB/s) | 172.9 ms (4.8 GB/s) | −80.9% | 1.052 / 1.82 GB/s | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| Intel Core Ultra 9 185H (22T) | Qwen3-0.6B | 96.9 ms (12.3 GB/s) | 466.7 ms (1.76 GB/s) | −79.2% | 0.475 / 0.81 GB/s | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| Apple M3 Max (16T) | Qwen3-0.6B | 34.7 ms (34.4 GB/s) | 113.3 ms (7.27 GB/s) | −69.4% | 1.152 / 5.836 GB/s | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| Apple M3 Max (16T) | Qwen3-8B | 174.2 ms (86.9 GB/s) | 891.2 ms (11.68 GB/s) | −80.5% | 1.61 / 6.516 GB/s | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |

---

<a id="comfyui-results"></a>

## 🎨 ComfyUI での画像

ユーザー自身の投稿で報告されたもので、`scripts/benchmark.py` による計測ではありません。

| GPU | モデル | ファイル | 推定ピーク VRAM ¹ | 1 枚の時間 | 画像 | 報告 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| RX 9070 XT 16G | MOSS-Image INT8 (OneObsession, `int8_tensorwise`) | 5414 → **4651 MB** (−14.1%) | 12,123 → **7772 MiB** | 32.6 → 31.4 s | 全ピクセル一致 | [@LOREbeginning](https://x.com/LOREbeginning/status/2138923196875239474), 2027-01-01 |

<sub>¹ ComfyUI の `/system_stats` を 0.2 秒ごとに読んだ投稿者の推定値。880×1184、25 ステップ、cfg 2.5、er_sde、同一シード、モデル未ロード状態から各 2 回。</sub>

- 🎯 **INT8 の上でロスレス:** 756 テンソルすべて検証済みで、展開したファイルの SHA-256 は元と同じです。別の人もファイルサイズと
  ピクセル一致を確認しています。
- 💾 **VRAM の差のすべてが圧縮によるものではありません。** 重みは約 730 MiB 小さくなります。残りはおそらく、サンプラーのために
  テキストエンコーダーなどの待機中モデルがアンロードされたためで、個別には計測していません。

---

<a id="submissions"></a>

## 📋 マシン別の提出結果

### 🖥️ NVIDIA GeForce RTX 5080 (16 GB) · AMD Ryzen 7 5700X3D

**貢献者:** @watchowski · **GPU:** NVIDIA GeForce RTX 5080（`16303 MiB`、`sm_120`、ドライバー `621.47`、CUDA `13.5`、`360.00 W`） · **CPU:** AMD Ryzen 7 5700X3D 8-Core Processor（`16` スレッド） · **RAM / OS:** `31.9 GiB`、Windows 11

<a id="3-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#3 · Qwen3-0.6B</b> — 520.6 → 477.6 tok/s (−8.3%), −149 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #12</summary>

**提出者:** @watchowski、[#12](https://github.com/AmaLS367/AmaFloat/issues/12) · **日付:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **モデル:** Qwen3-0.6B

#### 💻 GPU：デコード、BF16 と `--hz`

400 トークン × 3 ラウンド（交互）。

| 方法 | デコード、tok/s | VRAM | GEMV の重み | ロード | BF16 とのロジット比較 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 520.6 (507.5–527.3) | 7316 MiB （GPU 全体） | 1136.8 MiB | 1.56 s | — |
| `.amaf` → `--hz` | 477.6 (466.6–483.4) | 7167 MiB （GPU 全体） | 840.4 MiB | 2.24 s | 同一 |
| **Δ** | **−8.3%** | **−149 MiB** | | | |

`-dirty` という接尾辞は、[#13](https://github.com/AmaLS367/AmaFloat/issues/13) に記載され [#14](https://github.com/AmaLS367/AmaFloat/pull/14) でマージされた、Windows 向けの `loader.rs` の移植性修正を指します。

#### 🧮 CPU：GEMV パス

Qwen3-0.6B、596 M パラメータ、重み 1137 → 785 MiB、16 スレッド、10 パスの中央値。

| 方法 | パス、ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 33.022 | 36.1 |
| AmaFloat | 172.915 | 4.76 |
| **Δ** | **−80.9%** | |

#### 🗜️ コーデック

| `.safetensors` → `.amaf` | 比率 | 圧縮 | 検証（デコード） | ビット単位で同一 |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.052 GB/s | 1.82 GB/s | はい |

</details>

<a id="4-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#4 · Qwen3.5-9B</b> — 3.0 → <b>71.1 tok/s</b> (+2238.8% / ×23.4), −2160 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #15</summary>

**提出者:** @watchowski、[#15](https://github.com/AmaLS367/AmaFloat/issues/15) · **日付:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **モデル:** Qwen3.5-9B

#### 💻 GPU：デコード、BF16 と `--hz`

400 トークン × 3 ラウンド（交互）。

| 方法 | デコード、tok/s | VRAM | GEMV の重み | ロード | BF16 とのロジット比較 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 3.0 (2.7–3.3) | 16280 MiB （GPU 全体） | 17076.0 MiB | 34.23 s | — |
| `.amaf` → `--hz` | 71.1 (70.9–71.2) | 14120 MiB （GPU 全体） | 11750.0 MiB | 30.36 s | max \|diff\| 0.125, argmax は同じ |
| **Δ** | **+2238.8%** | **−2160 MiB** | | | |

[#12](https://github.com/AmaLS367/AmaFloat/issues/12) と同じ `-dirty` の `loader.rs` 修正です（[#13](https://github.com/AmaLS367/AmaFloat/issues/13) / [#14](https://github.com/AmaLS367/AmaFloat/pull/14)）。BF16 の GEMV の重み（`17076.0 MiB`）は GPU の VRAM `16303 MiB` を超え、Windows WDDM でシステム RAM にあふれますが、`--hz`（`11750.0 MiB`）は VRAM に収まります。

#### 🗜️ コーデック

| `.safetensors` → `.amaf` | 比率 | 圧縮 | 検証（デコード） | ビット単位で同一 |
| :--- | ---: | ---: | ---: | :--- |
| 19306.3 → 12938.2 MB | 67.02 % | 0.636 GB/s | 0.744 GB/s | はい |

</details>

<a id="5-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#5 · gemma-4-E4B-it</b> — 83.7 → <b>97.8 tok/s</b> (+16.8%), −2142 MiB VRAM · <code>77b2beaf2bb8</code> · #16</summary>

**提出者:** @watchowski、[#16](https://github.com/AmaLS367/AmaFloat/issues/16) · **日付:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **モデル:** gemma-4-E4B-it

#### 💻 GPU：デコード、BF16 と `--hz`

400 トークン × 3 ラウンド（交互）。

| 方法 | デコード、tok/s | VRAM | GEMV の重み | ロード | BF16 とのロジット比較 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 83.7 (82.9–84.6) | 11765 MiB （GPU 全体） | 8700.0 MiB | 17.36 s | — |
| `.amaf` → `--hz` | 97.8 (96.8–98.8) | 9623 MiB （GPU 全体） | 6102.0 MiB | 20.18 s | 同一 |
| **Δ** | **+16.8%** | **−2142 MiB** | | | |

`77b2beaf2bb8` は PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) のコミットです（`4c0726c` として `master` にマージ済み）。提出された JSON の `tok_s` は、完了した 2 ラウンドをまとめたものです（`runs: 2`）。

#### 🗜️ コーデック

| `.safetensors` → `.amaf` | 比率 | 圧縮 | 検証（デコード） | ビット単位で同一 |
| :--- | ---: | ---: | ---: | :--- |
| 15992.6 → 10732.2 MB | 67.11 % | 0.644 GB/s | 1.0 GB/s | はい |

</details>

<a id="6-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#6 · Qwen3-4B-Instruct-2507</b> — 108.5 → <b>131.2 tok/s</b> (+21.0%), −2080 MiB VRAM · <code>77b2beaf2bb8</code> · #17</summary>

**提出者:** @watchowski、[#17](https://github.com/AmaLS367/AmaFloat/issues/17) · **日付:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **モデル:** Qwen3-4B-Instruct-2507

#### 💻 GPU：デコード、BF16 と `--hz`

400 トークン × 3 ラウンド（交互）。

| 方法 | デコード、tok/s | VRAM | GEMV の重み | ロード | プリフィル | BF16 とのロジット比較 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 108.5 (108.3–108.5) | 10041 MiB （GPU 全体） | 7671.9 MiB | 8.42 s | 255.8 tok/s | — |
| `.amaf` → `--hz` | 131.2 (130.9–131.4) | 7961 MiB （GPU 全体） | 5404.8 MiB | 10.07 s | 175.8 tok/s | 同一 |
| **Δ** | **+21.0%** | **−2080 MiB** | | | | |

`77b2beaf2bb8` は PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) のコミットです（`4c0726c` として `master` にマージ済み）。どちらの方法も 16 GB の VRAM に収まります。

#### 🗜️ コーデック

| `.safetensors` → `.amaf` | 比率 | 圧縮 | 検証（デコード） | ビット単位で同一 |
| :--- | ---: | ---: | ---: | :--- |
| 8045.0 → 5434.7 MB | 67.55 % | 1.302 GB/s | 2.036 GB/s | はい |

</details>

<a id="7-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#7 · Mistral-7B-Instruct-v0.2</b> — 65.7 → <b>83.6 tok/s</b> (+27.2%), −3808 MiB VRAM · <code>77b2beaf2bb8</code> · #18</summary>

**提出者:** @watchowski、[#18](https://github.com/AmaLS367/AmaFloat/issues/18) · **日付:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **モデル:** Mistral-7B-Instruct-v0.2

#### 💻 GPU：デコード、BF16 と `--hz`

400 トークン × 3 ラウンド（交互）。

| 方法 | デコード、tok/s | VRAM | GEMV の重み | ロード | プリフィル | BF16 とのロジット比較 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 65.7 (65.7–65.8) | 16043 MiB （GPU 全体） | 13812.0 MiB | 15.76 s | 190.9 tok/s | — |
| `.amaf` → `--hz` | 83.6 (83.5–83.6) | 12235 MiB （GPU 全体） | 9521.0 MiB | 18.13 s | 109.3 tok/s | max \|diff\| 0.0938, argmax は同じ |
| **Δ** | **+27.2%** | **−3808 MiB** | | | | |

`77b2beaf2bb8` は PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) のコミットです（`4c0726c` として `master` にマージ済み）。どちらの方法も 16 GB の VRAM に収まります（BF16 は 16043 MiB で、上限の 16303 MiB に近い状態です）。

#### 🗜️ コーデック

| `.safetensors` → `.amaf` | 比率 | 圧縮 | 検証（デコード） | ビット単位で同一 |
| :--- | ---: | ---: | ---: | :--- |
| 14483.5 → 9700.8 MB | 66.98 % | 1.043 GB/s | 0.9 GB/s | はい |

</details>

<a id="8-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#8 · Qwen3-8B</b> — 2.6 → <b>70.6 tok/s</b> (+2610.6% / ×27.1), −2541 MiB VRAM · <code>77b2beaf2bb8</code> · #19</summary>

**提出者:** @watchowski、[#19](https://github.com/AmaLS367/AmaFloat/issues/19) · **日付:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **モデル:** Qwen3-8B

#### 💻 GPU：デコード、BF16 と `--hz`

400 トークン × 3 ラウンド（交互）。

| 方法 | デコード、tok/s | VRAM | GEMV の重み | ロード | プリフィル | BF16 とのロジット比較 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 2.6 (2.6–2.7) | 16166 MiB （GPU 全体） | 15622.0 MiB | 22.0 s | 3.1 tok/s | — |
| `.amaf` → `--hz` | 70.6 (70.2–70.9) | 13625 MiB （GPU 全体） | 10910.3 MiB | 25.57 s | 87.5 tok/s | max \|diff\| 0.1875, argmax は同じ |
| **Δ** | **+2610.6%** | **−2541 MiB** | | | | |

`77b2beaf2bb8` は PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) のコミットです（`4c0726c` として `master` にマージ済み）。BF16 の GEMV の重み（`15622.0 MiB`）に KV キャッシュと実行時バッファを加えると VRAM `16303 MiB` を超え、Windows WDDM でホスト RAM にあふれますが、`--hz`（重み `10910.3 MiB`、合計 `13625 MiB`）は VRAM に収まります。

#### 🗜️ コーデック

| `.safetensors` → `.amaf` | 比率 | 圧縮 | 検証（デコード） | ビット単位で同一 |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 0.643 GB/s | 0.913 GB/s | はい |

</details>

<a id="9-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#9 · Llama-3.1-8B-Instruct</b> — 5.3 → <b>79.4 tok/s</b> (+1398.1% / ×15.0), −2838 MiB VRAM · <code>77b2beaf2bb8</code> · #20</summary>

**提出者:** @watchowski、[#20](https://github.com/AmaLS367/AmaFloat/issues/20) · **日付:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **モデル:** Llama-3.1-8B-Instruct

#### 💻 GPU：デコード、BF16 と `--hz`

400 トークン × 3 ラウンド（交互）。

| 方法 | デコード、tok/s | VRAM | GEMV の重み | ロード | プリフィル | BF16 とのロジット比較 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 5.3 (5.2–5.4) | 16171 MiB （GPU 全体） | 15316.0 MiB | 23.7 s | 6.7 tok/s | — |
| `.amaf` → `--hz` | 79.4 (79.2–79.5) | 13333 MiB （GPU 全体） | 10569.0 MiB | 26.51 s | 108.4 tok/s | max \|diff\| 0.1094, argmax は同じ |
| **Δ** | **+1398.1%** | **−2838 MiB** | | | | |

`77b2beaf2bb8` は PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) のコミットです（`4c0726c` として `master` にマージ済み）。BF16 の GEMV の重み（`15316.0 MiB`）に KV キャッシュと実行時バッファを加えると Windows WDDM でホスト RAM にあふれますが、`--hz`（重み `10569.0 MiB`、合計 `13333 MiB`）は VRAM に収まります。

#### 🗜️ コーデック

| `.safetensors` → `.amaf` | 比率 | 圧縮 | 検証（デコード） | ビット単位で同一 |
| :--- | ---: | ---: | ---: | :--- |
| 16060.6 → 10762.1 MB | 67.01 % | 0.83 GB/s | 0.866 GB/s | はい |

</details>

<a id="11-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#11 · SenseNova-Loop-9B</b> — BF16 はメモリ不足、<code>--hz</code> <b>41.4 tok/s</b> · <code>44d8fd8399bc</code> · #36</summary>

**提出者:** @watchowski、[#36](https://github.com/AmaLS367/AmaFloat/issues/36) · **日付:** 2026-12-25 · **AmaFloat:** `44d8fd8399bc` · **モデル:** SenseNova-Loop-9B

#### 💻 GPU：デコード、BF16 と `--hz`

400 トークン × 3 ラウンド（交互）。

| 方法 | デコード、tok/s | VRAM | GEMV の重み | ロード | プリフィル | BF16 とのロジット比較 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | **失敗**：メモリ不足（入らない） | | | | | |
| `.amaf` → `--hz` | 41.4 (41.2–41.4) | 14332 MiB （GPU 全体） | 11577.5 MiB | 24.67 s | 49.3 tok/s | — |

#### 🗜️ コーデック

| `.safetensors` → `.amaf` | 比率 | 圧縮 | 検証（デコード） | ビット単位で同一 |
| :--- | ---: | ---: | ---: | :--- |
| 19318.9 → 12915.1 MB | 66.85 % | 0.486 GB/s | 0.698 GB/s | はい |

</details>

---

### 💻 NVIDIA GeForce RTX 4080 Laptop (12 GB) · Intel Core Ultra 9 185H

**貢献者:** @compwiz21 · **GPU:** NVIDIA GeForce RTX 4080 Laptop GPU（`12282 MiB`、`sm_89`、ドライバー `596.36`、CUDA はドライバー `13.2` / ツールキット `12.6`、ノート PC 標準の電力上限） · **CPU:** Intel Core Ultra 9 185H（論理 CPU `22`） · **RAM / OS:** `31.4 GiB`、Windows 11（ネイティブ）

<a id="10-nvidia-geforce-rtx-4080-laptop-gpu"></a>
<details>
<summary><b>#10 · Qwen3-0.6B</b> — 267.1 → <b>272.4 tok/s</b> (+2.0%), −256 MiB VRAM · <code>9ca72d910d05</code> · #21</summary>

**提出者:** @compwiz21、[#21](https://github.com/AmaLS367/AmaFloat/issues/21) · **日付:** 2026-12-13 · **AmaFloat:** `9ca72d910d05` · **モデル:** Qwen3-0.6B

#### 💻 GPU：デコード、BF16 と `--hz`

400 トークン × 3 ラウンド（交互）。

| 方法 | デコード、tok/s | VRAM | GEMV の重み | ロード | プリフィル | BF16 とのロジット比較 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 267.1 (262.2–271.1) | 3816 MiB （GPU 全体） | 1136.8 MiB | 9.75 s | 214.0 tok/s | — |
| `.amaf` → `--hz` | 272.4 (244.9–287.1) | 3560 MiB （GPU 全体） | 831.4 MiB | 17.71 s | 61.8 tok/s | 同一 |
| **Δ** | **+2.0%** | **−256 MiB** | | | | |

[提出結果](https://github.com/AmaLS367/AmaFloat/issues/21)の注記：Windows ネイティブビルド（MSVC + CUDA 12.6、`--no-build`）。`--cool-to` なしのため、`--hz` のラウンド間にノート PC の温度による変動が見られます（`244.9–287.1 tok/s`）。`--hz` のプリフィルは ~3.5× 遅く（`61.8` 対 `214.0 tok/s`）、ロードは ~1.8× 長くかかりました（`17.71` 対 `9.75 s`）。実行中にマシンがアイドルだった保証はありません（22 スレッドのハイブリッド CPU のスケジューリングが、下の CPU GEMV のスループットにも影響した可能性があります）。

#### 🧮 CPU：GEMV パス

Qwen3-0.6B、596 M パラメータ、重み 1136.8 → 785.6 MiB、22 スレッド、10 パスの中央値、可逆（最大相対差 `7.8e-4`）。

| 方法 | パス、ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 96.928 | 12.3 |
| AmaFloat | 466.722 | 1.76 |
| **Δ** | **−79.2%** | |

#### 🗜️ コーデック

| `.safetensors` → `.amaf` | 比率 | 圧縮 | 検証（デコード） | ビット単位で同一 |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.475 GB/s | 0.81 GB/s | はい |

</details>

---

### 💻 NVIDIA GeForce RTX 2050 (4 GB) · Intel Core i7-12650H

**貢献者:** @wizardpro417-design · **GPU:** NVIDIA GeForce RTX 2050（`4096 MiB`、`sm_86`、ドライバー `617.14`、CUDA `13.4`） · **CPU:** Intel Core i7-12650H（`16` スレッド） · **RAM / OS:** `31.7 GiB`、Windows 11

<a id="2-nvidia-geforce-rtx-2050"></a>
<details>
<summary><b>#2 · Qwen3-0.6B</b> — 43.9 → 28.6 tok/s (−34.8%)、空き VRAM +320 MiB · <code>5114e0b010cf-dirty</code> · #4</summary>

**提出者:** @wizardpro417-design、[#4](https://github.com/AmaLS367/AmaFloat/issues/4) · **日付:** 2026-12-10 · **AmaFloat:** `5114e0b010cf-dirty` · **モデル:** Qwen3-0.6B

#### 💻 GPU：デコード、BF16 と `--hz`

デコードは 400 トークン × 3 ラウンドを交互に測定しました。空き VRAM とロード時間は、出力がビット単位で同一であることも確認した別の `amafloat-run.exe --ctx 4096` の検査によるものです。

| 方法 | デコード、tok/s | 空き VRAM | GEMV の重み | ロード時間 | BF16 とのロジット比較 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 43.9 (43.4–45.0) | 2301 MiB | 1136.8 MiB | 3.45 s | ベースライン |
| `.amaf` → `--hz` | 28.6 (28.0–29.7) | 2621 MiB | 802.3 MiB | 2.90 s | 同一 |
| **Δ** | **−34.8%** | **+320 MiB** | **−334.5 MiB** | **−0.55 s** | |

`-dirty` という接尾辞は[提出時の注記](https://github.com/AmaLS367/AmaFloat/issues/4)で説明されています：Windows との互換性のため、貢献者が `loader.rs` の Unix 専用の `read_exact_at` を、移植性のある seek と read に置き換えました。

#### 🧮 CPU：GEMV パス

Qwen3-0.6B、596 M パラメータ、重み 1137 → 785 MiB、16 スレッド、10 パスの中央値。

| 方法 | パス、ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 24.246 | 49.16 |
| AmaFloat | 151.419 | 5.44 |
| **Δ** | **−84%** | |

#### 🗜️ コーデック

| `.safetensors` → `.amaf` | 比率 | 圧縮 | 検証（デコード） | ビット単位で同一 |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.426 GB/s | 1.854 GB/s | はい |

</details>

---

### 🔴 AMD Radeon RX 9070 (16 GB) · AMD Ryzen 5 9600X

**提供者:** @juanda-097 · **GPU:** AMD Radeon RX 9070 (`16304 MiB`, `gfx1201`, Mesa 26.3.3 RADV) · **CPU:** AMD Ryzen 5 9600X · **RAM / OS:** `45.9 GiB`, PikaOS 4, Linux 7.4.0

<a id="14-amd-radeon-rx-9070"></a>
<details>
<summary><b>#14 · Qwen3.5-0.8B, Qwen3-4B, Qwen3-8B, Gemma-4-E4B, Llama-3.1-8B</b> — Vulkan, −13.5% / <b>+4.8%</b> / <b>+6.0%</b> · <code>24e9e5f178fb</code> · #48</summary>

**投稿者:** @juanda-097 [#48](https://github.com/AmaLS367/AmaFloat/issues/48) · **日付:** 2026-12-30 (`benchmark.py`), 2026-12-29 （4B と 8B）

#### 💻 GPU：`benchmark.py --suite vulkan,codec` による Qwen3.5-0.8B

400 トークン × 3 回の交互実行、AmaFloat `29681d087419`。

| 方式 | デコード、tok/s | VRAM | GEMV 重み | 読み込み | Prefill | BF16 との logits |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 271.7 (270.9–272.3) | 1518 MiB | 1434.1 MiB | 0.57 s | 357.2 tok/s | — |
| `.amaf` → `--hz` | 215.0 (214.7–215.3) | 1134 MiB | 1032.6 MiB | 1.55 s | 342.6 tok/s | 一致 |
| **Δ** | **−20.9%** | **−384 MiB** | | | | |

#### 💻 GPU：`amafloat-run` による Qwen3-4B-Instruct-2507 と Qwen3-8B

PyPI 0.3.0、400 トークンのプロンプトと 255 トークンの生成、`--ctx 4096`、順序を入れ替えた新規実行 3 回の平均。

| モデル | 方式 | デコード、tok/s | VRAM | 読み込み | Prefill |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | BF16 | 67.87 | 8310 MiB | 2.97 s | 985.7 tok/s |
| Qwen3-4B-Instruct-2507 | `--hz` | 70.21 | 6120 MiB | 6.93 s | 799.9 tok/s |
| Qwen3-8B | BF16 | 37.41 | 16212 MiB | 5.54 s | 41.8 tok/s |
| Qwen3-8B | `--hz` | 38.93 | 11751 MiB | 12.88 s | 430.7 tok/s |

BF16 の Qwen3-8B はバッチ prefill 用の VRAM が残らず、プロンプトを 1 トークンずつ読むため、丸め方が異なります（最大 \|diff\| 0.4062）。両方に `AMAF_VK_PREFILL=0` を指定すると logits は一致します。

#### 💻 GPU: 2027-01-01 の再測定

`24e9e5f178fb`（v0.4.0）で `benchmark.py --suite vulkan`（Qwen3.5-0.8B は `--suite vulkan,codec`）、400 トークン。Gemma と Llama の logits は BF16 と一致します。Qwen3.5-0.8B の `--hz` デコードは 215.0 から 236.0 tok/s になり、BF16 は変わりません。

| モデル | BF16 tok/s | `--hz` tok/s | 高速化 | VRAM |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | 1518 → 1134 MiB |
| Qwen3-4B-Instruct-2507 | 69.6 | 72.9 | +4.8% | 8265 → 6075 MiB |
| gemma-4-E4B-it | 57.7 | 58.3 | +1.1% | 9107 → 6543 MiB |
| Llama-3.1-8B-Instruct | 39.2 | 41.4 | +5.7% | 15846 → 11321 MiB |
| Qwen3-8B | 38.3 | 40.6 | +6.0% | 16212 → 11695 MiB |

#### 🗜️ コーデック

| `.safetensors` → `.amaf` | 比率 | 圧縮 | 検証（デコード） | ビット一致 |
| :--- | ---: | ---: | ---: | :--- |
| 1746.9 → 1177.3 MB | 67.39 % | 1.925 GB/s | 4.653 GB/s | はい |

</details>

---

### 🍎 Apple M3 Max (40-core GPU, 128 GB)

**提供者:** @MarchLiu · **GPU:** Apple M3 Max, 40 cores （内蔵、Metal 4） · **CPU:** Apple M3 Max （`16` スレッド） · **RAM / OS:** `128 GiB` ユニファイドメモリ, macOS 26.6.2

<a id="12-apple-m3-max"></a>
<details>
<summary><b>#12 · Qwen3-0.6B</b> — 209.1 → 88.1 tok/s (−57.9%), −313 MiB の重み · <code>a9bfac396195</code> · #49</summary>

**投稿者:** @MarchLiu [#49](https://github.com/AmaLS367/AmaFloat/issues/49) · **日付:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **モデル:** Qwen3-0.6B

#### 💻 GPU：デコード、BF16 と `--hz` の比較（`--backend metal`）

128 トークン、ウォームアップ後 3 回の中央値、`--ctx 8192`。`amafloat-run` で計測（`benchmark.py` にはまだ Metal スイートがありません）。

| 方式 | デコード、tok/s | GEMV 重み | 最大メモリ | Prefill (23 tok) | Prefill (361 tok) | BF16 との logits |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 209.1 | 1136.8 MiB | 3.07 GB | 804.9 tok/s | 2531.8 tok/s | — |
| `.amaf` → `--hz` | 88.1 | 823.5 MiB | 3.23 GB | 516.5 tok/s | 2069.3 tok/s | 一致 |
| **Δ** | **−57.9%** | **−313 MiB** | | | | |

投稿では同じ BF16 重みで llama.cpp とも比較しています：デコード 179.4 tok/s、テキストは同一。

#### 🧮 CPU：GEMV パス

Qwen3-0.6B、596 M パラメータ、重み 1136.8 → 785.3 MiB、16 スレッド、10 パスの中央値。

| 方式 | パス、ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 34.693 | 34.36 |
| AmaFloat | 113.341 | 7.27 |
| **Δ** | **−69.4%** | |

#### 🗜️ コーデック

| `.safetensors` → `.amaf` | 比率 | 圧縮 | 検証（デコード） | ビット一致 |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 805.3 MB | 53.57 % | 1.152 GB/s | 5.836 GB/s | はい |

</details>

<a id="13-apple-m3-max"></a>
<details>
<summary><b>#13 · Qwen3-8B</b> — 22.8 → 8.1 tok/s (−64.7%), −4731 MiB の重み · <code>a9bfac396195</code> · #50</summary>

**投稿者:** @MarchLiu [#50](https://github.com/AmaLS367/AmaFloat/issues/50) · **日付:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **モデル:** Qwen3-8B

#### 💻 GPU：デコード、BF16 と `--hz` の比較（`--backend metal`）

128 トークン、ウォームアップ後 3 回の中央値、`--ctx 8192`。`amafloat-run` で計測（`benchmark.py` にはまだ Metal スイートがありません）。

| 方式 | デコード、tok/s | GEMV 重み | 最大メモリ | Prefill (23 tok) | Prefill (361 tok) | BF16 との logits |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 22.8 | 15622.0 MiB | 21.91 GB | 119.1 tok/s | 241.4 tok/s | — |
| `.amaf` → `--hz` | 8.1 | 10891.2 MiB | 16.92 GB | 35.6 tok/s | 148.1 tok/s | 一致 |
| **Δ** | **−64.7%** | **−4731 MiB** | | | | |

投稿では同じ BF16 重みで llama.cpp とも比較しています：デコード 21.3 tok/s、テキストは同一。

#### 🧮 CPU：GEMV パス

Qwen3-8B、7568 M パラメータ、重み 14435.0 → 9927.4 MiB、16 スレッド、10 パスの中央値。

| 方式 | パス、ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 174.209 | 86.89 |
| AmaFloat | 891.209 | 11.68 |
| **Δ** | **−80.5%** | |

#### 🗜️ コーデック

| `.safetensors` → `.amaf` | 比率 | 圧縮 | 検証（デコード） | ビット一致 |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 1.61 GB/s | 6.516 GB/s | はい |

</details>

---

### 🧮 CPU のみ · Intel Core i7-3770（*ref*）

**貢献者:** メンテナー（*ref*、開発用ではないマシン） · **CPU:** Intel Core i7-3770（`8` スレッド、AVX2 なし） · **RAM / OS:** `16 GB`、Linux · **GPU:** なし

<a id="1-intel-core-i7-3770"></a>
<details>
<summary><b>#1 · Qwen3-0.6B</b> — CPU GEMV −82%, Codec 1.11 / 2.15 GB/s · <code>878f45b</code> · <em>ref</em></summary>

**提出者:** メンテナー（*ref*、開発用ではないマシン） · **AmaFloat:** `878f45b` · **モデル:** Qwen3-0.6B

#### 🧮 CPU：GEMV パス

Qwen3-0.6B、596 M パラメータ、重み 1137 → 785 MiB。

| 方法 | パス、ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 79.2 | 15.1 |
| AmaFloat | 448.7 | 1.8 |
| **Δ** | **−82%** | |

#### 🗜️ コーデック

| `.safetensors` → `.amaf` | 比率 | 圧縮 | 検証（デコード） | ビット単位で同一 |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.11 GB/s | 2.15 GB/s | はい |

</details>

---

# 📖 仕組み

<a id="run-it"></a>

## 🏃 実行方法

必要なもの：Python 3.8+（標準ライブラリのみ）、Rust（stable、`rustup update stable`）、git。GPU スイートには CUDA ツールキットも必要です（ドライバーはツールキットと同じかそれより新しいもの。[ソースからのビルド](cli.md#source-builds)と [CUDA ビルド手順](serving.md#2-build)を参照）。

```bash
git clone https://github.com/AmaLS367/AmaFloat.git
cd AmaFloat
python3 scripts/benchmark.py
```

[Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)（1.75 GB）を `models/` にダウンロードし、実行ファイルをビルドし、マシンが対応するすべてのスイートを実行して（ノート PC で 5–10 分、大半はビルド）、次のものを出力します：

- 要約と、記入済みの issue フォームを開くリンク。
- `bench-results/<model>-<device>-<time>.json`：すべての測定値と CPU / GPU / OS / ドライバー / コミット。ホスト名、ユーザー名、パスは含みません。

<a id="options"></a>

## 🎛️ オプション

| オプション | 内容 |
| :--- | :--- |
| `--model DIR` | ローカルのモデルディレクトリ、またはカンマ区切りの複数ディレクトリを使う（`config.json`、`tokenizer.json`、`*.safetensors`）。 |
| `--hf REPO` | 別の Hugging Face モデル、またはカンマ区切りの複数リポジトリをダウンロードする（制限付きリポジトリには `HF_TOKEN`、ミラーには `HF_ENDPOINT`）。 |
| `--group NAME` | モデルのグループを実行：`auto`（GPU の VRAM と RAM に合わせて選択）、`quick`、`4gb`、`8gb`、`12gb`、`16gb`、`all-fit`、またはカンマ区切りのカタログキー / リポジトリ。 |
| `--list-groups` | 検出したハードウェア、自動選択されたグループ、調整後のパラメータ、カタログのモデルを、実行せずに表示する。 |
| `--dry-run` | 予定しているモデルとパラメータを、ダウンロード・ビルド・実行せずに表示する。 |
| `--suite codec,cpu,gpu,vulkan` | 指定したスイートだけを実行（既定：`codec` + `cpu`。`nvidia-smi` が GPU を認識すれば `gpu`、そうでなく Vulkan ドライバーがあれば `vulkan` も）。 |
| `--vk-device N` | Vulkan：デバイス番号（`gpu-bench list` と同じ。既定：最初のディスクリート GPU）。 |
| `--kvz` | GPU / Vulkan：`--kvz`（可逆圧縮 KV キャッシュ）を渡す。 |
| `--cool-to 55` | GPU：毎回の実行前に、GPU が 55 °C に冷えるまで待つ。ノート PC で推奨。 |
| `--ppl wikitext2 --ppl-tokens 1024` | GPU：両方の方法でパープレキシティも計算する。`wikitext2` は WikiText-2 テスト（`wiki.test.raw`、SHA-256 を検査）をダウンロード。テキストファイルの指定も可。 |
| `--tokens 400 --rounds 3` | GPU：1 回の実行でデコードするトークン数、方法ごとの交互ラウンド数（未指定の場合、低速な iGPU では自動的に `128` × `2` に下げる）。 |
| `--ctx N` | GPU：KV キャッシュの長さ（エンジンの既定は 4096、VRAM に余裕がなければ自動的に 2048 に下げる）。 |
| `--threads N`, `--cpu-iters 10` | CPU：ワーカースレッド数（既定はすべて）、計測するパス数。 |
| `--no-build` | `target/release` にある既存の実行ファイルを再利用する。 |

比較できるのは同じモデルの結果だけなので、まず既定のモデルを実行してください。他のモデルの追加実行も歓迎します。対応アーキテクチャ：Qwen3.5、SenseNova-Loop、Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3、LFM3、Gemma 4、Nanbeige 4.3、Phi-3 / Phi-3.5 / Phi-4-mini（GPU スイート）。codec と CPU のスイートは、任意の BF16 `.safetensors` チェックポイントを受け付けます。

<a id="what-is-measured"></a>

## 📏 測定するもの

| スイート | 実行ファイル | 測定内容 |
| :--- | :--- | :--- |
| 🗜️ **codec** | `amafloat compress`, `amafloat verify` | `.safetensors` → `.amaf` のサイズ、圧縮速度、`.amaf` が元のファイルにバイト単位でデコードされることの検査。 |
| 🧮 **cpu** | `amafloat bench` | モデルのすべての線形重みで 1 回ずつ GEMV を実行（1 トークンのデコードに相当する重みの読み取り量）。通常の BF16 と、`mistral.rs --cpu --isq amaf` が使う AmaFloat レイアウトを比較します。10 パスの中央値で、2 つの方法は交互に実行します。AmaFloat レイアウトは最初にデコードして、ビット単位で検査します。BF16 のベースラインは素直なベクトル化カーネル（AVX2+FMA / NEON）なので、メモリ帯域の上限近くで動きます。 |
| 💻 **gpu** | `amafloat-run` | CUDA メガカーネルによるバッチ 1 の貪欲デコード：BF16 の元の `.safetensors` と、`--hz` での `.amaf`（重みは VRAM 内でハフマン符号化のまま）を比較します。400 トークン（`--ignore-eos`）、交互に 3 ラウンド、平均（最小–最大）。VRAM は `nvidia-smi` が報告するプロセスの値です。`--hz` の最終位置のロジットを BF16 の実行と比較します：`identical` はビット単位の一致を意味します。 |

<a id="how-results-are-added"></a>

## 📜 結果の追加方法

- 提出 1 件 = issue 1 件 = [提出結果](#submissions)の項目 1 件、さらに [GPU](#gpu-results) または [CPU](#cpu-results) の表に 1 行。項目から issue へリンクします。
- どちらも issue に添付された JSON から生成するため、数値を手で編集することはありません：

  ```bash
  python3 scripts/benchmark.py --section results.json --number 2 --issue 42 --by @user   # or --section - to paste the JSON
  ```

  概要の行とセクションが出力されるので、表と該当マシンのグループに貼り付けます。
- 変更を加えたチェックアウト（`-dirty` コミット）での実行は、issue で変更内容が説明されている場合だけ掲載します。
- 他と食い違う結果も捨てません。再実行をお願いし、注記を加えます。
- *ref* と記した提出結果は、メンテナーが開発に使っていないマシンで実行したものです。

---

⬅️ [モデルのベンチマーク](model-benchmarks.md) · [🌐 すべての言語](../README.md)
