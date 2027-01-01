🌐 [English](../../../comfyui/README.md) · [Русский](../ru/comfyui.md) · [简体中文](../zh-CN/comfyui.md) · **日本語** · [한국어](../ko/comfyui.md) · [Español](../es/comfyui.md) · [Português (Brasil)](../pt-BR/comfyui.md) · [Français](../fr/comfyui.md) · [Deutsch](../de/comfyui.md) · [Italiano](../it/comfyui.md) · [Türkçe](../tr/comfyui.md)

[概要](README.md) · [コマンドライン](cli.md) · [サーバー](serving.md) · [拡散モデル](diffusion.md) · **ComfyUI** · [古い GPU](older-gpus.md) · [隠れた量子化](hidden-quantization.md) · [任意ビット幅と 8 ビット](varbit-and-8bit.md) · [モデルのベンチマーク](model-benchmarks.md) · [コミュニティのベンチマーク](community-benchmarks.md)

> このページは翻訳です。[英語の原文](../../../comfyui/README.md)と食い違う場合は、原文が正となります。

---

# 🧩 ComfyUI 用 AmaFloat ノード

**同じ画像を、より少ない VRAM で。** AmaFloat は拡散モデルの大きな層を GPU 上で圧縮したまま保持し、実行直前に 1 つずつデコードします。圧縮は可逆です。量子化は一切なく、結果は元のモデルと**ピクセル単位で**一致します。

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/compress.webp" alt="Load Checkpoint と KSampler の間に AmaFloat Compress Model ノードを置いた ComfyUI のワークフローと、生成されたキツネの画像" width="900">

**はじめに:** [インストール](#-install) · [最初のワークフロー](#-first-workflow) · [保存と再読み込み](#-save-once-load-compressed)

**調整:** [どれだけ節約できるか](#-what-you-save) · [設定](#-settings) · [LoRA](#-lora) · [制限事項](#-limitations) · [トラブルシューティング](#-troubleshooting)

> [!TIP]
> **ひとことで:** モデルローダーとサンプラーの間に **AmaFloat Compress Model** を置きます。最も得をするのは **BF16** のモデルで、重みの約 3 分の 1 が減ります。

<a id="-install"></a>

## 📦 インストール

**ComfyUI フォルダーで**コマンドを 1 つ実行します。Rust も CUDA ツールキットもコンパイルも不要です。

**Linux**（手動インストールの Windows も、有効化した環境内で：`python3 -` の代わりに `python -`）

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

**Windows ポータブル版**、`run_nvidia_gpu.bat` のあるフォルダーで：

```bat
curl.exe -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | .\python_embeded\python.exe -
```

ComfyUI を再起動すると、ノードが **AmaFloat** カテゴリに現れます。更新するには同じコマンドをもう一度実行します。

インストーラーは ComfyUI とその Python（`.venv`、`venv`、`python_embeded`、または有効な環境）を見つけ、ビルド済みの `amafloat-torch` wheel を追加し、ノードを `custom_nodes/ComfyUI-AmaFloat` にコピーし、出力がビット単位で同一であることをお使いの GPU で確認します。ComfyUI の PyTorch には触れません。

> [!IMPORTANT]
> NVIDIA GPU とドライバー 550 以降、Windows または Linux x86-64（glibc 2.28+）が必要です。GTX 10xx：Pascal にまだ対応している PyTorch のビルド（CUDA 12.6）を使ってください。該当カードではまだテストしていません。
> AMD GPU：実験的対応。ROCm 版の PyTorch と `amafloat-torch` 0.4.0 以降が必要です。デコーダーは初回使用時にお使いのカード向けにコンパイルされます。RX 7900 XTX でテスト済み（ビット一致）、[ユーザーにより](https://github.com/AmaLS367/AmaFloat/blob/master/docs/community-benchmarks.md#comfyui-results) RX 9070 XT でも確認（画像が同一）。他のカードは [#45](https://github.com/AmaLS367/AmaFloat/issues/45) で報告してください。
>

<details>
<summary><b>うまくいかないとき</b></summary>

| メッセージ | 対処 |
| :--- | :--- |
| *ComfyUI not found* | 末尾の `-` の後に `--comfyui /path/to/ComfyUI` を加えます。 |
| *no Python with PyTorch found* | 先に ComfyUI の環境を有効化するか、`--python /path/to/python` を加えます。 |
| Windows での *the package install failed* | ComfyUI を閉じてから、コマンドをもう一度実行します。 |
| *the GPU check failed* | NVIDIA ドライバーを更新します。 |
| ComfyUI のログの `IMPORT FAILED` | そのすぐ上のログ行に、実行すべきコマンドが書かれています。 |

</details>

<details>
<summary><b>ソースからビルドする</b></summary>

Rust と `nvcc`（CUDA 12 または 13）が必要です：

```bash
cd AmaFloat/crates/amafloat-torch
uvx "maturin>=1.7,<2" build --release --out dist
python3 ../../comfyui/install.py --comfyui /path/to/ComfyUI --wheel dist/amafloat_torch-*.whl
```

</details>

再現可能なインストールやベンチマークには、選んだタグまたはコミットの完全なチェックアウトと、同じソース（または対応するリリース）から明示的に選んで検証した wheel を使います。チェックアウトのコミットと、wheel のバージョンおよび SHA-256 を別々に記録してください。チェックアウト内のインストーラーを明示的なパスで実行します。例：

```bash
python3 /path/to/AmaFloat/comfyui/install.py --comfyui /path/to/ComfyUI --python /path/to/python --wheel /path/to/amafloat_torch-0.4.1-cp39-abi3-manylinux_2_28_x86_64.whl
```

こうするとインストーラーは、GitHub から取得せずに、隣にあるノードのファイルをコピーします。パイプで実行するインストーラーの URL だけを固定しても、ノードは固定されません。ネットワークからの取得では master をダウンロードするためです；`--wheel` 指定時のネットワークフォールバックは master から、それ以外は公開済み wheel 向けのノードをダウンロードします。`--wheel` なしでは、requirements が指定するのはパッケージの最低バージョンであり、特定の wheel ではありません。ベンチマーク結果を比較する前に、インストールされたパッケージのバージョンとノードのファイルを確認してください。

<a id="-first-workflow"></a>

## 🚀 最初のワークフロー

**1. ノードを探す。** キャンバスの何もない場所をダブルクリックし、`AmaFloat` と入力します。

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/search.webp" alt="3 つの AmaFloat ノードが表示された ComfyUI のノード検索" width="800">

**2. つなぐ。** *Load Checkpoint* または *Load Diffusion Model*（`weight_dtype` は `default`）の `MODEL` 出力を **AmaFloat Compress Model** に通し、サンプラーへつなぎます。CLIP と VAE の接続は、冒頭の画像のとおりそのままです。

**3. Run を押す。** 初回は CPU で重みを符号化し、1 GB あたり数秒かかります。その後、ComfyUI のコンソールに節約量が表示されます：

```text
AmaFloat: 280 layers, 1639 -> 1435 MiB
```

**本当に同じ画像ですか？** 同じシードと設定、Stable Diffusion 1.5、AmaFloat ありとなし：

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/identical.webp" alt="元の画像、AmaFloat の画像、その差分。差分は真っ黒で、すべてのピクセルがゼロ" width="900">

<a id="-save-once-load-compressed"></a>

## 💾 一度保存し、圧縮されたまま読み込む

次回からは符号化を省き、ディスク上のファイルも小さくできます。これを一度だけ実行します：

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/save.webp" alt="Load Checkpoint、AmaFloat Compress Model、AmaFloat Save Compressed Model を順につないだもの" width="900">

`models/diffusion_models/<filename>.amaf.safetensors` が書き出されます。以降は、元のローダーの代わりに **AmaFloat Load Compressed Model** を使います。フルサイズの重みが RAM や VRAM で丸ごと展開されることはありません。

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/load.webp" alt="AmaFloat Load Compressed Model を KSampler につなぎ、CLIP と VAE は Load Checkpoint から取るワークフロー" width="900">

> [!NOTE]
> このファイルに入っているのは拡散モデルだけです。CLIP と VAE は引き続きそれぞれのローダーから、または上のように元のチェックポイントから取ります。新しいファイルが一覧にない場合は、`R` を押してノードを更新してください。

<details>
<summary><b>ComfyUI も GPU も使わずに圧縮する</b></summary>

[`amafloat` コマンドライン](https://github.com/AmaLS367/AmaFloat/blob/master/docs/cli.md)は、同じローダーで読める `.amaf` ファイルを作ります：

```bash
pip install amafloat
amafloat compress model.safetensors models/diffusion_models/model.amaf
```

ローダーはこのファイルを GPU 用に再符号化するため、`.amaf.safetensors` より読み込みに時間がかかります。チェックポイントのキー構成は、diffusers のものではなく ComfyUI のものでなければなりません。

</details>

**テキストエンコーダー**にもローダーがあります。**AmaFloat Load Compressed CLIP**（`amafloat-torch` 0.4.1 が必要）は `models/text_encoders` の `.amaf.safetensors` ファイルを読みます。これまで MiniMax H3 のエンコーダーでテストしています。

> [!TIP]
> **4 GB のノート PC で音声付き動画:** MiniMax H3 と 32B テキストエンコーダー、[すぐ使えるワークフロー](https://github.com/AmaLS367/AmaFloat/blob/master/docs/big-models-laptop.md#minimax-h3)。

> [!TIP]
> **既製のファイルを試す:** [Wan2.1 T2V 1.3B](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat)、2.84 GB ではなく 1.95 GB。`models/diffusion_models/` に置いてください。

<a id="-what-you-save"></a>

## 📊 どれだけ節約できるか

モデルの種類ではなく、チェックポイントの形式で決まります：

| ファイル内の重み | 一般的な節約量 | |
| :--- | ---: | :--- |
| **BF16** | **約 31 %** | ✅ 最良のケース：Wan2.1、MOSS Image、BF16 で公開された最近のモデルのほとんど |
| **FP16** | 約 12 % | 🟡 小さな効果：Stable Diffusion 1.5 などの古いチェックポイント |
| BF16 または FP16 の値を格納した **F32** | 約 45 % から | ✅ 自動検出 |
| ComfyUI の `int8_tensorwise` 形式の **int8** | 約 11 % | 🟡 量子化に重ねて圧縮（`amafloat-torch` 0.3.0） |
| FP8, GGUF, NF4 | なし | ❌ すでに量子化済み、非対応 |

4 GB の RTX 3050 Laptop GPU で測定：

| | Wan2.1 1.3B, **BF16** | Stable Diffusion 1.5、**FP16** |
| :--- | ---: | ---: |
| モデルの重みの VRAM | 2704 → **1922 MiB** | 1639 → **1435 MiB** ¹ |
| ピーク VRAM | 3370 → **2474 MiB** | 2934 → **2710 MiB** |
| 時間 | ステップあたり +2.4 % | 1 画像あたり 6.0 → 6.9 s |
| 出力 | ✅ 潜在表現が同一 | ✅ ピクセルが同一、6 シード中 6 |

<sub>¹ デコード用バッファを除く（Wan2.1 の数値には含まれます）。Wan2.1：480×320、17 フレーム。SD 1.5：512×512、20 ステップ、モデルをロード済みの 2 回目以降の実行。</sub>

**数値の読み方**

- 💾 **効果が大きいのは BF16 です：** 4 GB カードで 900 MiB 近く減り、より長いクリップや高い解像度の余裕ができます。
- 🟡 **FP16 は絞れる余地が小さめです。** 値がより多くのビットを使っているため、可逆の符号化で取り除けるものが減ります。SD 1.5 では約 220 MiB が空き、1 画像あたり約 1 秒長くかかります。モデルがすでに収まっているなら、AmaFloat は不要です。
- ⏱️ **小さくて速いステップほどデコードが目立ちます。** ステップあたりの作業量は同じで、それを隠す計算が少ないためです。

その他のベンチマークと仕組み：[拡散モデルのガイド](https://github.com/AmaLS367/AmaFloat/blob/master/docs/diffusion.md)。

<a id="-settings"></a>

## 🎛️ 設定

| 設定 | 既定値 | 内容 |
| :--- | :--- | :--- |
| `budget_mb` | `0` | デコード済みのまま保持する層のための追加 VRAM（MiB）。それらの層にデコード時間はかかりません。 |
| `reserve_mb` | `1024` | `budget_mb = -1` のとき：VAE などの作業のために空けておく VRAM の量。 |
| `host_streaming` | `auto` | 圧縮された重みを RAM に置き、GPU へストリーミングする。`auto` は重みのサイズしか見ません。大きな動画でコンソールがモデルが収まらない可能性を警告する場合は `on` にしてください。 |
| `min_numel` | `65536` | 値の数がこれより少ない重みはそのままにする。変更する必要はありません。 |

**`budget_mb` はどれにする？**

| 希望 | 設定 |
| :--- | :--- |
| 💾 VRAM を最小にしたい | `0` |
| ⚖️ もう少し速くしたい | たとえば `768`：Wan2.1 のステップあたりの増加が +2.4 % から +1.0 % になる |
| 🏎️ 空いている分をすべて使いたい | `-1`：最初のステップの後に測定し、`reserve_mb` を引く |

予算を上げるのは、モデルがすでに収まっているときだけにしてください。ピーク VRAM も一緒に増えます。どの値でも画像は同一です。

**モデルが VRAM より大きいですか？** `host_streaming` を `auto` のままにしてください。圧縮したモデルが収まらない場合、ステップごとに層を RAM からストリーミングします。すべてが PCIe バスを通るため遅くなりますが、動きます。`on` はこのモードを強制し、`off` は重みを VRAM に置きます。Linux では、空き RAM にも収まらない場合はステップごとに SSD から読みます（`amafloat-torch` 0.4.1）。このモードでは、ComfyUI を `--disable-pinned-memory` で動かしていない限り、圧縮された重みが RAM にピン留めされます（指定すると RAM は減り、ストリーミングは遅くなります）。

メモリの管理は引き続き ComfyUI が行います：テキストエンコーダーや VAE の場所が必要になると、圧縮された重みは GPU から外れます。使用していないモデルはそのために場所を空けます。LoRA をマージした重みは、空き RAM が十分なら次の実行まで RAM で待機します。

<a id="-lora"></a>

## 🎨 LoRA

LoRA は AmaFloat ノードの**後**に読み込みます。複数つなげて組み合わせられます：

```text
AmaFloat Compress Model  →  AmaFloat LoRA  →  AmaFloat LoRA  →  KSampler
```

**AmaFloat LoRA**（`amafloat-torch` 0.3.0 が必要）は、LoRA も圧縮したまま保持します：

| 設定 | 既定値 | 内容 |
| :--- | :--- | :--- |
| `strength` | `1.0` | *Load LoRA* と同じ。 |
| `keep` | `ram` | 使っていない間の LoRA の置き場所。`vram`：戻すときに転送が不要。 |
| `precision` | `exact` | `bf16` は FP16 と F32 の LoRA を丸め、メモリを減らします。 |

- 使っていない LoRA は VRAM を使いません。最近使ったものは、モデルごとに最大 2 GiB まで RAM に圧縮したまま残ります。
- 通常の LoRA は、ステップごとに層へ統合するのではなく、層の横で実行します。Wan2.1 1.3B でランク 128 の LoRA を使った小さなテストは、1.29 s ではなく 1.05 s でした。その場合 LoRA は VRAM に置かれます：313 MB、`bf16` では 251 MB。
- 統合後の重みを丸める *Load LoRA* とは、画像がわずかに異なることがあります。DoRA、LoHa、LoKr ではまったく同じ画像になります。
- テキストエンコーダーは変更しません。LoRA にその部分がある場合は、そちらに *Load LoRA* を使ってください。

ComfyUI 自身の **Load LoRA (Model Only)** も使え、両方を混ぜられます：

- 各レイヤーのデコード時にマージされます。最初の数ステップでマージ済みの重みがバックグラウンドで圧縮され、VRAM の元の重みと置き換わります。そのステップは遅くなり、以降はデコードだけです。元の重みは RAM で待機するので、LoRA は自由に切り替えられます。空き RAM が足りない場合は毎ステップマージします。
- 圧縮モデルの保存は LoRA を加える**前**に行ってください：*AmaFloat Save Compressed Model* はベースの重みだけを格納し、LoRA が適用されたモデルは受け付けません。
- 実験的な *Load LoRA (Bypass, Model Only)* は、重み行列全体を対象とするアダプターで動きます。統合された QKV の重みの一部を対象とするものには、標準のローダーを使ってください。

> [!TIP]
> **どちらが速い？** 動画 1～2 本なら **AmaFloat LoRA** ノード、同じ LoRA で長く使うなら *Load LoRA* です。MiniMax H3 int8 と 8 ステップ LoRA、RX 7900 XTX（864x480、124 フレーム）、[#45](https://github.com/AmaLS367/AmaFloat/issues/45) の計測：AmaFloat LoRA はどの実行でも 1 ステップ 12.1 秒。*Load LoRA* は 1 回目 13.1 秒、2 回目 11.5 秒（AmaFloat なしで 11.3 秒）。

<a id="-limitations"></a>

## ⚠️ 制限事項

- Windows と Linux の NVIDIA GPU。ROCm 経由の AMD GPU は実験的対応です。
- BF16、FP16、それらの値を格納した F32、または ComfyUI の `int8_tensorwise` 形式の int8 のチェックポイント。その他の量子化ファイルには対応しません。
- `--disable-dynamic-vram` では、ComfyUI が一部の GPU で BF16 のチェックポイントをロード時に FP16 に変換するため、節約の大半が失われます。その場合は `--bf16-unet` を付けて起動してください。
- 重みの形状を変えるもの、または共有重みを別々に変更する LoRA やパッチは使えません。
- 圧縮した層では `torch.compile` は使えません。

<a id="-troubleshooting"></a>

## 🩹 トラブルシューティング

| 症状 | 対処 |
| :--- | :--- |
| 検索に AmaFloat のノードが出ない | ComfyUI を再起動します。それでも出なければ、コンソールで `AmaFloat` を探してください。メッセージに実行すべきコマンドがあります。 |
| *the model has no compressible weights* | チェックポイントが量子化済み（FP8、GGUF など）か、`weight_dtype` が `default` ではありません。 |
| 保存時の *the model is not compressed* | 保存ノードの前に **AmaFloat Compress Model** を置きます。 |
| VRAM がほとんど減らない | チェックポイントが BF16 で、`budget_mb` が `0` であることを確認します。 |
| それでもメモリが足りない | `host_streaming` を `on` にし、解像度またはフレーム数を下げます。 |

その他の問題は、ComfyUI のコンソール出力を添えて [issue を作成](https://github.com/AmaLS367/AmaFloat/issues/new/choose)してください。

---

⬅️ [拡散モデル](diffusion.md) · [🌐 すべての言語](../README.md) · [古い GPU](older-gpus.md) ➡️
