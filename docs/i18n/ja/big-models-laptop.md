🌐 [English](../../../docs/big-models-laptop.md) · [Русский](../ru/big-models-laptop.md) · [简体中文](../zh-CN/big-models-laptop.md) · **日本語** · [한국어](../ko/big-models-laptop.md) · [Español](../es/big-models-laptop.md) · [Português (Brasil)](../pt-BR/big-models-laptop.md) · [Français](../fr/big-models-laptop.md) · [Deutsch](../de/big-models-laptop.md) · [Italiano](../it/big-models-laptop.md) · [Türkçe](../tr/big-models-laptop.md)

[概要](README.md) · [コマンドライン](cli.md) · [サーバー](serving.md) · [拡散モデル](diffusion.md) · [ComfyUI](comfyui.md) · [古い GPU](older-gpus.md) · [隠れた量子化](hidden-quantization.md) · [任意ビット幅と 8 ビット](varbit-and-8bit.md) · [モデルのベンチマーク](model-benchmarks.md) · [コミュニティのベンチマーク](community-benchmarks.md)

> これは翻訳です。[英語の原文](../../big-models-laptop.md)と食い違う場合は原文が正しいです。

---

# 💻 4 GB ノート PC で大きなモデルを動かす

グラフィックカードの何倍も大きいモデルを、**量子化せずに**、普通のノート PC 1 台で動かします。
**VRAM 4 GB の RTX 3050、RAM 16 GB、NVMe SSD** です。AmaFloat は重みを可逆圧縮で保持し、
収まらない分はモデルの実行中に SSD から読み込みます。

| モデル | 元の BF16 重み | AmaFloat でのディスク使用量 | ノート PC での結果 |
| :--- | ---: | ---: | :--- |
| 🎬 [**MiniMax H3 pruned**](#minimax-h3): 音声付き動画 | 91.7 GB ¹ | 63.5 GB | **5 秒のクリップを約 11 分** |
| 💬 [**Qwen4-35B-A3B**](#qwen4): テキスト | 114 GB | 76.3 GB ² | **毎秒約 7 トークン** |

<sub>¹ 動画モデル 40.2 GB とテキストエンコーダー 51.5 GB。² ほかに初回実行時に書き出す 44.8 GB のエキスパートファイル。</sub>

> [!TIP]
> どちらも Linux と NVMe SSD が必要です。ノート PC は硬い面に置いて電源につなぐと楽になります。

<a id="minimax-h3"></a>

## 🎬 MiniMax H3: 音声付き動画

[結果](#h3-results) · [実行方法](#h3-run) · [収まる仕組み](#h3-how) · [制限事項](#h3-limitations)

[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) は動画とそのサウンドトラックを同時に作ります。ここで使うのは
[Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) の**枝刈り版**と 4 ステップの **turbo LoRA** で、ComfyUI 上で動かします。
プロンプト、動画モデル、VAE のすべてがノート PC 上で、ワンクリックで実行されます。

<img src="../../assets/h3-laptop-fox.webp" alt="クリップの 6 フレーム: 夜の雪の森で赤いキツネが新年の花火を眺めている" width="900">

<a id="h3-results"></a>

### 📊 結果

960×544、24 fps で 124 フレーム、音声付き。*Run* を押してから MP4 が完成するまで:

| 段階 | 時間 |
| :--- | ---: |
| モデル読み込み、プロンプト処理（32B テキストエンコーダー） | 21 s |
| 生成、約 130 s のステップを 4 回 | 8 min 38 s |
| 動画と音声のデコード、MP4 書き出し | 2 min 3 s |
| **クリップ全体** | **11 min 2 s** |

ピーク VRAM: **3554 MiB**（カード上のすべてを含む）。RAM: 最大 8.4 GiB（システムのファイルキャッシュを除く）。

**数値の読み方**

- 🎯 **何も量子化していません。** 動画モデルとテキストエンコーダーのすべての層は、実行前に正確な BF16 値へ復元されます。
- ⚡ **turbo LoRA で実用になります。** これがないと 20 ステップだけで 50 分かかりました。8 ステップではクリップに 21 分かかり、
  同じプロンプトとシードで 4 ステップとの違いは見られませんでした。
- 🔁 **再現します。** 2 つ目のシーンは 10 min 51 s でした。

<a id="h3-run"></a>

### 🚀 実行方法

約 75 GB の空きディスク、最新の ComfyUI、`amafloat-torch` **0.4.1 以降**の
[AmaFloat ノード](comfyui.md#-install)が必要です。

**1. ファイルをダウンロード**して ComfyUI の `models` フォルダに入れます。

| ファイル | フォルダ | サイズ |
| :--- | :--- | ---: |
| [minimax_h3_fl2va_pruned_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Pruned-AmaFloat) | `diffusion_models` | 27.9 GB |
| [qwen3vl_32b_minimax_h3_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Text-Encoder-AmaFloat) | `text_encoders` | 35.6 GB |
| [minimax_h3_video_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 5.2 GB |
| [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 0.6 GB |
| [minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/loras) | `loras` | 2.0 GB |

LoRA の名前には *8step* とありますが、作者は 4 ステップでの使用も推奨しています。

**2. ワークフローを開きます。** [`minimax-h3-4gb-laptop.json`](../../../comfyui/workflows/minimax-h3-4gb-laptop.json) を ComfyUI の
キャンバスにドラッグします。上の結果はこのファイルで得たものです。

**3. プロンプトを書き**（ノード *Prompt, size and length*）、**Run** を押します。音についても記述してください。

> [!IMPORTANT]
> **まずライセンスを確認してください。** MiniMax H3 のライセンスは、欧州連合、英国、韓国、米国での利用を対象外としています。
> 重みと、それで作った動画の両方です。

<a id="h3-how"></a>

### ⚙️ 収まる仕組み

- 💾 **重みは SSD に置いたままです。** 各ステップで層はシステムのファイルキャッシュを経由せず、数層先まで読み込まれ、
  圧縮したまま GPU に送られ、実行直前にそこでデコードされます。
- 🧠 **空き RAM はキャッシュになります。** 入るだけの層がステップ間で RAM に残ります。キャッシュは VAE の開始前に返されます。
- 📖 **テキストエンコーダーの読み込みはプロンプトごとに一度です。** トークン表は RAM に残り、プロンプトの行だけを引きます。
- 🎨 **LoRA は RAM 上で層の横で実行される**ので、SSD 上の重みは変更されません。

すべて自動です。重みが空き RAM に収まらないとき、ノードは SSD に切り替えます。

<a id="h3-limitations"></a>

### ⚠️ 制限事項

- 🐧 **Linux 専用です。** 他のシステムでは重みが RAM に収まる必要があります。
- 🏃 **4 ステップでの速い動き**は、歩くキツネの足などにざらつきが出ることがあります。
- 🔈 **音が小さいことがあります。** モデル自身のサウンドトラックで、増幅していません。
- 🔍 **正確性:** 重みはビット単位で正確です。完成動画は、ここには収まらない BF16 実行と比較していません。
- 🌡️ **GPU は 87 °C に達し**、35 W の電力上限で抑えられます。これらの実行ではステップ中の CPU を半コアに制限し、
  同じ GPU クロックで約 15 °C 低く保ちました。

<a id="qwen4"></a>

## 💬 Qwen4-35B-A3B: テキスト

[結果](#results) · [実行方法](#run-it) · [内部の仕組み](#under-the-hood) · [高速化の要因](#what-made-it-faster) · [制限事項](#limitations)

35B の mixture-of-experts モデル（**BF16 で 114 GB**）が、**RTX 3050 4 GB** と **RAM 16 GB** のノート PC で
**毎秒約 7 トークン**でデコードします。量子化なし: すべての重みは BF16 の値を保ちます。VRAM と RAM に収まらない分は、
モデルの実行中に SSD から読み込みます。

> [!NOTE]
> このモードは、ルーティングされたエキスパートを NVMe SSD からストリーミングします。ソースからの CUDA ビルドと NVIDIA GPU
> 1 基が必要です。全エキスパートが入る RAM があるなら、代わりに [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram) を使ってください。はるかに高速です。

<a id="results"></a>

### 📊 結果

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="RTX 3050 4 GB ノート PC での Qwen4-35B-A3B の各最適化後のデコード速度: 毎秒 3.85 から 7.07 トークン" width="900">
</picture>

RTX 3050 Laptop 4 GB（PCIe 4.0 x8）、Intel Core i5-11400H、RAM 16 GB、Kingston NV3 1 TB NVMe、Linux。
`.amaf` 重みと `--hz`、コンテキスト 1024、エキスパート用に RAM 8000 MiB と VRAM 400 MiB。

| 段階 | デコード、tok/s |
| :--- | ---: |
| エキスパートを SSD から RAM に読み、GPU が PCIe 経由で読む | 3.85 |
| + 次の層のエキスパートを予測して先読み | 4.32 |
| + よく使うエキスパートを DMA で VRAM にコピー | 6.1–6.3 |
| + 予測分のコピーは一度に 1 つだけキューに入れる | 6.6 |
| + 層あたりの予測を 8 個でなく 6 個に | **7.07** |

**数値の読み方**

- 🎯 **どの段階でも同じテキストです。** 配置、予測、コピー順はバイトが届く*時刻*を変えるだけです。
- 🏆 **7.07 は最良の実行です**（27 トークンのプロンプトの後に 127 トークン）。ノート PC を冷やすためのアイドル休止を
  入れると、約 6.7 と考えてください。
- ⏳ **起動:** 読み込み 34 s。最初の版では 27 トークンのプロンプトに 6.1 s かかりました。
- 📚 **長いプロンプト:** 3730 トークンを 12.6 s（296 tok/s）、10,480 トークンを 28.6 s（366 tok/s、コンテキスト 11264、
  エキスパート用 RAM 6000 MiB と VRAM 104 MiB）で読みます。
- 🧠 **32K コンテキスト:** `--ctx 32768` ではランチャーが KV キャッシュを RAM に置きます（`--kv-host`）。13,207 トークンを
  43 s、31,677 トークンを 112 s で読み、生成は約 6.6 tok/s です（各 1 回の測定、`--kvz`、エキスパート用 RAM 8500 MiB と
  VRAM 320 MiB）。
- 📦 **ディスク:** `.amaf` チェックポイント 72 GiB と、約 100 s で一度だけ書く 44.8 GB のエキスパートファイル。

<a id="run-it"></a>

### 🚀 実行方法

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # shows the chosen settings and the command
python3 scripts/run_qwen4.py               # interactive chat
```

[`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py) は空き VRAM と RAM を調べ、エキスパートが入らなければ SSD モードを選び、
両キャッシュのサイズを決め、バイナリがなければビルドします。このノート PC では `--kvz` 付きの 4096 トークンのコンテキスト、
エキスパート用に RAM 8448 MiB と VRAM 320 MiB を選びます。上の速度はランチャーではなく、下の手動設定で測定しました。

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> まずブラウザなど GPU を使うプログラムを閉じてください。エンジンはエキスパートキャッシュの前に約 3.3 GB の VRAM を必要とし、
> RAM を 1 GB 空けるごとに約 230 個多くエキスパートが入ります。

<a id="under-the-hood"></a>

### ⚙️ 内部の仕組み

#### そもそもなぜ収まるのか

モデルは 40 層で、30 層は Gated DeltaNet（固定サイズの再帰状態）、10 層は QSA 疎アテンションを使います。各層には
256 のエキスパートがあり、1 トークンが使うのは**層あたり 8 個だけ**です。10240 中 320 個、約 1.4 GB です。毎トークン
必要な部分は GPU の近くに置き、エキスパートは必要に応じて移動します。

| データ | サイズ | 置き場所 |
| :--- | ---: | :--- |
| 共有重み、再帰状態、バッファ、CUDA コンテキスト | ~2.6 GB | VRAM |
| 出力ヘッド（`lm_head`） | ~0.7 GB | VRAM |
| アテンション 10 層の KV キャッシュ | < 0.1 GB | VRAM |
| 最もよく使う約 90 エキスパート | 400 MiB | VRAM |
| 次によく使う約 1800 エキスパート（18 %） | 8000 MiB | ページロック RAM |
| 全 10240 エキスパート | 44.8 GB | SSD（エキスパートファイル） |
| トークン埋め込み、n-gram テーブル（~40 GB） | 行のみ | チェックポイントから読む |

#### エキスパートを小さく: `--hz`

各エキスパート行列は、BF16 重みの上位部（符号、指数、仮数の上位ビット）を Huffman 符号化し、下位ビットはそのまま
保存します。GPU は行列ベクトル積の中でこれをデコードします。可逆で、エキスパートは BF16 の **73 %** になります。SSD から
読む量も PCIe で送る量も減ります。

#### エキスパートファイル

初回使用時に、エキスパートは GPU が読むレイアウトのまま、4096 バイト境界のオフセットで別ファイルに一度だけ書き出します。
読み込みは `O_DIRECT` による 1 回の読み取りで、OS のページキャッシュを通さず、ページロックされたスロットに直接入ります。
ファイルはチェックポイントとレイアウトに紐付き、各エキスパートは初回読み取り時に CRC-32 で検査されます。

#### 止まって尋ねる 1 つのカーネル

トークン全体は 1 つの常駐 CUDA カーネルで処理されます。層のルーターが動くまで、その層に必要なエキスパートは分からないので、
カーネルはマップされたホストメモリ上のメールボックスで CPU とやり取りします。

```mermaid
sequenceDiagram
    participant G as GPU kernel
    participant C as CPU
    participant S as SSD
    G->>G: run the layer's router, pick 8 experts
    G->>C: mailbox: these 8, and my guess for the next layer
    C->>S: read the ones missing from RAM
    C->>G: DMA into VRAM, then answer with 8 addresses
    C-->>S: meanwhile read the guessed ones
    G->>G: compute the experts, go to the next layer
```

カーネル実行中にスロットが再充填され得るため、カーネルはエキスパート重みを L1 キャッシュを通さずに読み、スロットは
それを読むステップ内では再利用されません。

#### 2 つのキャッシュ、1 つのルール

RAM スロットも VRAM スロットも、**最もよく使われ、直近の使用ほど重く数える**エキスパートを保持します（トークンごとに
0.98 の減衰）。会話は同じエキスパートを選び続けるので、キャッシュはすぐに温まります。

#### 次の層の予測

層がエキスパートを選んだ直後、カーネルは現時点の隠れ状態（この層のエキスパート出力を加える前）で**次の層のルーター**を
実行します（MIT ライセンスの moepath プロジェクトのアイデア）。GPU が計算している間に、CPU はそれらのエキスパートを
読み始めます。

予測はタイミングにしか影響しません。何を計算するかは本物のルーターが決め、外れた予測は無駄な読み取りになるだけです。
必要な読み取りは常に予測より先で、未着手の予測は取り消されます。8 個中 6 個しか予測しないのもこのためです。可能性の低い
ものは外れやすく、当たりの分の SSD と PCIe の時間を奪います。

#### n-gram 埋め込みとトークン埋め込み

Qwen4 は 2 層目に、ハッシュした 2-gram と 3-gram の参照を加えます。約 40 GB のテーブルからトークンごとに 16 行です。
テーブルは読み込みません。CPU はマップしたチェックポイントから 16 行を読み、それを含む `.amaf` ブロックだけを
デコードします。トークン埋め込みも同様にトークンごとに 1 行で（`AMAF_Q4_EMBED_HOST=1`）、VRAM が約 1 GB 空きます。

#### 長いプロンプト

64 トークン以上のプロンプトは層ごとに処理します。数千トークン（1 パス）が 1 層を通ってから次の層が始まるので、各
エキスパートはトークンごとでなくパスごとに一度読みます。その間、エキスパートキャッシュの VRAM（さらに長いプロンプトでは
`lm_head` の分も）はバッファに貸し出され、後で戻されます。

#### ノート PC を冷たく保つ

待機中はどちらも全力で空回りしません。カーネルはメールボックスを 10 µs ごと、CPU スレッドは 20 µs ごとに確認します
（`AMAF_Q4_SSD_NAP`）。ある比較では、CPU が 19 から 16–17.5 W、72 から 63–68 °C に、GPU が 36 から 33–35 W になり、
速度の代償は 0–3 % でした。

<a id="what-made-it-faster"></a>

### 🔬 高速化の要因

4.3 tok/s の時点の限界は SSD ではなく、GPU が RAM からエキスパートを PCIe で読むこと（約 8 GB/s）でした。DMA コピーは
12.4 GB/s に達し、必要とする層より先行できるため、小さな VRAM キャッシュが大きく効きます。7 tok/s では 1 トークンが
約 141 ms で、**SSD 待ちが 67 ms、コピー待ちが 36 ms**、残りが計算です。

| 試したこと | 結果 |
| :--- | :--- |
| 層あたり 4 / 6 / 8 / 12 / 16 個を予測 | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| カーネルの各バリアで空回りせずスリープ | 速度は同じ、1.3 W 減 |
| 他の追い出しルール（LRU、他の減衰） | SSD 読み取り量の差は約 10 % 以内 |
| エキスパートをさらに圧縮 | `--hz` が利用する以上の構造は見つからず |

<a id="limitations"></a>

### ⚠️ 制限事項

- 🔒 **CUDA、GPU 1 基。** Vulkan、Metal、`--gpus`、`--expert-cache` では使えません。
- 🚫 **投機的デコードなし:** エキスパートが SSD にあると `--spec` と `--dflash` は動きません。
- 🔍 **正確性:** ストリーミングは `qwen4-tiny` と合成モデルで、メモリ上の実行とビット単位で比較しました。35B 実行そのものの
  logits はリファレンスと比較していません。
- 📝 **プロンプトのバッチ処理**は、ストリーミングの有無にかかわらず、トークンごとの処理とわずかに異なる logits になります。
  2 つの実行を比べるには、同じ `AMAF_PREFILL_T` か `AMAF_PREFILL=0` を指定してください。
- 🌡️ **SSD の速度が重要です。** 熱で速度を落とすドライブはデコードを遅くします。

### 🎛️ 設定

| 変数 | デフォルト | 意味 |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | オフ | エキスパートファイル。初回使用時に書き出す |
| `AMAF_Q4_SSD_RAM` | 6144 | エキスパート用ページロック RAM（MiB） |
| `AMAF_Q4_SSD_VRAM` | 0 | エキスパート用 VRAM（MiB） |
| `AMAF_Q4_CPU` | 0 | GPU と並行してエキスパートを計算する CPU スレッド数（例：6）。`--hz` と `AMAF_Q4_SSD_VRAM` が必要。AVX2 対応の x86-64、AVX-512 VBMI ではさらに大幅に高速 |
| `AMAF_Q4_EMBED_HOST` | 0 | トークン埋め込みをチェックポイントに残す |
| `AMAF_Q4_HEAD_HOST` | 0 | `lm_head` を RAM に置く: VRAM が約 0.7 GB 空くが遅い |
| `AMAF_Q4_SSD_GUESS` | 1 | 次の層のエキスパートを先読みする |
| `AMAF_Q4_SSD_GUESS_K` | 6 | 予測する個数 |
| `AMAF_Q4_SSD_THREADS` | 8 | 読み取りスレッド数。各スレッドはエキスパートの一部分を 1 つずつ読む |
| `AMAF_Q4_SSD_PIECE` | 256 | 1 回に読むエキスパートの KiB |
| `AMAF_Q4_SSD_PEEK` | 1 | 1：`AMAF_Q4_CPU` 使用時、SSD の読み取りを待つ間に、未着のエキスパートを除いた状態から次の層のエキスパートを予測し直す（的中率が上がる）。`--kvz` とは併用不可。0：オフ |
| `AMAF_Q4_SSD_REUSE_ROUTE` | 1 | SSD 要求時のエキスパート ID と重みを再利用する。0 なら MoE up で再計算 |
| `AMAF_Q4_SSD_NAP` | 20 | CPU のポーリング間隔（µs）。0 は空回り |
| `AMAF_Q4_PROFILE` | オフ | 処理ごとの時間を表示 |

CUDA GPU で 2 つのルーティング経路を比較するには、
`cargo test --release -p amafloat-engine --test ssd_experts_cuda -- --nocapture` を実行します。
このテストは logits をメモリ上のモデルとビット単位で比較します。`guess 1` と同じキャッシュサイズで、`reuse 0` と
`reuse 1` の実行を比べてください。ノート PC のモデルでデコード時間を測るには、上のコマンドで 2 つの設定を交互にし、
`--ignore-eos --max-tokens 128` を付けます。別の実行で `AMAF_Q4_PROFILE=1` を使い、`moe.ssd` と `moe.up` を併せて確認します。

### 📐 測定方法

- ⏱️ **デコード速度**はプロンプト後の greedy デコードで、1 台のマシン、`--hz`、コンテキスト 1024。最初の 2 段階は、後の
  3 段階より古いビルドで測定しました。
- 🔁 **実行間のばらつき**は数 % です。その程度の差は結果とは言えません。
- 🌡️ 実行前にはノート PC を冷ましました。

### 🔁 再現

```bash
AMAF_Q4_SSD_GUESS=0 ...            # no guessing (first stage, with AMAF_Q4_SSD_VRAM=0)
AMAF_Q4_SSD_VRAM=0 ...             # experts read over PCIe
AMAF_Q4_SSD_GUESS_K=8 ...          # guess all 8
```

これらを[実行方法](#run-it)のコマンドの前に付け、`--max-tokens 128` を追加します。グラフは
`python3 scripts/render_benchmarks.py` が [`assets/benchmarks.json`](../../assets/benchmarks.json) から描きます。
