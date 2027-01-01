🌐 [English](../../../docs/big-models-laptop.md#qwen4) · [Русский](../ru/qwen4-laptop.md) · [简体中文](../zh-CN/qwen4-laptop.md) · **日本語** · [한국어](../ko/qwen4-laptop.md) · [Español](../es/qwen4-laptop.md) · [Português (Brasil)](../pt-BR/qwen4-laptop.md) · [Français](../fr/qwen4-laptop.md) · [Deutsch](../de/qwen4-laptop.md) · [Italiano](../it/qwen4-laptop.md) · [Türkçe](../tr/qwen4-laptop.md)

[概要](README.md) · [コマンドライン](cli.md) · [サーバー](serving.md) · [拡散モデル](diffusion.md) · [ComfyUI](comfyui.md) · [古い GPU](older-gpus.md) · [隠れた量子化](hidden-quantization.md) · [任意ビット幅と 8 ビット](varbit-and-8bit.md) · [モデルのベンチマーク](model-benchmarks.md) · [コミュニティのベンチマーク](community-benchmarks.md)

> これは翻訳です。[英語の原文](../../big-models-laptop.md#qwen4)と食い違う場合は原文が正しいです。

---

# 💻 4 GB ノート PC で Qwen4-35B-A3B

[結果](#results) · [実行方法](#run-it) · [内部のしくみ](#under-the-hood) · [高速化の要因](#what-made-it-faster) · [制限事項](#limitations)

35B の mixture-of-experts モデル(**BF16 で 114 GB**)が、**RTX 3050 4 GB** と **RAM 16 GB** のノート PC で**毎秒約 7 トークン**でデコードします。量子化はしません。すべての重みは BF16 の値のままです。VRAM と RAM に収まらない分は、モデルの実行中に SSD から読み込みます。

> [!NOTE]
> このモードはルーティングされるエキスパートを NVMe SSD からストリーミングします。ソースからの CUDA ビルドと NVIDIA GPU 1 基が必要です。全エキスパートが入るホスト RAM があるなら、代わりに [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram) を使ってください。はるかに高速です。

<a id="results"></a>

## 📊 結果

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="RTX 3050 4 GB ノート PC での Qwen4-35B-A3B の各最適化後のデコード速度:毎秒 3.85 から 7.07 トークン" width="900">
</picture>

RTX 3050 Laptop 4 GB(PCIe 4.0 x8)、Intel Core i5-11400H、RAM 16 GB、Kingston NV3 1 TB NVMe、Linux。`.amaf` の重みと `--hz`、コンテキスト 1024、エキスパート用に RAM 8000 MiB と VRAM 400 MiB。

| 段階 | デコード、tok/s |
| :--- | ---: |
| エキスパートを SSD から RAM に読み、GPU が PCIe 経由で読む | 3.85 |
| + 次の層のエキスパートを予測して先読み | 4.32 |
| + よく使うエキスパートを DMA で VRAM にコピー | 6.1–6.3 |
| + 予測分のコピーはキューに 1 つだけ | 6.6 |
| + 層ごとの予測を 8 ではなく 6 に | **7.07** |

**数字の読み方**

- 🎯 **どの段階でも出力テキストは同じです。** 配置、予測、コピー順が変えるのは、バイトが*いつ*届くかだけです。
- 🏆 **7.07 は最良の実行値です**(27 トークンのプロンプト後に 127 トークン)。ノート PC の発熱を抑える待機中のスリープを入れると約 6.7 が目安です。
- ⏳ **起動:**ロードに 34 s。27 トークンのプロンプトは最初の版で 6.1 s でした。
- 📚 **長いプロンプト:** 3878 トークンの読み込みは 17.6 s(220 tok/s)、10477 トークンは 55 s(190 tok/s、コンテキスト 10752、エキスパート用に RAM 6000 MiB と VRAM 104 MiB)です。
- 📦 **ディスク:**`.amaf` チェックポイントが 72 GiB、加えて 44.8 GB のエキスパートファイル(約 100 s で一度だけ書き込み)。

<a id="run-it"></a>

## 🚀 実行方法

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # 選ばれた設定とコマンドを表示
python3 scripts/run_qwen4.py               # 対話チャット
```

[`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py) は空き VRAM と RAM を調べ、エキスパートが収まらなければ SSD モードを選び、2 つのキャッシュのサイズを決め、バイナリがなければビルドします。このノート PC では、コンテキスト 4096 トークンと `--kvz`、エキスパート用に RAM 8448 MiB と VRAM 320 MiB が選ばれます。上の速度はランチャーの設定ではなく、下の手動設定で測定したものです:

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> 先にブラウザなど GPU を使うプログラムを閉じてください。エンジンはエキスパートキャッシュ以外に約 3.3 GB の VRAM を使い、RAM を 1 GB 空けるごとに約 230 個多くエキスパートを保持できます。

<a id="under-the-hood"></a>

## ⚙️ 内部のしくみ

### そもそもなぜ収まるのか

モデルは 40 層で、30 層は Gated DeltaNet(固定サイズの再帰状態)、10 層は QSA 疎アテンションを使います。各層に 256 のエキスパートがあり、1 トークンが使うのは**層ごとに 8 個だけ**です。10240 個中 320 個、約 1.4 GB です。そのため毎トークン必要なものは GPU の近くに置き、エキスパートは必要に応じて移動します。

| データ | サイズ | 置き場所 |
| :--- | ---: | :--- |
| 共有の重み、再帰状態、バッファ、CUDA コンテキスト | ~2.6 GB | VRAM |
| 出力ヘッド(`lm_head`) | ~0.7 GB | VRAM |
| アテンション 10 層の KV キャッシュ | < 0.1 GB | VRAM |
| 最もよく使う約 90 エキスパート | 400 MiB | VRAM |
| 次によく使う約 1800 エキスパート(18 %) | 8000 MiB | ページロックされた RAM |
| 全 10240 エキスパート | 44.8 GB | SSD(エキスパートファイル) |
| トークン埋め込み、n-gram テーブル(約 40 GB) | 必要な行のみ | チェックポイントから読み込み |

### エキスパートを小さくする:`--hz`

各エキスパート行列を、BF16 の各重みの上位部分(符号、指数、仮数の上位ビット)を Huffman 符号化したものと、そのまま保存する下位ビットに分けます。GPU は行列ベクトル積の中でこれを復号します。ロスレスで、エキスパートは BF16 サイズの **73 %** になります。SSD から読む量も PCIe で送る量も減ります。

### エキスパートファイル

初回使用時に、エキスパートを GPU が読むレイアウトのまま別ファイルへ一度だけ書き出します。各エキスパートは 4096 バイト境界に置かれます。読み込みは `O_DIRECT` による 1 回の読み取りで、OS のページキャッシュを通さず、直接ページロックされたスロットに入ります。ファイルはチェックポイントとレイアウトに紐づき、各エキスパートは初回読み込み時に CRC-32 で検査されます。

### 途中で止まって尋ねる 1 つのカーネル

トークン全体が 1 つの永続 CUDA カーネルで実行されます。層のルーターが走るまで必要なエキスパートは分からないため、カーネルはマップされたホストメモリ上のメールボックスで CPU とやり取りします:

```mermaid
sequenceDiagram
    participant G as GPU カーネル
    participant C as CPU
    participant S as SSD
    G->>G: 層のルーターを実行し 8 個を選ぶ
    G->>C: メールボックス:この 8 個と次の層の予測
    C->>S: RAM にないものを読む
    C->>G: VRAM へ DMA し 8 個のアドレスを返す
    C-->>S: その間に予測分を読む
    G->>G: エキスパートを計算し次の層へ
```

カーネルの実行中にスロットが上書きされることがあるため、カーネルはエキスパートの重みを L1 キャッシュを通さずに読み、スロットを読んでいるステップ内ではそのスロットを再利用しません。

### 2 つのキャッシュ、1 つのルール

RAM のスロットも VRAM のスロットも、**最もよく使われ、最近の使用ほど重みの大きい**エキスパートを保持します(トークンごとに 0.98 で減衰)。会話は同じエキスパートを繰り返し選ぶので、キャッシュはすぐに温まります。

### 次の層の予測

層がエキスパートを選んだ直後、カーネルは現在の隠れ状態(この層のエキスパートを足す前)に対して**次の層のルーター**を実行します(MIT ライセンスのプロジェクト moepath の考え方です)。GPU が計算している間に、CPU がそのエキスパートを読み始めます。

予測が影響するのは時間だけです。何を計算するかは本物のルーターが決め、外れた予測は無駄な読み込みになるだけです。必要な読み込みは常に予測より先で、まだ始まっていない予測の読み込みは取り消されます。8 個中 6 個しか予測しないのもこのためです。可能性の低いものは外れやすく、当たりの分の SSD と PCIe の時間を奪います。

### n-gram 埋め込みとトークン埋め込み

Qwen4 は第 2 層にハッシュ化した 2-gram と 3-gram の参照を加えます。約 40 GB のテーブルから 1 トークンあたり 16 行です。テーブル全体はロードしません。CPU はマップしたチェックポイントからその 16 行を読み、それを含む `.amaf` ブロックだけを復号します。トークン埋め込みも同様に 1 トークン 1 行で(`AMAF_Q4_EMBED_HOST=1`)、VRAM が約 1 GB 空きます。

### 長いプロンプト

64 トークン以上のプロンプトは層ごとに処理します。数千トークン(1 パス)が 1 つの層を通り終えてから次の層に進むため、各エキスパートの読み込みはトークンごとではなくパスごとに 1 回です。その間、エキスパートキャッシュの VRAM と、より長いプロンプトでは `lm_head` の VRAM もバッファに貸し出し、後で戻します。

### ノート PC の発熱を抑える

待っている間、どちらも全力で空回りしません。カーネルは 10 µs ごと、CPU スレッドは 20 µs ごとにメールボックスを確認します(`AMAF_Q4_SSD_NAP`)。ある比較では、CPU は 19 W から 16–17.5 W、72 から 63–68 °C に、GPU は 36 W から 33–35 W に下がり、速度の代償は 0–3 % でした。

<a id="what-made-it-faster"></a>

## 🔬 高速化の要因

4.3 tok/s の時点の限界は SSD ではなく、GPU が PCIe 経由で RAM からエキスパートを読むこと(約 8 GB/s)でした。DMA コピーは 12.4 GB/s に達し、必要とする層より先に進められるので、小さな VRAM キャッシュがよく効きます。7 tok/s では 1 トークン約 141 ms で、**SSD 待ちが 67 ms、コピー待ちが 36 ms**、残りが計算です。

| 試したこと | 結果 |
| :--- | :--- |
| 層ごとに 4 / 6 / 8 / 12 / 16 個を予測 | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| カーネルの全バリアでスピンせずスリープ | 速度は同じ、1.3 W 減 |
| 別の追い出し規則(LRU、別の減衰) | SSD 読み込み量の差は約 10 % 以内 |
| エキスパートをさらに圧縮 | `--hz` が使う以上の構造は見つからなかった |

<a id="limitations"></a>

## ⚠️ 制限事項

- 🔒 **CUDA、GPU 1 基のみ。** Vulkan、Metal、`--gpus`、`--expert-cache` とは併用できません。
- 🚫 **投機的デコードなし:**SSD 上のエキスパートでは `--spec` と `--dflash` は使えません。
- 🔍 **正確性:**ストリーミングは `qwen4-tiny` と合成モデルで、メモリ内実行とビット単位で比較しました。35B の実行の logits は参照値と比較していません。
- 📝 **バッチ処理したプロンプト**は、ストリーミングの有無にかかわらず、1 トークンずつの処理とわずかに異なる logits になります。2 回の実行を比べるときは同じ `AMAF_PREFILL_T` か `AMAF_PREFILL=0` を指定してください。
- 🌡️ **SSD の速度は重要です。** 熱でスロットリングするドライブではデコードが遅くなります。

## 🎛️ 設定

| 変数 | 既定値 | 意味 |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | 無効 | エキスパートファイル。初回使用時に作成 |
| `AMAF_Q4_SSD_RAM` | 6144 | エキスパート用のページロック RAM(MiB) |
| `AMAF_Q4_SSD_VRAM` | 0 | エキスパート用の VRAM(MiB) |
| `AMAF_Q4_EMBED_HOST` | 0 | トークン埋め込みをチェックポイントに残す |
| `AMAF_Q4_HEAD_HOST` | 0 | `lm_head` を RAM に置く:VRAM が約 0.7 GB 空くが低速 |
| `AMAF_Q4_SSD_GUESS` | 1 | 次の層のエキスパートを先読み |
| `AMAF_Q4_SSD_GUESS_K` | 6 | 予測する数 |
| `AMAF_Q4_SSD_THREADS` | 4 | 読み込みスレッド数 |
| `AMAF_Q4_SSD_NAP` | 20 | CPU のポーリング間隔(µs)。0 はスピン |
| `AMAF_Q4_PROFILE` | 無効 | 操作ごとの時間を表示 |

## 📐 測定方法

- ⏱️ **デコード速度**はプロンプト後の greedy デコード、同一マシン、`--hz`、コンテキスト 1024。最初の 2 段階は後の 3 段階より前のビルドで測定しました。
- 🔁 **実行ごとのばらつき**は数パーセントです。その程度の差は結果とは言えません。
- 🌡️ 実行前にノート PC を冷ましました。

## 🔁 再現手順

```bash
AMAF_Q4_SSD_GUESS=0 ...            # 予測なし(第 1 段階、AMAF_Q4_SSD_VRAM=0 と併用)
AMAF_Q4_SSD_VRAM=0 ...             # エキスパートを PCIe 経由で読む
AMAF_Q4_SSD_GUESS_K=8 ...          # 8 個すべて予測
```

これらを[実行方法](#run-it)のコマンドの前に付け、`--max-tokens 128` を追加します。グラフは `python3 scripts/render_benchmarks.py` で [`assets/benchmarks.json`](../../assets/benchmarks.json) から生成します。
