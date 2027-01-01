🌐 [English](../../../docs/cli.md) · [Русский](../ru/cli.md) · [简体中文](../zh-CN/cli.md) · **日本語** · [한국어](../ko/cli.md) · [Español](../es/cli.md) · [Português (Brasil)](../pt-BR/cli.md) · [Français](../fr/cli.md) · [Deutsch](../de/cli.md) · [Italiano](../it/cli.md) · [Türkçe](../tr/cli.md)

[概要](README.md) · **コマンドライン** · [サーバー](serving.md) · [拡散モデル](diffusion.md) · [ComfyUI](comfyui.md) · [古い GPU](older-gpus.md) · [隠れた量子化](hidden-quantization.md) · [任意ビット幅と 8 ビット](varbit-and-8bit.md) · [モデルのベンチマーク](model-benchmarks.md) · [コミュニティのベンチマーク](community-benchmarks.md)

> このページは翻訳です。[英語の原文](../../cli.md)と食い違う場合は、原文が正となります。

---

# 💻 AmaFloat のコマンドライン：チャット、サーバー、圧縮

**`pip install` 1 回、コマンド 1 つで、フル精度のモデルがターミナルで答えます。** `amafloat` はモデルのダウンロード、チャット、API の提供、重みの圧縮を行います。量子化は一切しません。重みは GPU 上で可逆圧縮されたまま保持され、元の BF16 のビットにデコードされます。

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

**第 1 部 · 使う:** [インストールとチャット](#install-and-chat) · [モデルを選ぶ](#choose-a-model) · [ダウンロード](#downloads-and-offline-use) · [API サーバー](#start-a-local-api-server) · [全コマンド](#commands)

**第 2 部 · より大きなモデルを動かす:** [どのオプション？](#fit-a-bigger-model) · [`--offload`](#models-larger-than-vram) · [`--bit-split`](#half-the-vram-for-the-weights---bit-split) · [`--bit-split grid`](#smaller-still---bit-split-grid) · [複数の GPU](#several-gpus)

**第 3 部 · ファイルを扱う:** [コーデック](#codec-commands) · [パターンスキャン](#pattern-scan)

**第 4 部 · ビルドと修復:** [ソースからのビルド](#source-builds) · [トラブルシューティング](#troubleshooting)

> [!TIP]
> **ひとことで:** `amafloat run owner/model` は互換性のある任意の Hugging Face モデルとチャットし、`amafloat serve owner/model` は同じモデルを OpenAI、Ollama、Anthropic の API で提供します。

---

# 🚀 第 1 部 · 使う

<a id="install-and-chat"></a>

## 📦 インストールとチャット

wheel は **Windows x64** と **glibc 2.39 以降の Linux x86-64** に対応し、**Vulkan** で動作します。必要なのは Vulkan 1.2 対応の GPU ドライバーと、ダウンロード用に PATH 上にある `curl` だけです。Rust コンパイラも CUDA ツールキットも不要です。

メッセージを入力して Enter を押します。見出し、リスト、表、コードが整形された回答がストリーミング表示され、最後にトークン数と速度が出ます。モデルはターン間もロードされたままで、チャット履歴はセッション中保持されます。

| キーまたはコマンド | 動作 |
| :--- | :--- |
| `Alt+Enter`、`Ctrl+J`、または `\` のあとに `Enter` | 改行 |
| `Up` / `Down` | 以前のメッセージ |
| `Esc` | 回答を止め、書かれた分は残す |
| `Ctrl+C` | 回答を止めるか入力を消去、2 回で終了 |
| `/clear` | 新しい会話を始める |
| `/help`, `/exit` | すべてのキーを表示、モデルをアンロードして終了 |

入力または出力がパイプの場合、`run` は画面を出さずにプレーンテキストを表示します。色を消すには `NO_COLOR=1` を設定します。

<details>
<summary><b>Python なしで：スタンドアロン ZIP</b></summary>

[GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) からお使いのプラットフォーム用の ZIP をダウンロードし、3 つの実行ファイルをすべて同じフォルダーに展開します。そのフォルダーで、以下の `amafloat` を Linux では `./amafloat`、Windows PowerShell では `.\amafloat.exe` に読み替えてください。

</details>

| 実行ファイル | 用途 |
| :--- | :--- |
| `amafloat` | チャット、ダウンロード、サーバー、圧縮 |
| `amafloat-run` | 1 つのプロンプトまたはベンチマーク。すべての推論設定に対応 |
| `amafloat-serve` | API サーバー。すべてのサーバー設定に対応（[ガイド](serving.md)） |

> [!NOTE]
> PyTorch / diffusers / ComfyUI の拡張は別パッケージ `amafloat-torch` です：[拡散モデルのガイド](diffusion.md)を参照してください。

<a id="choose-a-model"></a>

## 🤗 モデルを選ぶ

`amafloat models` が表示するショートカットは必須ではありません。[AmaFloat コレクション](https://hf.co/collections/AmaLS367/amafloat)以外の互換リポジトリも、事前登録なしで使えます。

| 入力 | 例 |
| :--- | :--- |
| Hugging Face リポジトリ | `amafloat run HuggingFaceTB/SmolLM2-135M-Instruct` |
| Hugging Face の URL | `amafloat run https://huggingface.co/AmaLS367/LFM3-1.7B-AmaFloat` |
| ショートカット | `amafloat run lfm3:1.7b` |
| ローカルディレクトリ | `amafloat run ./models/my-model` |
| 単一の重みファイル | `amafloat run ./models/my-model/model.amaf` |

シャード分割されたチェックポイントにはディレクトリを使います。ローカルディレクトリには `config.json`、`tokenizer.json`、重みが必要です。単一の `.amaf` または `.safetensors` ファイルの場合も、同じ設定とトークナイザーを隣に置いてください。モデルに `tokenizer_config.json`、`chat_template.jinja`、`generation_config.json` があれば、それらも残してください。

エンジンは Llama、Mistral、Qwen2/2.5、Qwen3、Qwen3.5、SenseNova-Loop、Dory 2.0（CUDA のみ）、Qwen4 MoE、LFM3、Gemma 4、Muse Glimmer 1.5、Nanbeige、Phi-3、K2 Horizon の各ファミリーの設定に対応します。[アーキテクチャの振り分け](../../../crates/amafloat-engine/src/lib.rs)と[モデルタイプ](../../../crates/amafloat-engine/src/llama.rs)を参照してください。チャットには指示チューニング済みのモデルを選びます。

> [!IMPORTANT]
> チャットとサーバーには、完全な BF16 または AmaFloat の重みが必要です。GGUF ファイル、量子化済みチェックポイント、アダプターのみのリポジトリは直接使えません。

<a id="downloads-and-offline-use"></a>

## 📥 ダウンロードとオフライン利用

```bash
amafloat pull HuggingFaceTB/SmolLM2-135M-Instruct
amafloat list
```

`pull` は推論を始めずにモデルを準備し、最後の行にそのディレクトリを表示します。同じモデル ID を `run`、`serve`、`benchmark` で使えば、オフラインで再利用できます。

1. AmaFloat は Hub のリビジョンを固定し、重みをダウンロードする前にモデル設定を確認します。設定、トークナイザー、重みはリポジトリのルートになければなりません。
2. リポジトリに `.amaf` ファイルがあれば、AmaFloat はそれを直接ダウンロードします。なければ BF16 の `.safetensors` シャードを 1 つずつダウンロードし、可逆圧縮した `.amaf` ファイルを書き出し、圧縮が成功したら一時的な元シャードを削除します。
3. AmaFloat はダウンロードサイズを確認し、Hub がダイジェストを提供する場合は SHA-256 を検証します。転送が途切れたら、コマンドを再実行すると大きなファイルの続きから再開します。

💾 **ディスク容量:** 変換中は、圧縮後のモデルに加えて最大の元シャード 1 つ分が必要です。BF16 チェックポイントの初回ダウンロードでは元の重みを転送します。既製の `.amaf` リポジトリならダウンロード量も節約できます。

📁 **キャッシュ:** ホームディレクトリの `~/.amafloat/models`。別のディレクトリを使うには、CLI の実行前に `AMAFLOAT_MODELS` を設定します。

🔑 **非公開または制限付きリポジトリ:** Hugging Face でアクセス権を取得し、環境変数 `HF_TOKEN` を設定します。

> [!NOTE]
> **ローカルの入力は変更されません。** ローカルの BF16 チェックポイントを実行すると、圧縮された重みは GPU メモリにだけ置かれ、元のファイルの隣に新しい `.amaf` ファイルは作られません。圧縮コピーを保存するには[コーデックのコマンド](#codec-commands)を使います。

<a id="start-a-local-api-server"></a>

## 🛰️ ローカル API サーバーを起動する

GPU メモリを空けるため、先にターミナルのチャットを終了します。サーバーを起動し、ターミナルは開いたままにしてください。

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

OpenAI の base URL には `http://127.0.0.1:8080/v1` を使います。Hub のモデルでは、ショートカットも含め、指定したモデル引数がそのまま使われます。正確な ID は `http://127.0.0.1:8080/v1/models` で確認できます。

2 つ目のターミナルで、Bash または PowerShell 7.3+ から次のリクエストを試してください。

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"HuggingFaceTB/SmolLM2-135M-Instruct","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64}'
```

同じプロセスが、`/api/chat` で Ollama、`/v1/messages` で Anthropic の API も提供します。停止は Ctrl+C です。ポートを変えるには、`amafloat pull` が表示したディレクトリを指定して、同梱のサーバーを直接起動します。下の 2 か所のパスをそのディレクトリに置き換えてください。

```bash
amafloat-serve --model ./models/my-model --weights ./models/my-model --hz --port 9000
```

元の safetensors だけのローカルディレクトリでは `--weights` を省略します。クライアント設定、認証、ストリーミング、高度なオプションは[サーバーガイド](serving.md)を参照してください。サーバーの実行ファイルは wheel と ZIP に含まれています。

<a id="commands"></a>

## 📋 全コマンド

| コマンド | 用途 |
| :--- | :--- |
| `amafloat run owner/model` | ターミナルで会話を始める |
| `amafloat serve owner/model` | ローカル API でモデルを提供する |
| `amafloat benchmark owner/model` | 圧縮重みでの GPU 生成速度を 128 出力トークンで測定する |
| `amafloat pull owner/model` | チャットを始めずにモデルをダウンロードして準備する |
| `amafloat list` | 現在のキャッシュ内の完全なモデルを一覧表示する |
| `amafloat models` | ショートカットと対応する Hub リポジトリを一覧表示する |
| `amafloat doctor` | 実行ファイルのパス、curl、GPU を確認し、キャッシュの場所と、ドライバーが報告する場合は利用可能な GPU メモリを表示する |
| `amafloat compress`, `decompress`, `verify`, `check`, `info`, `analyze`, `bench` | 重みファイルを扱う（[コーデックのコマンド](#codec-commands)） |
| `amafloat mod info`, `merge`, `overlay`, `set`, `list` | `.amaf` モデルに LoRA、DoRA、IA³、Heretic などの変更を適用（[ガイド](../../modifications.md)） |
| `amafloat scan` | モデル内の圧縮可能なパターンを探す（[パターンスキャン](#pattern-scan)） |

モデルを省略すると、`run`、`serve`、`benchmark` は `qwen3:0.6b` を使います。共通のオプションは次のとおりです：

| オプション | 意味 |
| :--- | :--- |
| `--ctx N` | コンテキスト長。既定では利用可能なメモリから見積もり |
| `--backend NAME` | `cuda`、`vulkan`、`metal` または `opengl`（インストール済みエンジンに組み込まれている場合） |
| `--offload [N]`, `--offload-mode MODE` | 最後の層をホスト RAM に置く（[詳細](#models-larger-than-vram)）、CUDA ビルド |
| `--bit-split [MODE]` | 各重みの一部をホスト RAM に置く（[詳細](#half-the-vram-for-the-weights---bit-split)）、CUDA ビルド |
| `--gpus 0,1`, `--gpu-layers 10,18` | 層を複数の GPU に分割（[詳細](#several-gpus)）、CUDA ビルド |
| `--overlay DIR` | モデル読み込み時に適用する LoRA などの変更（[ガイド](../../modifications.md)） |

使い方は `amafloat help` または `amafloat run --help` で確認できます。

---

# 🎒 第 2 部 · より大きなモデルを動かす

<a id="fit-a-bigger-model"></a>

## 🧭 どのオプション？

`amafloat run`、`serve`、`benchmark` は、はじめから重みを VRAM 内で圧縮して保持します（エンジンの実行ファイルでは `--hz`）。それでも足りないときは：

| 状況 | 使うもの | 出力 |
| :--- | :--- | :--- |
| 数層だけ入らない | [`--offload`](#models-larger-than-vram) | PCIe 経由でビット単位に同一 |
| 不足がずっと大きい、密モデル | [`--bit-split`](#half-the-vram-for-the-weights---bit-split)、次に [`grid`](#smaller-still---bit-split-grid) | BF16 と同じ貪欲出力 |
| 2 台目の NVIDIA GPU がある | [`--gpus`](#several-gpus) | 重みは同じ、層を分割 |
| Qwen4 MoE | `amafloat-run` と `amafloat-serve` の `--expert-vram`、`--expert-cache`（[オプション](serving.md#options)）。Vulkan でも利用可 | 同一 |

> [!IMPORTANT]
> `--offload`、`--bit-split`、`--gpus` には、ソースからの **CUDA ビルド** が必要です：[ソースからのビルド](#source-builds)を参照。PyPI の wheel とリリースの ZIP は Vulkan を使い、これらを含みません。

<a id="models-larger-than-vram"></a>

## 🧳 VRAM より大きいモデル：`--offload`

`--offload` は密モデルの最後の層をホスト RAM に置きます。

```bash
target/release/amafloat run ./models/my-model --offload
target/release/amafloat run ./models/my-model --offload 12 --offload-mode cpu
```

数字を付けないと、エンジンがロード中に空き VRAM を測り、入らない層をオフロードします。数字を付けると、その数だけオフロードします。KV キャッシュ、正規化、埋め込み、出力ヘッドは VRAM に残ります。これらのフラグは `serve`、`benchmark`、`amafloat-run`、`amafloat-serve` でも使えます。

| `--offload-mode` | オフロードした層を計算するもの | ホスト RAM | 出力 |
| :--- | :--- | :--- | :--- |
| `pcie`（既定） | GPU が PCIe 経由で重みを読む | `--hz` では圧縮 | VRAM 内のモデルとビット単位で同一 |
| `cpu` | CPU が BF16 の重みで計算 | BF16 のフルサイズ | 重みは同じ、加算の順序が異なる |
| `cpu-hz` | CPU がハフマン符号化された重みで計算 | BF16 の約 70 % | 重みは同じ、加算の順序が異なる |

RTX 3050 Laptop（PCIe 4.0 x8）、i5-11400H、デュアルチャネル DDR4-3200 で測定：

| モデル | In VRAM | `pcie` | `cpu` | `cpu-hz` |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B `--hz`、28 層すべてをオフロード | 142 tok/s | 17.2 tok/s | 29–32 tok/s | 9.0 tok/s |
| LFM3-1.7B BF16、`--ctx 4096`、層は `--offload` が選択 | 未測定 | 20.0 tok/s | 32.6 tok/s | 未測定 |

**数値の読み方**

- 🔌 **速度はトークンあたりに読むバイト数で決まります。** `pcie` は PCIe リンク、`cpu` は RAM の帯域が上限です。
- 🐢 **`cpu-hz` は用途が限られます。** RAM の使用量は `pcie --hz` と同じで、ここではより低速でした。PCIe が遅く CPU が速い環境でだけ試す価値があります。
- 🧹 `cpu` と `cpu-hz` では、CPU を多く使う他のプログラムを閉じてください。

**知っておくとよいこと**

- 📥 バッチ処理されるプロンプトは常に GPU で実行されます。オフロードした各行列は、チャンクごとに 1 回 VRAM にコピーされます。
- 🎯 プロンプトのチャンク長は重みの形式と空き VRAM に応じて決まり、ロジットの末尾のビットが変わることがあります。ビット単位で比較するには、両方の実行で `AMAF_PREFILL_T` を同じ値に設定します。
- ⚡ `--spec`、`--mtp`、`--dflash`、`--parallel` には `pcie` が必要です。複数トークンに対してオフロードした重みを 1 回だけ読みます。
- 💾 オフロードによって空きホスト RAM が 1 GiB を下回る場合、ロードはエラーで停止します（Linux）。
- 🧱 `--gpus`、`--variant`、8 ビット重み、SenseNova-Loop、Dory 2.0 では使えません。Qwen4 MoE は代わりにエキスパートをオフロードします（`--expert-vram`、`--expert-cache`）。

<a id="half-the-vram-for-the-weights---bit-split"></a>

## ✂️ 重みの VRAM を半分に：`--bit-split`

`--bit-split` はすべての BF16 重みを 2 つに分けます。符号、指数、仮数の上位 3 ビットは、`--hz` と同じくエントロピー符号化して VRAM に残します。残りの 4 ビットはページロックされたホスト RAM に移します。

> [!IMPORTANT]
> これは VRAM を減らすモードであり、圧縮率を上げるものではありません。ビットは GPU から出ていくだけで、消えはしません。VRAM とホスト RAM の合計は、`--hz` が VRAM だけに置く量とほぼ同じです。`--hz` でモデルが入るなら `--hz` を使ってください。そのほうが高速です。

```bash
target/release/amafloat run ./models/my-model --bit-split
target/release/amafloat run ./models/my-model --bit-split grid   # a third of the BF16 size
target/release/amafloat-run --model ./models/my-model --bit-split 3 --split-draft 11 --prompt "Hello"
```

**仕組み**

1. VRAM 内の重みだけで、切り詰めたモデルになります。これが次のトークンをドラフトします（既定では 11 個）。
2. 続いて GPU が、そのすべてに対して正確なモデルを一度に実行します。下位ビットをホスト RAM から最大 64 MiB の BF16 分（それより大きい行列があればそれ以上）のチャンクでコピーし、VRAM 内のビットと結合し、使い終わったチャンクは破棄します。
3. トークンは、正確なモデルが最初に異を唱える位置まで採用され、その位置のトークンは正確なモデルの選択に置き換わります。

どのトークンも正確な重みから得られるので、貪欲な出力は通常の BF16 実行と同じです。ドラフトが外れても失うのは時間だけです。

| オプション | 既定値 | 意味 |
| :--- | :--- | :--- |
| `--bit-split [MODE]` | オフ。値を省略すると `3` | VRAM に残すもの：仮数の上位 `3` または `4` ビット（`4` は BF16 サイズの半分を超え、ここではより低速でした）、または[グリッド](#smaller-still---bit-split-grid)：`grid`、`grid-small` |
| `--split-draft N` | `11` | 検査 1 回あたりのドラフトトークン数：3、7、11、… 31（`amafloat-run` のみ） |

RTX 3050 Laptop 4 GB（PCIe 4.0 x8）と i5-11400H で測定。3 つのプロンプトの平均、実行は交互。ピーク VRAM は GPU 全体の値で、重み、KV キャッシュ、バッファ、CUDA コンテキストを含みます。

**Qwen3-0.6B**、160 トークン、BF16 の重み 1136.8 MiB：

| モード | VRAM 内の重み | ピーク VRAM | デコード | 重みと加算が正確か |
| :--- | ---: | ---: | ---: | :--- |
| BF16 | 1136.8 MiB | 1750 MiB | 122.1 tok/s | はい |
| `--hz` | 785.8 MiB | 1430 MiB | 142.4 tok/s | はい |
| **`--bit-split`** | **501.6 MiB (44.1 %)** | **1206 MiB** | **80.7 tok/s** | **はい** |
| `--bit-split 4` | 572.7 MiB (50.4 %) | 1270 MiB | 74.8 tok/s | はい |
| `--hz --offload 11` | 557.6 MiB | 1206 MiB | 36.3 tok/s | はい |
| `--hz --offload 11 --offload-mode cpu` | 557.6 MiB | 1206 MiB | 53.4 tok/s | いいえ、加算の順序が異なる |

**Gemma 4 E2B**、96 トークン、`--ctx 1024`、BF16 の重み 4384 MiB（4 GB には入りません）：

| モード | VRAM 内の重み | ピーク VRAM | デコード | 重みと加算が正確か |
| :--- | ---: | ---: | ---: | :--- |
| `--hz` | 2924.7 MiB | 3350 MiB | 42.4 tok/s | はい |
| **`--bit-split`** | **1895.4 MiB (43.2 %)** | **2328 MiB** | **24.5 tok/s** | **はい** |
| `--hz --offload 3` | 2670.1 MiB | 3094 MiB | 21.0 tok/s | はい |
| `--hz --offload 3 --offload-mode cpu` | 2670.1 MiB | 3094 MiB | 29.4 tok/s | いいえ、加算の順序が異なる |
| `--hz --offload 6` | 2415.9 MiB | 2998 MiB | 13.7 tok/s | はい |
| `--hz --offload 6 --offload-mode cpu` | 2415.9 MiB | 2998 MiB | 21.6 tok/s | いいえ、加算の順序が異なる |

**数値の読み方**

- 🚀 **`--offload` に対して ×2.2。** ピーク VRAM が同じなら、`--bit-split` は Qwen3-0.6B を PCIe 経由の `--offload` の 2.2 倍の速度でデコードします。バスを 1 往復するごとに最大 12 トークンをまかなえるためです。
- 🎯 **速度はドラフトの受理率に比例**し、テキストによって変わります：Qwen3 の 3 つのプロンプトでは 77–89 % で 74–89 tok/s、Gemma 4 では 80–97 % で 23–25 tok/s でした。
- ⚖️ ***正直な限界:*** 2、3 層を移すだけで入るなら、`--offload-mode cpu` のほうが速いことがあります。
- 💾 **ホスト RAM:** 重みあたり半バイトが、実行中ずっとページロックされます：Qwen3-0.6B で 284 MiB、Gemma 4 E2B で 1.1 GiB。プロセス全体の RAM は、デコード中がそれぞれ約 0.6–0.9 GiB と 1.5–1.6 GiB、ロード中が最大 1.2 GiB と 3.1 GiB でした。空きが 1 GiB を下回る場合はエラーで停止します（Linux）。
- 🧮 **検査用バッファ:** Qwen3-0.6B で 103 MiB、Gemma 4 E2B で 122 MiB の VRAM を重みとは別に使い、ピークに含まれています。最大の行列に応じて増え、Qwen2.5-7B の行列では 397 MiB です。
- 📄 **Gemma 4:** 層別埋め込み（E2B で 4.4 GiB）は `.safetensors` ファイルに置いたまま、トークンごとに 1 行ずつ読みます。そのため `.amaf` の重みは受け付けず、ディスクが遅いとデコードも遅くなります。
- 🎲 **API サーバー:** `amafloat serve ./models/my-model --bit-split` は、サンプリング、ペナルティ、構造化出力、ツール呼び出し、logprobs、会話キャッシュに対応します。回答は同じシードの BF16 サーバーと同じです。ドラフトはリクエストのサンプラーと乱数のコピーでトークンを選ぶため、ほとんどの推測は当たります：Qwen3-0.6B は貪欲で 80 tok/s、温度 0.6 で 59–69 tok/s、1.0 で 45 tok/s でした（BF16：116–123）。
- ⏱️ トークンは最大 12 個ずつまとめて届き、プロンプト処理は BF16 の約 1.4 倍の時間がかかります。
- 🧱 **対象範囲:** CUDA メガカーネルの単一 GPU、密モデル、サーバーでは `--parallel` とも併用可能。それ以外はエラーで停止します：`--hz`、`--kvz`、`--offload`、`--gpus`、`--variant`、`--spec`、`--mtp`、`--dflash`、`--profile`、および Qwen4 MoE（そちらでは `--expert-cache` のほうが PCIe 経由の読み取りが少なくなります）。

<a id="smaller-still---bit-split-grid"></a>

### 🔬 さらに小さく：`--bit-split grid`

`--bit-split grid` は、44 % ではなく **BF16 サイズの約 34 %** を VRAM に置き、`grid-small` では 30–31 % です。どちらも `--bit-split 3` よりデコードが遅く、ホスト RAM も多く使うので、既定のモードで入らないときに使ってください。

- **VRAM 内:** 各重みを、行ごとに 1 つの刻み幅を持つグリッドに切り下げたもの。刻み幅は行の RMS の 0.12（`grid`）または 0.18（`grid-small`）に近い 2 のべき乗です。グリッド位置の上位ビットはハフマン符号化し、最下位の 2 ビットはそのまま格納します。
- **ホスト RAM 内:** グリッドが切り捨てた残り。大きな重みでは数ビット、ゼロに近い重みでは最大 10 ビットで、平均すると重みあたり 5.7（`grid`）または 6.1（`grid-small`）ビットです。両者を合わせると、ゼロ、非正規化数、Inf、NaN を含むすべての BF16 パターンが復元されます。
- **検査は同じ:** GPU が正確な BF16 重みをチャンクごとに復元し、それがすべてのトークンを決めます。

> [!IMPORTANT]
> 圧縮率が上がるのではなく、より多くのビットをホスト RAM に移すだけです。VRAM と RAM の合計は BF16 サイズの約 70 % で、`--hz` が VRAM だけに置く量よりわずかに多くなります。

同じノート PC で測定、全モード交互、3 つのプロンプトの平均。ホスト RAM は実行中ずっとページロックされます。

**Qwen3-0.6B**、160 トークン：

| モード | VRAM 内の重み | ピーク VRAM | ホスト RAM | デコード | ドラフトの受理率 | ロード |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1136.8 MiB | 1766 MiB | – | 121.0 tok/s | – | 1.2 s |
| `--bit-split 3` | 501.6 MiB (44.1 %) | 1222 MiB | 284 MiB | 76.2 tok/s | 79 % | 1.7 s |
| **`--bit-split grid`** | **386.5 MiB (34.0 %)** | **1126 MiB** | **403 MiB** | **64.8 tok/s** | 79 % | 3.0 s |
| `--bit-split grid-small` | 353.8 MiB (31.1 %) | 1094 MiB | 435 MiB | 58.1 tok/s | 68 % | 3.4 s |
| `--hz --offload 14` | 495.3 MiB | 1158 MiB | 291 MiB | 30.5 tok/s | – | 1.5 s |
| `--hz --offload 17` | 433.1 MiB | 1094 MiB | 353 MiB | 25.7 tok/s | – | 1.6 s |

**Gemma 4 E2B**、96 トークン、`--ctx 1024`：

| モード | VRAM 内の重み | ピーク VRAM | ホスト RAM | デコード | ドラフトの受理率 | ロード |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--hz` | 2982.4 MiB | 3374 MiB | – | 41.1 tok/s | – | 11.7 s |
| `--bit-split 3` | 1895.4 MiB (43.2 %) | 2346 MiB | 1087 MiB | 25.6 tok/s | 96 % | 8.3 s |
| **`--bit-split grid`** | **1471.0 MiB (33.6 %)** | **1930 MiB** | **1527 MiB** | **21.1 tok/s** | 92 % | 13.4 s |
| `--bit-split grid-small` | 1316.0 MiB (30.0 %) | 1770 MiB | 1690 MiB | 19.9 tok/s | 86 % | 13.8 s |
| `--hz --offload 10` | 2145.3 MiB | 2704 MiB | 837 MiB | 9.4 tok/s | – | 11.8 s |

**Gemma 4 E4B**、96 トークン、`--ctx 1024`、BF16 の重み 8859 MiB、カードのメモリの 2 倍以上：

| モード | VRAM 内の重み | ピーク VRAM | ホスト RAM | デコード | ドラフトの受理率 | ロード |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--bit-split 3` | 入らない | – | – | – | – | – |
| **`--bit-split grid`** | **3001.5 MiB (33.9 %)** | **3439 MiB** | **3100 MiB** | **10.4 tok/s** | 83 % | 23.9 s |
| `--bit-split grid-small` | 2671.3 MiB (30.2 %) | 3215 MiB | 3397 MiB | 9.4 tok/s | 72 % | 23.7 s |

**数値の読み方**

- 💾 `--bit-split 3` と比べて、`grid` はピーク VRAM を Qwen3-0.6B で 96 MiB、Gemma 4 E2B で 416 MiB 減らし、代わりに速度が 15–18 % 落ちます。
- 💎 **4 GB カードで 8.7 GiB の BF16 重み。** Gemma 4 E4B は `grid` で 10.0–11.1 tok/s でデコードします。`grid-small` はピーク VRAM を 224 MiB 減らしますが、ドラフトの外れが増え、8.4–11.3 tok/s です。どちらも 3 つのプロンプトすべてで同じテキストを出しました。入らないため、比較できる BF16 の実行はありません。
- 🚀 PCIe 経由の `--offload` に対し、より少ない VRAM で 2 倍以上高速です。
- 📏 Gemma 4 の重みサイズには小さな層別行列が含まれます。上の古い表の `--hz` と `--offload` の行には含まれていません（`--hz` で 58 MiB）。
- ⏱️ **時間の内訳:** Qwen3-0.6B の検査 1 回で PCIe 経由にコピーするデータは `--bit-split 3` より 40 % 多く、重みの復元には 2 倍の時間がかかります：14 ms ではなく 29 ms、毎秒約 40 GB の BF16 に相当します。Gemma 4 E2B では 58 ms ではなく 99 ms です。
- 📈 **ロード中の RAM:** プロセスのピークは、Qwen3-0.6B で 1.2 GiB、Gemma 4 E2B で 3.2 GiB、Gemma 4 E4B で 5.6 GiB でした（`grid`、マップされたモデルファイルを除く）。
- 🧮 **検査用バッファ:** VRAM を Qwen3-0.6B で 117 MiB、Gemma 4 E2B で 136 MiB、Gemma 4 E4B で 187 MiB 使い、ピークに含まれています。

<a id="kv-rings"></a>

### 🛟 より長いコンテキスト：KV リング

スライディングウィンドウアテンションの層は、最後のトークンだけを読みます（Gemma 4 E4B では 512 個）。CUDA ではその KV キャッシュがリングになり、`--ctx` の値にかかわらず、ウィンドウとプロンプト 1 チャンク分だけを保持します。ウィンドウを持つ Gemma 4、Muse Glimmer、LFM3、Mistral のモデルで、重みの形式を問わず既定で有効です。

**Gemma 4 E4B**, `--bit-split`, RTX 3050 4 GB:

| `--ctx` | KV キャッシュ、全体 | KV キャッシュ、リング | リング使用時のピーク VRAM |
| ---: | ---: | ---: | ---: |
| 4096 | 224 MiB | **96.5 MiB** | 3439 MiB (`grid`) |
| 8192 | 448 MiB、入らない | **170.5 MiB** | 3503 MiB (`grid`) |
| 20480 | 1120 MiB、入らない | **362.5 MiB** | 3681 MiB (`grid`) |
| 36864 | 2016 MiB、入らない | **618.5 MiB** | 3631 MiB (`grid-small`) |

**数値の読み方**

- 🎯 **出力は同じ。** プロンプトのチャンク長（`AMAF_PREFILL_T`）が同じなら、トークンとロジットはキャッシュ全体を持つ場合とビット単位で同一です。リングの末尾を越えた E4B と、4 ファミリーすべての合成モデルで確認しました。
- 🚀 **速度も同じ:** Gemma 4 E2B `--hz` のデコードは、リングありで 37.1 tok/s、なしで 37.0 です。
- 🐢 **VRAM がほぼ満杯だと、長いプロンプトは遅くなります。** 空き VRAM が減るとプロンプトのチャンクも小さくなり、`--bit-split` はチャンクごとに重みを 1 回コピーします：`grid` の E4B は、`--ctx 4096` でチャンク最大 64 のとき 124 tok/s、チャンク 16 のとき 33 tok/s でプロンプトを読みます。20480 と 36864 の行は短いプロンプトで実行したもので、コンテキストが収まることを示すものであり、それを埋める速度ではありません。
- 🗜️ **`--kvz` はリングを無効にします。** コンテキスト全体を圧縮して保持するため、これらのモデルでは、コンテキストがウィンドウよりずっと長くなるとリングより多くの VRAM を使います。
- 🔧 `AMAF_KV_RING=0` でキャッシュ全体の保持に戻せます。`--gpus`、Vulkan、Metal ではリングは使われません。

<a id="bit-split-recurrent"></a>

### 🔁 再帰型モデルとループ型モデル

`--bit-split` は LFM3、Qwen3.5、Nanbeige、SenseNova-Loop、Dory 2.0 も動かせます。ドラフトは LFM3、Qwen3.5、SenseNova-Loop、Dory 2.0 の再帰状態を変えるため、AmaFloat はドラフト前のコピーを保持し、検査の結論が出たら受理されたトークンだけを再生します。ループ型モデルは毎回同じ行列を読むため、検査のたびにその下位ビットを PCIe 経由でコピーします。

3 つのプロンプトの平均、160 トークン、`--ctx 1024`。**RTX 3050 Laptop 4 GB:**

| モデル | モード | VRAM 内の重み | ピーク VRAM | ホスト RAM | デコード | ドラフトの受理率 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **LFM3-1.7B** | BF16 | 3296.7 MiB | 3527 MiB | – | 46.9 tok/s | – |
| | `--hz` | 2250.0 MiB | 2631 MiB | – | 57.6 tok/s | – |
| | **`--bit-split 3`** | **1425.8 MiB (43 %)** | **1769 MiB** | **824 MiB** | **31.9 tok/s** | 81 % |
| | `--bit-split grid` | 1163.7 MiB (35 %) | 1515 MiB | 1097 MiB | 28.3 tok/s | 86 % |
| **Qwen3.5-0.8B** | BF16 | 1434.1 MiB | 1735 MiB | – | 99.8 tok/s | – |
| | `--hz` | 988.6 MiB | 1351 MiB | – | 117.4 tok/s | – |
| | **`--bit-split 3`** | **630.0 MiB (44 %)** | **1063 MiB** | **359 MiB** | **68.2 tok/s** | 82 % |
| | `--bit-split grid` | 499.5 MiB (35 %) | 935 MiB | 492 MiB | 52.8 tok/s | 73 % |

**Tesla T4 16 GB** (Colab):

| モデル | モード | VRAM 内の重み | ピーク VRAM | ホスト RAM | デコード | ドラフトの受理率 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Dory 2.0 4B** | BF16 | 7665.8 MiB | 8053 MiB | – | 14.1 tok/s | – |
| | `--hz` | 5267.4 MiB | 5909 MiB | – | 10.7 tok/s | – |
| | **`--bit-split 3`** | **3350.9 MiB (44 %)** | **3993 MiB** | **1916 MiB** | **6.9 tok/s** | 80 % |
| | `--bit-split grid` | 2665.1 MiB (35 %) | 3321 MiB | 2631 MiB | 6.2 tok/s | 77 % |
| **Nanbeige4.3-3B** | BF16 | 7953.0 MiB | 8405 MiB | – | 18.6 tok/s | – |
| | `--hz` | 5435.6 MiB | 6133 MiB | – | 13.6 tok/s | – |
| | **`--bit-split 3`** | **3447.4 MiB (43 %)** | **4091 MiB** | **1988 MiB** | **7.1 tok/s** | 65 % |
| | `--bit-split grid` | 2619.5 MiB (33 %) | 3293 MiB | 2828 MiB | 6.9 tok/s | 60 % |
| **SenseNova-Loop 9B** | `--hz` | 11549.3 MiB | 12757 MiB | – | 9.1 tok/s | – |
| | **`--bit-split 3`** | **7280.3 MiB (43 %)** | **8575 MiB** | **4269 MiB** | **5.5 tok/s** | 88 % |
| | `--bit-split grid` | 5763.1 MiB (34 %) | 7107 MiB | 5942 MiB | 4.2 tok/s | 86 % |

**数値の読み方**

- 🎯 **ビット単位で同一:** 最初のプロンプトの 96 個の貪欲トークンとその全ロジットが、すべてのモデルと両方のモードで BF16 の実行と一致しました。SenseNova-Loop は BF16 重みが T4 に入らないため `--hz` と比較しました。
- 💾 **得るのは VRAM、払うのは速度です。** デコードは BF16 の 37–68 % の速度です。時間の大半は PCIe ではなくドラフトに使われます：RTX 3050 の LFM3-1.7B で 1 ラウンドの 57 %、T4 の Dory 2.0 と Nanbeige で約 65 %。
- 🧮 **検査用バッファ**は状態のコピーを含めて、3050 のモデルで 106–151 MiB、Dory 2.0 と Nanbeige で 198–225 MiB、SenseNova-Loop で 424–466 MiB です。ピークに含まれています。

<a id="several-gpus"></a>

## 🔗 モデルを複数の CUDA GPU に分割：`--gpus`

`--gpus` は 1 つのモデルを複数の NVIDIA カードで動かします。どのカード単体にも入らないモデル向けです。

```bash
target/release/amafloat run Qwen/Qwen3-0.6B --gpus 0,1
target/release/amafloat benchmark Qwen/Qwen3-0.6B --gpus 0,1 --gpu-layers 10,18
```

同じフラグが `serve`、`amafloat-run`、`amafloat-serve` でも使えます。異なる CUDA 番号を 2 つ以上、実行順に、`CUDA_VISIBLE_DEVICES` に対する相対番号で指定します。既定では、連続する層が均等に分割されます。容量の異なるカードでは、GPU ごとに正の層数を 1 つずつ、合計がモデルの層数になるように指定します。最初の GPU は埋め込みと、共有されている出力重みを保持します。共有されていない出力ヘッドは、MTP が最初の GPU に必要としない限り、最後の GPU に置かれます。各カードには、それぞれのキャッシュと作業領域の空きも必要です。

各ステージはトークンごとに順番に実行されます。扱えるモデルは大きくなりますが、転送の遅延が増えることがあります。転送をホスト RAM 経由にするには `AMAF_GPU_HOST_COPY=1` を使います。単一 GPU とビット単位で比較するには、両方の実行で `AMAF_PREFILL=0` を設定し、同じ種類の GPU を使ってください。トレースの比較は [Kaggle ノートブック](../../../notebooks/amafloat_kaggle.ipynb)にあります。

CUDA のパイプラインは、BF16 と `--hz` の重み、任意で `--kvz` に対応し、Llama 系、Qwen3.5、SenseNova-Loop、LFM3、Muse Glimmer、Gemma 4、Qwen4 MoE で使えます。

- 💎 **Gemma 4:** 共有 KV 行は必要に応じて GPU の境界を越えます。`--kvz` では、自動分割が共有層とその KV の参照元を最後の GPU にまとめます。手動で分割する場合も同じようにしてください。
- 🔁 **ループ型モデル**（Nanbeige、SenseNova-Loop など）：`--gpu-layers` では物理的な層を 1 回だけ数えます。各回は重みを再利用し、独自の KV 状態を持ちます。Dory 2.0 は単一 GPU でのみ動作します。
- 🧩 **Qwen4 MoE:** `--expert-vram` と `--reserve` は GPU ごとに適用されます。各ステージが自分のエキスパートとキャッシュを管理します。

**投機的デコード。** プロンプトルックアップによる投機的デコードには、エンジンの実行ファイルで `--spec` を使います。例：

```bash
target/release/amafloat-run --model /path/to/model --gpus 0,1 --hz --spec
```

MTP の重みを持つ Qwen3.5 と SenseNova-Loop のモデルでは `--mtp` が使えます。互換性のある pre-norm の Llama 系モデル、および Muse Glimmer と Qwen4（単一 GPU）では `--dflash /path/to/draft` が使えます（CUDA または `--backend vulkan`、Metal は不可）。どちらのドラフト方式も最初の GPU を使い、`--kvz` をオフにする必要があります。Gemma 4 には専用のドラフトモデルがあります：`--assistant /path/to/gemma-4-E2B-it-assistant`（CUDA、1 GPU。BF16 または `--hz`）。ループ型モデルと MTP は、複数 GPU ではプロンプトをトークンごとに処理します。

複数 GPU での実行は、8 ビット重み、演算ごとのプロファイリング、`--no-mega` に対応しません。

<details>
<summary><b>コントリビューター向けテスト</b></summary>

CUDA のチェックアウトで投機的検証とロールバックを確認するには、Gemma 4 とループ型モデルの合成テストを実行します。利用可能なら CUDA デバイス 0 と 1 を使います。GPU が 1 台の場合は両方のステージを同じデバイスで実行するため、表示される番号を確認してください。

```bash
AMAF_PREFILL=0 cargo test --release -p amafloat-engine --lib split_ -- \
  --ignored --nocapture --test-threads=1 --skip split_logits --skip split_qwen4
```

Qwen4 MoE では、`AMAF_TEST_MODEL` に小さな BF16 チェックポイントの絶対パスを設定し、`AMAF_PREFILL=0` で `cargo test --release -p amafloat-engine --lib split_qwen4 -- --ignored --nocapture` を実行します。基準モデルは、エキスパートをオフロードした状態で 1 台の GPU に収まる必要があります。

</details>

---

# 🗜️ 第 3 部 · ファイルを扱う

<a id="codec-commands"></a>

## 📦 コーデックのコマンド

これらのコマンドはローカルファイルを直接処理し、GPU は不要です。`compress`、`decompress`、`check`、`info` はシャードのディレクトリも受け付けます。

```bash
amafloat analyze model.safetensors
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat info model.amaf
amafloat check model.amaf
amafloat decompress model.amaf restored.safetensors
```

> [!TIP]
> `verify` が成功するまで元のファイルを残しておいてください。

`verify` は元のファイルと比較します。`check` はファイルをデコードし、テンソルのチェックサムがあれば確認します。CPU の GEMV 比較には `amafloat bench model.safetensors` を使います。

別のモデルを少しだけ編集したモデルでは、`--base` が差分だけを保存します（単一ファイルのみ。デコードにはベースが必要）：

```bash
amafloat compress --base base.safetensors derived.safetensors derived.amaf
amafloat verify derived.safetensors derived.amaf --base base.safetensors
amafloat decompress derived.amaf restored.safetensors --base base.safetensors
```

<a id="pattern-scan"></a>

## 🔎 パターンスキャン

`amafloat scan` は、`.gguf`、`.safetensors`、`.amaf` のモデルから可逆符号化に使える構造を探し、VRAM の正味の節約量をバイト単位で数えます。モデルは決して変更しません。

```bash
amafloat scan model.gguf                  # or .amaf, .safetensors, or a directory of shards
amafloat scan a.gguf b/ --json scan.json  # several models, JSON report
amafloat scan model.gguf --codecs-only    # just the implemented lossless codecs
cargo run --release -p amafloat-cli --features cuda -- scan model.gguf --gpu   # also check on the GPU
```

`--codecs-only` は、統計的な探索なしで重みを符号化・デコードし、節約量を数えます。通常の `scan` は同じことに加え、将来のコーデックの基礎になりうるパターンも探します。

VRAM の基準値は、隣にある `config.json` のモデルで実際に有効な `tie_word_embeddings` 設定に従い、既定値はエンジンと同じです。このメタデータがなければ、保存された各テンソルを別々に数えます。埋め込みと出力ヘッドのバイトが同一であることは、別のディスク上の重複排除の余地です。一致するだけで VRAM が共有されるわけではありません。JSON レポートはこの前提を `detectorConfig.allocationPolicy` に記録します。

| 状態 | 意味 |
| :--- | :--- |
| `encoded` | すべてのテンソルを CPU で符号化し、ビット単位でデコードした |
| `measured` | `--gpu` では：GPU でもデコードして比較し、最大 1 GiB のサンプルで、ドライバーの空きメモリカウンターが計算上の節約量の 90 % 以上を示した |
| `potential` | 節約量の見積もりはあるがコーデックがまだない構造：別に表示し、VRAM の合計には加えない |
| `disk` | ファイルサイズのみを節約。例：同一の埋め込みと `lm_head` のバイトを 1 回だけ保存。実行時に共有されるかは別に判定されます |

> [!NOTE]
> これは研究用のツールです。これらのコーデックを推論に使うランタイムはまだなく、表現が小さいほどデコードに時間がかかることもあります。

### 🧩 VRAM の合計に数えるコーデック

| コーデック | 内容 |
| :--- | :--- |
| `shared_dict` | 層をまたいで同じ役割を持つ F32 テンソルの共通辞書 |
| `block_huffman` | 同じ種類のテンソルで共有するハフマン表 |
| `block_rans` | 重みのグループごとにコンテキストを持つレンジ非対称数系（rANS） |
| `lo_given_hi` | `.amaf` の BF16 テンソルの、圧縮されていない各下位バイトの上位 5 ビット。表は上位バイトで選択 |

### 🔭 可能性として報告されるパターン

| パターン | 探すもの |
| :--- | :--- |
| `row_formula` | 他の行や列の短い加重和になっている行や列。例：GQA グループの 2 つのクエリヘッドの同じ次元。式の当てはめに使わなかった位置で測定し、係数の分を差し引きます。このため 0.6B モデルのスキャンには約 3 分かかります |
| `head_pair` | 同じ構造の直接検査：グループ化クエリアテンションでは、ヘッド `2i` と `2i+1` が似た `q_proj` の行と `o_proj` の列を持つため、行ごとのスケールだけを格納し、インデックスは不要です |
| `prev_layer` | 各テンソルを 1 つ下の層の同じテンソルから予測し（`a · previous + b`）、平均による予測を上回る節約だけを数えます：LayerNorm の重みは互いに追随します |
| `neuron_link` | MLP の行列をニューロン単位で対応づけ（`gate_proj` と `up_proj` の行 `i`、`down_proj` の列 `i`）、各ベクトルをそれより前にデコードしたベクトルから予測します |

浮動小数点テンソル（safetensors と GGUF）、量子化された GGUF テンソル、`.amaf` テンソルの格納セクションに対しては、AmaBits の検出器も実行し、テンソル同士を比較します（重複、相関のあるペア、似た行の帯）。ID とバイト数は AmaBits の詳細スキャンと一致します。`row_formula` は AmaBits 由来ではありません。

<details>
<summary><b>内部の仕組み：コーデックの詳細と数値に含まれるもの</b></summary>

- **`block_huffman`** は、フィールドごとに、長さ制限付きのさまざまなサイズのハフマン表と固定幅の格納を比較します。Q2_K ではスーパーブロックの最小値をスケールとは別に符号化します。Q4_K と Q5_K では、各グループのスケールと最小値から導いたゼロ点を使い、隣り合うペアを符号化します。Q3_K のサブスケールと Q6_K の重みは、分割されたビットプレーンから組み立て直してペアで符号化します。パックされていない BF16 と F16 では、上位バイトの 4 ビットが下位バイトの表を選びます。
- **TQ1_0 での `block_huffman`:** ゼロの数が決まっている正準ブロックでは、256 個のトリットすべてにわたるゼロの位置をまとめて順位付けします。ゼロが 84 個なら、2 ブロックで符号込み 803 ビット、加えてスケールです。各ストリームは独立に符号化した FP16 スケールから始まり、以降のスケールはビットパターンの差として格納します。
- **`block_rans`:** Q4_0、Q5_0、Q8_0、Q4_K、Q5_K では、32 重みの各グループで最初の極値コードの位置を記録し、極値のないグループには専用の場合分けを設けます。その前後では異なる分布を使います。Q6_K ではサブブロックのスケールを使います。BF16、F16、I8、FP8 では、256 値のグループを平均の大きさで分類し、そのクラスをストリームに格納します。
- **種類ごとに結果は 1 つ。** 両方のブロックコーデックが使える場合、スキャナーは両方を検証し、小さいほうだけを数えます。GPU は種類ごとに選ばれたコーデックをデコードします。
- **すべてを数えます。** JSON の指標 `huffmanBytes` と `ransBytes` には、表、オフセット、アラインメント、パディングが含まれます。ストリーム長は Q2_K と Q3_K が 16 ブロック、Q4_K から Q6_K が 32、その他の対応量子化が 128、スカラーが 2048 値です。チャンクは最大 32 MiB。すべてのブロック型が最大 8 MiB のデコードウィンドウ 1 つを共有し、これは `summary.vramNetBytes` と `summary.vramNetPct` に含まれます。GPU のサンプルでは、格納バッファをウィンドウとは別に測定します。
- **二重には数えません。** BF16 または FP16 の値しか持たない F32 テンソルは `shared_dict` から除外します。AmaFloat はすでに 16 ビット重みとして格納しているためです。同一のテンソルは `compress` が 1 回だけ格納します。その他の dtype はスキップします。

</details>

---

# 🛠️ 第 4 部 · ビルドと修復

<a id="source-builds"></a>

## 🔨 ソースからのビルド

### 🌋 Vulkan

Rust と `glslc` をインストールし、リポジトリのルートで次のコマンドを実行します。

```bash
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan --bin amafloat --bin amafloat-run --bin amafloat-serve
target/release/amafloat doctor
```

### ⚡ CUDA メガカーネル

CUDA ツールキットと、そのバージョンに対応するドライバーをインストールします。Windows の設定や [GTX 10xx / P100](older-gpus.md) 用の専用ビルドを含む [CUDA ビルド手順](serving.md#2-build)を参照してください。CLI とエンジンは既定の feature でビルドします。

```bash
cargo build --release -p amafloat-cli -p amafloat-engine
target/release/amafloat run ./models/my-model
```

### 🦀 mistral.rs

別途用意された [mistral.rs 統合](README.md#mistralrs)は独自の実行ファイルを使います。統合用ワークスペース `mistral.rs-amafloat` で、CUDA あり、Flash Attention なしでビルドします。

```bash
cargo build --release -p mistralrs-cli --bin mistralrs --features cuda
./target/release/mistralrs run --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
./target/release/mistralrs run --cpu --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
```

<a id="troubleshooting"></a>

## 🩹 トラブルシューティング

| 症状 | 対処 |
| :--- | :--- |
| **No matching distribution** | OS と CPU アーキテクチャを確認してください。Linux では `ldd --version` で glibc のバージョンが分かります。それ以外の環境では[ソースからビルド](#source-builds)します |
| **GPU check failed** | `amafloat doctor` を実行し、Vulkan ドライバーを確認してください。PyPI の wheel は NVIDIA GPU でも Vulkan を使います。`--backend` で選べるのは、インストール済みエンジンに組み込まれたバックエンドだけです |
| **メモリ不足** | `amafloat run owner/model --ctx 1024` か、より小さいモデルを試してください。CUDA ビルドなら[第 2 部](#fit-a-bigger-model)を参照 |
| **コンテキストが満杯** | `/clear` を使うか、メモリに余裕があれば `--ctx` を増やします。同じフラグが `serve` と `benchmark` でも使えます |
| **実行ファイルがない** | 3 つの実行ファイルを同じ場所に置いてください。pip でインストールした場合は、パッケージを入れた環境を有効化します |

その他の問題は、完全な出力を添えて [issue を作成](https://github.com/AmaLS367/AmaFloat/issues/new/choose)してください。

---

⬅️ [概要](README.md) · [🌐 すべての言語](../README.md) · [サーバー](serving.md) ➡️
