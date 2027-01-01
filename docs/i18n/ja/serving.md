🌐 [English](../../../docs/serving.md) · [Русский](../ru/serving.md) · [简体中文](../zh-CN/serving.md) · **日本語** · [한국어](../ko/serving.md) · [Español](../es/serving.md) · [Português (Brasil)](../pt-BR/serving.md) · [Français](../fr/serving.md) · [Deutsch](../de/serving.md) · [Italiano](../it/serving.md) · [Türkçe](../tr/serving.md)

[概要](README.md) · [コマンドライン](cli.md) · **サーバー** · [拡散モデル](diffusion.md) · [ComfyUI](comfyui.md) · [古い GPU](older-gpus.md) · [隠れた量子化](hidden-quantization.md) · [任意ビット幅と 8 ビット](varbit-and-8bit.md) · [モデルのベンチマーク](model-benchmarks.md) · [コミュニティのベンチマーク](community-benchmarks.md)

> このページは翻訳です。[英語の原文](../../serving.md)と食い違う場合は、原文が正となります。

---

# 🛰️ OpenAI、Ollama、Anthropic の API で AmaFloat モデルを提供する

`amafloat-serve` は AmaFloat エンジン（CUDA メガカーネル、Vulkan、Metal）でモデルを動かし、HTTP で 3 つの API を同時に提供します：OpenAI（`/v1/chat/completions`）、Ollama（`/api/chat`）、Anthropic（`/v1/messages`）。そのいずれかを話すクライアントなら何でも使えます：Unsloth Studio、Open WebUI、Python パッケージの `openai`、`ollama`、`anthropic`、`curl` など。

> [!NOTE]
> 重みは VRAM 内で可逆圧縮されたままです（`--hz`）。出力は BF16 とビット単位で同じで、メモリは約 2/3 です。

- 📋 [1. 要件](#1-requirements)
- 🔨 [2. ビルド](#2-build)
- 📥 [3. モデルを入手する](#3-get-a-model)
- 🚀 [4. サーバーを起動する](#4-start-the-server)
- ✅ [5. 動作を確認する](#5-check-that-it-works)
- 🦥 [6. Unsloth Studio を接続する](#6-connect-unsloth-studio)
- 🔌 [7. その他のクライアント](#7-other-clients)
- 🌐 [8. 別のマシンからアクセスする](#8-access-from-another-machine)
- 📖 [9. API リファレンス](#9-api-reference)
- ⚠️ [10. 制限事項](#10-limitations)
- 🛠️ [11. トラブルシューティング](#11-troubleshooting)

<a id="1-requirements"></a>

## 📋 1. 要件

**最短の方法（CUDA ツールキットも Rust も不要）:** PyPI パッケージをインストールするか（`pip install amafloat`）、[GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) から ZIP をダウンロードし（Windows x64 と Linux x86-64 glibc 2.39+、AMD / Intel / NVIDIA の Vulkan 1.2 ドライバー、`curl`）、`amafloat serve owner/model` を実行します。[CLI ガイド](cli.md)を参照してください。

**ソースからのビルドの場合**（CUDA メガカーネル、`--mtp`、macOS の Metal に必要）：

- **CUDA (NVIDIA):** Turing 以降（`sm_75+`：T4、RTX 20xx–50xx、A10、A100、L4、H100 など）、CUDA ツールキット（12.x または 13.x）と対応ドライバー（`nvidia-smi`）、Linux または Windows。GTX 10xx と P100 は[古い NVIDIA GPU](older-gpus.md)を参照。
- **Vulkan (AMD / Intel / NVIDIA):** Vulkan 1.2 ドライバーと `glslc`（shaderc / Vulkan SDK）。
- **Metal (Apple Silicon):** Metal 3 対応の macOS、`glslc`、`spirv-cross`（`brew install shaderc spirv-cross`。Apple のハードウェアではまだ実行していません）。
- **CPU / Mock のみ:** GPU ツールキットは不要（`--no-default-features`）。
- **Rust:** [rustup](https://rustup.rs) でインストールします。

<a id="2-build"></a>

## 🔨 2. ビルド

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
cargo build --release -p amafloat-cli -p amafloat-engine                                              # CUDA (default)
# Or without CUDA:
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan  # Vulkan
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/metal   # Metal (macOS)
```

`target/release/` に 3 つの実行ファイルができます：

| 実行ファイル | 用途 |
| :--- | :--- |
| `amafloat` | チャット、モデルのダウンロード、サーバーの起動、`.safetensors` から `.amaf` への圧縮（[ガイド](cli.md)） |
| `amafloat-run` | コマンドラインから 1 つのプロンプトを実行（速度、VRAM、パープレキシティ） |
| `amafloat-serve` | サーバー（OpenAI、Ollama、Anthropic の API） |

CUDA ツールキットは `CUDA_ROOT`、`CUDA_PATH`、`CUDA_HOME`、`PATH`、または標準のパスから自動検出されます（`.cargo/config.toml` は `CUDA_COMPUTE_CAP` と `CUDARC_CUDA_VERSION` だけを設定します）。CUDA 13+ の Windows では、Visual Studio x64 Native Tools プロンプト（`vcvars64.bat`）で `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"`（`candle-kernels` に必要）を設定してビルドします。`cargo run` を使わずに `.exe` を直接実行する場合は、`<CUDA>\bin\x64` を `PATH` に追加してください。

**GTX 10xx または P100 ですか？** CUDA 12 での専用ビルドが必要です：[古い NVIDIA GPU](older-gpus.md)を参照。

初回のビルドには時間がかかります。大半は candle の CUDA カーネルのコンパイルです。2 コアのマシンでは約 25 分です。

<a id="3-get-a-model"></a>

## 📥 3. モデルを入手する

**方法 A：既製のモデル。** Hugging Face の [AmaFloat コレクション](https://hf.co/collections/AmaLS367/amafloat)には、`.amaf` に圧縮済みで設定とトークナイザー付きのモデルがあります：

```bash
pip install -U "huggingface_hub[hf_xet]"
hf download AmaLS367/Qwen3.5-0.8B-AmaFloat --local-dir models/Qwen3.5-0.8B-AmaFloat
```

- `AmaLS367/SmolLM2-360M-Instruct-AmaFloat`
- `AmaLS367/Qwen2.5-0.5B-Instruct-AmaFloat`
- `AmaLS367/Qwen3-0.6B-AmaFloat`
- `AmaLS367/Qwen3.5-0.8B-AmaFloat`
- `AmaLS367/LFM3-1.7B-AmaFloat`
- `AmaLS367/gemma-4-E2B-it-AmaFloat`
- `AmaLS367/Nanbeige4.3-3B-AmaFloat`
- `AmaLS367/Phi-4-mini-instruct-AmaFloat`
- `AmaLS367/Phi-3.5-mini-instruct-AmaFloat`
- `AmaLS367/Qwen2.5-7B-Instruct-AmaFloat`
- `AmaLS367/Qwen3-8B-AmaFloat`
- `AmaLS367/Qwen3.5-9B-AmaFloat`
- `AmaLS367/SenseNova-Loop-9B-AmaFloat`（AmaFloat 0.3.0 が必要）
- `AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat`（CUDA でソースからビルドした AmaFloat 0.3.0 が必要）
- `AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat`（VRAM 約 38 GB）
- `AmaLS367/Qwen4-35B-A3B-AmaFloat`（MoE、76 GB：VRAM に入らないエキスパートはホスト RAM から実行）

`--hz` では重みは BF16 サイズの約 2/3、10 億パラメータあたりおよそ 1.35 GB の VRAM を使います。KV キャッシュとバッファ用にさらに約 1 GB を空けてください。Qwen4-35B-A3B は例外で、全エキスパートをホスト RAM に置くと VRAM は 4129 MiB と CUDA コンテキスト分になり、入らないエキスパートはホスト RAM が保持します（最大 44920 MiB、[model-benchmarks.md](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram) を参照）。

**方法 B：自分でモデルを圧縮する。** 元の BF16 モデルをダウンロードし、重みを圧縮します：

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir models/qwen3.5-0.8B
./target/release/amafloat compress models/qwen3.5-0.8B models/qwen3.5-0.8B-amaf
# Optional bit-exact check, one shard at a time:
./target/release/amafloat verify models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors \
    models/qwen3.5-0.8B-amaf/model.safetensors-00001-of-00001.amaf
```

ディレクトリは `.amaf` シャードのディレクトリに圧縮され、`.safetensors` ファイルごとに 1 つできます。元のディレクトリは残してください。サーバーはそこから `config.json`、`tokenizer.json`、チャットテンプレートを読みます。

**対応アーキテクチャ:** Qwen3.5、SenseNova-Loop、Qwen4 MoE、Dory 2.0（CUDA のみ）、Muse Glimmer 1.5、および Llama 系モデル（Llama、Mistral、Qwen2/2.5、Qwen3、K2 Horizon、Phi-3 / Phi-3.5 / Phi-4-mini、LFM3、Gemma 4、Nanbeige 4.3）。重みは BF16 でなければなりません。

<a id="4-start-the-server"></a>

## 🚀 4. サーバーを起動する

```bash
# Option A (the downloaded directory has both the .amaf files and the config)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat \
    --weights models/Qwen3.5-0.8B-AmaFloat --hz

# Option B (config from the original directory, weights from the compressed one)
./target/release/amafloat-serve --model models/qwen3.5-0.8B \
    --weights models/qwen3.5-0.8B-amaf --hz
```

準備ができると次のように表示されます：

```
megakernel: 32 blocks, 121 ops, context 8192
load: 4.73s
chat template: tokenizer_config.json
listening on http://127.0.0.1:8080/v1
```

これでサーバーは `http://127.0.0.1:8080/v1` で待ち受けています。リクエストごとに、プリフィルとデコードの速度を 1 行で表示します。

<a id="options"></a>

### オプション

| オプション | 既定値 | 意味 |
| :--- | :--- | :--- |
| `--model <dir>` | 必須 | `config.json`、`tokenizer.json`、トークナイザー設定のあるディレクトリ |
| `--weights <path>...` | モデルの `*.safetensors` | `.amaf` ファイル、または `.amaf` シャードのディレクトリ |
| `--hz` | オフ | 重みを VRAM 内で圧縮したまま保持（推奨）。指定しないと重みは VRAM 内で BF16 になります |
| `--kvz` | オフ | 可逆圧縮 KV キャッシュ（KV の VRAM が `~0.77–0.81×`）。Llama 系、LFM3、Qwen3.5、SenseNova-Loop、Gemma 4、Muse Glimmer、Qwen4 に対応、Dory 2.0 は不可 |
| `--spec` | オフ | プロンプト検索のドラフトによる投機的デコード。貪欲法とサンプリングのリクエスト、構造化出力、logprobs に対応（CUDA メガカーネル。Vulkan は attention のみの Llama 系モデルと `--kvz` なしの Qwen4。同じ seed なら未使用時と同じ出力） |
| `--mtp` | オフ | Qwen3.5 と SenseNova-Loop のみ（CUDA メガカーネル、`--spec` を含む、`--kvz` と併用不可）：`mtp.*` ヘッドでドラフト |
| `--dflash <dir>` | オフ | DFlash 2 ドラフトモデル（`config.json` + `.amaf` または `.safetensors`）。Nanbeige 4.3 などの Llama 系ターゲットと、単一 GPU の Muse Glimmer / Qwen4 向け（CUDA メガカーネルまたは Vulkan、`--spec` を含む、`--kvz` / `--mtp` と併用不可） |
| `--assistant <dir>` | オフ | Google の Gemma 4 アシスタント（`google/gemma-4-E2B-it-assistant` / `-E4B-`）を、対応する Gemma 4 のドラフトモデルとして使用（1 GPU の CUDA メガカーネル、`--spec` を含む、`--kvz` / `--bit-split` / `--parallel` とは併用不可） |
| `--backend <api>` | `cuda`（ビルドに含まれる場合）、なければ `metal` / `vulkan` | GPU バックエンド：`cuda`、`vulkan`、`metal` または [`opengl`](older-gpus.md#opengl)（Linux、非常に古い GPU） |
| `--device <n>` | 最初のディスクリート GPU | Vulkan のデバイス番号（`gpu-bench list` の順、または `AMAF_VK_DEVICE`） |
| `--engine <name>` | `fast` | `fast`、`candle`（`--cpu` での CPU リファレンス）、`mock`（[GPU なしのクライアントテスト](#mock-engine)） |
| `--ctx <n>` | 4096 | Llama 系と Qwen4 のモデルのコンテキスト長（KV キャッシュ）。Qwen3.5 は常に 8192 |
| `--host <addr>` | `127.0.0.1` | 待ち受けるアドレス。`0.0.0.0` ですべてのインターフェース |
| `--port <n>` | `8080` | ポート |
| `--alias <name>` | ディレクトリ名 | `/v1/models` が返すモデル ID |
| `--api-key <key>` | なし | `Authorization: Bearer <key>`（または `x-api-key: <key>`）を必須にする。複数のキーを受け付けるには、繰り返すかカンマで区切ります。`AMAFLOAT_API_KEY` も使えます |
| `--cors-origin <url>` | 任意のオリジン | CORS で許可するブラウザのオリジン。例：`http://localhost:3000`。複数指定するには繰り返します |
| `--parallel <n>` | 1 | 同時に生成するリクエスト数（1–4）、[リクエストの処理方法](#conversation-cache)を参照。それぞれが VRAM に `--ctx` トークン分の KV キャッシュを持ちます |
| `--max-queue <n>` | 64 | モデル待ちのリクエストがこの数を超えると、`Retry-After` 付きの `503` を返します（0：無制限） |
| `--rate-limit <n>` | オフ | クライアント IP ごとの 1 分あたりのリクエスト数。超えると `Retry-After` 付きの `429` を返します。`/health` と `/metrics` は対象外です |
| `--no-access-log` | オフ | HTTP リクエストごとの 1 行表示（クライアント、メソッド、パス、ステータス、時間）をやめる |
| `--config <file>` | なし | TOML または JSON ファイルからオプションを読む（[後述](#config-file)） |
| `--chat-template-kwargs <json>` | `{}` | チャットテンプレート変数の既定値。例：`'{"enable_thinking": true}'` |
| `--reasoning-format <fmt>` | `deepseek` | `deepseek`：思考は `reasoning_content` に入る。`none`：`content` に残る |
| `--cache-slots <n>` | 8 | ホスト RAM に保持する以前の会話（[会話キャッシュ](#conversation-cache)）。0 で無効 |
| `--cache-ram <MiB>` | 4096 | それらの会話に使うホスト RAM |
| `--cachez` | オフ | RAM の約 ⅔ に可逆圧縮する（[会話キャッシュ](#conversation-cache)） |
| `--gpus <ids>` | 単一 GPU | CUDA：層を複数の GPU に分割。例：`0,1`。`--gpu-layers 10,18` で GPU ごとの層数を指定（[詳細](cli.md#several-gpus)） |
| `--variant <name=path>` | なし | LFM3、CUDA：モデルの編集済みコピーも並べて提供（[モデルのバリアント](#model-variants)） |
| `--offload [N]` | オフ | 密モデル、CUDA：最後の N 層をホスト RAM に置く。数字がなければ、VRAM に入らない分だけ（[詳細](cli.md#models-larger-than-vram)） |
| `--offload-mode <mode>` | `pcie` | `pcie`：GPU が PCIe 経由で読む。`cpu` / `cpu-hz`：CPU が BF16 / 圧縮重みで計算 |
| `--bit-split [MODE]` | オフ | 密モデル（Qwen4 MoE は不可）、CUDA：BF16 重みの約 44 %（`grid` で 34 %）を VRAM に、残りのビットをホスト RAM に置き、回答は BF16 と同じ。`--hz` や `--spec` と併用不可（[詳細](cli.md#half-the-vram-for-the-weights---bit-split)） |
| `--expert-vram <MiB>` | 空き VRAM | Qwen4 のみ：ルーティングエキスパート用の VRAM。残りはホスト RAM に置かれます |
| `--expert-cache` | オフ | Qwen4 のみ：最もよく使うエキスパートをエキスパート用 VRAM に移す（24 GB の予算でデコード ×2.6）。CUDA では各エキスパートが VRAM かホスト RAM に 1 つだけ保持され、Vulkan / Metal ではホスト RAM がすべてを保持します |
| `--reserve <MiB>` | 1024 | Qwen4 のみ：エキスパートを配置するとき空けておく VRAM |
| `--kv-host` | オフ | Qwen4 のみ：KV キャッシュをホスト RAM に置く（長いコンテキスト） |

<a id="model-variants"></a>

### モデルのバリアント

`--variant NAME=PATH`（繰り返し可）は、モデルの編集済みコピーを並べて提供します。`PATH` は差分の `.amaf`（`amafloat compress --base`）、通常の重み（`.amaf` / `.safetensors`）、またはそれらのディレクトリです。ベースと等しいテンソルは VRAM で共有されます。

```bash
amafloat-serve --model models/lfm3-1.7b --hz --variant heretic=heretic.amaf
```

`model` が `heretic` のリクエストはその重みで実行され、それ以外の名前はベースを使います。`/v1/models` と `/api/tags` は両方を一覧に出します。切り替えは数十ミリ秒で、各モデルは会話キャッシュに独自のエントリを持ちます。CUDA メガカーネル上の LFM3 のみで、`--parallel`、`--spec`、`--kvz`、`--mtp`、`--dflash`、`--gpus` とは併用できません。

<a id="config-file"></a>

### 設定ファイル

すべてのオプションは TOML（または `.json`）ファイルでも指定できます。キーはオプションの長い名前で、リストはオプションの繰り返しになります。コマンドラインのオプションがファイルより優先されます。

```toml
# serve.toml
model = "models/qwen3.5-0.8B"
weights = ["qwen.amaf"]
hz = true
host = "0.0.0.0"
port = 8080
api_key = ["key-for-studio", "key-for-webui"]
rate_limit = 120
chat_template_kwargs = { enable_thinking = true }
```

```bash
./target/release/amafloat-serve --config serve.toml
./target/release/amafloat-serve --config serve.toml --port 8081   # same, another port
```

### 停止

`Ctrl-C` または `SIGTERM`（`systemctl stop`、`docker stop`）で新しい接続の受け付けを止め、ストリームを含む処理中のリクエストを最後まで完了させます。もう一度 `Ctrl-C` を押すと即座に終了します。

### 例

```bash
# Qwen3 8B with a 16k context
./target/release/amafloat-serve --model models/Qwen3-8B-AmaFloat --weights models/Qwen3-8B-AmaFloat \
    --hz --ctx 16384

# Thinking on by default (Qwen3, Qwen3.5)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat --weights models/Qwen3.5-0.8B-AmaFloat \
    --hz --chat-template-kwargs '{"enable_thinking": true}'

# Qwen4 MoE larger than VRAM: the experts that do not fit stay in host RAM
./target/release/amafloat-serve --model models/Qwen4-35B-A3B-AmaFloat --weights models/Qwen4-35B-A3B-AmaFloat \
    --hz --ctx 32768
```

<a id="5-check-that-it-works"></a>

## ✅ 5. 動作を確認する

```bash
curl http://127.0.0.1:8080/health
# {"status":"ok"}

curl http://127.0.0.1:8080/v1/models

curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "temperature": 0
}'
```

`"stream": true` を加えると、回答をトークンごとに受け取れます（Server-Sent Events）。

<a id="6-connect-unsloth-studio"></a>

## 🦥 6. Unsloth Studio を接続する

Linux 上の Unsloth Studio 2026.12.5 でテスト済みです。

**1. Studio をインストールして起動する。** 詳細は [Unsloth のドキュメント](https://unsloth.ai/docs/get-started/install/linux)を参照してください。

```bash
curl -fsSL https://unsloth.ai/install.sh | sh
unsloth studio -p 8888
```

Studio を AmaFloat とのチャットだけに使うなら、数 GB ある PyTorch を省略できます：`curl -fsSL https://unsloth.ai/install.sh | UNSLOTH_NO_TORCH=1 sh`。その場合、Studio での学習は使えません。

`http://127.0.0.1:8888` を開き、初回起動時にパスワードを作成します。

**2. `amafloat-serve` を起動する。** [セクション 4](#4-start-the-server) の手順で、ポート 8080（または Studio 以外の任意のポート）を使います。

**3. 接続を追加する。**

1. Studio で **Settings**（左下の歯車アイコン）→ **Connections** を開きます。
2. **Add a connection** で **Custom** を選びます。
3. 次のように入力します：
   - **Connection name**：`AmaFloat`（任意の名前）。
   - **API type**：`OpenAI Chat Completions`（既定）。
   - **Base URL**：`http://127.0.0.1:8080/v1`。
   - **API key**：サーバーを `--api-key` 付きで起動していなければ空欄のまま。
4. **Load available models** をクリックします。Studio が `/v1/models` を読み、モデルにチェックを入れます。
5. **Add connection** をクリックします。接続が **Connected** と表示されます。

**4. チャットする。** Settings を閉じ、メッセージ欄のモデル選択（**Select model**）をクリックし、**AmaFloat** タブを開いてモデルを選びます。Studio のサンプリング設定（temperature、top-p、top-k、min-p、ペナルティ、最大トークン数）はサーバーに渡されます。

Studio の **Search** と **Tools** のボタンはツール呼び出しを使います。サーバーは Qwen、Gemma 4、Muse Glimmer のモデルでこれに対応します（[ツール呼び出し](#tool-calls)を参照）。

<a id="7-other-clients"></a>

## 🔌 7. その他のクライアント

OpenAI 互換のクライアントには次の設定を使います：

| 設定 | 値 |
| :--- | :--- |
| Base URL | `http://127.0.0.1:8080/v1` |
| API key | `--api-key` のキー。`--api-key` なしなら任意の文字列（無視されます） |
| モデル | `/v1/models` の ID（ディレクトリ名、または `--alias`） |

**テスト済みのクライアント。** 以下の各クライアントは、2026-12-09 に Qwen3.5-0.8B とここに示す手順で、`amafloat-serve` に対して確認しました：

| クライアント | バージョン | 確認した内容 |
| :--- | :--- | :--- |
| Unsloth Studio | 2026.12.5 | 接続テスト、モデル一覧、履歴付きチャット、ストリーミング |
| Open WebUI | 0.14.0 (Docker) | API キー付きの接続確認、チャット、ストリーミング、チャットのタイトルと追加質問 |
| SillyTavern | 1.19.1 | 接続、モデル一覧、チャット、ストリーミング |
| LibreChat | 0.8.9 (Docker) | カスタムエンドポイント、モデル一覧、チャット、チャットのタイトル |
| Continue | CLI 1.5.47 | ヘッドレスモードでの回答（`cn -p`） |
| `openai` (Python) | 3.66.0 | `models.list`、チャット、ストリーミング |
| LangChain (`langchain-openai`) | 1.8.8 | `invoke`, `stream` |

その他の OpenAI 互換クライアントも同じ設定で動くはずですが、テストはしていません。

### Python（`openai` パッケージ）

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
model = client.models.list().data[0].id

stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Write a haiku about rivers."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### LangChain

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none", model="qwen3.5-0.8B")
print(llm.invoke("What is the capital of Italy?").content)
for chunk in llm.stream("Count from 1 to 5."):
    print(chunk.content, end="", flush=True)
```

<a id="open-webui"></a>

### Open WebUI

Open WebUI は通常 Docker で動きます。コンテナ内の `127.0.0.1` はコンテナ自身なので、ホスト上のサーバーに到達する手段が必要です。

**Linux（テスト済み）:** コンテナをホストのネットワークで動かします。すると `127.0.0.1` がホストを指し、サーバーは `127.0.0.1` だけで待ち受けたままで済みます。8080 は `amafloat-serve` が使っているため、Open WebUI 自体のポートは 3000 に移します：

```bash
docker run -d --name open-webui --network host -e PORT=3000 \
    -v open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main
```

`http://127.0.0.1:3000` を開き、次の操作をします：

1. **Settings** → **Connections** を開きます（管理者セクション）。
2. **+**（**Add Connection**）→ **OpenAI-Compatible (Chat Completions)** をクリックします。
3. **URL** を `http://127.0.0.1:8080/v1` にします。**Auth** は **Bearer** のまま、API キーを入力します（サーバーに `--api-key` がなければ任意の文字列）。
4. **Verify Connection** をクリックします。Open WebUI に "Server connection verified" と表示されます。
5. **Save** をクリックします。新しいチャットのモデル選択にモデルが現れます。

**macOS と Windows（Docker Desktop）:** Open WebUI の通常の `-p 3000:8080` のまま、URL に `http://host.docker.internal:8080/v1` を使います。Linux でも、`--add-host=host.docker.internal:host-gateway` とサーバーの `--host 0.0.0.0` で動きますが、ファイアウォールが Docker ブリッジを遮断している場合は除きます。`ufw` は既定で遮断します。その場合は接続確認がタイムアウトするので、上のように `--network host` を使ってください。

### SillyTavern

1. プラグのアイコン（**API Connections**）をクリックします。
2. **API**：**Chat Completion**。
3. **Chat Completion Source**：**Custom (OpenAI-compatible)**。
4. **Custom Endpoint (Base URL)**：`http://127.0.0.1:8080/v1`。サーバーがキーを使う場合は **Custom API Key** に入力します。
5. **Connect** をクリックします。状態が **Valid** になり、**Available Models** にモデルが表示されます。

SillyTavern は会話の途中でシステムメッセージを送ります。Qwen3.5 など一部のチャットテンプレートは、先頭のシステムメッセージしか受け付けません。テンプレートがメッセージを拒否した場合、サーバーは受け付けられる位置に移してプロンプトを再度レンダリングします（[セクション 9](#9-api-reference) を参照）。

### LibreChat

`librechat.yaml` にカスタムエンドポイントを追加します：

```yaml
endpoints:
  custom:
    - name: 'AmaFloat'
      apiKey: 'none'          # or the key from --api-key
      baseURL: 'http://127.0.0.1:8080/v1'
      models:
        default: ['qwen3.5-0.8B']
        fetch: true           # read the model list from /v1/models
      titleConvo: true
      titleModel: 'current_model'
```

LibreChat を再起動し、モデルメニューで **AmaFloat** → モデルを選びます。

LibreChat の Docker 構成では API がコンテナで動くため、`127.0.0.1` には Open WebUI と同じ問題があります。Linux で、`api` サービスをホストネットワークに置き、次の `docker-compose.override.yml` を使ってテストしました：

```yaml
services:
  api:
    network_mode: host
    ports: !reset []
    extra_hosts: !reset []
    environment:
      - MONGO_URI=mongodb://127.0.0.1:27017/LibreChat
      - MEILI_HOST=http://127.0.0.1:7700
    volumes:
      - type: bind
        source: ./librechat.yaml
        target: /app/librechat.yaml
  mongodb:
    ports: ["127.0.0.1:27017:27017"]
  meilisearch:
    ports: ["127.0.0.1:7700:7700"]
```

Docker Desktop では代わりに `baseURL: 'http://host.docker.internal:8080/v1'` を使います。

### Continue

Continue の `config.yaml`（`~/.continue/config.yaml`）にモデルを書きます：

```yaml
name: amafloat
version: 0.0.1
schema: v1
models:
  - name: AmaFloat
    provider: openai
    model: qwen3.5-0.8B
    apiBase: http://127.0.0.1:8080/v1
    apiKey: none
    roles: [chat, edit, apply]
```

Continue CLI（`cn -p "..." --config config.yaml`）でテストしました。VS Code と JetBrains の拡張も同じ `config.yaml` を読みますが、テストはしていません。エージェントモードでは、[ツール呼び出し](#tool-calls)に挙げたモデルならツールを呼び出せます。

<a id="8-access-from-another-machine"></a>

## 🌐 8. 別のマシンからアクセスする

既定では、サーバーは同じマシンからの接続だけを受け付けます。方法は 2 つあります：

- **SSH トンネル**（推奨）：クライアント側のマシンで `ssh -N -L 8080:127.0.0.1:8080 user@gpu-host` を実行し、そこで `http://127.0.0.1:8080/v1` を使います。
- **ネットワークで待ち受ける:** `--host 0.0.0.0 --api-key <secret>` とし、そのキーで `http://<gpu-host>:8080/v1` に接続します。サーバーは平文の HTTP で通信します。信頼できるネットワークでのみ使うか、前段に TLS リバースプロキシを置いてください。

<a id="9-api-reference"></a>

## 📖 9. API リファレンス

| メソッド | パス | 説明 |
| :--- | :--- | :--- |
| `GET` | `/health` | モデルのロード後に `{"status":"ok"}` |
| `GET` | `/v1/models` | モデルとその `--variant` コピー。`meta.n_ctx` がコンテキスト長 |
| `POST` | `/v1/chat/completions` | チャット。SSE には `stream` |
| `POST` | `/v1/completions` | 生テキストの補完。SSE には `stream` |
| `POST` | `/v1/audio/speech` | 音声合成（モデルが音声モデルの場合、[ドキュメント](speech.md)） |
| `POST` | `/apply-template` | `{"prompt": ...}` を返す：モデルが見るチャットプロンプト |
| `POST` | `/tokenize` | `{"content": ..., "with_pieces": bool}` → `{"tokens": [...]}` |
| `POST` | `/detokenize` | `{"tokens": [...]}` → `{"content": ...}` |
| `GET` | `/metrics` | Prometheus カウンター：リクエスト、トークン、時間、キュー、キャッシュ |
| `POST` | `/v1/messages` | Anthropic Messages API（[後述](#anthropic-api)） |
| `POST` | `/v1/messages/count_tokens` | Anthropic：プロンプトの長さ |
| `GET` / `POST` | `/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `/api/chat`, `/api/generate` | Ollama API（[後述](#ollama-api)） |

**対応するリクエストフィールド（OpenAI）:** `messages`、`prompt`、`max_tokens` / `max_completion_tokens`、`temperature`、`top_p`、`top_k`、`min_p`、`repetition_penalty`、`presence_penalty`、`frequency_penalty`、`seed`、`stop`（文字列またはリスト）、`stream`、`stream_options.include_usage`、`chat_template_kwargs`、`tools`、`tool_choice`、`response_format`、`n`（最大 16）、`logprobs`、`top_logprobs`（最大 20）、`logit_bias`、`echo`（`/v1/completions`）、および OpenAI にない 2 つのフィールド：`json_schema`（llama.cpp と同じスキーマ）と `grammar`（llguidance 方言の [Lark 文法](https://github.com/guidance-ai/llguidance/blob/main/docs/syntax.md)）。その他のフィールドは無視されます。

- **`n`:** 候補は `seed`、`seed + 1`、… のシードで順番に生成されます。プロンプトの処理は 1 回だけです。
- **`logprobs`:** モデル自身の分布の対数確率（サンプリング設定、`logit_bias`、制約を適用する前）。`/v1/completions` では旧 API と同じ `logprobs: <k>` を受け付けます。
- **`echo`**（`/v1/completions`）：テキストがプロンプトから始まります。`logprobs` を付けるとプロンプトのトークンにも対数確率が付き（最初の 1 つは `null`）、`max_tokens: 0` ならそれだけを返します。つまりパープレキシティの評価器になります。このときプロンプトは `amafloat-run --ppl` と同様に空のキャッシュから 1 トークンずつ入力されるため、両者のパープレキシティは一致します（Qwen3-0.6B `--hz`、WikiText-2 `wiki.test.raw`、1023 トークン：どちらも `12.5496`）。
- **`logit_bias`:** `{"<token id>": bias}` をロジットに加算します。`-100` でトークンを禁止します。ID は `/tokenize` で分かります。

- **サンプリングの既定値**はモデルの `generation_config.json` から取ります。`temperature: 0` は貪欲デコードです。
- **`max_tokens`** の既定値は、チャットではコンテキストの残り、`/v1/completions` では 16 です（OpenAI API と同じ）。
- **チャットテンプレート:** モデル自身の Jinja テンプレート（`chat_template.jinja`、または `tokenizer_config.json` 内の `chat_template`）を `transformers` と同じようにレンダリングします。テンプレートのないモデルは、特殊トークンに応じて ChatML または Llama 3 を使います。
- **思考モデル**（Qwen3、Qwen3.5、Qwen4）はテンプレートの既定に従います：Qwen3.5 では思考がオフ、Qwen3 ではオンです。`"chat_template_kwargs": {"enable_thinking": true}` でリクエストごとに切り替えられます。サーバーを `--reasoning-format none` で起動していない限り、思考のテキストは `content` とは別に `reasoning_content` で返されます。
- **メッセージの内容**は文字列か、`{"type": "text"}` パーツのリストです。`developer` ロールは `system` として扱います。
- **厳格なテンプレート:** チャットテンプレートがメッセージを拒否した場合、サーバーは並べ替えて再度レンダリングします。先頭のシステムメッセージは 1 つにまとめ、後のシステムメッセージはユーザーメッセージにし、同じロールが連続するメッセージは結合します。ユーザーメッセージが残らなければ、システムメッセージをユーザーメッセージにします。それでも失敗した場合にだけ、テンプレートのエラー（400）を返します。
- **`finish_reason`** は `stop`（シーケンスの終わり、停止文字列、文法の終わり）、`length`（`max_tokens` に達したか、コンテキストが満杯）、`tool_calls` のいずれかです。
- **エラー**は OpenAI 形式です：`{"error": {"message": ..., "type": "invalid_request_error", "code": 400}}`。

<a id="tool-calls"></a>

### 🧰 ツール呼び出し

`tools` を含むリクエストでは、モデルのチャットテンプレートがツールをプロンプトに書き込みます。モデルがツールを呼び出すと、レスポンスには OpenAI 形式の `tool_calls` と `finish_reason: "tool_calls"` が入ります。OpenAI API と同様に、結果を `tool` メッセージとして送り返してください。

| 呼び出し形式 | モデル |
| :--- | :--- |
| `<tool_call>{"name": ..., "arguments": ...}</tool_call>` | Qwen2.5, Qwen3 |
| `<tool_call><function=...><parameter=...>` | Qwen3.5, Qwen4 |
| `<\|tool_call>call:name{...}<tool_call\|>` | Gemma 4 |
| `<atem:function_calls><atem:invoke name="...">` | Muse Glimmer 1.5 |

- **ストリーミング:** 呼び出しの前のテキストは通常どおりストリームされます。呼び出し自体は、モデルが書き終えた時点で、`arguments` 文字列全体を含む 1 つのチャンクとして届きます。
- **`tool_choice`:** `"auto"`（既定）ではモデルが判断し、形式の崩れた呼び出しは通常の `content` として返されます。`"required"` または `{"type": "function", "function": {"name": ...}}` は、文法によって回答を必ず呼び出しにします：JSON 形式では引数がツールのスキーマに従い、その他の形式では文法が固定するのは関数名と呼び出しの構造で、引数の型は固定しません。`"none"` ではツールをプロンプトに入れません。
- その他のモデル（SmolLM2、チャットテンプレートのない LFM3 など）では、テンプレートが対応している場合だけツールがプロンプトに入り、呼び出しはテキストとして返ります。

> [!TIP]
> Qwen3-0.6B、Qwen3.5-0.8B、Gemma 4 E2B で、呼び出し、ツールの結果、最終回答の流れを、ストリーミングの有無の両方でテストしました。

<a id="structured-output"></a>

### 🧩 構造化出力

`response_format` は回答を有効な JSON にします：

```json
{"response_format": {"type": "json_object"}}
{"response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {
  "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
  "required": ["name", "age"]}}}}
```

サーバーはスキーマが許さないトークンをすべてマスクします（[llguidance](https://github.com/guidance-ai/llguidance)）。思考モデルは先に思考し、制約は `</think>` の後から始まります。`/v1/completions`、Ollama の `format`、`grammar` フィールドでも同じです。

> [!TIP]
> フィールドはプロンプトでもモデルに伝えてください。マスクはトークンを取り除くだけです。スキーマが禁じるフィールドを追加したいモデルは、残った選択肢から選び続けます（たとえば数値の桁を増やし続けるなど）。

<a id="ollama-api"></a>

### 🦙 Ollama API

Ollama しか話せないクライアントは `http://127.0.0.1:8080`（`/v1` なし）に接続します。`/api/chat` と `/api/generate` は Ollama と同じく既定で NDJSON をストリームし、`"stream": false` なら 1 つのオブジェクトを返します。対応フィールド：`messages`（`tool_calls`、`tool_name`、`thinking` を含む）、`tools`、`format`（`"json"` またはスキーマ）、`think`、`system`、`raw`、および `options` 内の `temperature`、`top_p`、`top_k`、`min_p`、`num_predict`、`stop`、`seed`、`repeat_penalty`、`presence_penalty`、`frequency_penalty`。`/api/tags`、`/api/ps`、`/api/show` はロード中のモデルを返します。リクエストの `model` フィールドが意味を持つのは [`--variant`](#model-variants) 使用時だけで、それ以外の名前ではロード中のモデルが動きます。

```bash
curl http://127.0.0.1:8080/api/chat -d '{"model": "x", "stream": false,
  "messages": [{"role": "user", "content": "Hi!"}]}'
```

<a id="anthropic-api"></a>

### 🅰️ Anthropic API

`POST /v1/messages` は Anthropic Messages のリクエストを受け付けます：`system`、テキスト・`tool_use`・`tool_result`・`thinking` ブロックを含む `messages`、`tools`（`input_schema`）、`tool_choice`（`auto`、`any`、`tool`、`none`）、`thinking`（`enabled` / `disabled`：テンプレートの `enable_thinking`）、`max_tokens`、`stop_sequences`、`temperature`、`top_p`、`top_k`、`stream`。ストリーミングでは通常のイベント（`message_start`、`content_block_*`、`message_delta`、`message_stop`）を送ります。API キーは `x-api-key` に入れます。思考ブロックの `signature` は空です。

```python
import anthropic
client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="none")
msg = client.messages.create(model="x", max_tokens=512,
                             messages=[{"role": "user", "content": "Hi!"}])
```

<a id="conversation-cache"></a>

### リクエストの処理方法

- **1 件ずつ、または最大 4 件（`--parallel <n>`）。** 既定では、1 つのモデルがリクエストを順番に処理し、残りはキューで待ちます。`--parallel 4` では最大 4 件を同時に生成します：1 ステップで重みを 1 回だけ読み（`--hz` ではデコードも 1 回）、各リクエストに次のトークンを渡します。ステップのロジットは、そのリクエストを単独で実行した場合とビット単位で同一なので、貪欲な回答は隣のリクエストに左右されません。（プロンプト自体の結果は末尾のビットが異なることがあります。下の*プロンプトの速度*を参照。）プロンプトはステップの合間にチャンクで処理されるため、長いプロンプトは他のリクエストを遅くしますが、止めはしません。単独のリクエストは `--spec` 使用時も含めてフルスピードで動きます。代償は VRAM です：`--ctx` トークン分の KV キャッシュが `n` 個（さらに Qwen3.5、Qwen4、Dory 2.0、LFM3 の DeltaNet と畳み込みの状態）。1 GPU の CUDA メガカーネル：全モデル。または `--backend vulkan`：そのエンジンが動かす全モデル。`--mtp`、`--dflash`、`--assistant`、`--gpus` とは併用できません。Metal でも動作しますが、まだ高速化はありません。カーネルがリクエストごとに重みを読むためです。Metal では Qwen4 と、`--parallel` 併用の `--kvz` は未検証です。
  - 🗜️ **`--kvz`:** 全リクエストのキャッシュが 1 つのオーバーフロープールを共有します。終了したリクエストが残した内容は、そのスロットの再利用時に破棄されます。
  - 🪓 **`--bit-split`**（CUDA）: 各リクエストのドラフトをまとめて検証するため、正確な重みは全員分で 1 回だけ PCIe を渡ります。貪欲法の回答は `--bit-split` 単独と同じです。1 リクエストのドラフトはもともと検証を共有するので効果は小さく、Qwen3-0.6B の `grid` で短いリクエスト 6 件が 6.7 秒ではなく 6.4 秒でした（RTX 3050）。
  - 🧩 **Qwen4 MoE:** 密行列は 1 ステップに 1 回、ルーティングされたエキスパートはリクエストごとに 1 回読みます。`--expert-cache` は全リクエストに効きます。`--kv-host` では全リクエストの KV キャッシュがホスト RAM に置かれます。エキスパートの自動配置は追加キャッシュ分の余裕を残します。

  RTX 3050 Laptop で、1 リクエストのステップを 2 件・4 件のステップと比較（中央値 ms。プロンプトは CUDA で 600 トークン、Vulkan で 200）、および合計の高速化：

  | CUDA | 1 リクエスト | 2 リクエスト | 4 リクエスト | 合計 tok/s、2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 8.24 | 9.36 | 11.55 | ×1.8 / ×2.9 |
  | Qwen3-0.6B `--hz` | 7.05 | 8.80 | 13.64 | ×1.6 / ×2.1 |
  | Qwen3.5-0.8B BF16 | 10.05 | 11.00 | 13.76 | ×1.8 / ×2.9 |
  | Qwen3.5-0.8B `--hz` | 8.37 | 10.15 | 14.53 | ×1.6 / ×2.3 |
  | LFM3-1.7B BF16 | 21.31 | 22.00 | 24.88 | ×1.9 / ×3.4 |
  | LFM3-1.7B `--hz` | 17.19 | 20.45 | 27.43 | ×1.7 / ×2.5 |
  | SmolLM2-360M `--hz` | 5.15 | 6.52 | 9.64 | ×1.6 / ×2.1 |
  | Gemma 4 E2B `--hz` | 24.83 | 36.60 | 47.51 | ×1.4 / ×2.1 |

  | Vulkan | 1 リクエスト | 2 リクエスト | 4 リクエスト | 合計 tok/s、2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 9.75 | 12.87 | 15.00 | ×1.5 / ×2.6 |
  | Qwen3-0.6B `--hz` | 9.00 | 12.40 | 14.92 | ×1.5 / ×2.4 |
  | Qwen3.5-0.8B BF16 | 11.63 | 14.71 | 16.84 | ×1.6 / ×2.8 |
  | Qwen3.5-0.8B `--hz` | 10.55 | 14.26 | 17.33 | ×1.5 / ×2.4 |
  | LFM3-1.7B `--hz` | 20.80 | 25.50 | 37.31 | ×1.6 / ×2.2 |
  | Gemma 4 E2B `--hz` | 29.01 | 37.87 | 53.89 | ×1.5 / ×2.2 |

  **数値の読み方。** 1、2 件のリクエストは 2 トークンのステップ、3、4 件は 4 トークンのステップを使います。そのため 3 件目でステップが長くなり、4 件目はほぼ無料です。`--hz` の伸びは BF16 より小さくなります。単独のステップがもともと速く、デコードした重みを各リクエストの入力と掛ける作業はリクエスト数とともに増えるからです。
- **プレフィックスの再利用。** サーバーは処理済みのトークンを保持し、新しいプロンプトでは共通しない部分だけを処理します。アテンションのみのモデル（Llama 系、Qwen2/3、Gemma 4）ではどんな共通プレフィックスも有効なので、回答の再生成や `n` の別候補にかかるプリフィルは 1 トークン分だけです。
- **会話キャッシュ。** 別の会話に切り替えるとき、サーバーはモデルの状態（使用中の KV 行と、DeltaNet・畳み込みの状態）をホスト RAM にコピーします。上限は `--cache-slots` 会話と `--cache-ram` MiB で、最も長く使われていないものから捨てます。会話に戻るときは、再処理せずに状態をコピーし直します。状態を巻き戻せない Qwen3.5、Qwen4、LFM3、Dory 2.0 と、CUDA でスライディングウィンドウアテンションを使うモデル（Gemma 4、Muse Glimmer。約 1 プロンプトチャンク分だけ戻れます、[KV リング](cli.md#kv-rings)）では、サーバーは各会話の末尾、アシスタントのターンの直前の状態も保存します。Qwen3.5 のテンプレートが以前のアシスタントのターンを書き換えても、次のターン、再生成した回答、`n` はすべてそこから始まります。`--kvz` と、Qwen4 では `--expert-cache`、`--kv-host`、`--gpus` とも併用できます。
- **圧縮された会話キャッシュ（`--cachez`）。** 保存した状態の RAM が約 ⅔ になるため、同じ `--cache-ram` に 1.5 倍の会話が入り、復元した会話はビット単位で同じように続きます。圧縮はバックグラウンドのスレッドが行うので、保存のコストは `--cachez` なしの場合と変わりません。展開により、6 コアのノート PC では 1k–3k トークンのチャットの切り替えが 0.02–0.12 s 長くなります。圧縮中のデコードは最大 3 % 遅くなります。まだ圧縮されていない状態が最大 2 つ、`--cache-ram` とは別に場所を取ります。`/metrics` は使用中の RAM を `amafloat_cache_bytes`、`--cachez` なしの場合の量を `amafloat_cache_raw_bytes` として示します。数値：[README](README.md#cachez)。
- **プロンプトの速度。** プロンプトは最大 512 トークン（`--hz` では 1024）のバッチで GEMM として処理され、デコードより何倍も高速です。プロンプトの結果の末尾のビットは、バッチの区切り方に左右されます：空き VRAM（バッチの大きさを決める）と、プロンプトのうちキャッシュ済みだった量です。そのため長い貪欲な回答は、`--parallel` の有無にかかわらず、それまでのリクエストの履歴によって別の方向に進むことがあります。
- **キャンセル。** クライアントが切断すると、生成は止まります。

<a id="mock-engine"></a>

### 🧪 GPU なしでクライアントをテストする（`--engine mock`）

`--engine mock` は重みを読み込まず、GPU も不要です。必要なのはモデルディレクトリの `config.json` と `tokenizer.json` だけです。「モデル」は会話中の最後の `<<reply>>...<</reply>>` 内のテキスト（なければ `Hello from the mock model.`）をトークンごとに返すため、クライアント、エージェントのループ、ツール呼び出しの往復を既知の出力でテストできます。それ以外はすべて本物のサーバーです：チャットテンプレート、ストリーミング、思考の分離、ツール呼び出しの解析、文法、会話キャッシュ。`AMAF_MOCK_TOKEN_MS=50` は各トークンを遅らせます。

```bash
./target/release/amafloat-serve --engine mock --model models/qwen3-0.6b --port 8080
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"<<reply>><think>2+2</think>It is 4.<</reply>>"}]}'
# "content": "It is 4.", "reasoning_content": "2+2"
```

[`scripts/test_serve.py`](../../../scripts/test_serve.py) はこの方法でサーバーを起動し、公式の Python クライアント `openai`、`anthropic`、`ollama` でテストします（チャット、ストリーミング、思考、ツール、ツール選択の強制、JSON スキーマ、logprobs、logit bias、`n`、停止、エラー、キャッシュ、レート制限、キュー制限、グレースフルシャットダウン、設定ファイル、CORS）。所要時間は約 10 秒です：

```bash
cargo build --release -p amafloat-engine --bin amafloat-serve
uv run scripts/test_serve.py            # -k <name> for one test, --model <dir> for another tokenizer
```

> [!TIP]
> マシンに CUDA ツールキットがありませんか？サーバーはなくてもビルドできます。その場合は mock エンジン（と `--cpu` での candle）だけになります。CI はプッシュごとにこの方法でテストを実行します：
>
> ```bash
> cargo build --release -p amafloat-engine --no-default-features --bin amafloat-serve
> ```
>
> `AMAFLOAT_SERVE_BIN=<path>` で `test_serve.py` に別のビルドを使わせます。

<a id="10-limitations"></a>

## ⚠️ 10. 制限事項

- ツール呼び出しは[ツール呼び出し](#tool-calls)に挙げた形式のみです。
- 構造化出力には、バイトレベルまたはバイトフォールバック付きの BPE トークナイザーが必要です（対応モデルはすべて備えています）。
- テキストのみ：画像と音声は扱えません。
- 同時に生成するリクエストは最大 4 件です（`--parallel`）。`--mtp`、`--dflash`、`--assistant`、`--gpus`、および Qwen4 のエキスパートを SSD からストリーミングする場合（`AMAF_Q4_SSD`）は使えず、リクエストは 1 件ずつ処理されます。1 リクエストの `n` 個の候補は順番に生成されます。
- プロンプトの評価（`echo` と `logprobs`）中は、終わるまで他のリクエストが待たされます。
- 投機的デコードは、同時に生成するリクエストが 1 件であれば、貪欲法とサンプリングの両方（temperature、ペナルティ、文法、logit bias、logprobs）に対応します。各トークンは正確な logits からサンプリングされ、ドラフトは引かれたトークンと一致した場合だけ採用されるため、seed が同じなら使っても使わなくても同じ回答になります。temperature が高いほどドラフトは当たりにくくなります。CUDA メガカーネルは `--spec` / `--mtp` / `--dflash`、Vulkan は `--spec` / `--dflash`（attention のみの Llama 系モデル、`--dflash` の Muse Glimmer、Qwen4。`--kvz` なし。RTX 3050 で 4 トークン検証は約 1.4–1.5 ステップ分）。`--dflash` では、RAM キャッシュから復元した会話（巻き戻せないエンジン）は次の新しい会話までドラフトなしでデコードします。
- Metal（`--backend metal`）は CPU エミュレーションと `aarch64-apple-darwin` ビルドで検証済みですが、Apple Silicon の実機ではまだ調整していません。`--engine candle --cpu` は CPU で動きますが、低速なリファレンス実装です。

<a id="11-troubleshooting"></a>

## 🛠️ 11. トラブルシューティング

| 症状 | 原因と対処 |
| :--- | :--- |
| `bind 127.0.0.1:8080` エラー | ポートが使用中です（別の llama-server、Jupyter など）。`--port 8081` を使ってください |
| ロード中の `out of memory` | 重みが VRAM に入りません。`--hz`、より小さい `--ctx`、より小さいモデルを使ってください。Qwen4 では `--expert-vram` を下げます |
| `prompt has N tokens; the context is M` | 会話がコンテキストより長くなっています。`--ctx` を増やすか（Llama 系と Qwen4）、新しいチャットを始めてください |
| Studio："No /models endpoint at this URL" | base URL は `/v1` で終わる必要があります。例：`http://127.0.0.1:8080/v1` |
| Docker 内のクライアントが接続できない、または接続確認がタイムアウトする | コンテナ内の `127.0.0.1` はコンテナ自身です。Linux では `--network host` で実行し、Docker Desktop では `host.docker.internal` を使います。[Open WebUI](#open-webui) を参照 |
| `401 invalid API key` | サーバーが `--api-key` 付きで起動されています。クライアントに同じキーを設定してください |
| `429 rate limit ... exceeded` | この IP からの 1 分あたりのリクエストが `--rate-limit` を超えています。`Retry-After` 秒待つか、上限を上げてください |
| `503 server busy` | すでに `--max-queue` 件のリクエストが待っています（既定では 1 件ずつ処理）。後で再試行するか、`--parallel` または `--max-queue` を上げてください |
| 回答がすべて思考で、`content` が空になる | モデルが思考中に `max_tokens` を使い切りました。`max_tokens` を増やすか、`chat_template_kwargs` で思考をオフにしてください |
| `no chat template ... /v1/chat/completions disabled` | モデルにチャットテンプレートも既知の特殊トークンもありません（ベースモデル）。`/v1/completions` を使ってください |
| 初回のビルドが candle のカーネルで失敗する | `nvcc --version` が動くこと、必要なら `CUDA_PATH` / `CUDA_ROOT` が設定されていること、Windows/CUDA 13+ では `vcvars64.bat` と `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` が有効であることを確認してください |

---

⬅️ [コマンドライン](cli.md) · [🌐 すべての言語](../README.md) · [拡散モデル](diffusion.md) ➡️
