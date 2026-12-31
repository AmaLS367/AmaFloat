🌐 [English](../../../docs/speech.md) · [Русский](../ru/speech.md) · [简体中文](../zh-CN/speech.md) · **日本語** · [한국어](../ko/speech.md) · [Español](../es/speech.md) · [Português (Brasil)](../pt-BR/speech.md) · [Français](../fr/speech.md) · [Deutsch](../de/speech.md) · [Italiano](../it/speech.md) · [Türkçe](../tr/speech.md)

[概要](README.md) · [コマンドライン](cli.md) · [サーバー](serving.md) · [拡散モデル](diffusion.md) · [ComfyUI](comfyui.md) · [古い GPU](older-gpus.md) · [隠れた量子化](hidden-quantization.md) · [任意ビット幅と 8 ビット](varbit-and-8bit.md) · [モデルのベンチマーク](model-benchmarks.md) · [コミュニティのベンチマーク](community-benchmarks.md)

> これは翻訳です。[英語の原文](../../speech.md)と食い違う場合は原文が正しいです。

---

# 🗣️ 音声合成

AmaFloat は [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts) で話します。10 言語に対応し、ノート PC の GPU で実時間より速く動きます。`--hz` では重みが VRAM 内で可逆圧縮されたままになり、音声ファイルはバイト単位で同じです。

- 🚀 [はじめに](#start)
- 🛰️ [サーバー](#server)
- 📊 [数値の読み方](#numbers)
- 🎯 [オリジナルと同じか](#exact)
- ⚠️ [制限事項](#limitations)

<a id="start"></a>

## 🚀 はじめに

`pip install -U amafloat`（0.4.0 以降）で、Windows と Linux に Vulkan 版の `amafloat-tts` が入ります。Linux の NVIDIA では [`amafloat-colab.tar.gz`](https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz) の CUDA 版のほうが高速です（CUDA 13 のライブラリが必要）。

CUDA（NVIDIA、最速）または Vulkan（`--features cuda` の代わりに `--no-default-features --features vulkan`）で動作します：

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --bin amafloat-serve --features cuda
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir models/qwen3-tts

./target/release/amafloat-tts --model models/qwen3-tts --hz --voice ryan --language english \
  -t "Hello! This is a test." -o hello.wav
```

`--voices` はモデルの声と言語を一覧表示します。`-t` がなければ標準入力からテキストを読みます。`--seed` を変えると同じテキストの別の読み方になり、`--temperature 0` では常に同じ結果になります。

**説明文から声を作る。** 1.7B VoiceDesign モデルには用意された声がなく、`--instruct` で声を説明します（サーバーでは `instructions`）。

```bash
./target/release/amafloat-tts --model models/qwen3-tts-design --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

**声のコピー。** Base モデル（0.6B と 1.7B）は録音の声で話します。録音は .wav ファイルで、3〜15 秒が最適です。

```bash
hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir models/qwen3-tts-base
./target/release/amafloat-tts --model models/qwen3-tts-base --hz --language english \
  --ref-audio voice.wav --ref-text "What is said in the recording." -t "Hello! This is a test." -o hello.wav
```

`--ref-text` は録音で話されている内容と正確に一致させてください。違うテキストを渡すと、モデルが話し終わらないことがあります（オリジナルも同じです）。`--ref-text` がないと声の特徴だけが使われ、似る度合いは下がります。**使用許可のある声だけをクローンしてください。**

**ファイルを小さくする（任意）。** モデルは 2.49 GB ではなく 1.73 GB になり、`amafloat decompress` で元のファイルに戻せます：

```bash
mkdir -p models/qwen3-tts-amaf/speech_tokenizer
cp models/qwen3-tts/*.json models/qwen3-tts/merges.txt models/qwen3-tts-amaf/
cp models/qwen3-tts/speech_tokenizer/*.json models/qwen3-tts-amaf/speech_tokenizer/
amafloat compress models/qwen3-tts/model.safetensors models/qwen3-tts-amaf/model.amaf
amafloat compress models/qwen3-tts/speech_tokenizer/model.safetensors models/qwen3-tts-amaf/speech_tokenizer/model.amaf
```

<a id="server"></a>

## 🛰️ サーバー

`amafloat-serve` は `config.json` から音声モデルを判別し、OpenAI の音声 API を提供します：

```bash
./target/release/amafloat-serve --model models/qwen3-tts --hz

curl http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Hello! This is a test.", "voice": "ryan", "language": "english"}' -o hello.wav
```

| フィールド | 意味 |
| :--- | :--- |
| `input` | テキスト |
| `voice` | モデルの声（`GET /v1/audio/voices` で一覧） |
| `language` | 既定は auto。OpenAI にはないフィールド |
| `instructions` | 話し方（モデルが対応している場合） |
| `ref_audio` | Base モデル用：録音。base64 の .wav ファイルまたは `data:` URL。最後の録音は保持され、同じ録音を使う次のリクエストは早く始まる |
| `ref_text` | 録音で話されている内容（一語一句そのまま） |
| `response_format` | `wav`（既定）または `pcm`（16 ビット、モノラル、24 kHz） |
| `stream` | 生成しながら音声を送信。`pcm` では既定で有効 |
| `temperature`, `seed` | サンプリング。`seed` がないとリクエストごとに少し違って聞こえる |

リクエストは 1 件ずつ処理され、残りはキューで待ちます。`--api-key`、`--rate-limit`、`--cors-origin`、`--max-queue` は[テキストモデル](serving.md)と同じように使えます。

<a id="numbers"></a>

## 📊 数値の読み方

Qwen3-TTS 0.6B CustomVoice、RTX 3050 Laptop 4 GB、サーバー経由：

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="Qwen3-TTS, RTX 3050 4 GB: BF16 vs --hz" width="900">
</picture>

| | BF16 | `--hz` | |
|---|---:|---:|---:|
| VRAM 内の重み、MiB | 1056 | **725** | −31% |
| 1 秒あたりのフレーム数（実時間：12.5） | 39.5 | **45.4** | ×1.15 |
| リクエスト全体の速度、実時間比 | 2.5 | **2.8** |  |
| ストリーミング時の最初の音声、ms | 279 | **261** |  |

- **4 GB で 1.7B：** Qwen3-TTS 1.7B VoiceDesign は BF16 ではこの GPU に収まりません。`--hz` では重みが 1982 MiB になり、実時間の 1.8 倍の速さで話します。31 秒の音声でピークは 3.6 GB だったため、ほかのプログラムが使える VRAM はわずかです。
- **T4（16 GB）で 1.7B：** `--hz` では重みが 2910 MiB ではなく 1996 MiB になります。速さは実時間の 1.6–2.1 倍で、BF16 と同じか、最大 16% 遅くなります。
- **同じ RTX 3050 での Vulkan：** `--hz` で 0.6B は実時間の 2.2 倍、1.7B は 1.5 倍の速さで話し、0.6B の最初の音は 0.33 秒後に出ます。ここでも `--hz` と BF16 の音声は同一です。NVIDIA で確認済み。Intel UHD 内蔵 GPU でも動きますが、実時間より約 14 倍遅くなります。AMD では未確認です。
- **重み**は 2 つのデコーダーの分です。音声デコーダーは別に自分の重み（float32）を使い、テキスト埋め込みはホストの RAM に残ります（659 MiB）。
- **長いテキストも収まります：** 51 秒の音声で、`--hz` 使用時の VRAM のピークは 2.6 GB でした。

<a id="exact"></a>

## 🎯 オリジナルと同じか

このページのすべてのモデルで、`--hz` と BF16 の音声は同一です（1.7B のモデルは T4 で比較）。元の PyTorch コードとの比較では、両方に同じコードを入力し（英語とロシア語の文、各 60 フレーム）、float32 のオリジナルとの距離を測りました：

| float32 のオリジナルとの距離 | BF16 のオリジナル | AmaFloat |
|---|---:|---:|
| メインデコーダー、KL ダイバージェンス（en / ru） | 0.00055 / 0.00109 | **0.00049 / 0.00096** |
| コード予測器、KL ダイバージェンス（en / ru） | 0.0133 / 0.0107 | **0.0023 / 0.0015** |
| 同じコードからの音声、SNR（en / ru） | 36 / 35 dB | **67 / 66 dB** |

つまり AmaFloat は BF16 のオリジナルより float32 に近い結果です。音声については、ここでは音声デコーダーが float32 のままだからです。自由に生成すると、同じ声の 2 回のテイクのように読み方は異なります。丸めで 1 つのコードが変わると、その後も変わるためです。

**声のクローン。** 同じ録音から、AmaFloat は float32 のオリジナルと同じコード（100% / 99.95%）を得ます。BF16 のオリジナルでは、丸めによって細かいコードが変わるため、一致するのは半分だけです。同じ文を 10 回読ませたときの長さはオリジナルと同程度で、79〜88 フレーム（オリジナルは 75〜94）でした。

<a id="limitations"></a>

## ⚠️ 制限事項

- CUDA または Vulkan（Metal は未対応）、GPU 1 台のみ。`--kvz`、`--spec`、`--offload`、`--bit-split`、`--parallel` とは併用できません。
- 声のクローンに使えるのは 60 秒までの .wav ファイルです。ほかの形式は `ffmpeg -i IN OUT.wav` で変換してください。
- mp3 と opus の出力、および `speed` には対応していません。
