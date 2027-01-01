🌐 [English](../../../docs/vllm.md) · [Русский](../ru/vllm.md) · [简体中文](../zh-CN/vllm.md) · **日本語** · [한국어](../ko/vllm.md) · [Español](../es/vllm.md) · [Português (Brasil)](../pt-BR/vllm.md) · [Français](../fr/vllm.md) · [Deutsch](../de/vllm.md) · [Italiano](../it/vllm.md) · [Türkçe](../tr/vllm.md)

[概要](README.md) · [コマンドライン](cli.md) · [サーバー](serving.md) · [拡散モデル](diffusion.md) · [ComfyUI](comfyui.md) · [古い GPU](older-gpus.md) · [隠れた量子化](hidden-quantization.md) · [任意ビット幅と 8 ビット](varbit-and-8bit.md) · [モデルのベンチマーク](model-benchmarks.md) · [コミュニティのベンチマーク](community-benchmarks.md)

> これは翻訳です。[英語の原文](../../vllm.md)と食い違う場合は原文が正しいです。

---

# ⚡ vLLM で AmaFloat モデルを使う

`amafloat-torch` は [vLLM](https://github.com/vllm-project/vllm) のプラグインです。vLLM は `.amaf` モデルをそのまま読み込みます。
出力は BF16 モデルとビット単位で一致します。

- 🚀 [始め方](#start)
- 🎛️ [2 つのモード](#modes)
- 📊 [数値の読み方](#numbers)
- ⚙️ [仕組み](#how)
- ⚠️ [制限事項](#limitations)

<a id="start"></a>

## 🚀 始め方

```bash
pip install vllm amafloat-torch
vllm serve AmaLS367/Qwen3-0.6B-AmaFloat
```

vLLM はプラグインを自動で見つけるので、フラグは不要です。Python では次のようになります。

```python
from vllm import LLM

llm = LLM("AmaLS367/Qwen3-0.6B-AmaFloat")
print(llm.generate("The capital of France is")[0].outputs[0].text)
```

<a id="modes"></a>

## 🎛️ 2 つのモード

| | デフォルト | `--quantization amafloat` |
|---|---|---|
| VRAM 上の重み | BF16、読み込み時に一度デコード | 圧縮状態、使用のたびにデコード |
| 出力 | BF16 と同じ | BF16 と同じ |
| 速度 | BF16 と同じ | 低下する。程度は GPU、モデル、バッチによる |
| VRAM | BF16 と同じ | 線形層は約 70% |
| 使いどころ | モデルが収まるとき | BF16 が収まらないとき |

`--quantization amafloat` は通常の BF16 / FP16 モデルにも使えます。`--load-format amafloat` は、横に
`.safetensors`、`.bin`、`.pt` ファイルがあっても `.amaf` ファイルを読み込みます。指定しなければそれらが使われます。

<a id="numbers"></a>

## 📊 数値の読み方

RTX 3050 Laptop 4 GB、vLLM 0.36.0（`torch.compile` と CUDA graphs 有効）、greedy、リクエストあたり 128 トークン生成、
合計 tok/s、モードごとに 1 回の実行。Qwen3-0.6B:

| | BF16 | `.amaf`、デフォルト | | `--quantization amafloat` | |
|---|---:|---:|---:|---:|---:|
| VRAM 上のモデル、GiB | 1.12 | 1.12 | | **0.90** | −20% |
| 1 リクエスト | 121.1 | 120.6 | ×1.00 | 50.1 | ×0.41 |
| 4 リクエスト | 434.1 | 429.5 | ×0.99 | 188.9 | ×0.44 |
| 16 リクエスト | 1510.2 | 1493.5 | ×0.99 | 706.8 | ×0.47 |
| 32 リクエスト | 2368.4 | 2342.4 | ×0.99 | 1249.2 | ×0.53 |
| 最初のトークン、851 トークンのプロンプト、ms | 96.7 | 97.6 | | 112.2 | |

- **同じ出力:** 6 プロンプト × 64 トークンのトークンと対数確率は、両モードとも BF16 と完全に一致します。
- **速度:** デフォルトでは読み込み後は BF16 モデルそのものです。1% は単発実行のばらつきの範囲です。圧縮モードは
  ステップごとにすべての重みを一度デコードします。そのコストは GPU によります。この比率は小さなカード 1 枚のものです。
- **メモリ:** 圧縮された層は BF16 の 70% です。埋め込みは BF16 のままで、これほど小さなモデルでは全体の大きな部分を
  占めるため、合計の縮小は小さくなります。

**BF16 が収まらない場合:** LFM3-1.7B は同じ 4 GB カードで、BF16 だと起動時にメモリ不足になります。圧縮すると 2.58 GiB で、
1 / 2 / 4 リクエストで 18.5 / 35.0 / 69.2 tok/s です。vLLM 0.36.0 は KV キャッシュのサイズを決めるとき 1 GiB を空けて
おきますが、ここでは多すぎます。この実行の設定は次のとおりです。

```bash
vllm serve ./lfm3-1.7b-amaf --quantization amafloat --enforce-eager --no-enable-extensible-kv-cache \
  --gpu-memory-utilization 0.95 --max-model-len 1024 --max-num-seqs 4 --max-num-batched-tokens 1024
```

<a id="how"></a>

## ⚙️ 仕組み

プラグインは vLLM の登録関数だけを使います。vLLM 本体にはパッチを当てません。

- **デフォルト:** モデルローダーが `.amaf` ファイルをデコードして元のテンソルを vLLM に渡すため、vLLM はいつもどおり
  融合とシャーディングを行います。以降は普通のモデルです。
- **`--quantization amafloat`:** 層がそろうとすぐに GPU 向けに圧縮し、一度デコードして元と照合します。未圧縮なのは
  一度に 1 層だけなので、BF16 モデル全体が収まる必要はありません。使用のたびに、層は全層で共有する 1 つのバッファへ
  デコードされ、vLLM 自身の行列積がその上で実行されます。

<a id="limitations"></a>

## ⚠️ 制限事項

- vLLM 0.36.0、NVIDIA GPU 1 基でテストしています。テンソル並列、LoRA、sleep mode、重みの再読み込みは未テストです。
- `--quantization amafloat` では、埋め込み、それに結び付いた出力ヘッド、MoE モデルのエキスパートは BF16 のままです。
  そのため Qwen4-35B-A3B のような MoE モデルはほとんど節約できません。これらには [`amafloat-serve`](serving.md) を使ってください。
- 量子化済みモデル（FP8、GPTQ、AWQ）の `.amaf` ファイルは、vLLM のそれぞれの方式で読み込む想定ですが、未テストです。
