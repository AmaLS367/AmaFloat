🌐 [English](../../../docs/vllm.md) · [Русский](../ru/vllm.md) · [简体中文](../zh-CN/vllm.md) · [日本語](../ja/vllm.md) · [한국어](../ko/vllm.md) · [Español](../es/vllm.md) · [Português (Brasil)](../pt-BR/vllm.md) · [Français](../fr/vllm.md) · **Deutsch** · [Italiano](../it/vllm.md) · [Türkçe](../tr/vllm.md)

[Überblick](README.md) · [Kommandozeile](cli.md) · [Server](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Ältere GPUs](older-gpus.md) · [Versteckte Quantisierung](hidden-quantization.md) · [Beliebige Bitbreite und 8 Bit](varbit-and-8bit.md) · [Modell-Benchmarks](model-benchmarks.md) · [Community-Benchmarks](community-benchmarks.md)

> Dies ist eine Übersetzung. Weicht sie vom [englischen Original](../../vllm.md) ab, gilt das Original.

---

# ⚡ AmaFloat-Modelle in vLLM

`amafloat-torch` ist ein [vLLM](https://github.com/vllm-project/vllm)-Plugin: vLLM liest `.amaf`-Modelle so, wie sie sind. Die
Ausgabe ist Bit für Bit die des BF16-Modells.

- 🚀 [Start](#start)
- 🎛️ [Zwei Modi](#modes)
- 📊 [Die Zahlen lesen](#numbers)
- ⚙️ [Funktionsweise](#how)
- ⚠️ [Einschränkungen](#limitations)

<a id="start"></a>

## 🚀 Start

```bash
pip install vllm amafloat-torch
vllm serve AmaLS367/Qwen3-0.6B-AmaFloat
```

vLLM findet das Plugin selbst; Optionen sind nicht nötig. In Python:

```python
from vllm import LLM

llm = LLM("AmaLS367/Qwen3-0.6B-AmaFloat")
print(llm.generate("The capital of France is")[0].outputs[0].text)
```

<a id="modes"></a>

## 🎛️ Zwei Modi

| | Standard | `--quantization amafloat` |
|---|---|---|
| Gewichte im VRAM | BF16, einmal beim Laden dekodiert | komprimiert, vor jeder Nutzung dekodiert |
| Ausgabe | wie BF16 | wie BF16 |
| Geschwindigkeit | wie BF16 | geringer; wie viel, hängt von GPU, Modell und Batch ab |
| VRAM | wie BF16 | lineare Schichten belegen etwa 70% |
| Wann nutzen | wenn das Modell passt | wenn BF16 nicht passt |

`--quantization amafloat` funktioniert auch mit gewöhnlichen BF16- / FP16-Modellen. `--load-format amafloat` nimmt die
`.amaf`-Dateien, auch wenn daneben `.safetensors`-, `.bin`- oder `.pt`-Dateien liegen; ohne die Option werden diese verwendet.

<a id="numbers"></a>

## 📊 Die Zahlen lesen

RTX 3050 Laptop 4 GB, vLLM 0.36.0 mit `torch.compile` und CUDA graphs, greedy, 128 neue Token pro Anfrage, tok/s insgesamt,
ein Lauf pro Modus. Qwen3-0.6B:

| | BF16 | `.amaf`, Standard | | `--quantization amafloat` | |
|---|---:|---:|---:|---:|---:|
| Modell im VRAM, GiB | 1.12 | 1.12 | | **0.90** | −20% |
| 1 Anfrage | 121.1 | 120.6 | ×1.00 | 50.1 | ×0.41 |
| 4 Anfragen | 434.1 | 429.5 | ×0.99 | 188.9 | ×0.44 |
| 16 Anfragen | 1510.2 | 1493.5 | ×0.99 | 706.8 | ×0.47 |
| 32 Anfragen | 2368.4 | 2342.4 | ×0.99 | 1249.2 | ×0.53 |
| Erstes Token, Prompt mit 851 Token, ms | 96.7 | 97.6 | | 112.2 | |

- **Gleiche Ausgabe:** Token und Log-Wahrscheinlichkeiten von 6 Prompts × 64 Token sind in beiden Modi identisch mit BF16.
- **Geschwindigkeit:** Standardmäßig ist es nach dem Laden das BF16-Modell; 1% liegt in der Streuung einzelner Läufe. Der
  komprimierte Modus dekodiert jedes Gewicht einmal pro Schritt. Was das kostet, hängt von der GPU ab; diese Verhältnisse
  stammen von einer kleinen Karte.
- **Speicher:** Die komprimierten Schichten belegen 70% von BF16. Das Embedding bleibt BF16, und in einem so kleinen Modell ist es
  ein großer Teil des Ganzen, daher schrumpft die Summe weniger.

**Wenn BF16 nicht passt:** LFM3-1.7B läuft auf derselben 4-GB-Karte in BF16 schon beim Start in Speichermangel. Komprimiert belegt
es 2.58 GiB und liefert 18.5 / 35.0 / 69.2 tok/s bei 1 / 2 / 4 Anfragen. vLLM 0.36.0 hält beim Bemessen des KV-Caches 1 GiB frei,
was hier zu viel ist; die Einstellungen dieses Laufs waren:

```bash
vllm serve ./lfm3-1.7b-amaf --quantization amafloat --enforce-eager --no-enable-extensible-kv-cache \
  --gpu-memory-utilization 0.95 --max-model-len 1024 --max-num-seqs 4 --max-num-batched-tokens 1024
```

<a id="how"></a>

## ⚙️ Funktionsweise

Das Plugin nutzt nur die Registrierungsfunktionen von vLLM; an vLLM selbst wird nichts gepatcht.

- **Standard:** Ein Model Loader dekodiert die `.amaf`-Dateien und gibt vLLM die ursprünglichen Tensoren, sodass vLLM sie wie
  üblich fusioniert und verteilt. Ab da ist es das gewöhnliche Modell.
- **`--quantization amafloat`:** Sobald eine Schicht vollständig ist, wird sie für die GPU komprimiert, einmal dekodiert und mit
  dem Original verglichen. Nur eine Schicht ist gleichzeitig unkomprimiert, das BF16-Modell muss also nie passen. Vor jeder
  Nutzung wird eine Schicht in einen Puffer dekodiert, den alle Schichten teilen, und darauf läuft vLLMs eigenes Matrixprodukt.

<a id="limitations"></a>

## ⚠️ Einschränkungen

- Getestet mit vLLM 0.36.0 auf einer NVIDIA-GPU. Tensor-Parallelität, LoRA, Sleep Mode und das Neuladen von Gewichten sind
  ungetestet.
- Mit `--quantization amafloat` bleiben Embeddings, ein daran gebundener Ausgabekopf und die Experten von MoE-Modellen in BF16.
  MoE-Modelle wie Qwen4-35B-A3B sparen daher fast nichts; nutze für sie [`amafloat-serve`](serving.md).
- `.amaf`-Dateien bereits quantisierter Modelle (FP8, GPTQ, AWQ) sollen mit vLLMs eigener Methode dafür laden; das ist ungetestet.
