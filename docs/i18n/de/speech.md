🌐 [English](../../../docs/speech.md) · [Русский](../ru/speech.md) · [简体中文](../zh-CN/speech.md) · [日本語](../ja/speech.md) · [한국어](../ko/speech.md) · [Español](../es/speech.md) · [Português (Brasil)](../pt-BR/speech.md) · [Français](../fr/speech.md) · **Deutsch** · [Italiano](../it/speech.md) · [Türkçe](../tr/speech.md)

[Überblick](README.md) · [Kommandozeile](cli.md) · [Server](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Ältere GPUs](older-gpus.md) · [Versteckte Quantisierung](hidden-quantization.md) · [Beliebige Bitbreite und 8 Bit](varbit-and-8bit.md) · [Modell-Benchmarks](model-benchmarks.md) · [Community-Benchmarks](community-benchmarks.md)

> Dies ist eine Übersetzung. Weicht sie vom [englischen Original](../../speech.md) ab, gilt das Original.

---

# 🗣️ Sprachausgabe

AmaFloat spricht mit [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts): 10 Sprachen, auf einer Laptop-GPU, schneller als Echtzeit. Mit `--hz` bleiben die Gewichte im VRAM verlustfrei komprimiert, und die Audiodatei ist Byte für Byte dieselbe.

- 🚀 [Start](#start)
- 🛰️ [Server](#server)
- 📊 [Die Zahlen lesen](#numbers)
- 🎯 [Ist es dasselbe wie das Original?](#exact)
- ⚠️ [Einschränkungen](#limitations)

<a id="start"></a>

## 🚀 Start

`pip install -U amafloat` (ab 0.4.0) installiert `amafloat-tts` für Vulkan unter Windows und Linux. Schneller auf NVIDIA unter Linux: die CUDA-Programme in [`amafloat-colab.tar.gz`](https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz), sie benötigen die CUDA-13-Bibliotheken.

Läuft mit CUDA (NVIDIA, am schnellsten) oder Vulkan (`--no-default-features --features vulkan` statt `--features cuda`):

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --bin amafloat-serve --features cuda
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir models/qwen3-tts

./target/release/amafloat-tts --model models/qwen3-tts --hz --voice ryan --language english \
  -t "Hello! This is a test." -o hello.wav
```

`--voices` zeigt die Stimmen und Sprachen eines Modells. Ohne `-t` kommt der Text von der Standardeingabe. `--seed` ergibt eine andere Lesung desselben Textes, `--temperature 0` immer dieselbe.

**Eine Stimme nach Beschreibung.** Das Modell 1.7B VoiceDesign hat keine fertigen Stimmen: `--instruct` beschreibt eine (`instructions` im Server).

```bash
./target/release/amafloat-tts --model models/qwen3-tts-design --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

**Die Kopie einer Stimme.** Die Base-Modelle (0.6B und 1.7B) sprechen mit der Stimme einer Aufnahme: einer .wav-Datei, am besten 3 bis 15 s lang.

```bash
hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir models/qwen3-tts-base
./target/release/amafloat-tts --model models/qwen3-tts-base --hz --language english \
  --ref-audio voice.wav --ref-text "What is said in the recording." -t "Hello! This is a test." -o hello.wav
```

`--ref-text` muss genau das sein, was in der Aufnahme gesagt wird: Mit falschem Text spricht das Modell womöglich endlos weiter (das Original auch). Ohne `--ref-text` wird nur der Charakter der Stimme übernommen, die Ähnlichkeit ist dann geringer. **Klonen Sie nur Stimmen, die Sie verwenden dürfen.**

**Kleinere Dateien (optional).** Das Modell belegt 1.73 GB statt 2.49, und `amafloat decompress` stellt die Originaldateien wieder her:

```bash
mkdir -p models/qwen3-tts-amaf/speech_tokenizer
cp models/qwen3-tts/*.json models/qwen3-tts/merges.txt models/qwen3-tts-amaf/
cp models/qwen3-tts/speech_tokenizer/*.json models/qwen3-tts-amaf/speech_tokenizer/
amafloat compress models/qwen3-tts/model.safetensors models/qwen3-tts-amaf/model.amaf
amafloat compress models/qwen3-tts/speech_tokenizer/model.safetensors models/qwen3-tts-amaf/speech_tokenizer/model.amaf
```

<a id="server"></a>

## 🛰️ Server

`amafloat-serve` erkennt ein Sprachausgabe-Modell an seiner `config.json` und stellt die Speech-API von OpenAI bereit:

```bash
./target/release/amafloat-serve --model models/qwen3-tts --hz

curl http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Hello! This is a test.", "voice": "ryan", "language": "english"}' -o hello.wav
```

| Feld | Bedeutung |
| :--- | :--- |
| `input` | Der Text |
| `voice` | Eine Stimme des Modells (`GET /v1/audio/voices` listet sie auf) |
| `language` | Standard: auto. Kein OpenAI-Feld |
| `instructions` | Wie es gesprochen wird, falls das Modell das unterstützt |
| `ref_audio` | Für Base-Modelle: die Aufnahme, eine .wav-Datei in Base64 oder als `data:`-URL. Die letzte bleibt gespeichert, die nächste Anfrage mit ihr beginnt daher schneller |
| `ref_text` | Was in der Aufnahme gesagt wird, Wort für Wort |
| `response_format` | `wav` (Standard) oder `pcm` (16 Bit, mono, 24 kHz) |
| `stream` | Audio schon während der Erzeugung senden; bei `pcm` standardmäßig an |
| `temperature`, `seed` | Sampling; ohne `seed` klingt jede Anfrage etwas anders |

Anfragen werden einzeln gesprochen, die übrigen warten in der Schlange. `--api-key`, `--rate-limit`, `--cors-origin` und `--max-queue` funktionieren wie bei [Textmodellen](serving.md).

<a id="numbers"></a>

## 📊 Die Zahlen lesen

Qwen3-TTS 0.6B CustomVoice auf einer RTX 3050 Laptop mit 4 GB, über den Server:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="Qwen3-TTS, RTX 3050 4 GB: BF16 vs --hz" width="900">
</picture>

| | BF16 | `--hz` | |
|---|---:|---:|---:|
| Gewichte im VRAM, MiB | 1056 | **725** | −31% |
| Frames pro Sekunde (Echtzeit: 12.5) | 39.5 | **45.4** | ×1.15 |
| Tempo der ganzen Anfrage, × Echtzeit | 2.5 | **2.8** |  |
| Erster Ton beim Streaming, ms | 279 | **261** |  |

- **1.7B auf 4 GB:** Qwen3-TTS 1.7B VoiceDesign passt in BF16 nicht auf diese Karte. Mit `--hz` belegen die Gewichte 1982 MiB, und das Modell spricht mit 1.8× Echtzeit. Bei 31 s Sprache lag die Spitze bei 3.6 GB; für andere Programme bleibt also wenig VRAM.
- **1.7B auf einer T4 (16 GB):** Mit `--hz` belegen die Gewichte 1996 MiB statt 2910; das Tempo liegt bei 1.6–2.1× Echtzeit, gleich schnell wie BF16 oder bis zu 16% langsamer.
- **Vulkan auf derselben RTX 3050:** Das 0.6B-Modell spricht mit `--hz` mit 2.2× Echtzeit, das 1.7B mit 1.5×; der erste Ton des 0.6B kommt nach 0.33 s. Auch dort liefern `--hz` und BF16 identisches Audio. Getestet auf NVIDIA; eine Intel-UHD-iGPU funktioniert, ist aber etwa 14× langsamer als Echtzeit; auf AMD noch nicht getestet.
- **Die Gewichte** sind die der beiden Decoder. Der Audio-Decoder bringt eigene mit (float32), und die Text-Embeddings bleiben im RAM (659 MiB).
- **Lange Texte passen hinein:** 51 s Sprache brauchten mit `--hz` in der Spitze 2.6 GB VRAM.

<a id="exact"></a>

## 🎯 Ist es dasselbe wie das Original?

`--hz` und BF16 liefern bei allen Modellen auf dieser Seite identisches Audio (die 1.7B-Modelle wurden auf einer T4 verglichen). Für den Vergleich mit dem originalen PyTorch-Code bekamen beide dieselben Codes (ein englischer und ein russischer Satz, je 60 Frames), und wir maßen den Abstand zum Original in float32:

| Abstand zum Original in float32 | Original in BF16 | AmaFloat |
|---|---:|---:|
| Hauptdecoder, KL-Divergenz (en / ru) | 0.00055 / 0.00109 | **0.00049 / 0.00096** |
| Code-Prädiktor, KL-Divergenz (en / ru) | 0.0133 / 0.0107 | **0.0023 / 0.0015** |
| Audio aus denselben Codes, SNR (en / ru) | 36 / 35 dB | **67 / 66 dB** |

AmaFloat liegt also näher an float32 als das Original in BF16; beim Audio liegt das daran, dass der Audio-Decoder hier in float32 bleibt. Bei freier Erzeugung lesen beide den Satz trotzdem unterschiedlich, wie zwei Aufnahmen derselben Stimme: Die Rundung ändert einen Code, und alles Weitere ändert sich mit.

**Stimmen klonen.** Aus derselben Aufnahme erhält AmaFloat dieselben Codes wie das Original in float32 (100% / 99.95%). Das Original in BF16 trifft nur die Hälfte davon, weil Rundung die feineren ändert. Bei 10 Lesungen eines Satzes ist die Sprache so lang wie beim Original: 79 bis 88 Frames gegenüber 75 bis 94.

<a id="limitations"></a>

## ⚠️ Einschränkungen

- CUDA oder Vulkan (noch kein Metal), eine GPU; nicht mit `--kvz`, `--spec`, `--offload`, `--bit-split` oder `--parallel`.
- Das Klonen nimmt .wav-Dateien bis 60 s an; andere wandelt `ffmpeg -i IN OUT.wav` um.
- Keine Ausgabe als mp3 oder opus und kein `speed`.
