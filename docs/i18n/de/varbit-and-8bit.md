🌐 [English](../../../docs/varbit-and-8bit.md) · [Русский](../ru/varbit-and-8bit.md) · [简体中文](../zh-CN/varbit-and-8bit.md) · [日本語](../ja/varbit-and-8bit.md) · [한국어](../ko/varbit-and-8bit.md) · [Español](../es/varbit-and-8bit.md) · [Português (Brasil)](../pt-BR/varbit-and-8bit.md) · [Français](../fr/varbit-and-8bit.md) · **Deutsch** · [Italiano](../it/varbit-and-8bit.md) · [Türkçe](../tr/varbit-and-8bit.md)

[Überblick](README.md) · [Kommandozeile](cli.md) · [Server](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Ältere GPUs](older-gpus.md) · [Versteckte Quantisierung](hidden-quantization.md) · **Beliebige Bitbreite und 8 Bit** · [Modell-Benchmarks](model-benchmarks.md) · [Community-Benchmarks](community-benchmarks.md)

> Diese Seite ist eine Übersetzung. Bei Abweichungen gilt das [englische Original](../../varbit-and-8bit.md).

---

# 🔢 Beliebige Bitbreite und 8-Bit-Inferenz

Die verlustfreie Entropiekodierung von AmaFloat ist nicht auf 16-Bit-`BF16` beschränkt: Sie verarbeitet **jede Bitbreite von 1 bis 64** (`4`, `8`, `12`, `16`, `24`, `32`, `64`, ...). Der `.amaf`-Container komprimiert sie alle, und die GEMVs für CPU und CUDA dekodieren im laufenden Betrieb Gewichte mit 8 Bit (`FP8 E4M3`, `FP8 E5M2`, `INT8`, `UINT8`), 16 Bit (`BF16`, `F16`) und 32 Bit (`F32`).

[Funktionsweise](#how-it-works) · [Kompression](#compression) · [GPU-Inferenz](#gpu-inference) · [Kernel-Mikrobenchmark](#kernel-microbenchmark) · [Analyse](#analysis)

<a id="how-it-works"></a>

## ⚙️ Funktionsweise

### 1. Universeller Codec für Bitbreiten (`amafloat-core::varbit`, `.amaf` v2 und neuer)

- **Ebenen, MSB zuerst.** Jeder `W`-Bit-Wert (`1..=64`) wird von MSB nach LSB in Ebenen von höchstens 8 Bits zerlegt: `8 → [8]`, `12 → [8, 4]`, `16 → [8, 8]`, `32 → [8, 8, 8, 8]`, `64 → 8 × [8]`.
- **Ein Modus pro Ebene.** Für jede Ebene zählt der Encoder die Symbolhäufigkeiten und wählt die kleinste verlustfreie Darstellung:

  | Modus | Wann | Inhalt |
  | :--- | :--- | :--- |
  | `Constant` | alle Werte identisch | 0 Bytes; entfernt die unteren Nullbytes hochgestufter `F32` / `I32` / `I64` |
  | `Huffman` | ungleiche Verteilung | kanonisches Huffman mit Längengrenze (`MAX_LEN = 12`), für paralleles Dekodieren in unabhängige `block_size`-Blöcke an `u32`-Wortgrenzen geschnitten |
  | `Raw` | Entropie zu hoch für einen Gewinn | exakte, bitgepackte Werte |

- **Container.** `amafloat analyze`, `compress`, `decompress` und `verify` verarbeiten jeden Standard-Dtype von `.safetensors` (`BF16`, `F16`, `F32`, `F64`, `F8_E4M3`, `F8_E5M2`, `I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`, `BOOL`) und lesen weiterhin `.amaf`-v1-Dateien.

### 2. `LB = 8 / 10 / 12`, pro Matrix für das GEMV gewählt

Im warp-verschränkten `HgemvLayout` / `Hgemv8Layout` wird die Längengrenze `LB` der Huffman-Codes **pro Matrix** von `hgemv::choose_lb(&hist)` gewählt:

| Gewichte | `LB` | LUT | Symbole pro Nachfüllprüfung | Warum |
| :--- | ---: | ---: | ---: | :--- |
| 16-Bit-`BF16` | 8 | 256 Einträge | 4 | am schnellsten |
| 8-Bit-`FP8` / `INT8` | 10 | 1024 Einträge | 3 | ein dichtes Alphabet mit 256 Symbolen stößt bei `LB = 8` an die Kraft-Grenze ($2^8 = 256$) und bleibt bei 8 Bits/Symbol (100 % der Größe); `LB = 10` behält fast die ganze Reduktion (+0.6–1.3 pp Größe gegenüber `LB = 12`) und dekodiert ~15 % schneller |
| 8 Bit, sehr ungleich verteilt | 12 | 4096 Einträge | 2 | nur wenn `LB = 12` gegenüber `LB = 10` noch > 2 % spart |

`hgemv8_lb8`, `hgemv8_lb10` und `hgemv8_lb12` sind alle in dasselbe PTX kompiliert (`kernels/hgemv.cu`) und werden zur Laufzeit nach dem `lb` jeder Matrix gewählt, 16-Bit- und 8-Bit-Gewichte laufen also ohne Neukompilieren nebeneinander. Mit `LB = 10` werden die 8 Gewichte eines Blocks in Gruppen zu 3, 3, 2 dekodiert; der Bitstrom selbst hängt nicht von der Gruppierung ab. Die Decoder für Vulkan, Metal und CPU unterstützen alle drei.

## 📊 Benchmarks

Alle Messungen: **NVIDIA GeForce RTX 3050 Laptop GPU** (4 GB, `sm_86`, 40 W Leistungslimit). Die 8-Bit-Modelle entstanden aus den originalen BF16-Gewichten durch symmetrische Absmax-Quantisierung pro Zeile (`I8` und OCP `F8_E4M3`) mit `F32`-Skalen pro Zeile (`*_scale`); 1D-Tensoren für Normen / Bias bleiben unverändert.

<a id="compression"></a>

### 🗜️ 1. Verlustfrei `.safetensors` → `.amaf` (8-Bit-Modelle)

| Modell | 8-Bit-Format | Quelle | `.amaf` | Verhältnis | Bits / Gewicht | Roundtrip |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3.5-0.8B** | `INT8 (I8)` | 0.878 GB | 0.782 GB | **89.04 %** | 7.127 | bitidentisch (734/734 Tensoren, 2.39 GB/s) |
| **Qwen3.5-0.8B** | `FP8 (F8_E4M3)` | 0.878 GB | 0.725 GB | **82.56 %** | 6.610 | bitidentisch (734/734 Tensoren, 2.45 GB/s) |
| **LFM3-1.7B** | `INT8 (I8)` | 1.732 GB | 1.530 GB | **88.33 %** | 7.067 | bitidentisch (440/440 Tensoren, 1.41 GB/s) |
| **LFM3-1.7B** | `FP8 (F8_E4M3)` | 1.732 GB | 1.434 GB | **82.82 %** | 6.628 | bitidentisch (440/440 Tensoren, 1.59 GB/s) |

- **`FP8 (F8_E4M3)`** schrumpft zusätzlich zur 8-Bit-Quantisierung um weitere **17.2–17.4 %** (6.61–6.63 Bits/Gewicht): Sein 4-Bit-Exponent ist stark ungleich verteilt.
- **`INT8 (I8)`** schrumpft um weitere **11.0–11.7 %** (7.07–7.13 Bits/Gewicht).
- Die `F32`-Skalentensoren derselben Checkpoints komprimieren auf **43–71 %**.

<a id="gpu-inference"></a>

### ⚡ 2. GPU-Inferenz Ende-zu-Ende (`amafloat-run`, Qwen3.5-0.8B)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/8bit-benchmarks-dark.svg">
  <img src="../../assets/8bit-benchmarks-light.svg" alt="Qwen3.5-0.8B auf einer RTX 3050: VRAM der GEMV-Gewichte und Decoding-Geschwindigkeit für BF16, FP8 E4M3 und INT8, normal und mit AmaFloat --hz" width="900">
</picture>

Prompt `"The capital of France is"`, greedy, 64 Tokens, Mittel aus 3 verschränkten Runden (2026-12-18). 8-Bit-Gewichte laufen auf dem Pfad pro Operation mit CUDA Graphs (`--no-mega`); BF16 `--hz` läuft nur im persistenten Megakernel, die BF16-Zeilen zeigen daher beide Pfade.

| Modus | GEMV-Gewichte | VRAM des Prozesses | Freier VRAM | Decoding | Ausgabe |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **BF16** (pro Operation) | 1434.1 MiB | 1638 MiB | 2139 / 4096 MiB | 94.47 tok/s (10.59 ms/tok) | `Paris.` (identisch) |
| **BF16** (Megakernel) | 1434.1 MiB | 1640 MiB | 2137 / 4096 MiB | 103.02 tok/s (9.71 ms/tok) | `Paris.` (identisch) |
| **BF16 + `--hz`** (Megakernel, `lb=8`) | 988.6 MiB (**−446 MiB**) | 1192 MiB (**−448 MiB**) | 2585 / 4096 MiB | **126.30 tok/s** (**+22.6 %**) | `Paris.` (identisch) |
| **FP8 E4M3** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 167.15 tok/s (5.98 ms/tok) | `Paris.` (identisch) |
| **FP8 E4M3 + `--hz`** (`lb=10`) | 634.9 MiB (**−84.7 MiB / −11.8 %**) | 838 MiB (**−96 MiB**) | 2939 / 4096 MiB | 125.21 tok/s (7.99 ms/tok) | `Paris.` (identisch) |
| **INT8** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 165.40 tok/s (6.05 ms/tok) | `Paris.` (identisch) |
| **INT8 + `--hz`** (`lb=10`) | 683.0 MiB (**−36.6 MiB / −5.1 %**) | 902 MiB (**−32 MiB**) | 2875 / 4096 MiB | 124.66 tok/s (8.02 ms/tok) | `Paris.` (identisch) |

<a id="kernel-microbenchmark"></a>

### 🔬 3. Mikrobenchmark der CUDA-Kernel pro Matrix

`gemv-bench hg8`, Qwen3.5-0.8B `F8_E4M3`, `lb=10` (Standard):

| Matrix | Form | Komprimiert | `pgemv8` (normal) | `hgemv8_lb10` (Huffman) | Abweichungen |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `embed_tokens.weight` | 248320 × 1024 | 85.7 % | 1580.3 µs (160.9 GB/s) | 2362.1 µs (92.3 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_qkv` | 6144 × 1024 | 88.9 % | 43.2 µs (145.7 GB/s) | 56.6 µs (98.9 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_z` | 2048 × 1024 | 96.3 % | 17.6 µs (119.5 GB/s) | 25.0 µs (80.8 GB/s eff.) | 0 |
| `layers.0.linear_attn.out_proj` | 1024 × 2048 | 95.9 % | 16.6 µs (126.7 GB/s) | 20.9 µs (96.1 GB/s eff.) | 0 |
| `layers.0.mlp.down_proj` | 1024 × 3584 | 89.8 % | 26.5 µs (138.8 GB/s) | 32.7 µs (100.7 GB/s eff.) | 0 |

<a id="analysis"></a>

## 🧠 Analyse und nächster Schritt

- ✅ **Exakt.** Alle 7 Ende-zu-Ende-Läufe liefern dieselbe Greedy-Ausgabe, und `hgemv8_lb10` stimmt bei jeder Matrix mit **0 Abweichungen** mit `pgemv8` überein.
- 💾 **VRAM.** Bei `FP8 E4M3` spart AmaFloat **96 MiB** aktiven VRAM bei einem 0.8B-Modell (~0.5–0.9 GiB bei FP8-Modellen mit 4B–7B), ohne Verlust über den von FP8 selbst hinaus.
- 🐢 **Warum 8 Bit mit Huffman langsamer ist als normales 8 Bit:**
  1. Normales 8 Bit (`pgemv8`) halbiert den Speicherverkehr von BF16 bereits (~167 tok/s).
  2. Längere Codes bedeuten mehr Nachfüllen: `LB = 12` prüft alle 2 Symbole, `LB = 10` alle 3, `LB = 8` alle 4.
  3. Das Dekodieren ist durch ALU / Shared Memory begrenzt: Selbst `LB = 8` (4 Symbole pro Nachfüllen, kein Größengewinn) erreicht nur x0.77–0.87 von `pgemv8`.
- ⚡ **Verschmolzene LUT (erledigt).** Jeder `u32`-Eintrag der LUT enthält jetzt den dekodierten Wert und die Codelänge (`bf16_bits << 16 | len`, exakt für jedes 8-Bit-Format), ein Gewicht kostet also einen Shared-Memory-Zugriff statt zweier abhängiger (`lut` → `val_lut`). Die Kernelgeschwindigkeit gegenüber `pgemv8` stieg von x0.50–0.60 auf **x0.59–0.67** (0 Abweichungen); Qwen3.5-0.8B FP8 `--hz` dekodiert mit 111 tok/s gegen 163 tok/s normal.
- 🚀 **`LB = 10` (erledigt).** 3 Symbole pro Nachfüllprüfung statt 2: Kernelgeschwindigkeit x0.67–0.79 von `pgemv8` (CUDA, samt verschmolzener LUT), x0.58–0.62 unter Vulkan (vorher x0.45 bei `LB = 12`); Qwen3.5-0.8B `--hz` dekodiert mit **125 tok/s** (FP8 und INT8) gegen 167 / 165 tok/s normal, bei gleicher Ausgabe. `LB = 10` gibt etwas Größe auf (FP8 `627.0 → 634.9 MiB` GEMV-Gewichte gegenüber `LB = 12`). Die Tabellen oben enthalten beide Änderungen.

Die Diagramme zeichnet `python3 scripts/render_benchmarks.py` aus [`assets/benchmarks.json`](../../assets/benchmarks.json); die CI führt es mit `--check` aus, das fehlschlägt, wenn ein Diagramm oder eine Tabelle oben nicht mehr zum JSON passt.

---

⬅️ [Versteckte Quantisierung](hidden-quantization.md) · [🌐 Alle Sprachen](../README.md) · [Modell-Benchmarks](model-benchmarks.md) ➡️
