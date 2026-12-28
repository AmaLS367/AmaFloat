🌐 [English](../../../docs/hidden-quantization.md) · [Русский](../ru/hidden-quantization.md) · [简体中文](../zh-CN/hidden-quantization.md) · [日本語](../ja/hidden-quantization.md) · [한국어](../ko/hidden-quantization.md) · [Español](../es/hidden-quantization.md) · [Português (Brasil)](../pt-BR/hidden-quantization.md) · [Français](../fr/hidden-quantization.md) · **Deutsch** · [Italiano](../it/hidden-quantization.md) · [Türkçe](../tr/hidden-quantization.md)

[Überblick](README.md) · [Kommandozeile](cli.md) · [Server](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Ältere GPUs](older-gpus.md) · **Versteckte Quantisierung** · [Beliebige Bitbreite und 8 Bit](varbit-and-8bit.md) · [Modell-Benchmarks](model-benchmarks.md) · [Community-Benchmarks](community-benchmarks.md)

> Diese Seite ist eine Übersetzung. Bei Abweichungen gilt das [englische Original](../../hidden-quantization.md).

---

# 🕵️ Versteckte Quantisierung: quantisierte Gewichte, ausgeliefert als BF16 / F32

Viele Checkpoints auf dem Hub sehen aus wie normales `BF16` oder `F32`, sind es aber nicht: Sie wurden quantisiert (GPTQ, QAT, FP8, MXFP4) und vor dem Hochladen in einen breiten Dtype **zurückdequantisiert**, oder ein `BF16`-Modell wurde als `F32` gespeichert. Jeder Wert ist weiterhin genau `bf16(code × scale)` oder ein auf 32 Bits aufgefüllter `BF16`-Wert, die meisten gespeicherten Bits tragen also keine Information.

AmaFloat findet diese Gewichte **automatisch, ohne Metadaten**, und speichert sie als das, was sie wirklich sind: kleine Codes plus gemeinsame Skalen. Das Dekodieren stellt jeden Wert Bit für Bit wieder her, auf der Platte (`.amaf` v4) wie im VRAM (`amafloat-torch`).

> [!NOTE]
> GPU-Benchmarks ganzer Modelle für Checkpoints über 4 GB stehen noch aus; die Zahlen hier stammen von ganzen Dateien auf der Platte, einzelnen Tensoren aus großen Checkpoints und kleinen Modellen auf einer RTX 3050 Laptop GPU (4 GB).

[Was es findet](#what-it-finds) · [Ergebnisse auf der Platte](#results-on-disk) · [Ergebnisse im VRAM](#results-in-vram) · [Unter der Haube](#under-the-hood) · [Einschränkungen](#limitations) · [Nachmessen](#reproduce)

<a id="what-it-finds"></a>

## 🔎 Was es findet

| Fall | Gesehen bei | Wie es gespeichert wird |
| :--- | :--- | :--- |
| **Ganzzahlige Codes × Skala** pro Zeile, Spalte oder Gruppe von 32 / 64 / 128 (symmetrisch oder mit Nullpunkt, int2 … int8) | Audio- / Vision-Türme von Gemma 4 E2B, GPTQ-Diffusions-UNets, QAT-int4-Checkpoints | `row_int`, `col_int`, `group_int` |
| **FP8 E4M3 × Skala** pro 128 × 128-Block oder pro Zeile | Nach BF16 dequantisierte FP8-Checkpoints (FP8-Stil von DeepSeek / Qwen) | `tile_e4m3`, `row_e4m3` |
| **FP4 E2M1 × 2^e** pro 32 Gewichte entlang einer Zeile oder eine Spalte hinab | Nach BF16 dequantisierte MXFP4- / NVFP4-Checkpoints (gpt-oss) | `group_e2m1`, `tile_e2m1` |
| **BF16-Werte, als F32 gespeichert** (die unteren 16 Bits sind null) | Transformer von Z-Image-Turbo | `f32_wide+…` (die oberen Hälften durchlaufen jeden BF16-Codec) |
| **FP16-Werte, als F32 gespeichert** | Whisper, CLIP (im VRAM) | in `amafloat-torch` direkt nach F32 dekodiert |

Gewöhnliche `BF16`-Gewichte bleiben beim üblichen Huffman-Codec (`bf16_hi_huff`). Der Detektor wechselt nur, wenn das Raster kleiner ist und exakt zurückdekodiert wird. Bei echten trainierten Gewichten schlägt er nie an: LFM3-1.7B und Qwen3.5-0.8B sind unverändert, und der `F32`-Decoder von taesd bleibt, wie er ist.

<a id="results-on-disk"></a>

## 🗜️ Ergebnisse auf der Platte (`.safetensors` → `.amaf`)

**Gespart** ist der Anteil der Originaldatei, der weggefallen ist (höher ist besser).

### Ganze Dateien

| Modell | Was darin versteckt ist | Original | Vorher (Huffman) | **Mit Erkennung** | **Gespart** | Roundtrip |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Gemma 4 E2B-it** | Audio-Turm int2 / int4 pro Zeile, Vision-Turm int8 pro Zeile (232 Tensoren) | 10.246 GB | 6.868 GB (33.0%) | **6.494 GB** | **36.6%** | bitidentisch |
| **EdgeDiffusion UNet** (SD-Turbo, GPTQ) | 107 int8- + 45 int4-Schichten, Gruppe 128 mit Nullpunkten: alle 152 gefunden | 1.284 GB | 0.867 GB (32.5%) | **0.805 GB** | **37.3%** | bitidentisch |
| Transformer von **Z-Image-Turbo**, Shard 3/3 | `BF16`, als `F32` gespeichert (98 Tensoren, untere Hälften zu 100% null) | 4.672 GB | 1.585 GB (66.1%) | **1.585 GB** | **66.1%** | bitidentisch, 98/98 |
| LFM3-1.7B | nichts (Kontrolle) | 3.458 GB | 2.325 GB | 2.325 GB | 32.8% | — |
| Qwen3.5-0.8B | nichts (Kontrolle) | 1.747 GB | 1.177 GB | 1.177 GB | 32.6% | — |

### Einzelne Tensoren aus vollständig quantisierten Checkpoints

| Checkpoint | Tensor | Gefunden | BF16 | Huffman | **Raster** | **Gespart** | Ausnahmen |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **gpt-oss-20b** (MXFP4 → BF16) | `layers.0.mlp.experts.down_proj` `[32, 2880, 2880]` | `tile_e2m1`, 32 × 1 | 530.8 MB | 367.1 MB · 11.07 b/w | **163.1 MB · 4.92 b/w** | **69.3%** | 0 |
| **Gemma 4 12B QAT** (int4 → BF16) | `layers.0.self_attn.k_proj` `[2048, 3840]` | `group_int`, 32 | 15.7 MB | 10.4 MB · 10.62 b/w | **4.6 MB · 4.69 b/w** | **71%** | 0.038% |
| **Qwen3-32B** (FP8 → BF16) | `layers.0.self_attn.k_proj` `[1024, 5120]` | `tile_e4m3`, 128 × 128 | 10.5 MB | 7.1 MB · 10.77 b/w | **4.5 MB · 6.79 b/w** | **57%** | 0.239% |
| gpt-oss-20b | `layers.0.self_attn.k_proj` (Attention ist nicht quantisiert) | — | 2.9 MB | Huffman | — | — | — |

In den Türmen von Gemma 4 E2B: int2-Zeilen kosten **1.9–2.0 b/w** (Huffman: ~10.5), int4-Zeilen **~3.6**, int8-Zeilen **~6.35** (Huffman: 10.8); 0–0.08% Ausnahmen.

**So liest man die Zahlen**

- 🧩 **Teilweise quantisierte Modelle gewinnen ein paar Punkte.** Gemma 4 E2B hat nur seine Audio- und Vision-Encoder quantisiert (~1 GB von 10); das Sprachmodell ist gewöhnliches `BF16` mit den üblichen ~33%. Bei EdgeDiffusion sind die meisten Schichten int8, was etwa 8 Bits braucht.
- 🚀 **Vollständig quantisierte Modelle gewinnen am meisten.** Stammt jede Matrix aus einem dequantisierten int4- / FP4- / FP8-Checkpoint, springt die Ersparnis von ~33% auf **57–71%**: Die Datei schrumpft etwa auf die Größe des ursprünglichen quantisierten Modells und stellt trotzdem die exakten `BF16`-Bytes wieder her.
- 📦 **Als `F32` gespeichertes `BF16`** war mit dem Ebenen-Codec schon ~66% kleiner (untere Hälften aus Nullen kosten nichts). `f32_wide` greift nur, wenn es `var_bit` strikt schlägt (zum Beispiel bei Ausnahmen in der unteren Hälfte oder einem Raster in den oberen Hälften), während einfaches BF16-in-F32 mit 0 Ausnahmen bei `.amaf` v3 bleibt. Der Gewinn im VRAM steht weiter unten.
- ✅ **Jede Datei wird geprüft.** Jedes Raster wird vor dem Schreiben zurückdekodiert und verglichen; bei jedem Lesen wird eine CRC-32 pro Tensor kontrolliert.

<a id="results-in-vram"></a>

## 🎮 Ergebnisse im VRAM (`amafloat-torch`)

`amafloat.compress(module)` nimmt jetzt auch `F32`- und `FP16`-Gewichte und findet Raster selbst. `F32`-Gewichte mit `BF16`- / `FP16`-Werten werden **direkt nach `F32`** dekodiert, das Modell rechnet also weiter in seiner eigenen Präzision, und seine Ausgaben bleiben **bitidentisch**. Rastergewichte liegen im VRAM als gepackte 2 / 4 / 8-Bit-Codes plus Skalen, und ein Dequantisierungs-Kernel baut das exakte Gewicht direkt vor jeder Schicht auf.

### Ganze Modelle (RTX 3050 Laptop GPU, 4 GB)

| Modell | Gewichte | Ausgangsgewichte → AmaFloat | Spitzen-VRAM | Zeit des Vorwärtsdurchlaufs | Ausgabe |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **CLIP ViT-L/14** | `FP16`-Werte in `F32` (219 Schichten) | 1631 → **881 MiB** (−46%) | 1707 → **955 MiB** | 311.9 → 340.8 ms (+9%) | **bitidentisch** |
| **whisper-tiny** | `FP16`-Werte in `F32` (69 Schichten, gebundenes Embedding) | 144 → **123 MiB** | 214 → **191 MiB** | 26.8 → 28.6 ms (+7%) | **bitidentisch** |
| **Qwen3-0.6B** | `BF16` (197 Schichten, gebundenes Embedding) | 1137 → **957 MiB** | 1396 → **1216 MiB** | 48.9 → 58.5 ms | **bitidentisch** |
| taesd (Kontrolle) | echtes `F32` | unangetastet | 273 = 273 MiB | 47.6 ≈ 47.3 ms | identisch |

### Eine Schicht, echte Tensoren: Dekodieren + GEMM gegen ein normales `BF16`-GEMM

| Tensor | Gespeichert als | VRAM (BF16 → Huffman → **Raster**) | Decoding | 4096 Tokens (GEMM) | 1 Token (GEMV) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-32B FP8 `k_proj` | `tile_e4m3` | 10.0 → 6.9 → **5.1 MiB** | 0.12 ms | **1.01×** | 2.6× |
| Gemma 12B QAT `k_proj` | `group_int` / 32 | 15.0 → 10.1 → **4.7 MiB** | 0.13 ms | **1.01×** | 2.4× |
| `down_proj` eines Experten von gpt-oss-20b | `tile_e2m1` 32 × 1 | 15.8 → 11.1 → **4.9 MiB** | 0.19 ms | **1.03×** | 2.5× |

In jeder Zeile beider Tabellen sind die Ausgaben bitidentisch zur `BF16`-Schicht.

**So liest man die Zahlen**

- 🎯 **Diffusion rechnet GEMMs, und dort versteckt sich das Dekodieren.** Bei 4096 Tokens kostet ein Dekodieren 0.12–0.19 ms gegenüber einem GEMM von 4–5 ms: **1.01–1.03×** der normalen Schicht (Huffman: 0.98–1.04×), während das Rastergewicht **3× weniger VRAM als `BF16`** und bis zu 2.3× weniger als Huffman braucht.
- 🧮 **`F32`-Modelle sparen am meisten VRAM.** CLIP-L rechnet weiter in `F32` mit 46% weniger Gewichtsspeicher. Für Z-Image-Turbo (24.6 GB `F32`-Gewichte) heißt das grob 8.4 GB im VRAM (noch nicht Ende-zu-Ende gelaufen).
- 🐢 **Ein Token nach dem anderen ist noch nicht das Ziel.** Ein ganzes Gewicht vor einem GEMV mit einem einzigen Token zu dekodieren kostet 2.4–2.6×. LLM-Decoding verlangt, dass die Codes im GEMV selbst gelesen werden (der Megakernel der Engine tut das für Huffman-Gewichte); ein verschmolzenes Raster-GEMV ist der nächste Schritt.

<a id="under-the-hood"></a>

## 🔧 Unter der Haube

### Der Raster-Codec (`amafloat-core::rowint`)

Jeder Wert wird wiederhergestellt als

```
bf16_rne( value(code) × scale[unit] )         then the exceptions are written over it
```

mit einer IEEE-`f32`-Multiplikation und Rundung zur nächsten geraden Zahl, dieselbe Regel auf der CPU und im CUDA-Kernel. `value(code)` ist die Ganzzahl `code + base` (base = `code_min` oder ein `i16`-Offset pro Einheit bei asymmetrischen GPTQ-Gruppen) oder ein Eintrag eines Gleitkomma-Codebuchs (FP8 E4M3: 256 Muster; FP4 E2M1: 16).

- **Einheiten sind Kacheln der Matrix.** Zeile (`1 × cols`), Spalte (`rows × 1`), Gruppe (`1 × g`, g = 32 / 64 / 128, mit kürzerer letzter Gruppe, wenn g die Zeile nicht teilt) und Kachel (`h × w`: FP8-Blöcke mit 128 × 128, MXFP4-Gruppen mit 32 × 1). 3D-Tensoren werden sowohl als `[d0, d1·d2]` (Faltung) als auch als `[d0·d1, d2]` (gestapelte Experten) probiert.
- **Die Skala anpassen.** Jeder Wert mit seinem Code erlaubt ein Intervall von Skalen (sein BF16-Rundungsintervall geteilt durch den Code); die Skala kommt dorthin, wo sich die meisten Intervalle überlappen. Einzelne Ausreißer werden dann zu Ausnahmen, statt die Anpassung zu verzerren. Anpassungen werden nach ihren Kosten in Bits geordnet (ein feineres Raster verfehlt nie mehr, eine Rangfolge nach Fehlschlägen würde also `s/2` wählen und die Codes verdoppeln).
- **Billiges Verwerfen.** Jedes Layout / Codebuch wird zuerst an 16 Stichprobeneinheiten probiert (mit einer schnellen Zählung verschiedener Werte). Gewöhnliche Gewichte scheitern dort, ein ganzes Modell ohne Fund kostet daher Sekunden (LFM3-1.7B: 2 s).
- **`-0.0`.** Es bekommt bei ganzzahligen Codes ein eigenes Symbol (Tensoren mit simulierter Quantisierung sind voll davon); Gleitkomma-Codebücher haben es von Haus aus.
- **Ausnahmen.** Höchstens 1% eines Tensors (Index `u32` + Originalbits); 0–0.24% bei den Checkpoints oben.
- **Zwei Metriken.** Auf der Platte sind die Codes entropiekodiert (`Metric::Coded`); im VRAM sind sie mit festen 2 / 4 / 8 Bits gepackt (`Metric::Packed`), was ein anderes Layout wählen kann (Experten von gpt-oss: `col_int` von der Platte würde im VRAM 8-Bit-Codes kosten, `tile_e2m1` kostet 4).

### `.amaf` v4

Neue Datenformate `row_int` / `col_int` / `group_int` / `tile_int`, `row_e4m3` / `tile_e4m3`, `group_e2m1` / `tile_e2m1` und `f32_wide` (ein `F32`-Tensor, dessen obere Hälften ein innerer `BF16`-Inhalt sind, plus Ausnahmen der unteren Hälfte). Eine Datei wird nur dann als v4 geschrieben, wenn sie eines davon nutzt; sonst bleibt sie v3 und für ältere Builds lesbar. (v5 und v6 ergänzen Deltas gegen ein Basismodell und Tabellen pro Gruppe für gepackte quantisierte Gewichte.)

### `amafloat-torch`

| Quellgewicht | In VRAM | Dekodiert nach |
| :--- | :--- | :--- |
| `BF16` | Huffman-Daten oder Rastercodes, wenn das Gewicht ein Raster ist | `BF16` (oder `FP16` mit `set_dtype`) |
| `FP16` | Huffman-Daten der 16-Bit-Werte | `FP16` |
| `F32` mit `BF16`-Werten (≤ 1% Ausnahmen) | Huffman-Daten der oberen Hälften + Ausnahmen | `F32` (exakt) |
| `F32` mit `FP16`-Werten (≤ 1% Ausnahmen) | Huffman-Daten der `FP16`-Werte + Ausnahmen | `F32` (exakt) |
| echtes `F32` | unangetastet | — |

Gebundene Gewichte (Embedding + LM-Kopf) sind ein einziger Eintrag für alle ihre Module. Die Arbeitsplätze sind auf das Modell zugeschnitten, und die größten Gewichte bleiben dekodiert, wenn ihr Streaming mehr VRAM kosten würde, als es spart (`pin_large=True`).

<a id="limitations"></a>

## ⚠️ Einschränkungen

- **Vollständig quantisierte Checkpoints wurden an einzelnen Tensoren gemessen**, nicht an ganzen Dateien (gpt-oss-20b, Gemma 4 12B QAT, Qwen3-32B FP8). Z-Image-Turbo wurde an Shard 3 von 3 geprüft.
- **Noch kein GPU-Benchmark ganzer Modelle** für die großen Fälle (Z-Image-Turbo `F32`, gpt-oss-20b): Die Vergleichsmodelle passen nicht auf eine 4-GB-GPU.
- **Die LLM-Engine nutzt noch keine Raster im VRAM.** `amafloat-run` dekodiert `.amaf`-v4-Dateien exakt, Rastertensoren werden beim Laden aber zu `BF16` / Huffman entfaltet; ein verschmolzenes Raster-GEMV ist geplant.
- **Raster in `amafloat-torch` brauchen zusammenhängende, zeilenweise abgelegte Gewichte**; andere Layouts fallen auf Huffman zurück.
- FP8-Gewichte, die mit einer anderen Skalenregel als `f32` dequantisiert wurden, oder FP4 mit `E4M3`-Gruppenskalen (NVFP4), die in `f32` nicht exakt sind, können mehr Ausnahmen zeigen oder unerkannt bleiben.

<a id="reproduce"></a>

## 🔁 Nachmessen

```bash
# On disk: compress, verify bit for bit, inspect the encodings
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat info model.amaf

# What the detector finds in a file (no file written)
cargo run --release -p amafloat-core --example rowint_scan -- model.safetensors

# In VRAM: baseline vs amafloat (bit-identical outputs, peak VRAM, time)
python scripts/bench_torch_wide.py clip models/clip-vit-large-patch14
python scripts/bench_torch_wide.py whisper models/whisper-tiny
python scripts/bench_torch_wide.py taesd models/taesd
python scripts/bench_torch_wide.py lm models/qwen3-0.6b

# One layer: decode + GEMM / GEMV vs BF16, grid vs Huffman (one tensor per file)
python scripts/bench_grid_layers.py tensor.safetensors --tokens 4096,1
```

Gemessen auf einer NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, `sm_86`), CUDA 13, PyTorch 2.14. Schichtzeiten sind Mittelwerte über 50 Läufe nach dem Aufwärmen; die erste in einem Prozess gemessene Konfiguration kann ein paar Prozent langsamer erscheinen (kalte Takte), daher wurden die Läufe in beiden Reihenfolgen wiederholt.

---

⬅️ [Ältere GPUs](older-gpus.md) · [🌐 Alle Sprachen](../README.md) · [Beliebige Bitbreite und 8 Bit](varbit-and-8bit.md) ➡️
