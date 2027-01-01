🌐 [English](../../../docs/model-benchmarks.md) · [Русский](../ru/model-benchmarks.md) · [简体中文](../zh-CN/model-benchmarks.md) · [日本語](../ja/model-benchmarks.md) · [한국어](../ko/model-benchmarks.md) · [Español](../es/model-benchmarks.md) · [Português (Brasil)](../pt-BR/model-benchmarks.md) · [Français](../fr/model-benchmarks.md) · **Deutsch** · [Italiano](../it/model-benchmarks.md) · [Türkçe](../tr/model-benchmarks.md)

[Überblick](README.md) · [Kommandozeile](cli.md) · [Server](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Ältere GPUs](older-gpus.md) · [Versteckte Quantisierung](hidden-quantization.md) · [Beliebige Bitbreite und 8 Bit](varbit-and-8bit.md) · **Modell-Benchmarks** · [Community-Benchmarks](community-benchmarks.md)

> Diese Seite ist eine Übersetzung. Bei Abweichungen gilt das [englische Original](../../model-benchmarks.md).

---

# 📊 Modell-Benchmarks

Der eigenständige Megakernel (`amafloat-run`) führt jedes Modell unten auf drei Arten aus, mit denselben Gewichten. Das sind Messwerte für diese Modelle und GPUs, kein allgemeines Versprechen einer Beschleunigung.

[RTX 3050](#rtx-3050) · [Spekulativ und MTP](#speculative-decoding) · [Gemma 4 in 4 GB](#gemma-4-e2b-in-4-gb) · [T4](#t4) · [Nanbeige4.3-3B](#nanbeige43-3b-looped-layers) · [Phi-4-mini / Phi-3.5-mini](#phi-4-mini-and-phi-35-mini) · [Qwen4-35B-A3B](#qwen4-35b-a3b-routed-experts-in-host-ram) · [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b-full-precision-in-48-gb) · [Dory 2.0 4B](#dory-20-4b-four-loops-on-a-t4) · [Größe auf der Platte](#size-on-disk) · [Qualität](#quality) · [Methodik](#methodology) · [Nachmessen](#reproduce)

## ⚙️ Drei Arten, dieselben Gewichte auszuführen

| Variante | Befehl | Auf der Platte | In VRAM |
| :--- | :--- | :--- | :--- |
| **safetensors → BF16** | `amafloat-run --model DIR` | originaler Checkpoint | BF16 |
| **`.amaf` → BF16** | `--weights model.amaf` | ~67 % | BF16, beim Laden dekodiert |
| **`.amaf` → `--hz`** | `--weights model.amaf --hz` | ~67 % | Huffman-kodiert, innerhalb der GEMVs dekodiert |

<a id="rtx-3050"></a>

## 💻 RTX 3050 Laptop · 4 GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-3050-benchmarks-dark.svg">
  <img src="../../assets/rtx-3050-benchmarks-light.svg" alt="RTX 3050: gesamter VRAM und Decoding-Geschwindigkeit, BF16 gegen AmaFloat --hz, für SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B, LFM3-1.7B und Gemma-4-E2B-it" width="900">
</picture>

| Modell | Variante | Laden | VRAM (gesamt) | GEMV-Gewichte | Decoding, tok/s | gegen BF16 | PPL | Logits gegenüber BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **SmolLM2-360M** | safetensors → BF16 | 0.54 s | 936 MiB | 690 MiB | 195.5 (195.2–195.6) | — | 9.1807 | — |
| | `.amaf` → BF16 | 0.73 s | 936 MiB | 690 MiB | 195.1 (194.7–195.6) | −0.2 % | — | identisch |
| | `.amaf` → `--hz` | 1.03 s | **744 MiB** | 510 MiB | **201.9** (201.2–202.6) | +3.3 % | 9.1807 | identisch |
| **Qwen2.5-0.5B** | safetensors → BF16 | 0.65 s | 1064 MiB | 942 MiB | 153.0 (152.9–153.0) | — | 8.6705 | — |
| | `.amaf` → BF16 | 0.92 s | 1064 MiB | 942 MiB | 152.9 (152.8–153.0) | −0.1 % | — | identisch |
| | `.amaf` → `--hz` | 1.26 s | **776 MiB** | 649 MiB | **174.3** (173.8–174.6) | +13.9 % | 8.6705 | identisch |
| **Qwen3-0.6B** | safetensors → BF16 | 0.86 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | — | 12.5496 | — |
| | `.amaf` → BF16 | 1.10 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | 0.0 % | — | identisch |
| | `.amaf` → `--hz` | 1.51 s | **1320 MiB** | 786 MiB | **147.1** (146.8–147.4) | +15.9 % | 12.5496 | identisch |
| **Qwen3.5-0.8B** | safetensors → BF16 | 1.00 s | 1640 MiB | 1434 MiB | 101.9 (101.8–101.9) | — | 10.8164 | — |
| | `.amaf` → BF16 | 1.38 s | 1640 MiB | 1434 MiB | 101.9 (101.9–102.0) | 0.0 % | — | identisch |
| | `.amaf` → `--hz` | 1.85 s | **1192 MiB** | 989 MiB | **121.3** (120.9–121.7) | +19.0 % | 10.8164 | identisch |
| **LFM3-1.7B** | safetensors → BF16 | 2.39 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | — | 9.6590 | — |
| | `.amaf` → BF16 | 3.12 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | 0.0 % | — | identisch |
| | `.amaf` → `--hz` | 3.89 s | **2440 MiB** | 2250 MiB | **58.2** (57.8–58.6) | +23.3 % | 9.6590 | identisch |
| **Gemma-4-E2B-it** | safetensors → BF16 | — | passt nicht | 4384 MiB | — | — | — | — |
| | `.amaf` → BF16 | — | passt nicht | 4384 MiB | — | — | — | — |
| | `.amaf` → `--hz` | 7.47 s | **3144 MiB** | 2925 MiB | **42.5** (42.4–42.6) | — | 62.23 | [siehe Qualität](#quality) |

*GEMV-Gewichte* sind die Matrizen, die der Megakernel pro Token durchläuft (Schichten plus Embedding / `lm_head`). *VRAM (gesamt)* enthält zusätzlich den KV-Cache (4096 Tokens bei Llama-artigen Modellen), Aktivierungen und den CUDA-Kontext. Decoding ist das Mittel aus 3 Runden, min–max in Klammern.

**So liest man die Zahlen**

- 💾 **`.amaf` → BF16 spart nur Plattenplatz**, etwa 33 %. Nach dem Laden ist der Lauf derselbe wie aus safetensors: gleicher VRAM, gleiche Geschwindigkeit. Das Laden dauert 0.2–0.7 s länger als aus einer safetensors-Datei im Cache: Die CPU dekodiert die Gewichte mit 1–4 GB/s.
- ⚡ **`.amaf` → `--hz` spart auch VRAM**: 192–1056 MiB, die GEMV-Gewichte schrumpfen um 26–32 %. Das Decoding wird schneller, weil jedes Token weniger Bytes liest, und der Gewinn wächst mit der Modellgröße: +3 % bei SmolLM2-360M, +14 % bei Qwen2.5-0.5B, +16 % bei Qwen3-0.6B, +19 % bei Qwen3.5-0.8B, **+23 % bei LFM3-1.7B**. Das Laden dauert 0.5–1.5 s länger: Die Matrizen werden in das GEMV-Layout umkodiert.
- 🐢 **SmolLM2-360M gewinnt am wenigsten**: Seine GEMVs sind kurz, daher bestimmen feste Kosten (Barrieren, Attention, Normen) den Schritt.
- 🆕 **Gemessen mit der aktuellen Engine** (2026-12-18, `fad432e`): Standard-Layout HZ2 (gepaarte Vorwärts-/Rückwärtsströme, Höhen pro Paar, `L2::128B`-Prefetch-Hinweise) und die Kernel-Arbeit seit dem ersten Lauf der Suite. Gegenüber jenem Lauf (HZ v1) ist `--hz` bei jedem Modell 3–7 % schneller (Qwen3.5-0.8B `117.7 → 121.3`, LFM3-1.7B `56.4 → 58.2`, Qwen2.5-0.5B `163.2 → 174.3 tok/s`), BF16 bewegte sich um 0–2 %, die `--hz`-GEMV-Gewichte sind ~2 % kleiner, und Gemma-4-E2B-it lädt in 7.5 s statt 11 s.

<a id="speculative-decoding"></a>

### ⚡ Spekulatives Decoding (`--spec` / `--mtp`) auf der RTX 3050

Der CUDA-Megakernel unterstützt die Prüfung von T Tokens (`SPEC_T = 4`, BF16, `--hz`, `--kvz` und Split-K) mit **byteidentischer Greedy-Ausgabe** zum normalen Decoding: `--spec` entwirft per Suche im Prompt aus dem Kontext bei jedem unterstützten Modell außer Dory 2.0, und `--mtp` (Qwen3.5 und SenseNova-Loop, schließt `--spec` ein, nicht mit `--kvz`) entwirft mit dem eingebauten `mtp.*`-Kopf des Modells.

| Modell und Modus | Aufgabe | Normal | Spekulativ | Beschleunigung |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | Code-Änderung | 127 tok/s | **226 tok/s** | ×1.78 |
| **Qwen3-0.6B** (`BF16 --spec`) | Wiederholte Liste | 127 tok/s | **345 tok/s** | ×2.71 |
| **Qwen3-0.6B** (`--hz --spec`) | Code-Änderung / Wiederholte Liste | 147 / 149 tok/s | **194 / 304 tok/s** | ×1.33 / ×2.03 |
| **Qwen3.5-0.8B** (`BF16 --spec`) | Code-Änderung | 102 tok/s | **277 tok/s** | ×2.72 |
| **Qwen3.5-0.8B** (`--hz --spec`) | Code-Änderung | 121 tok/s | **246 tok/s** | ×2.04 |
| **Qwen3.5-0.8B** (`BF16 --mtp`, 400 tok) | Geschichte / Zusammenfassung / Code / Code-Änderung | 102 tok/s | **129 / 133 / 189 / 253 tok/s** | ×1.27 – ×2.49 |
| **Qwen3.5-0.8B** (`--hz --mtp`, 400 tok) | Geschichte / Zusammenfassung / Code / Code-Änderung | 121 tok/s | 116 / 121 / **171 / 229 tok/s** | bis zu ×1.90 |

Greedy, `--chat`, bis zu 400 Tokens, Mittel aus 3 verschränkten normalen / spekulativen Runden; die Ausgabe ist in jeder Runde byteidentisch. Mit `--hz` ist der Prüfschritt durch die ALU begrenzt, daher lohnen sich Entwürfe bei Prosa weniger. Das Entwurfsmodell DFlash 2 (`--dflash`) ist auf der T4 gemessen: [Nanbeige4.3-3B mit DFlash 2](#nanbeige-dflash2).

<a id="gemma-4-e2b-in-4-gb"></a>

### 💎 Gemma 4 E2B in 4 GB

"E2B" zählt die *effektiven* Parameter, etwa 2 B pro Token. Der Text-Decoder enthält etwa 4.7 B:

| Teil | Parameter | BF16 | AmaFloat `--hz` |
| :--- | ---: | ---: | ---: |
| 35 Decoder-Schichten | ~1.9 B | 3590 MiB | |
| Embedding (262144 × 1536, gebundener `lm_head`) | ~0.4 B | 768 MiB | |
| Eingabeprojektion pro Schicht | ~14 M | 26 MiB | |
| **Bei jedem Token gelesene GEMV-Gewichte (VRAM)** | | **4384 MiB** | **2925 MiB** |
| Embedding-Tabelle pro Schicht (eine Zeile pro Token) | ~2.35 B | 4.7 GB, gepinnter Host-RAM | gleich |
| **VRAM gesamt** | | **passt nicht in 4 GB** | **3144 MiB** (≈ 600 MiB frei) |

Die Embedding-Tabelle pro Schicht wird über PCIe gelesen, eine Zeile von 17.5 KB pro Token, und bleibt deshalb in beiden Fällen im Host-RAM. Selbst ohne sie übersteigt BF16 die 4-GB-Karte, noch vor KV-Cache oder Aktivierungen. Mit `--hz` passen dieselben Gewichte mit Reserve und dekodieren mit **42.5 tok/s**.

<a id="t4"></a>

## 🖥️ Tesla T4 · 16 GB: 7–9B-Modelle, die nur mit AmaFloat passen

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/t4-benchmarks-dark.svg">
  <img src="../../assets/t4-benchmarks-light.svg" alt="Tesla T4: gesamter VRAM und Decoding-Geschwindigkeit mit AmaFloat --hz für Qwen2.5-7B, Qwen3-8B und Qwen3.5-9B; BF16 geht der Speicher aus" width="900">
</picture>

| Modell | GEMV-Gewichte BF16 | BF16 | GEMV-Gewichte `--hz` | VRAM `--hz` (gesamt) | Decoding `--hz`, tok/s | PPL (`--hz`) |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| **Qwen2.5-7B-Instruct** | 14525 MiB | **passt nicht** | 9990 MiB | **10344 MiB** | **16.7** (16.5–16.9) | 5.6715 |
| **Qwen3-8B** | ~15620 MiB | **passt nicht** (Speicher reicht nicht) | 10834 MiB | **11528 MiB** | **15.4** (15.35–15.36) | 6.9200 |
| **Qwen3.5-9B** | ~17076 MiB | **passt nicht** (Speicher reicht nicht) | 11681 MiB | **12104 MiB** | **15.2** (ein Lauf) | 5.5244 |
| **SenseNova-Loop-9B** ³ | ~17076 MiB | **passt nicht** | 11549 MiB | **12754 MiB** | **8.3** (ein Lauf) | — |

Mit ~ markierte BF16-GEMV-Größen sind aus den Formen berechnet: Der BF16-Lauf bricht ab, bevor er sie ausgibt.

³ [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) führt 24 seiner 32 Schichten zweimal aus, ein Token braucht also 56 Schichtdurchläufe, und sein VRAM enthält einen KV-Cache pro Durchlauf (448 MiB). 250 Tokens; gemessen mit dem Build kurz vor der Änderung der `--kvz`-Aufteilung im [Änderungsprotokoll](../../../CHANGELOG.md). Mit `--mtp` (13556 MiB) ist der Text derselbe. Gegenüber dem eigenen `transformers`-Code des Modells (BF16) wählt die Engine in 64 von 64 Schritten dasselbe Greedy-Token. `--kvz` braucht 347 MiB statt 448 MiB, mit bitidentischen Logits über 100 Tokens.

- ⏱️ **Das Laden dauert 130–150 s** auf der T4-VM: Die Gewichte werden auf 2 CPU-Kernen in das GEMV-Layout umkodiert. Der Host-RAM erreicht in der Spitze 7–8 GB: Tensoren werden direkt aus der eingeblendeten `.safetensors` gelesen oder einzeln aus der `.amaf` dekodiert, daher lädt auch ein Modell, das größer als der RAM ist.
- 🐢 **Wo BF16 passt, ist `--hz` auf einer T4 etwa 10 % langsamer** (Qwen3-0.6B: 171 → 153 tok/s; Qwen3.5-0.8B: 144 → 132). Die T4 hat wenig Rechenleistung pro Byte Bandbreite, daher wird das Dekodieren des Huffman-Stroms zur Grenze, nicht das Lesen des Speichers. Auf der RTX 3050 sind dieselben Kernel 3–23 % schneller als BF16. Auf einer T4 liegt der Gewinn im Speicher: 7–9B-Modelle, die sonst nicht passen.

<a id="nanbeige43-3b-looped-layers"></a>

### 🔁 Nanbeige4.3-3B: Schichten in Schleife

[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) führt seine 22 Llama-Schichten **zweimal pro Token** aus (`num_loops: 2`): dieselben Gewichte, ein KV-Cache pro Durchlauf, die abschließende Norm zwischen den Durchläufen auf das Residuum angewandt. Jedes Token durchläuft die Schichten zweimal, liest also pro Token etwa so viel wie ein 6–7B-Modell.

| Variante | Laden | VRAM (gesamt) | GEMV-Gewichte | Decoding, tok/s | gegen BF16 | PPL | Logits gegenüber BF16 |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16 | 43.1 s | 8914 MiB | 7953 MiB | 18.7 (18.70–18.73) | — | 21.5205 | — |
| `.amaf` → BF16 | 41.3 s | 8914 MiB | 7953 MiB | 18.7 (18.69–18.70) | −0.1 % | — | identisch |
| `.amaf` → `--hz` | 76.9 s | **6706 MiB** | 5487 MiB | 15.0 (15.00–15.04) | −19.8 % | 21.5205 | identisch |

- 💾 **`--hz` spart 2.2 GB VRAM** (GEMV-Gewichte −31 %). Das Decoding ist auf der T4 20 % langsamer: Jedes Gewicht wird pro Token zweimal dekodiert, und die T4 ist beim Huffman-Strom durch die Rechenleistung begrenzt (siehe oben). Auf GPUs mit mehr Rechenleistung pro Byte schlagen dieselben Kernel BF16 bei anderen Modellen (RTX 3050: +3–23 %); dieses 3B-Modell passt selbst mit `--hz` (6.7 GB) nicht in 4 GB und wurde deshalb nur auf der T4 gemessen.
- 🧾 **`transformers` auf derselben T4** (BF16, eager Attention): dieselben 5 wahrscheinlichsten nächsten Tokens für den Standard-Prompt (das 4. und 5. vertauscht), Logits innerhalb von 0.83 (Mittel 0.19) bei einem höchsten Logit von 26.9, Perplexität 21.5536 gegen 21.5205 über dieselben 1023 Tokens (NLL −0.05 %), nach 44 Schichtdurchläufen mit anderer Summationsreihenfolge. Bei einem kleinen zufälligen Nanbeige (3 Schichten × 2 Schleifen) liegt der Megakernel so nah am `fp32`-Modell wie das BF16 von `transformers` selbst (NLL 12.8998 gegen fp32 12.8995, BF16 12.9024), für Decoding, gebündelten Prefill, `--hz` und `--kvz`.
- 🧩 Die Varianten FP8 / INT8 / INT4 / GGUF sind bereits quantisiert: AmaFloat komprimiert nur BF16.

<a id="nanbeige-dflash2"></a>

#### ⚡ Spekulatives Decoding mit dem Entwurfsmodell DFlash 2 (T4)

[Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2) ist ein Block-Diffusions-Entwerfer mit 5 Schichten (1.745 GB → **1.173 GB** als `.amaf`, 67.2 %). Mit `--dflash` liest er die verborgenen Zustände des Zielmodells aus dem Megakernel und entwirft einen Block aus 7 Tokens; die 4-Token-Prüfung kontrolliert die ersten 3. `--spec` (Suche im Prompt) und `--dflash` sind getrennte Modi, jeweils gegen normales Decoding desselben Zielmodells:

| Zielmodell | Aufgabe | Normal | `--spec` (Suche im Prompt) | `--dflash` (DFlash 2) |
| :--- | :--- | ---: | ---: | ---: |
| `.amaf` → BF16 | Chat (Farben des Himmels) | 18.7 tok/s | 19.0 tok/s · ×1.01 · 1.30 tok/verify | **24.7 tok/s · ×1.32** · 2.19 tok/verify |
| `.amaf` → BF16 | Code (ISO-8601-Parser) | 18.7 tok/s | 24.3 tok/s · ×1.30 · 1.92 tok/verify | **33.4 tok/s · ×1.79** · 2.85 tok/verify |
| `.amaf` → BF16 | Mathe (zwei Züge) | 18.6 tok/s | 23.4 tok/s · ×1.26 · 1.79 tok/verify | **35.3 tok/s · ×1.90** · 3.05 tok/verify |
| `.amaf` → `--hz` | Chat | 16.2 tok/s | 15.5 tok/s · ×0.96 · 1.29 tok/verify | **20.1 tok/s · ×1.24** · 2.17 tok/verify |
| `.amaf` → `--hz` | Code | 16.1 tok/s | 20.3 tok/s · ×1.26 · 1.93 tok/verify | **28.5 tok/s · ×1.77** · 2.85 tok/verify |
| `.amaf` → `--hz` | Mathe | 16.1 tok/s | 19.2 tok/s · ×1.19 · 1.80 tok/verify | **28.8 tok/s · ×1.79** · 3.05 tok/verify |

> [!NOTE]
> **So liest man die Zahlen.** "tok/verify" sind die Tokens, die ein Prüfschritt liefert (die angenommenen Entwürfe plus das eigene nächste Token des Zielmodells, höchstens 4). Ein DFlash-Zyklus kostet auf der T4 etwa **18 ms Entwurf + 68 ms Prüfung** (BF16; 82–87 ms mit `--hz`) gegenüber einem normalen Schritt von 53 ms, lohnt sich also ab etwa 1.6 Tokens pro Prüfung. Die Suche im Prompt entwirft umsonst und rechnet sich ab etwa 1.3, was sie nur bei Code und Mathe übertrifft. Die Ausgabe ist in allen 6 Läufen **byteidentisch** zum normalen Decoding (und in 6 weiteren eines früheren Builds), und die Entwürfe stimmen an 95 % der Positionen mit dem PyTorch-Referenzentwerfer von z-lab überein.

- 📏 Greedy, `--chat`, 400 Tokens, `--ctx 2048`, Grafiktakt auf 1590 MHz fixiert, ein Lauf pro Zelle (normal und `--spec` stimmen auf 1 % mit einem früheren Lauf über 2 Runden überein). VRAM: 8.4 GB normal, 12.1 GB mit dem Entwurfsmodell (BF16). Seitdem kopiert der Drafter Embedding und `lm_head` nicht mehr: 10.6 GB mit BF16, 7.9 GB mit `--hz`.
- 🔩 **Zwei Korrekturen für die T4 haben das ermöglicht:** Die 4-Token-Prüfung der Down-Projektion des MLP (4 × 10752 BF16-Eingaben, 86 KB) sprengte die 64 KB Shared Memory der T4, daher werden die nicht passenden Tokens im globalen Speicher bereitgestellt (die `_xg`-Prüf-Builds, gleiche Summationsreihenfolge); und BF16-GEMMs von cuBLAS liefen auf `sm_75` (ohne BF16-Tensor-Cores) mit 30–55 GB/s, daher nutzen die 8-zeiligen GEMMs des Entwurfsmodells einen eigenen GEMV-Kernel (ein Entwurf 78 ms → 18 ms).
- 🧪 **Eine 8-Token-Prüfung** (alle 7 Entwürfe) liefert mehr Tokens pro Prüfung (2.44 / 3.84 / 4.16), braucht auf der T4 aber 108–111 ms und ist deshalb bei allen drei Prompts langsamer (18.8 / 29.7 / 32.4 tok/s): Es bleibt bei der 4-Token-Prüfung.

<a id="phi-4-mini-and-phi-35-mini"></a>

### 🔷 Phi-4-mini und Phi-3.5-mini

Beide sind Phi-3-Decoder mit 3.8 B (`model_type` `phi3`, verschmolzene `qkv_proj` / `gate_up_proj`, `longrope`). [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) hat Attention mit gruppierten Abfragen, RoPE auf 96 seiner 128 Kopfdimensionen und ein 200k-Vokabular mit gebundenem Embedding. [Phi-3.5-mini-instruct](https://huggingface.co/microsoft/Phi-3.5-mini-instruct) hat 32 KV-Köpfe mit 96 Dimensionen, daher belegt sein KV-Cache bei Kontext 4096 1.5 GB.

| Modell | Variante | Laden | VRAM (gesamt) | GEMV-Gewichte | Decoding, tok/s | gegen BF16 | PPL | Logits gegenüber BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **Phi-4-mini-instruct** | safetensors → BF16 | 24–36 s | 8050 MiB | 7316 MiB | 33.7 (33.61–33.70) | — | 6.5479 | — |
| | `.amaf` → BF16 | 31–36 s | 8050 MiB | 7316 MiB | 33.6 (33.59–33.69) | 0.0 % | — | identisch |
| | `.amaf` → `--hz` | 50–62 s | **5938 MiB** | 5024 MiB | 29.1 (28.91–29.40) | −13.4 % | 6.5479 | identisch |
| | `.amaf` → `--hz --kvz` | 59 s | **5874 MiB** | 5024 MiB | 28.3 (ein Lauf) | | | argmax gleich ¹ |
| **Phi-3.5-mini-instruct** | safetensors → BF16 | 27–35 s | 9042 MiB | 7288 MiB | 34.5 (34.51–34.54) | — | 4.4566 | — |
| | `.amaf` → BF16 | 32–35 s | 9042 MiB | 7288 MiB | 34.5 (34.50–34.51) | 0.0 % | — | identisch |
| | `.amaf` → `--hz` | 48–53 s | **6930 MiB** | 4977 MiB | 29.8 (29.70–29.92) | −13.7 % | 4.4566 | identisch |
| | `.amaf` → `--hz --kvz` | 48 s | **6642 MiB** | 4977 MiB | 29.0 (ein Lauf) | | | identisch |

¹ Vor 0.3.0 gemessen, als `--kvz` die Attention-Schlüssel anders aufteilte (Logits innerhalb von 0.25). Seit 0.3.0 nutzen beide dieselbe Aufteilung, und die Logits sind bitidentisch ([Änderungsprotokoll](../../../CHANGELOG.md)).

- 💾 **`--hz` spart bei beiden 2.1 GB VRAM** (GEMV-Gewichte −31 %); `--kvz` verkleinert den KV-Cache bei Kontext 4096 `512 → 406 MiB` (Phi-4-mini) und `1536 → 1222 MiB` (Phi-3.5-mini). Das Decoding ist auf der T4 13–14 % langsamer, wie bei den anderen Modellen dort: Die Grenze ist der Huffman-Strom, nicht der Speicher. Keines passt selbst mit `--hz` in 4 GB, daher wurden beide nur auf der T4 gemessen.
- 🧾 **`transformers` 5.27.1 auf derselben T4** (BF16, eager Attention): dasselbe nächste Token (` Paris`) für den Standard-Prompt, Logits innerhalb von 0.375 / 0.25 (Mittel 0.045 / 0.058), Perplexität `6.5616` gegen `6.5479` (Phi-4-mini, NLL −0.11 %) und `4.4608` gegen `4.4566` (Phi-3.5-mini, NLL −0.06 %) über dieselben 1023 Tokens. Die Engine nutzt bis `--ctx 4096` (Standard) die kurzen longrope-Faktoren, wie `transformers` bei solchen Sequenzen; ein größeres `--ctx` nutzt die langen Faktoren für den ganzen Kontext.
- 📥 Zum Download bereit: [AmaLS367/Phi-4-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-4-mini-instruct-AmaFloat), [AmaLS367/Phi-3.5-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-3.5-mini-instruct-AmaFloat).

<a id="kvz-t4"></a>

### 🗜️ Verlustfreier KV-Cache (`--kvz`) auf der T4

BF16-Cache gegen `--kvz`, `--ctx 8192`, ein WikiText-2-Prompt mit 3255 Tokens (gebündelter Prefill), dann 256 Decoding-Tokens. SM-Takt auf 1590 MHz fixiert (`nvidia-smi -lgc 1590`); ohne Fixierung schwankte derselbe Lauf zwischen den Runden um bis zu 35 %. Decoding: Programm `95f6fc7`; Perplexität neu gemessen auf `wiki.test.raw` mit `cf90abe`.

| Modell | KV-Cache bei `--ctx 8192` | Decoding bei ~3.3k Kontext, ms/token | PPL BF16-Cache → `--kvz` | Überlaufpool |
| :--- | ---: | :--- | :--- | ---: |
| Qwen3-0.6B | 896 → 704 MiB (0.79×) | 8.33 → 9.63 (+15.6 %) | 15.175 → 15.152 | 0.24 MiB |
| Llama-3.2-3B-Instruct | 896 → 705 MiB (0.79×) | 30.93 → 31.81 (+2.9 %) | 9.022 → 9.022 | 0 |
| Qwen2.5-7B-Instruct (`--hz`) | 448 → 356 MiB (0.80×) | 70.91 → 71.17 (+0.4 %) | 4.557 → 4.556 | 0.03 MiB |
| Qwen3-8B (`--hz`) | 1152 → 909 MiB (0.79×) | 76.79 → 77.51 (+0.9 %) | 7.271 → 7.271 | 0.67 MiB |
| Qwen3.5-9B (`--hz`) | 256 → 198 MiB (0.77×) | 75.25 → 76.42 (+1.6 %) | 6.640 → 6.631 | 0.01 MiB |

- 📉 **Je größer das Modell, desto weniger kostet `--kvz`**: Attention ist ein kleinerer Teil des Schritts, daher geht das Dekodieren der Cache-Zeilen in den Gewichtszugriffen unter (+0.4–1.6 % bei 7–9B, +15.6 % bei Qwen3-0.6B).
- 📦 **Der Überlaufpool bleibt bei allen fünf Modellen fast leer** (höchstens 0.67 MiB, < 0.1 % des Caches): Ihre K/V-Zeilen passen in das Format mit fester Schrittweite. Llama 3.2 und Qwen2.5-7B (7 q-Köpfe pro KV-Kopf, ein Kopf jeder Gruppe läuft also ungepaart) sind neue Familien für KVZ.
- 🎯 **Perplexität innerhalb von 0.2 %**: Der Cache selbst ist bitgenau; der Unterschied kam von der Summationsreihenfolge der aufgeteilten Decoding-Attention. Seit 0.3.0 nutzt `--kvz` dieselbe Aufteilung wie der normale Cache, die Logits sind also bitidentisch (siehe [README](README.md#kvz)).

Decoding: Median aus 4 Runden, BF16 und `--kvz` verschränkt. Perplexität: WikiText-2-Test, die ersten 1024 Tokens per Prefill, die nächsten 1024 bewertet (`--ppl-tokens 2048 --ppl-prefill 1024`), daher nicht mit der PPL-Spalte oben vergleichbar.

<a id="qwen4-35b-a3b-routed-experts-in-host-ram"></a>

## 🧩 Qwen4-35B-A3B: geroutete Experten im Host-RAM

Qwen4 MoE: 40 Schichten (Gated DeltaNet + dünn besetzte QSA-Attention), 4 Hyper-Connection-Ströme, 256 Experten (Top 8) + ein geteilter Experte, N-Gramm-Embeddings. 114 GB in BF16, davon 64 GB geroutete Experten. Der Megakernel hält alles außer den Experten im VRAM und platziert die Experten Schicht für Schicht: im VRAM, solange `--expert-vram` (MiB) reicht, der Rest in seitenfixiertem Host-RAM, den die GPU über PCIe liest, nur die 8 gewählten Experten pro Schicht und Token. Die N-Gramm-Tabellen (~40 GB) werden nicht geladen: Die 16 Zeilen, die ein Token braucht, werden aus dem eingeblendeten Checkpoint gelesen; aus einer `.amaf` werden nur die kodierten Blöcke mit diesen Zeilen dekodiert.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="Qwen4-35B-A3B auf einer L40S: von den gerouteten Experten belegter Host-RAM und Decoding-Geschwindigkeit für die Expertenplatzierungen in BF16 und --hz" width="900">
</picture>

**"RTX-5090-Budget"** bildet die 32-GB-Karte nach: `--expert-vram 24000` gibt den Experten 24000 MiB, und der Rest des Modells, der Cache und der CUDA-Kontext bringen die Summe auf ~28 GB.

| Variante | Experten: VRAM + Host-RAM | VRAM (unser Prozess) | Host-RAM (unser Prozess) | Laden | Decoding, tok/s | gegen BF16 | PPL | Logits gegenüber BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16, 5090-Budget | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 34 s | 15.3 (14.3–15.9) | — | 3.9453 | — |
| `.amaf` → BF16, 5090-Budget | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 47 s | 15.4 (14.6–15.8) | +0.5 % | — | identisch |
| safetensors → `--hz`, 5090-Budget | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 60 s | **22.3** (22.31–22.35) | +46 % | — | identisch |
| `.amaf` → `--hz`, 5090-Budget | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 62 s | **22.3** (22.27–22.29) | +45 % | 3.9453 | identisch |
| `.amaf` → `--hz`, VRAM voll (85 % der Experten) | 38179 + 6741 MiB | 42308 MiB | 6741 MiB | 61 s | **42.6** (42.52–42.62) | | | identisch |
| `.amaf` → `--hz`, alle Experten im Host-RAM | 0 + 44920 MiB | **4129 MiB** | 44920 MiB | 67 s | 12.6 (12.57–12.59) | | | identisch |

- 🗜️ **Experten schrumpfen auf 73 %**: 44920 MiB statt 61440 MiB. Beim selben VRAM-Budget sind das 17 GB weniger Host-RAM (auf einem Rechner mit 64 GB: KV-Cache für ~800k weitere Tokens bei ~20 KB pro Token, da QSA pro Schritt nur die ~2k ausgewählten Tokens liest) und 45 % schnelleres Decoding, weil weniger Bytes über PCIe gehen.
- 🔌 **Die Grenze sind die PCIe-Lesezugriffe.** Die Experten-GEMVs auf dem Host-RAM nehmen den größten Teil des Schritts ein; die Zugriffe ohne Kopie erreichen etwa 10 GB/s der 25 von PCIe 4.0 (`AMAF_Q4_PROFILE=1` gibt die Zeit pro Operation aus). Mit 85 % der Experten im VRAM dekodiert dasselbe Modell mit 42.6 tok/s.
- 📄 **`.amaf` → `--hz` läuft so schnell wie safetensors → `--hz`**: Das Lesen der N-Gramm-Zeilen aus der kodierten Datei kostet nichts Messbares. `.amaf` → BF16 lädt 13 s langsamer (Dekodieren beim Laden).
- 💬 **Der Chat** (`--chat`, Denken aus) antwortet schlüssig; z. B. liefert "Explain in two sentences why the sky is blue." die Erklärung über Rayleigh-Streuung in zwei Sätzen.

### ⚡ Experten-Cache: `--expert-cache`

Mit `--expert-cache` wird der Experten-VRAM zu einem Cache der zuletzt am häufigsten genutzten Experten. Nach jedem Token liest der Host, wie oft jeder Experte gewählt wurde (abklingende Zähler), und kopiert dann bis zu 32 heiße Experten per DMA (~2.5x schneller als die Zugriffe ohne Kopie) auf einem Nebenstream in den VRAM, an die Stelle der kältesten. Die Kopien laufen während des nächsten Tokens und werden ab dem darauffolgenden genutzt. Ein Gespräch wählt immer wieder dieselben wenigen Experten, daher enthält der Cache schnell die meisten davon.

**Auf CUDA liegt jeder Experte nur einmal vor**, im VRAM oder im Host-RAM: Einer, der in den VRAM kommt, tauscht den Platz mit einem, der ihn verlässt. Zuvor hielt der Host-RAM eine Kopie aller Experten (so ist es noch auf Vulkan und Metal und auf CUDA mit `AMAF_EC_COPIES=1`).

L40S, `.amaf` → `--hz`, ein Programm und ein Container, der Chat-Prompt unten, 400 Tokens:

| Experten-VRAM | Host-RAM, einmal vorhanden | Host-RAM, Kopien aller | Decoding, einmal vorhanden | Decoding, Kopien aller |
| ---: | ---: | ---: | ---: | ---: |
| 24000 MiB | **22217 MiB** | 44920 MiB | 57.6 tok/s | 58.8, 59.0 tok/s |
| 24000 MiB, Prompt mit 2337 Tokens | **22217 MiB** | 44920 MiB | 49.1 tok/s | 48.8 tok/s |
| 10500 MiB | **35670 MiB** | 44920 MiB | 35.9 tok/s | 37.0 tok/s |

- 💾 **Halber Host-RAM bei 24 GB Budget**, für 0–3 % der Decoding-Geschwindigkeit. Bei 10500 MiB sind die Logits aller 400 Tokens bitidentisch. Der Prompt mit 2337 Tokens dauert 3.0 s statt 2.8 s. Ein erster Lauf mit kaltem Platten-Cache für die N-Gramm-Zeilen dekodierte mit 48.1 tok/s und ist nicht aufgeführt.
- ↔️ Die verdrängten Experten gehen in Gegenrichtung über PCIe, während die neuen hereinkommen. 64 freie Plätze auf jeder Seite (~1 % der Experten) halten die Kopien unterwegs.

Die folgenden Messungen stammen von der Version, die Kopien aller Experten behielt.

L40S, 5090-Budget (`--expert-vram 24000`), `.amaf` → `--hz`, `--chat` mit *"Write a detailed technical explanation of how a CPU cache hierarchy works, with code examples in C."*, 400 Tokens, 2 Runden, Varianten verschränkt:

| Platzierung | Experten: VRAM + Host-RAM | Host-RAM (unser Prozess) | Auswahlen aus dem VRAM | Decoding, tok/s | gegen statisch | Text |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| Statisch: ganze Schichten im VRAM | 23583 + 21337 MiB | 21337 MiB | 52.5 % | 21.8 (21.0–22.7) | — | — |
| `--expert-cache` | 23998 (Cache) + 44920 MiB | 44920 MiB | **89.8 %** | **57.1** (57.11–57.13) | **×2.6** | identisch |

Der Cache lernt auch aus dem Prompt: Alle 16 Prompt-Tokens (`AMAF_EC_PREFILL`) liest er die Zähler und kopiert Experten, die Antwort beginnt also mit warmem Cache, und der Prompt selbst läuft schneller (Qwen4 verarbeitet den Prompt Token für Token). Gleicher Aufbau, ein Prompt mit 2146 Tokens (die ersten 6000 Zeichen der README dieses Projekts, dann *"Summarize the document above in detail, section by section."*), 400 Tokens, 2 Runden:

| Platzierung | Prompt, s | Prompt, tok/s | Decoding, tok/s | Auswahlen aus dem VRAM | Text |
| :--- | ---: | ---: | :--- | ---: | :--- |
| Statisch: ganze Schichten im VRAM | 94.2 | 22.8 | 20.9 (20.4–21.4) | 52.5 % | — |
| `--expert-cache`, ohne Lernen aus dem Prompt | 99.6 | 21.6 | 45.9 (45.7–46.1) | 57.5 % | identisch |
| `--expert-cache` | **42.2** | **50.9** | **51.6** (51.4–51.7) | **90.6 %** | identisch |

- 🎯 **Der Cache ist nach ~100 Tokens warm.** Beim Nachspielen der Routing-Aufzeichnung: ~80 % Treffer in den ersten 100 Tokens, ~95 % danach. 5701 kopierte Experten über die 400 Tokens (~14 pro Token, ~60 MiB).
- 💾 **Der Preis war Host-RAM**: 44920 MiB, 23.6 GB mehr als bei der statischen Platzierung. Auf CUDA sind es jetzt 22217 MiB, etwa so viel wie bei der statischen Platzierung (Tabelle oben).
- ✅ **Gleiche Ausgabe**: Die Platzierung ändert nur, woher die Bytes gelesen werden. Der Text über 400 Tokens ist identisch mit dem des statischen Laufs.
- 🎛️ Abstimmung (Umgebungsvariablen): `AMAF_EC_SWAPS`, Kopien pro Token (32); `AMAF_EC_DECAY`, Abklingen der Zähler pro Token (0.95); `AMAF_EC_MARGIN`, wie viel heißer ein neuer Experte sein muss als der verdrängte (0.5). `AMAF_EC_COPIES=1` behält eine Kopie jedes Experten im Host-RAM. `AMAF_Q4_ROUTES=file` schreibt das Routing jedes Schritts.


📥 Zum Download bereit: [AmaLS367/Qwen4-35B-A3B-AmaFloat](https://huggingface.co/AmaLS367/Qwen4-35B-A3B-AmaFloat).

<a id="muse-glimmer-15-30b-full-precision-in-48-gb"></a>

## 🌟 Muse Glimmer 1.5 30B: volle Präzision in 48 GB

Muse Glimmer 1.5 (`muse_glimmer`, Text-Decoder): dicht, 52 Schichten mit hidden 6656, 39 RoPE-Schichten mit gleitendem Fenster (2048) und 13 globale NoPE-Schichten, GQA 32 / 2 mit einem Sigmoid-Gate pro Kanal auf der Attention-Ausgabe, gewichtslose q- / k-Normen (q mal 3.87), Sandwich-Normen `(1 + w)`, eine gewichtslose Norm auf den Embeddings, Logits mal 0.196 unter einem Softcap von 20. 59.6 GB in BF16, davon 53126 MiB in den Matrizen des Text-Decoders: Mit KV-Cache und CUDA-Kontext braucht BF16 eine 80-GB-Karte. Mit `--hz` belegen die Matrizen 36343 MiB, und das Modell läuft auf einer mit 48 GB. Die Zahlen unten gelten für CUDA; `--backend vulkan` / `metal` führen dasselbe Modell aus (geprüft an kleinen zufälligen Muse-Glimmer-Modellen gegen CUDA und `transformers`; das 30B selbst lief noch nicht auf einer Vulkan-GPU oder einem Mac).

NVIDIA A100-SXM4 80 GB und L40S 48 GB (Modal), Treiber 620.70, CUDA 12.8; Decoding: Batch 1, greedy, Standard-Prompt, 400 Tokens, 3 Runden, Varianten verschränkt.

| GPU | Variante | VRAM (belegt) | Laden | Decoding, tok/s | gegen BF16 | PPL | Logits gegenüber BF16 |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| A100 80 GB | safetensors → BF16 | 54747 MiB | 64–105 s | 25.82 (25.82–25.82) | — | 4.8861 | — |
| A100 80 GB | `.amaf` → BF16 | 54747 MiB | 73–94 s | 25.82 (25.81–25.82) | 0.0 % | — | identisch |
| A100 80 GB | safetensors → `--hz` | **38683 MiB** | 69–83 s | 24.69 (24.68–24.71) | −4.4 % | — | identisch |
| A100 80 GB | `.amaf` → `--hz` | **38683 MiB** | 80–98 s | 24.70 (24.70–24.71) | −4.3 % | 4.8861 | identisch |
| A100 80 GB | `.amaf` → `--hz --kvz` | 38683 MiB | | 22.53 (1 Runde) | −12.7 % | — | identisch |
| **L40S 48 GB** | **`.amaf` → `--hz`** | **38551 MiB** | 46–79 s | **17.59** (17.59–17.59) | BF16 passt nicht | 4.8882 | |

- 💾 **16064 MiB weniger VRAM** bei denselben Logits: der Schritt von einer 80-GB-GPU zu einer mit 48 GB (L40S, RTX 6000 Ada, A6000) für das unquantisierte Modell.
- 🧮 **Auf der A100 ist `--hz` 4 % langsamer.** Ihr HBM mit 2 TB/s liest die 53 GB BF16-Gewichte so schnell, dass das Huffman-Dekodieren mehr kostet als die gesparten Bytes (25.8 tok/s sind 70 % der Roofline der A100 bei 53 GB pro Token). Bei langsamerem Speicher kippt das Verhältnis zur anderen Seite, wie bei den kleineren Modellen oben.
- 🔁 **PPL 4.8861 auf der A100, 4.8882 auf der L40S**: Auf einer GPU summieren BF16 und `--hz` in derselben Reihenfolge; zwischen GPUs unterscheidet sich die Aufteilung der Arbeit auf die SMs.
- 🗜️ `--kvz`: KV-Cache 208.0 → 175.5 MiB beim Standardkontext 4096 (0.84×), Logits identisch, keine übergelaufenen Zeilen.
- ✅ Geprüft gegen `transformers` 5.28.0.dev0 (BF16, A100) am echten Checkpoint: Perplexität 4.8935 gegen 4.8861 über dieselben 1023 Tokens (0.1 % NLL), dieselben 4 wahrscheinlichsten nächsten Tokens des Standard-Prompts, Logits der letzten Position im Mittel innerhalb von 0.020 (max 0.19). Bei kleinen zufälligen Muse-Glimmer-Modellen (`scripts/make_tiny_muse.py`, hidden 512 und 6656) liegt der Megakernel so nah am `f32`-Modell von `transformers` wie das BF16 von `transformers` selbst.
- 💬 `--chat` rendert die eigene Vorlage des Modells (derselbe Text wie `apply_chat_template` von `transformers`); beim Standard-Denkaufwand (`xhigh`) denkt das Modell vor der Antwort für sich nach.
- Die `.amaf`-Shards enthalten den ganzen Checkpoint samt Wahrnehmungs-Encoder; der Megakernel lädt nur den Text-Decoder.

📥 Zum Download bereit: [AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat](https://huggingface.co/AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat).

<a id="dory-20-4b-four-loops-on-a-t4"></a>

## 🐟 Dory 2.0 4B: vier Schleifen auf einer T4

NVIDIA Nemotron-Labs-Dory2.0-4B (`dory2`): 52 Einzelblock-Schichten mit hidden 3072, von denen die mittleren 24 mit gemeinsamen Gewichten bis zu viermal pro Token laufen. Bei 4 Schleifen sind das 124 Blockdurchläufe: 56 mit Gated DeltaProduct, 53 mit ReLU²-MLP und 15 mit Attention. Jeder Durchlauf hat seinen eigenen rekurrenten Zustand oder KV-Cache und seine eigene Modulation.

Tesla T4 16 GB (kostenloses Colab), Treiber 580.82, Takte auf 1590 MHz gesetzt; Batch 1, greedy, ein Chat-Prompt, 177 Tokens (das Modell hört von selbst auf), 5 Läufe pro Variante, verschränkt, aus der originalen `.safetensors`.

| Variante | VRAM (belegt) | Matrizen | Laden | Decoding, tok/s (Median, Spanne) | gegen BF16 | Logits gegenüber BF16 |
| :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| BF16 | 8242 MiB | 7666 MiB | 15–16 s | **13.9** (13.86–14.28) | — | — |
| `--hz` | **6066 MiB** | 5267 MiB | 35–37 s | 10.7 (10.57–11.85) | −23 % | identisch |

| Schleifen (`AMAF_LOOPS`, `--hz`, ein Lauf) | 1 | 2 | 3 | 4 (Standard) |
| :--- | ---: | ---: | ---: | ---: |
| Decoding, tok/s | 24.7 | 16.5 | 13.3 | 10.7 |

### 📖 So liest man die Zahlen

- 💾 **`--hz` spart 2176 MiB, keine Zeit.** Auf der T4 ist es 23 % langsamer als BF16, nimm es also, wenn der Speicher knapp ist: bei einer kleineren Karte oder einem weiteren Modell auf derselben GPU. BF16 passt so, wie es ist, auf eine 16-GB-Karte.
- 🔁 **Weniger Schleifen sind schneller.** Das Modell ist für 1 bis 4 Schleifen trainiert, und NVIDIA empfiehlt zwei als Ausgangspunkt: `AMAF_LOOPS=2`. Die [Modellkarte](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) vergleicht die Qualität; wir haben nur die Geschwindigkeit gemessen.
- 📥 **Gebündelter Prefill:** Ein Prompt mit 1956 Tokens dauert 16.1 s mit `--hz` (15.8 s in BF16) statt 172 s Token für Token, ×10.7.
- ✅ **Geprüft gegen llama.cpp** (der offene Dory-Pull-Request, BF16-GGUF, CPU) am 4B mit 4 Schleifen: dasselbe nächste Token an 39 von 41 Positionen, mittlere KL 8.8e-4. Die Engine hält Aktivierungen in BF16, und llama.cpp rundet andere Werte, daher weichen die letzten Stellen ab.
- 🧱 CUDA auf nur einer GPU. Noch nicht: `--kvz`, spekulatives Decoding, `--offload`, Vulkan, Metal.

📥 Zum Download bereit: [AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat).

<a id="size-on-disk"></a>

## 📦 Größe auf der Platte

`amafloat compress`, dann `amafloat verify`: Jede Datei wird Byte für Byte zur originalen `.safetensors` zurückdekodiert.

| Modell | `.safetensors` | `.amaf` | Verhältnis | Dekodieren bei `verify` |
| :--- | ---: | ---: | ---: | ---: |
| SmolLM2-360M | 723.7 MB | 486.9 MB | 67.3 % | 0.25 s |
| Qwen2.5-0.5B | 988.1 MB | 664.6 MB | 67.3 % | 0.76 s |
| Qwen3-0.6B | 1503.3 MB | 1015.0 MB | 67.5 % | 1.39 s |
| Qwen3.5-0.8B | 1746.9 MB | 1177.3 MB | 67.4 % | 0.81 s |
| LFM3-1.7B | 3457.6 MB | 2324.7 MB | 67.2 % | 1.70 s |
| Gemma-4-E2B-it ³ | 10246.6 MB | 6869.1 MB | 67.0 % | 12.19 s |
| Qwen2.5-7B-Instruct | 15.231 GB | 10.257 GB | 67.3 % | |
| Qwen3-8B | 16.382 GB | 11.088 GB | 67.7 % | |
| Qwen3.5-9B | 19.306 GB | 12.938 GB | 67.0 % | |
| SenseNova-Loop-9B (12 Dateien) | 19.319 GB | 12.915 GB | 66.9 % | |
| Dory2.0-4B (2 Shards) | 8.232 GB | 5.548 GB | 67.4 % | |
| Nanbeige4.3-3B (2 Shards) | 8.340 GB | 5.616 GB | 67.3 % | 54.0 s ¹ |
| Nanbeige4.3-3B-Dflash2 | 1.745 GB | 1.173 GB | 67.2 % | 10.9 s ¹ |
| Phi-4-mini-instruct (2 Shards) | 7.672 GB | 5.193 GB | 67.7 % | 31.7 s ¹ |
| Phi-3.5-mini-instruct (2 Shards) | 7.642 GB | 5.142 GB | 67.3 % | 52.1 s ¹ |
| Qwen4-35B-A3B (33 Shards) | 113.647 GB | 76.309 GB | 67.1 % | 20.8 s |
| Muse-Glimmer-1.5-30B (12 Shards) | 59.553 GB | 40.126 GB | 67.4 % | 9.9 s ² |

¹ Auf der Colab-VM mit T4 (2 CPU-Kerne); ² auf Modal (16 vCPU); die übrigen Zeiten stammen vom Laptop.

³ Bevor [versteckte Quantisierung](hidden-quantization.md) erkannt wurde: Seine Audio- und Vision-Türme sind quantisiert, und `compress` schreibt jetzt 6.494 GB (63.4 %).

Die Datei von Gemma 4 enthält die Vision- und Audio-Türme, die Shards von Muse Glimmer den Wahrnehmungs-Encoder; der Megakernel lädt daraus nur den Text-Decoder.

<a id="quality"></a>

## 🔍 Qualität

- ✅ **RTX 3050, jedes Modell, das in BF16 passt** (SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B, LFM3-1.7B): Mit `--hz` und mit `.amaf` → BF16 stimmen die Logits der letzten Position Bit für Bit mit dem BF16-Lauf überein, und die `--hz`-Perplexität gleicht der von BF16.
- ✅ **Qwen4-35B-A3B**: Jede Variante liefert Bit für Bit die BF16-Logits und dieselbe Perplexität. Die CPU-Referenzimplementierung (`qwen4.rs`, gegen `transformers` an einem kleinen zufälligen Qwen4 geprüft: Mittel von
  |diff| der Logits 0.005 gegen fp32, genau wie das BF16 von `transformers` selbst) weicht vom Megakernel
  nach 40 Schichten mit anderer Summationsreihenfolge im Mittel um 0.11 ab (max 0.73), bei gleichem argmax.
- 🔬 **Gemma-4-E2B-it** hat auf einer 4-GB-Karte keinen BF16-Lauf zum Vergleich. Der Megakernel wurde gegen eine unabhängige `f32`-Implementierung des `transformers`-Modells in NumPy geprüft: dieselben 5 wahrscheinlichsten nächsten Tokens bei Test-Prompts, Log-Wahrscheinlichkeiten innerhalb der BF16-Rundung der Logits und Perplexität 93.6 gegen 93.2 auf denselben 64 Tokens (aus der früheren WikiText-2-Datei, siehe [Methodik](#methodology)). Die hohe WikiText-Perplexität (62.23) kommt daher, dass der auf Anweisungen trainierte Checkpoint Rohtext bewertet, nicht vom Kernel.
- 🔬 **T4, 7–9B-Modelle**: Jeder `.amaf`-Shard wurde Byte für Byte verifiziert, und `--hz` aus der `.amaf` liefert dieselben Logits wie `--hz` aus der originalen `.safetensors`. Qwen3.5-9B nutzt gruppierte DeltaNet-Köpfe (32 Wertköpfe auf 16 Schlüsselköpfen); derselbe Kernelpfad wurde an Qwen3.5-4B geprüft, das dieselbe Gruppierung hat und in BF16 passt, gegen `transformers` auf der T4: dieselben 5 wahrscheinlichsten nächsten Tokens, Logits innerhalb von 0.16 (BF16-Rundung bei Logit ~18), Perplexität 6.4536 gegen 6.4487 (`transformers` 5.27.1) über dieselben 1023 Tokens.

<a id="methodology"></a>

## 🧪 Methodik

| | RTX 3050 Laptop | Tesla T4 | NVIDIA L40S | NVIDIA A100 |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** | 4 GB, `sm_86` | 15360 MiB, `sm_75`, ~320 GB/s | 48 GB, `sm_89`, PCIe 4.0 x16 | SXM4 80 GB, `sm_80`, ~2 TB/s |
| **Wo** | lokaler Laptop | kostenloses Colab | Modal | Modal |
| **Treiber, CUDA** | 620.85, 13.5 | 580.82, 13.0 | 620.70, 12.8 | 620.70, 12.8 |
| **CPU, Host-RAM** | | 2 Kerne, 12 GB | 16 vCPU | 8 vCPU, 96 GB |
| **Runden** | 3, Varianten verschränkt | 3 (Qwen3.5-9B: 1), Streuung < 2.5 % | 3, Varianten verschränkt | 3, Varianten verschränkt |

- **Decoding**: Batch 1, greedy, Standard-Prompt, 400 Tokens (`--ignore-eos`). Mittelwert, min–max in Klammern. Auf der RTX 3050 kühlt die GPU vor jedem Lauf auf 55 °C ab (höchstens 90 s, ihr Leerlaufminimum liegt bei ~56 °C): Die Laptop-GPU wird heiß ~10 % langsamer. Die RTX-3050-Suite lief zuletzt am 2026-12-18 (`fad432e`).
- **Perplexität**: WikiText-2-Test wie veröffentlicht (`wiki.test.raw` aus wikitext-2-raw-v1, SHA-256 `173c87a5…7dd08`, die Datei, die llama.cpp bewertet), erste 1024 Tokens, 1023 bewertet (`--ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024`; `scripts/benchmark.py --ppl wikitext2` lädt sie herunter und prüft sie). Bis 2026-12-19 nutzte die Suite eine Kopie desselben Test-Splits mit den Artikeln in anderer Reihenfolge (derselbe Text, andere erste 1024 Tokens); jede Perplexität auf dieser Seite ist auf `wiki.test.raw` neu gemessen (T4: Colab, `cf90abe`; L40S: Modal), Decoding- und VRAM-Zahlen sind unverändert.
- **Logits**: Logits der letzten Position des Standard-Prompts, verglichen mit dem BF16-Lauf aus safetensors (`--dump-logits` / `--ref-logits`). Bei Qwen4 nutzt der BF16-Lauf dieselbe Expertenplatzierung.

<a id="reproduce"></a>

## 🔁 Nachmessen

```bash
cargo build --release
amafloat compress models/qwen3-0.6b/model.safetensors out/bench/qwen3-0.6b.amaf
amafloat verify   models/qwen3-0.6b/model.safetensors out/bench/qwen3-0.6b.amaf
amafloat-run --model models/qwen3-0.6b --max-tokens 400 --ignore-eos                                            # safetensors -> BF16
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --max-tokens 400 --ignore-eos       # .amaf -> BF16
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --hz --max-tokens 400 --ignore-eos  # .amaf -> --hz
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --hz --ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024
```

Qwen4-35B-A3B:

```bash
amafloat compress Qwen4-35B-A3B/model-00001-of-00033.safetensors amaf/model-00001-of-00033.amaf     # each shard
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --max-tokens 400 --ignore-eos  # experts beyond 24000 MiB in host RAM
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --expert-cache --chat --prompt "..." --max-tokens 400 --ignore-eos  # expert cache
```

Um deine eigene GPU oder CPU mit einem Befehl zu messen, siehe [Community-Benchmarks](community-benchmarks.md).

Die Diagramme zeichnet `python3 scripts/render_benchmarks.py` aus [`assets/benchmarks.json`](../../assets/benchmarks.json) (nur Standardbibliothek). Ändere die Zahlen dort und in den Tabellen oben gemeinsam: Die CI führt das Skript mit `--check` aus, das fehlschlägt, wenn ein Diagramm oder eine Tabelle nicht mehr zum JSON passt.

---

⬅️ [Beliebige Bitbreite und 8 Bit](varbit-and-8bit.md) · [🌐 Alle Sprachen](../README.md) · [Community-Benchmarks](community-benchmarks.md) ➡️
