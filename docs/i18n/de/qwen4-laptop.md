🌐 [English](../../../docs/big-models-laptop.md#qwen4) · [Русский](../ru/qwen4-laptop.md) · [简体中文](../zh-CN/qwen4-laptop.md) · [日本語](../ja/qwen4-laptop.md) · [한국어](../ko/qwen4-laptop.md) · [Español](../es/qwen4-laptop.md) · [Português (Brasil)](../pt-BR/qwen4-laptop.md) · [Français](../fr/qwen4-laptop.md) · **Deutsch** · [Italiano](../it/qwen4-laptop.md) · [Türkçe](../tr/qwen4-laptop.md)

[Überblick](README.md) · [Kommandozeile](cli.md) · [Server](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Ältere GPUs](older-gpus.md) · [Versteckte Quantisierung](hidden-quantization.md) · [Beliebige Bitbreite und 8 Bit](varbit-and-8bit.md) · [Modell-Benchmarks](model-benchmarks.md) · [Community-Benchmarks](community-benchmarks.md)

> Dies ist eine Übersetzung. Weicht sie vom [englischen Original](../../big-models-laptop.md#qwen4) ab, gilt das Original.

---

# 💻 Qwen4-35B-A3B auf einem 4-GB-Laptop

[Ergebnisse](#results) · [Ausführen](#run-it) · [Unter der Haube](#under-the-hood) · [Was es schneller gemacht hat](#what-made-it-faster) · [Einschränkungen](#limitations)

Ein Mixture-of-Experts-Modell mit 35B, **114 GB in BF16**, dekodiert mit **etwa 7 Tokens pro Sekunde** auf einem Laptop mit **RTX 3050 4 GB** und **16 GB RAM**. Ohne Quantisierung: jedes Gewicht behält seinen BF16-Wert. Was nicht in VRAM und RAM passt, wird während der Ausführung von der SSD gelesen.

> [!NOTE]
> Dieser Modus streamt die gerouteten Experten von einer NVMe-SSD. Er braucht einen CUDA-Build aus den Quellen und eine NVIDIA-GPU. Reicht der RAM für alle Experten, nutzen Sie stattdessen [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram): das ist viel schneller.

<a id="results"></a>

## 📊 Ergebnisse

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="Dekodiergeschwindigkeit von Qwen4-35B-A3B auf einem Laptop mit RTX 3050 4 GB nach jeder Optimierung: von 3.85 auf 7.07 Tokens pro Sekunde" width="900">
</picture>

RTX 3050 Laptop 4 GB (PCIe 4.0 x8), Intel Core i5-11400H, 16 GB RAM, Kingston NV3 1 TB NVMe, Linux. `.amaf`-Gewichte mit `--hz`, Kontext 1024, 8000 MiB RAM und 400 MiB VRAM für Experten.

| Stufe | Dekodieren, tok/s |
| :--- | ---: |
| Experten von der SSD in den RAM, die GPU liest sie über PCIe | 3.85 |
| + Experten der nächsten Schicht geraten und vorab gelesen | 4.32 |
| + heiße Experten per DMA in den VRAM kopiert | 6.1–6.3 |
| + nur eine geratene Kopie in der Warteschlange | 6.6 |
| + 6 statt 8 geratene Experten pro Schicht | **7.07** |

**Die Zahlen lesen**

- 🎯 **Derselbe Text auf jeder Stufe.** Platzierung, Raten und Kopierreihenfolge ändern nur, *wann* die Bytes ankommen.
- 🏆 **7.07 ist der beste Lauf** (127 Tokens nach einem Prompt von 27). Mit den Wartepausen, die den Laptop kühler halten, sind etwa 6.7 zu erwarten.
- ⏳ **Start:** 34 s Laden. Ein Prompt von 27 Tokens brauchte in der ersten Version 6.1 s.
- 📚 **Lange Prompts:** 3878 Tokens werden in 17.6 s gelesen (220 tok/s), 10477 Tokens in 55 s (190 tok/s, Kontext 10752, 6000 MiB RAM und 104 MiB VRAM für Experten).
- 📦 **Platte:** 72 GiB `.amaf`-Checkpoint plus eine 44.8 GB große Expertendatei, einmal in etwa 100 s geschrieben.

<a id="run-it"></a>

## 🚀 Ausführen

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # zeigt die gewählten Einstellungen und den Befehl
python3 scripts/run_qwen4.py               # interaktiver Chat
```

[`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py) prüft freien VRAM und RAM, wählt den SSD-Modus, wenn die Experten nicht passen, bemisst beide Caches und baut das Binary, falls es fehlt. Auf diesem Laptop wählt es 4096 Tokens Kontext mit `--kvz`, 8448 MiB RAM und 320 MiB VRAM für Experten. Die obigen Geschwindigkeiten wurden mit den manuellen Einstellungen unten gemessen, nicht mit denen des Startskripts:

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> Schließen Sie zuerst Browser und andere GPU-Programme. Die Engine braucht ohne Expertencache etwa 3.3 GB VRAM, und jedes freie Gigabyte RAM fasst rund 230 Experten mehr.

<a id="under-the-hood"></a>

## ⚙️ Unter der Haube

### Warum es überhaupt passt

Das Modell hat 40 Schichten: 30 nutzen Gated DeltaNet (rekurrenter Zustand fester Größe), 10 nutzen die dünne QSA-Attention. Jede Schicht hat 256 Experten, und ein Token nutzt nur **8 davon pro Schicht**: 320 Experten, etwa 1.4 GB, von 10240. Was jedes Token braucht, bleibt also nahe an der GPU, die Experten kommen bei Bedarf.

| Daten | Größe | Ort |
| :--- | ---: | :--- |
| Geteilte Gewichte, rekurrenter Zustand, Puffer, CUDA-Kontext | ~2.6 GB | VRAM |
| Ausgabekopf (`lm_head`) | ~0.7 GB | VRAM |
| KV-Cache der 10 Attention-Schichten | < 0.1 GB | VRAM |
| Die ~90 meistgenutzten Experten | 400 MiB | VRAM |
| Die nächsten ~1800 (18 %) | 8000 MiB | gepinnter RAM |
| Alle 10240 Experten | 44.8 GB | SSD (Expertendatei) |
| Token-Embedding, n-Gramm-Tabellen (~40 GB) | nur Zeilen | aus dem Checkpoint gelesen |

### Kleinere Experten: `--hz`

Jede Expertenmatrix wird in den oberen Teil jedes BF16-Gewichts (Vorzeichen, Exponent, obere Mantissenbits), Huffman-kodiert, und die unteren, unverändert gespeicherten Bits zerlegt. Die GPU dekodiert dies innerhalb der Matrix-Vektor-Multiplikation. Das ist verlustfrei und bringt die Experten auf **73 %** ihrer BF16-Größe: weniger von der SSD zu lesen, weniger über PCIe zu senden.

### Die Expertendatei

Beim ersten Gebrauch werden die Experten einmal in eine eigene Datei geschrieben, bereits im Layout, das die GPU liest, jeder an einem Vielfachen von 4096 Byte. Das Laden ist ein einziger `O_DIRECT`-Lesevorgang direkt in einen gepinnten Slot, am Page-Cache des Betriebssystems vorbei. Die Datei ist an Checkpoint und Layout gebunden, und jeder Experte wird beim ersten Lesen per CRC-32 geprüft.

### Ein Kernel, der anhält und fragt

Das ganze Token läuft in einem persistenten CUDA-Kernel. Welche Experten eine Schicht braucht, weiß er erst, nachdem ihr Router gelaufen ist; deshalb spricht er über ein Postfach im gemappten Host-Speicher mit der CPU:

```mermaid
sequenceDiagram
    participant G as GPU-Kernel
    participant C as CPU
    participant S as SSD
    G->>G: Router der Schicht ausführen, 8 Experten wählen
    G->>C: Postfach: diese 8 und meine Vermutung für die nächste Schicht
    C->>S: im RAM fehlende lesen
    C->>G: per DMA in den VRAM, dann 8 Adressen antworten
    C-->>S: währenddessen die geratenen lesen
    G->>G: Experten berechnen, weiter zur nächsten Schicht
```

Da ein Slot neu befüllt werden kann, während der Kernel noch läuft, liest der Kernel die Expertengewichte am L1-Cache vorbei, und ein Slot wird nie innerhalb des Schritts wiederverwendet, der ihn liest.

### Zwei Caches, eine Regel

RAM-Slots wie VRAM-Slots halten die **am häufigsten genutzten Experten, wobei jüngere Nutzungen mehr zählen** (Abklingen um 0.98 pro Token). Ein Gespräch wählt immer wieder dieselben Experten, die Caches wärmen sich also schnell auf.

### Die nächste Schicht raten

Direkt nachdem eine Schicht ihre Experten gewählt hat, führt der Kernel den **Router der nächsten Schicht** auf dem aktuellen verborgenen Zustand aus, noch ohne die Experten dieser Schicht (eine Idee aus dem MIT-lizenzierten Projekt moepath). Die CPU liest diese Experten, während die GPU noch rechnet.

Eine Vermutung wirkt nur auf die Zeit. Was berechnet wird, entscheidet der echte Router; eine falsche Vermutung ist ein vergeblicher Lesevorgang. Benötigte Lesevorgänge gehen immer vor geratenen, und ein noch nicht begonnener geratener wird abgebrochen. Deshalb werden auch nur 6 von 8 geraten: die unwahrscheinlichsten sind oft falsch und nehmen den richtigen SSD- und PCIe-Zeit weg.

### n-Gramm-Embeddings und Token-Embedding

Qwen4 ergänzt in Schicht 2 eine Suche nach gehashten 2- und 3-Grammen: 16 Zeilen pro Token aus Tabellen von etwa 40 GB. Die Tabellen werden nie geladen. Die CPU liest diese 16 Zeilen aus dem gemappten Checkpoint und dekodiert nur die `.amaf`-Blöcke, die sie enthalten. Das Token-Embedding funktioniert genauso, eine Zeile pro Token (`AMAF_Q4_EMBED_HOST=1`), was fast 1 GB VRAM freigibt.

### Lange Prompts

Ein Prompt ab 64 Tokens läuft Schicht für Schicht: Tausende Tokens (ein Durchgang) durchlaufen eine Schicht, bevor die nächste beginnt, sodass jeder Experte einmal pro Durchgang gelesen wird und nicht einmal pro Token. In dieser Zeit wird der VRAM des Expertencaches, bei längeren Prompts auch der von `lm_head`, an die Puffer verliehen und danach zurückgeholt.

### Den Laptop kühl halten

Beim Warten dreht keine Seite mit voller Leistung: der Kernel prüft das Postfach alle 10 µs, der CPU-Thread alle 20 µs (`AMAF_Q4_SSD_NAP`). In einem Vergleich sank die CPU von 19 auf 16–17.5 W und von 72 auf 63–68 °C, die GPU von 36 auf 33–35 W, bei 0–3 % Geschwindigkeitsverlust.

<a id="what-made-it-faster"></a>

## 🔬 Was es schneller gemacht hat

Bei 4.3 tok/s war nicht die SSD die Grenze, sondern das Lesen der Experten aus dem RAM durch die GPU über PCIe, etwa 8 GB/s. DMA-Kopien erreichen 12.4 GB/s und können der Schicht, die sie braucht, vorauslaufen, deshalb hilft der kleine VRAM-Cache so viel. Bei 7 tok/s dauert ein Token etwa 141 ms: **67 ms Warten auf die SSD, 36 ms Warten auf Kopien**, der Rest ist Rechnen.

| Versucht | Ergebnis |
| :--- | :--- |
| 4 / 6 / 8 / 12 / 16 Experten pro Schicht raten | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| Schlafen statt Spinnen an jeder Kernel-Barriere | gleiche Geschwindigkeit, 1.3 W weniger |
| Andere Verdrängungsregeln (LRU, anderes Abklingen) | innerhalb von etwa 10 % derselben SSD-Lesevorgänge |
| Die Experten stärker komprimieren | keine Struktur über das hinaus, was `--hz` schon nutzt |

<a id="limitations"></a>

## ⚠️ Einschränkungen

- 🔒 **CUDA, eine GPU.** Nicht verfügbar mit Vulkan, Metal, `--gpus` oder `--expert-cache`.
- 🚫 **Kein spekulatives Dekodieren:** `--spec` und `--dflash` funktionieren nicht mit Experten auf der SSD.
- 🔍 **Exaktheit:** das Streaming wurde auf `qwen4-tiny` und einem synthetischen Modell Bit für Bit mit Läufen im Speicher verglichen. Die Logits des 35B-Laufs selbst wurden nicht mit einer Referenz verglichen.
- 📝 **Gebatchte Prompts** ergeben leicht andere Logits als die Verarbeitung Token für Token, mit oder ohne Streaming. Zum Vergleich zweier Läufe dasselbe `AMAF_PREFILL_T` setzen oder `AMAF_PREFILL=0`.
- 🌡️ **Die SSD-Geschwindigkeit zählt.** Ein Laufwerk, das bei Hitze drosselt, bremst das Dekodieren.

## 🎛️ Einstellungen

| Variable | Standard | Bedeutung |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | aus | Expertendatei; beim ersten Gebrauch geschrieben |
| `AMAF_Q4_SSD_RAM` | 6144 | MiB gepinnter RAM für Experten |
| `AMAF_Q4_SSD_VRAM` | 0 | MiB VRAM für Experten |
| `AMAF_Q4_EMBED_HOST` | 0 | Token-Embedding im Checkpoint lassen |
| `AMAF_Q4_HEAD_HOST` | 0 | `lm_head` im RAM halten: spart ~0.7 GB VRAM, langsamer |
| `AMAF_Q4_SSD_GUESS` | 1 | Experten der nächsten Schicht vorab lesen |
| `AMAF_Q4_SSD_GUESS_K` | 6 | Wie viele geraten werden |
| `AMAF_Q4_SSD_THREADS` | 4 | Lese-Threads |
| `AMAF_Q4_SSD_NAP` | 20 | µs zwischen CPU-Abfragen; 0 spinnt |
| `AMAF_Q4_PROFILE` | aus | Zeit pro Operation ausgeben |

## 📐 Methodik

- ⏱️ **Dekodiergeschwindigkeit** bei gierigem Dekodieren nach dem Prompt, auf einer Maschine, `--hz`, Kontext 1024. Die ersten beiden Stufen wurden mit einem früheren Build gemessen als die letzten drei.
- 🔁 **Die Streuung zwischen Läufen** beträgt einige Prozent; Unterschiede dieser Größe sind kein Ergebnis.
- 🌡️ Vor den Läufen durfte der Laptop abkühlen.

## 🔁 Nachstellen

```bash
AMAF_Q4_SSD_GUESS=0 ...            # kein Raten (erste Stufe, mit AMAF_Q4_SSD_VRAM=0)
AMAF_Q4_SSD_VRAM=0 ...             # Experten über PCIe gelesen
AMAF_Q4_SSD_GUESS_K=8 ...          # alle 8 raten
```

Stellen Sie diese dem Befehl aus [Ausführen](#run-it) voran und ergänzen Sie `--max-tokens 128`. Das Diagramm zeichnet `python3 scripts/render_benchmarks.py` aus [`assets/benchmarks.json`](../../assets/benchmarks.json).
