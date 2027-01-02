🌐 [English](../../../docs/big-models-laptop.md) · [Русский](../ru/big-models-laptop.md) · [简体中文](../zh-CN/big-models-laptop.md) · [日本語](../ja/big-models-laptop.md) · [한국어](../ko/big-models-laptop.md) · [Español](../es/big-models-laptop.md) · [Português (Brasil)](../pt-BR/big-models-laptop.md) · [Français](../fr/big-models-laptop.md) · **Deutsch** · [Italiano](../it/big-models-laptop.md) · [Türkçe](../tr/big-models-laptop.md)

[Überblick](README.md) · [Kommandozeile](cli.md) · [Server](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Ältere GPUs](older-gpus.md) · [Versteckte Quantisierung](hidden-quantization.md) · [Beliebige Bitbreite und 8 Bit](varbit-and-8bit.md) · [Modell-Benchmarks](model-benchmarks.md) · [Community-Benchmarks](community-benchmarks.md)

> Dies ist eine Übersetzung. Weicht sie vom [englischen Original](../../big-models-laptop.md) ab, gilt das Original.

---

# 💻 Große Modelle auf einem 4-GB-Laptop

Modelle, die um ein Vielfaches größer sind als die Grafikkarte, **nicht quantisiert**, auf einem gewöhnlichen Laptop:
**RTX 3050 mit 4 GB VRAM, 16 GB RAM, eine NVMe-SSD**. AmaFloat hält die Gewichte verlustfrei komprimiert
und liest während des Laufs von der SSD, was nicht passt.

| Modell | Originale BF16-Gewichte | Auf der Platte mit AmaFloat | Ergebnis auf dem Laptop |
| :--- | ---: | ---: | :--- |
| 🎬 [**MiniMax H3 pruned**](#minimax-h3): Video mit Ton | 91.7 GB ¹ | 63.5 GB | **ein 5-Sekunden-Clip in etwa 11 Minuten** |
| 💬 [**Qwen4-35B-A3B**](#qwen4): Text | 114 GB | 76.3 GB ² | **etwa 7 Token pro Sekunde** |

<sub>¹ Videomodell 40.2 GB und Text-Encoder 51.5 GB. ² Dazu eine Expertendatei von 44.8 GB, beim ersten Lauf geschrieben.</sub>

> [!TIP]
> Beides braucht Linux und eine NVMe-SSD und fällt dem Laptop leichter, wenn er auf etwas Hartem steht und am Strom hängt.

<a id="minimax-h3"></a>

## 🎬 MiniMax H3: Video mit Ton

[Ergebnisse](#h3-results) · [Ausführen](#h3-run) · [Wie es passt](#h3-how) · [Einschränkungen](#h3-limitations)

[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) erzeugt Video und Tonspur zusammen. Dies ist die
**beschnittene** Version von [Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) mit einem 4-Schritt-**Turbo-LoRA**, in ComfyUI.
Prompt, Videomodell und VAE laufen alle auf dem Laptop, mit einem Klick.

<img src="../../assets/h3-laptop-fox.webp" alt="Sechs Bilder des Clips: Ein Rotfuchs in einem verschneiten Wald sieht nachts dem Neujahrsfeuerwerk zu" width="900">

<a id="h3-results"></a>

### 📊 Ergebnisse

960×544, 124 Bilder bei 24 fps, mit Ton, vom Klick auf *Run* bis zur fertigen MP4:

| Phase | Zeit |
| :--- | ---: |
| Modelle laden, Prompt lesen (32B-Text-Encoder) | 21 s |
| Erzeugen, 4 Schritte zu je etwa 130 s | 8 min 38 s |
| Video und Ton dekodieren, MP4 schreiben | 2 min 3 s |
| **Ganzer Clip** | **11 min 2 s** |

Spitzen-VRAM: **3554 MiB**, alles auf der Karte eingerechnet. RAM: bis 8.4 GiB, ohne den Dateicache des Systems.

**Die Zahlen lesen**

- 🎯 **Nichts ist quantisiert.** Jede Schicht des Videomodells und des Text-Encoders wird vor dem Ausführen auf ihre exakten BF16-Werte zurückgebracht.
- ⚡ **Das Turbo-LoRA macht es brauchbar.** Ohne es dauerten allein die 20 Schritte 50 Minuten. Mit 8 Schritten brauchte der Clip
  21 Minuten, und bei gleichem Prompt und Seed sahen wir keinen Unterschied zu 4.
- 🔁 **Es wiederholt sich.** Eine zweite Szene brauchte 10 min 51 s.

<a id="h3-run"></a>

### 🚀 Ausführen

Nötig sind etwa 75 GB freier Plattenplatz, ein aktuelles ComfyUI und die [AmaFloat-Nodes](comfyui.md#-install)
mit `amafloat-torch` **0.4.1 oder neuer**.

**1. Lade die Dateien** in den `models`-Ordner von ComfyUI:

| Datei | Ordner | Größe |
| :--- | :--- | ---: |
| [minimax_h3_fl2va_pruned_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Pruned-AmaFloat) | `diffusion_models` | 27.9 GB |
| [qwen3vl_32b_minimax_h3_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Text-Encoder-AmaFloat) | `text_encoders` | 35.6 GB |
| [minimax_h3_video_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 5.2 GB |
| [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 0.6 GB |
| [minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/loras) | `loras` | 2.0 GB |

Das LoRA hat *8step* im Namen, seine Autoren empfehlen es aber auch für 4 Schritte.

**2. Öffne den Workflow.** Ziehe [`minimax-h3-4gb-laptop.json`](../../../comfyui/workflows/minimax-h3-4gb-laptop.json) auf die
ComfyUI-Fläche. Die Ergebnisse oben entstanden mit dieser Datei.

**3. Schreibe deinen Prompt** im Node *Prompt, size and length* und drücke **Run**. Beschreibe auch den Ton.

> [!IMPORTANT]
> **Prüfe zuerst die Lizenz.** Die Lizenz von MiniMax H3 deckt die Nutzung in der Europäischen Union, im Vereinigten Königreich,
> in Südkorea und in den Vereinigten Staaten nicht ab, weder für die Gewichte noch für die damit erstellten Videos.

<a id="h3-how"></a>

### ⚙️ Wie es passt

- 💾 **Die Gewichte bleiben auf der SSD.** In jedem Schritt werden die Schichten am Dateicache des Systems vorbei gelesen, mehrere
  im Voraus, komprimiert an die GPU geschickt und dort kurz vor dem Ausführen dekodiert.
- 🧠 **Freier RAM dient als Cache.** So viele Schichten wie möglich bleiben zwischen den Schritten im RAM. Der Cache wird vor dem VAE zurückgegeben.
- 📖 **Der Text-Encoder wird einmal pro Prompt gelesen.** Seine Token-Tabelle bleibt im RAM, wo nur die Zeilen deines Prompts nachgeschlagen werden.
- 🎨 **Das LoRA läuft neben den Schichten** aus dem RAM, die Gewichte auf der SSD werden also nie geändert.

All das geschieht automatisch: Passen die Gewichte nicht in den freien RAM, wechseln die Nodes auf die SSD.

<a id="h3-limitations"></a>

### ⚠️ Einschränkungen

- 🐧 **Nur Linux.** Auf anderen Systemen müssen die Gewichte in den RAM passen.
- 🏃 **Schnelle Bewegung bei 4 Schritten** kann Körnung zeigen, etwa an den Pfoten eines laufenden Fuchses.
- 🔈 **Der Ton kann leise sein.** Es ist die eigene Tonspur des Modells, nicht verstärkt.
- 🔍 **Exaktheit:** Die Gewichte sind bitgenau. Das fertige Video wurde nicht mit einem BF16-Lauf verglichen, der hier nicht passt.
- 🌡️ **Die GPU erreicht 87 °C** und wird von ihrem 35-W-Limit gebremst. Bei diesen Läufen war die CPU während der Schritte auf
  einen halben Kern begrenzt, was sie bei gleichem GPU-Takt etwa 15 °C kühler hielt.

<a id="qwen4"></a>

## 💬 Qwen4-35B-A3B: Text

[Ergebnisse](#results) · [Ausführen](#run-it) · [Unter der Haube](#under-the-hood) · [Was es schneller machte](#what-made-it-faster) · [Einschränkungen](#limitations)

Ein 35B-Mixture-of-Experts-Modell, **114 GB in BF16**, dekodiert mit **etwa 7 Token pro Sekunde** auf einem Laptop mit einer
**RTX 3050 4 GB** und **16 GB RAM**. Keine Quantisierung: Jedes Gewicht behält seinen BF16-Wert. Was nicht in VRAM und RAM
passt, wird während des Laufs von der SSD gelesen.

> [!NOTE]
> Dieser Modus streamt die gerouteten Experten von einer NVMe-SSD. Er braucht einen CUDA-Build aus dem Quellcode und eine
> NVIDIA-GPU. Mit genug Host-RAM für alle Experten nimm stattdessen [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram): viel schneller.

<a id="results"></a>

### 📊 Ergebnisse

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="Dekodiergeschwindigkeit von Qwen4-35B-A3B auf einem RTX-3050-4-GB-Laptop nach jeder Optimierung, von 3.85 bis 7.07 Token pro Sekunde" width="900">
</picture>

RTX 3050 Laptop 4 GB (PCIe 4.0 x8), Intel Core i5-11400H, 16 GB RAM, Kingston NV3 1 TB NVMe, Linux.
`.amaf`-Gewichte mit `--hz`, Kontext 1024, 8000 MiB RAM und 400 MiB VRAM für Experten.

| Stufe | Dekodieren, tok/s |
| :--- | ---: |
| Experten von der SSD in den RAM gelesen, die GPU liest sie über PCIe | 3.85 |
| + Experten der nächsten Schicht erraten und vorausgelesen | 4.32 |
| + heiße Experten per DMA in den VRAM kopiert | 6.1–6.3 |
| + jeweils nur eine erratene Kopie in der Warteschlange | 6.6 |
| + 6 statt 8 erratene Experten pro Schicht | **7.07** |

**Die Zahlen lesen**

- 🎯 **Auf jeder Stufe derselbe Text.** Platzierung, Raten und Kopierreihenfolge ändern nur, *wann* die Bytes ankommen.
- 🏆 **7.07 ist der beste Lauf** (127 Token nach einem Prompt aus 27). Mit den Ruhepausen, die den Laptop kühlen, rechne mit etwa 6.7.
- ⏳ **Start:** 34 s zum Laden. Ein Prompt aus 27 Token brauchte in der ersten Version 6.1 s.
- 📚 **Lange Prompts:** 3730 Token werden in 12.6 s gelesen (296 tok/s), 10,480 Token in 28.6 s (366 tok/s, Kontext
  11264, 6000 MiB RAM und 104 MiB VRAM für Experten).
- 🧠 **32K Kontext:** Mit `--ctx 32768` hält der Launcher den KV-Cache im RAM (`--kv-host`): 13,207 Token werden in
  43 s gelesen, 31,677 Token in 112 s, die Ausgabe läuft mit etwa 6.6 tok/s (je ein Lauf, `--kvz`, 8500 MiB RAM und
  320 MiB VRAM für Experten).
- 📦 **Platte:** 72 GiB `.amaf`-Checkpoint plus eine Expertendatei von 44.8 GB, einmal in etwa 100 s geschrieben.

<a id="run-it"></a>

### 🚀 Ausführen

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # shows the chosen settings and the command
python3 scripts/run_qwen4.py               # interactive chat
```

[`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py) prüft freien VRAM und RAM, wählt den SSD-Modus, wenn die Experten nicht
passen, bemisst beide Caches und baut die Binärdatei, falls sie fehlt. Auf diesem Laptop wählt es einen Kontext von 4096 Token
mit `--kvz`, 8448 MiB RAM und 320 MiB VRAM für Experten. Die Geschwindigkeiten oben wurden mit den manuellen Einstellungen unten
gemessen, nicht mit denen des Launchers:

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> Schließe zuerst Browser und andere GPU-Programme. Die Engine braucht vor dem Expertencache etwa 3.3 GB VRAM, und jedes
> freigemachte Gigabyte RAM fasst etwa 230 Experten mehr.

<a id="under-the-hood"></a>

### ⚙️ Unter der Haube

#### Warum es überhaupt passt

Das Modell hat 40 Schichten: 30 nutzen Gated DeltaNet (ein rekurrenter Zustand fester Größe), 10 die dünne QSA-Attention.
Jede Schicht hat 256 Experten, und ein Token nutzt nur **8 davon pro Schicht**: 320 Experten, etwa 1.4 GB, von 10240. Was jedes
Token braucht, bleibt also nahe an der GPU, und die Experten wandern bei Bedarf.

| Daten | Größe | Wo sie liegen |
| :--- | ---: | :--- |
| Gemeinsame Gewichte, rekurrenter Zustand, Puffer, CUDA-Kontext | ~2.6 GB | VRAM |
| Ausgabekopf (`lm_head`) | ~0.7 GB | VRAM |
| KV-Cache der 10 Attention-Schichten | < 0.1 GB | VRAM |
| Die ~90 heißesten Experten | 400 MiB | VRAM |
| Die nächsten ~1800 Experten (18 %) | 8000 MiB | Page-locked RAM |
| Alle 10240 Experten | 44.8 GB | SSD (Expertendatei) |
| Token-Embedding, N-Gramm-Tabellen (~40 GB) | nur Zeilen | aus dem Checkpoint gelesen |

#### Kleinere Experten: `--hz`

Jede Expertenmatrix wird geteilt in den oberen Teil jedes BF16-Gewichts (Vorzeichen, Exponent, obere Mantissenbits),
Huffman-kodiert, und die unteren Bits, unverändert gespeichert. Die GPU dekodiert das innerhalb der Matrix-Vektor-Multiplikation.
Es ist verlustfrei und bringt Experten auf **73 %** ihrer BF16-Größe: weniger von der SSD zu lesen, weniger über PCIe zu senden.

#### Die Expertendatei

Beim ersten Gebrauch werden die Experten einmal in eine eigene Datei geschrieben, bereits in der Anordnung, die die GPU liest,
jeder an einem 4096-Byte-Offset. Einen zu laden ist ein einziger Lesevorgang mit `O_DIRECT`, direkt in einen page-locked Slot,
ohne den Seitencache des Betriebssystems. Die Datei ist an ihren Checkpoint und ihre Anordnung gebunden, und jeder Experte wird
beim ersten Lesen mit CRC-32 geprüft.

#### Ein Kernel, der anhält und fragt

Das ganze Token läuft in einem dauerhaften CUDA-Kernel. Welche Experten eine Schicht braucht, kann er erst wissen, wenn ihr
Router gelaufen ist, deshalb spricht er mit der CPU über einen Briefkasten in gemapptem Host-Speicher:

```mermaid
sequenceDiagram
    participant G as GPU kernel
    participant C as CPU
    participant S as SSD
    G->>G: run the layer's router, pick 8 experts
    G->>C: mailbox: these 8, and my guess for the next layer
    C->>S: read the ones missing from RAM
    C->>G: DMA into VRAM, then answer with 8 addresses
    C-->>S: meanwhile read the guessed ones
    G->>G: compute the experts, go to the next layer
```

Weil ein Slot neu befüllt werden kann, während der Kernel noch läuft, liest der Kernel Expertengewichte an seinem L1-Cache
vorbei, und ein Slot wird innerhalb des Schritts, der ihn liest, nie wiederverwendet.

#### Zwei Caches, eine Regel

RAM-Slots wie VRAM-Slots behalten die **am häufigsten genutzten Experten, wobei jüngere Nutzungen mehr zählen** (ein Abfall von
0.98 pro Token). Ein Gespräch wählt immer wieder dieselben Experten, die Caches wärmen sich also schnell auf.

#### Die nächste Schicht erraten

Direkt nachdem eine Schicht ihre Experten gewählt hat, lässt der Kernel den **Router der nächsten Schicht** auf dem jetzigen
Hidden State laufen, bevor die Experten dieser Schicht addiert sind (eine Idee aus dem MIT-lizenzierten Projekt moepath). Die CPU
beginnt diese Experten zu lesen, während die GPU noch rechnet.

Eine Vermutung wirkt nur auf das Timing. Was berechnet wird, entscheidet der echte Router; eine falsche Vermutung ist ein
vergeudeter Lesevorgang. Nötige Lesevorgänge kommen immer vor vermuteten, und eine noch nicht begonnene Vermutung wird
abgebrochen. Deshalb werden auch nur 6 von 8 geraten: Die unwahrscheinlichsten sind oft falsch und nehmen den richtigen SSD- und PCIe-Zeit weg.

#### N-Gramm-Embeddings und Token-Embedding

Qwen4 ergänzt in Schicht 2 eine Abfrage gehashter 2- und 3-Gramme: 16 Zeilen pro Token aus Tabellen von etwa 40 GB. Die Tabellen
werden nie geladen. Die CPU liest diese 16 Zeilen aus dem gemappten Checkpoint und dekodiert nur die `.amaf`-Blöcke, die sie
enthalten. Das Token-Embedding funktioniert genauso, eine Zeile pro Token (`AMAF_Q4_EMBED_HOST=1`), was fast 1 GB VRAM freimacht.

#### Lange Prompts

Ein Prompt ab 64 Token läuft Schicht für Schicht: Tausende Token (ein Durchgang) gehen durch eine Schicht, bevor die nächste
beginnt, sodass jeder Experte einmal pro Durchgang statt einmal pro Token gelesen wird. In dieser Zeit wird der VRAM des
Expertencaches, bei längeren Prompts auch der von `lm_head`, an die Puffer verliehen und danach zurückgeholt.

#### Den Laptop kühl halten

Beim Warten dreht keine Seite mit voller Leistung: Der Kernel fragt den Briefkasten alle 10 µs ab, der CPU-Thread alle 20 µs
(`AMAF_Q4_SSD_NAP`). In einem Vergleich sank die CPU damit von 19 auf 16–17.5 W und von 72 auf 63–68 °C, die GPU von 36 auf
33–35 W, für 0–3 % der Geschwindigkeit.

<a id="what-made-it-faster"></a>

### 🔬 Was es schneller machte

Bei 4.3 tok/s war nicht die SSD die Grenze, sondern das Lesen der Experten aus dem RAM durch die GPU über PCIe, etwa 8 GB/s.
DMA-Kopien erreichen 12.4 GB/s und können der Schicht, die sie braucht, vorauslaufen, deshalb hilft der kleine VRAM-Cache so
sehr. Bei 7 tok/s dauert ein Token etwa 141 ms: **67 ms Warten auf die SSD, 36 ms Warten auf Kopien**, der Rest ist Rechnen.

| Probiert | Ergebnis |
| :--- | :--- |
| 4 / 6 / 8 / 12 / 16 Experten pro Schicht raten | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| Schlafen statt Drehen in jeder Kernel-Barriere | gleiche Geschwindigkeit, 1.3 W weniger |
| Andere Verdrängungsregeln (LRU, andere Abfälle) | innerhalb von etwa 10 % derselben SSD-Lesevorgänge |
| Die Experten weiter komprimieren | keine Struktur gefunden über das hinaus, was `--hz` schon nutzt |

<a id="limitations"></a>

### ⚠️ Einschränkungen

- 🔒 **CUDA, eine GPU.** Nicht verfügbar mit Vulkan, Metal, `--gpus` oder `--expert-cache`.
- 🚫 **Kein spekulatives Dekodieren:** `--spec` und `--dflash` funktionieren nicht mit Experten auf der SSD.
- 🔍 **Exaktheit:** Das Streaming wurde auf `qwen4-tiny` und einem synthetischen Modell Bit für Bit mit Läufen im Speicher
  verglichen. Die Logits des 35B-Laufs selbst wurden nicht mit einer Referenz verglichen.
- 📝 **Gebündelte Prompts** ergeben leicht andere Logits als die tokenweise Verarbeitung, mit oder ohne Streaming. Um zwei Läufe
  zu vergleichen, setze dasselbe `AMAF_PREFILL_T` oder `AMAF_PREFILL=0`.
- 🌡️ **Die SSD-Geschwindigkeit zählt.** Ein Laufwerk, das bei Hitze drosselt, bremst das Dekodieren.

### 🎛️ Einstellungen

| Variable | Standard | Bedeutung |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | aus | Expertendatei; beim ersten Gebrauch geschrieben |
| `AMAF_Q4_SSD_RAM` | 6144 | MiB page-locked RAM für Experten |
| `AMAF_Q4_SSD_VRAM` | 0 | MiB VRAM für Experten |
| `AMAF_Q4_CPU` | 0 | CPU-Threads, die neben der GPU Experten berechnen, zum Beispiel 6. Braucht `--hz` und `AMAF_Q4_SSD_VRAM`; x86-64 mit AVX2, mit AVX-512 VBMI deutlich schneller |
| `AMAF_Q4_EMBED_HOST` | 0 | Das Token-Embedding im Checkpoint lassen |
| `AMAF_Q4_HEAD_HOST` | 0 | `lm_head` im RAM halten: spart ~0.7 GB VRAM, langsamer |
| `AMAF_Q4_SSD_GUESS` | 1 | Experten der nächsten Schicht vorauslesen |
| `AMAF_Q4_SSD_GUESS_K` | 6 | Wie viele geraten werden |
| `AMAF_Q4_SSD_THREADS` | 8 | Lese-Threads; jeder liest jeweils ein Stück eines Experten |
| `AMAF_Q4_SSD_PIECE` | 256 | KiB eines Experten pro Lesevorgang |
| `AMAF_Q4_SSD_PEEK` | 1 | 1: mit `AMAF_Q4_CPU` die Experten der nächsten Schicht erneut vorhersagen, während die SSD noch liest, aus dem Zustand ohne die fehlenden Experten (trifft öfter). Nicht mit `--kvz`. 0: aus |
| `AMAF_Q4_SSD_REUSE_ROUTE` | 1 | Experten-IDs und -Gewichte aus der SSD-Anfrage wiederverwenden. Mit 0 werden sie in MoE up neu berechnet |
| `AMAF_Q4_SSD_NAP` | 20 | µs zwischen CPU-Abfragen; 0 dreht durch |
| `AMAF_Q4_PROFILE` | aus | Zeit pro Operation ausgeben |

Um beide Routing-Pfade auf einer CUDA-GPU zu vergleichen, führe
`cargo test --release -p amafloat-engine --test ssd_experts_cuda -- --nocapture` aus.
Der Test prüft die Logits Bit für Bit gegen das Modell im Speicher. Vergleiche die Läufe mit `guess 1` und gleichen
Cachegrößen bei `reuse 0` und `reuse 1`. Für die Dekodierzeit auf dem Laptop-Modell wechsle die beiden Einstellungen im Befehl
oben mit `--ignore-eos --max-tokens 128` ab. Nutze `AMAF_Q4_PROFILE=1` in einem eigenen Lauf, um `moe.ssd` und `moe.up`
zusammen zu betrachten.

### 📐 Methodik

- ⏱️ **Dekodiergeschwindigkeit** beim Greedy-Dekodieren nach dem Prompt, auf einem Rechner, `--hz`, Kontext 1024. Die ersten
  beiden Stufen wurden mit einem früheren Build gemessen als die letzten drei.
- 🔁 **Die Streuung zwischen Läufen** beträgt einige Prozent; Unterschiede dieser Größe sind kein Ergebnis.
- 🌡️ Der Laptop durfte vor den Läufen abkühlen.

### 🔁 Reproduzieren

```bash
AMAF_Q4_SSD_GUESS=0 ...            # no guessing (first stage, with AMAF_Q4_SSD_VRAM=0)
AMAF_Q4_SSD_VRAM=0 ...             # experts read over PCIe
AMAF_Q4_SSD_GUESS_K=8 ...          # guess all 8
```

Stelle dies dem Befehl aus [Ausführen](#run-it) voran und ergänze `--max-tokens 128`. Das Diagramm zeichnet
`python3 scripts/render_benchmarks.py` aus [`assets/benchmarks.json`](../../assets/benchmarks.json).
