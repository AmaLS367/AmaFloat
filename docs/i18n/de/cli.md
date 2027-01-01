🌐 [English](../../../docs/cli.md) · [Русский](../ru/cli.md) · [简体中文](../zh-CN/cli.md) · [日本語](../ja/cli.md) · [한국어](../ko/cli.md) · [Español](../es/cli.md) · [Português (Brasil)](../pt-BR/cli.md) · [Français](../fr/cli.md) · **Deutsch** · [Italiano](../it/cli.md) · [Türkçe](../tr/cli.md)

[Überblick](README.md) · **Kommandozeile** · [Server](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Ältere GPUs](older-gpus.md) · [Versteckte Quantisierung](hidden-quantization.md) · [Beliebige Bitbreite und 8 Bit](varbit-and-8bit.md) · [Modell-Benchmarks](model-benchmarks.md) · [Community-Benchmarks](community-benchmarks.md)

> Diese Seite ist eine Übersetzung. Bei Abweichungen gilt das [englische Original](../../cli.md).

---

# 💻 Die AmaFloat-Kommandozeile: chatten, bereitstellen und komprimieren

**Ein `pip install`, ein Befehl, und ein Modell in voller Präzision antwortet in deinem Terminal.** `amafloat` lädt Modelle herunter, chattet, stellt eine API bereit und komprimiert Gewichte. Nichts wird quantisiert: Die Gewichte bleiben verlustfrei komprimiert auf der GPU und werden zu den ursprünglichen BF16-Bits dekodiert.

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

**Teil 1 · Benutzen:** [Installieren und chatten](#install-and-chat) · [Ein Modell wählen](#choose-a-model) · [Downloads](#downloads-and-offline-use) · [API-Server](#start-a-local-api-server) · [Alle Befehle](#commands)

**Teil 2 · Ein größeres Modell unterbringen:** [Welche Option?](#fit-a-bigger-model) · [`--offload`](#models-larger-than-vram) · [`--bit-split`](#half-the-vram-for-the-weights---bit-split) · [`--bit-split grid`](#smaller-still---bit-split-grid) · [Mehrere GPUs](#several-gpus)

**Teil 3 · Mit Dateien arbeiten:** [Codec](#codec-commands) · [Mustersuche](#pattern-scan)

**Teil 4 · Bauen und beheben:** [Aus den Quellen bauen](#source-builds) · [Fehlerbehebung](#troubleshooting)

> [!TIP]
> **In einer Zeile:** `amafloat run owner/model` chattet mit jedem kompatiblen Modell von Hugging Face, `amafloat serve owner/model` stellt dasselbe Modell hinter die APIs von OpenAI, Ollama und Anthropic.

---

# 🚀 Teil 1 · Benutzen

<a id="install-and-chat"></a>

## 📦 Installieren und chatten

Die Wheels unterstützen **Windows x64** und **Linux x86-64 mit glibc 2.39 oder neuer** und laufen auf **Vulkan**. Du brauchst einen GPU-Treiber mit Vulkan 1.2 und für Downloads `curl` im PATH. Kein Rust-Compiler, kein CUDA-Toolkit.

Tippe eine Nachricht und drücke Enter. Die Antwort erscheint laufend, mit formatierten Überschriften, Listen, Tabellen und Code, gefolgt von Tokenzahl und Geschwindigkeit. Das Modell bleibt zwischen den Runden geladen, und der Chatverlauf hält für die Dauer der Sitzung.

| Taste oder Befehl | Aktion |
| :--- | :--- |
| `Alt+Enter`, `Ctrl+J` oder `\` und dann `Enter` | Neue Zeile |
| `Up` / `Down` | Frühere Nachrichten |
| `Esc` | Antwort anhalten und das Geschriebene behalten |
| `Ctrl+C` | Antwort anhalten oder Eingabe leeren, zweimal zum Beenden |
| `/clear` | Ein neues Gespräch beginnen |
| `/help`, `/exit` | Alle Tasten anzeigen, Modell entladen und beenden |

Bei umgeleiteter Ein- oder Ausgabe gibt `run` reinen Text ohne Oberfläche aus. `NO_COLOR=1` schaltet die Farben ab.

<details>
<summary><b>Ohne Python: das eigenständige ZIP</b></summary>

Lade das ZIP für deine Plattform von [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) herunter und entpacke alle drei Programme in denselben Ordner. Verwende aus diesem Ordner `./amafloat` unter Linux oder `.\amafloat.exe` in der Windows PowerShell anstelle von `amafloat` unten.

</details>

| Programm | Zweck |
| :--- | :--- |
| `amafloat` | Chat, Downloads, Bereitstellung und Kompression |
| `amafloat-run` | Ein Prompt oder ein Benchmark, mit allen Inferenz-Einstellungen |
| `amafloat-serve` | Der API-Server, mit allen Server-Einstellungen ([Anleitung](serving.md)) |

> [!NOTE]
> Die Erweiterung für PyTorch / diffusers / ComfyUI ist ein eigenes Paket, `amafloat-torch`: siehe die [Diffusions-Anleitung](diffusion.md).

<a id="choose-a-model"></a>

## 🤗 Ein Modell wählen

Die von `amafloat models` ausgegebenen Kürzel sind optional. Du kannst ein kompatibles Repository außerhalb der [AmaFloat-Sammlung](https://hf.co/collections/AmaLS367/amafloat) nutzen, ohne es vorher zu registrieren.

| Eingabe | Beispiel |
| :--- | :--- |
| Hugging-Face-Repository | `amafloat run HuggingFaceTB/SmolLM2-135M-Instruct` |
| Hugging-Face-URL | `amafloat run https://huggingface.co/AmaLS367/LFM3-1.7B-AmaFloat` |
| Kürzel | `amafloat run lfm3:1.7b` |
| Lokales Verzeichnis | `amafloat run ./models/my-model` |
| Einzelne Gewichtsdatei | `amafloat run ./models/my-model/model.amaf` |

Nimm für Checkpoints mit mehreren Shards ein Verzeichnis. Ein lokales Verzeichnis braucht `config.json`, `tokenizer.json` und die Gewichte. Eine einzelne `.amaf`- oder `.safetensors`-Datei braucht dieselbe Konfiguration und denselben Tokenizer daneben. Behalte `tokenizer_config.json`, `chat_template.jinja` und `generation_config.json`, wenn das Modell sie mitliefert.

Die Engine unterstützt Konfigurationen der Familien Llama, Mistral, Qwen2/2.5, Qwen3, Qwen3.5, SenseNova-Loop, Dory 2.0 (nur CUDA), Qwen4 MoE, LFM3, Gemma 4, Muse Glimmer 1.5, Nanbeige, Phi-3 und K2 Horizon. Siehe die [Auswahl der Architektur](../../../crates/amafloat-engine/src/lib.rs) und die [Modelltypen](../../../crates/amafloat-engine/src/llama.rs). Nimm zum Chatten ein auf Anweisungen trainiertes Modell.

> [!IMPORTANT]
> Chat und Server brauchen vollständige BF16- oder AmaFloat-Gewichte. GGUF-Dateien, vorquantisierte Checkpoints und reine Adapter-Repositorys lassen sich nicht direkt verwenden.

<a id="downloads-and-offline-use"></a>

## 📥 Downloads und Offline-Nutzung

```bash
amafloat pull HuggingFaceTB/SmolLM2-135M-Instruct
amafloat list
```

`pull` bereitet ein Modell vor, ohne die Inferenz zu starten, und gibt in der letzten Zeile sein Verzeichnis aus. Nutze dieselbe Modell-ID mit `run`, `serve` oder `benchmark`, um es offline wiederzuverwenden.

1. AmaFloat legt die Hub-Revision fest und prüft die Modellkonfiguration, bevor es Gewichte herunterlädt. Konfiguration, Tokenizer und Gewichte müssen im Wurzelverzeichnis des Repositorys liegen.
2. Enthält das Repository `.amaf`-Dateien, lädt AmaFloat sie direkt herunter. Sonst lädt es jeden BF16-`.safetensors`-Shard, schreibt eine verlustfrei komprimierte `.amaf`-Datei und entfernt den temporären Quell-Shard, sobald die Kompression gelungen ist.
3. AmaFloat prüft die Downloadgrößen und verifiziert SHA-256, wenn der Hub eine Prüfsumme liefert. Bricht eine Übertragung ab, wiederhole den Befehl, um große Dateien fortzusetzen.

💾 **Speicherplatz:** Plane während der Umwandlung Platz für das komprimierte Modell plus den größten Original-Shard ein. Der erste Download eines BF16-Checkpoints überträgt weiterhin die Originalgewichte. Ein fertiges `.amaf`-Repository spart auch Bandbreite beim Download.

📁 **Cache:** `~/.amafloat/models` in deinem Home-Verzeichnis. Setze vor dem Start der CLI `AMAFLOAT_MODELS`, um ein anderes Verzeichnis zu wählen.

🔑 **Private oder zugangsbeschränkte Repositorys:** Hol dir den Zugang auf Hugging Face und setze `HF_TOKEN` in deiner Umgebung.

> [!NOTE]
> **Lokale Eingaben bleiben unverändert.** Ein lokaler BF16-Checkpoint läuft mit komprimierten Gewichten im GPU-Speicher, ohne dass eine neue `.amaf`-Datei neben dem Original entsteht. Um eine komprimierte Kopie zu speichern, nutze [die Codec-Befehle](#codec-commands).

<a id="start-a-local-api-server"></a>

## 🛰️ Einen lokalen API-Server starten

Beende zuerst den Chat im Terminal, um GPU-Speicher freizugeben. Starte den Server und lass das Terminal offen.

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

Verwende `http://127.0.0.1:8080/v1` als OpenAI-Basis-URL. Bei einem Hub-Modell nutzt der Server das von dir angegebene Modellargument, auch ein Kürzel, falls du eines verwendet hast. Die genaue ID steht unter `http://127.0.0.1:8080/v1/models`.

Probiere in einem zweiten Terminal diese Anfrage in Bash oder PowerShell 7.3+.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"HuggingFaceTB/SmolLM2-135M-Instruct","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64}'
```

Derselbe Prozess bedient Ollama unter `/api/chat` und Anthropic unter `/v1/messages`. Mit Ctrl+C beendest du ihn. Für einen anderen Port nutze den mitgelieferten Server direkt mit dem Verzeichnis, das `amafloat pull` ausgibt. Ersetze beide Pfade unten durch dieses Verzeichnis.

```bash
amafloat-serve --model ./models/my-model --weights ./models/my-model --hz --port 9000
```

Bei einem lokalen Verzeichnis, das nur die originalen safetensors enthält, lass `--weights` weg. Siehe [die Server-Anleitung](serving.md) für Client-Einrichtung, Authentifizierung, Streaming und erweiterte Optionen. Das Serverprogramm ist im Wheel und im ZIP bereits enthalten.

<a id="commands"></a>

## 📋 Alle Befehle

| Befehl | Zweck |
| :--- | :--- |
| `amafloat run owner/model` | Ein Gespräch im Terminal beginnen |
| `amafloat serve owner/model` | Das Modell über die lokale API bereitstellen |
| `amafloat benchmark owner/model` | Geschwindigkeit der komprimierten GPU-Generierung über 128 Ausgabe-Tokens messen |
| `amafloat pull owner/model` | Ein Modell herunterladen und vorbereiten, ohne den Chat zu starten |
| `amafloat list` | Vollständige Modelle im aktuellen Cache auflisten |
| `amafloat models` | Kürzel und ihre Hub-Repositorys auflisten |
| `amafloat doctor` | Programmpfade, curl und GPU prüfen; den Ort des Caches und, wenn der Treiber es meldet, den verfügbaren GPU-Speicher anzeigen |
| `amafloat compress`, `decompress`, `verify`, `check`, `info`, `analyze`, `bench` | Mit Gewichtsdateien arbeiten ([Codec-Befehle](#codec-commands)) |
| `amafloat mod info`, `merge`, `overlay`, `set`, `list` | LoRA, DoRA, IA³, Heretic und andere Änderungen auf `.amaf`-Modelle anwenden ([Anleitung](../../modifications.md)) |
| `amafloat scan` | Komprimierbare Muster in einem Modell finden ([Mustersuche](#pattern-scan)) |

`run`, `serve` und `benchmark` nehmen `qwen3:0.6b`, wenn du das Modell weglässt, und teilen sich diese Optionen:

| Option | Bedeutung |
| :--- | :--- |
| `--ctx N` | Kontextlänge; standardmäßig aus dem verfügbaren Speicher geschätzt |
| `--backend NAME` | `cuda`, `vulkan`, `metal` oder `opengl`, sofern in die installierte Engine einkompiliert |
| `--offload [N]`, `--offload-mode MODE` | Letzte Schichten im Host-RAM ([Details](#models-larger-than-vram)), CUDA-Builds |
| `--bit-split [MODE]` | Ein Teil jedes Gewichts im Host-RAM ([Details](#half-the-vram-for-the-weights---bit-split)), CUDA-Builds |
| `--gpus 0,1`, `--gpu-layers 10,18` | Schichten auf GPUs aufgeteilt ([Details](#several-gpus)), CUDA-Builds |
| `--overlay DIR` | LoRA und andere Änderungen, beim Laden des Modells angewendet ([Anleitung](../../modifications.md)) |

Hilfe gibt es mit `amafloat help` oder `amafloat run --help`.

---

# 🎒 Teil 2 · Ein größeres Modell unterbringen

<a id="fit-a-bigger-model"></a>

## 🧭 Welche Option?

`amafloat run`, `serve` und `benchmark` halten die Gewichte bereits komprimiert im VRAM (`--hz` in den Engine-Programmen). Wenn das nicht reicht:

| Deine Lage | Nimm | Ausgabe |
| :--- | :--- | :--- |
| Ein paar Schichten passen nicht | [`--offload`](#models-larger-than-vram) | Bitidentisch über PCIe |
| Es fehlt viel mehr, dichtes Modell | [`--bit-split`](#half-the-vram-for-the-weights---bit-split), dann [`grid`](#smaller-still---bit-split-grid) | Gleiche Greedy-Ausgabe wie BF16 |
| Du hast eine zweite NVIDIA-GPU | [`--gpus`](#several-gpus) | Gleiche Gewichte, Schichten aufgeteilt |
| Qwen4 MoE | `--expert-vram`, `--expert-cache` von `amafloat-run` und `amafloat-serve` ([Optionen](serving.md#options)); auch auf Vulkan | Identisch |

> [!IMPORTANT]
> `--offload`, `--bit-split` und `--gpus` brauchen einen **CUDA-Build** aus den Quellen: siehe [Aus den Quellen bauen](#source-builds). Die PyPI-Wheels und Release-ZIPs nutzen Vulkan und enthalten sie nicht.

<a id="models-larger-than-vram"></a>

## 🧳 Modelle größer als der VRAM: `--offload`

`--offload` hält die letzten Schichten eines dichten Modells im Host-RAM.

```bash
target/release/amafloat run ./models/my-model --offload
target/release/amafloat run ./models/my-model --offload 12 --offload-mode cpu
```

Ohne Zahl misst die Engine beim Laden den freien VRAM und lagert die Schichten aus, die nicht passen. Mit einer Zahl lagert sie genau so viele aus. KV-Caches, Normen, Embedding und Ausgabekopf bleiben im VRAM. Die Optionen funktionieren auch mit `serve`, `benchmark`, `amafloat-run` und `amafloat-serve`.

| `--offload-mode` | Wer mit den ausgelagerten Schichten rechnet | Host-RAM | Ausgabe |
| :--- | :--- | :--- | :--- |
| `pcie` (Standard) | Die GPU, sie liest die Gewichte über PCIe | Mit `--hz` komprimiert | Bitidentisch zum Modell im VRAM |
| `cpu` | Die CPU, auf BF16-Gewichten | Volle BF16-Größe | Gleiche Gewichte, Summen in anderer Reihenfolge |
| `cpu-hz` | Die CPU, auf Huffman-kodierten Gewichten | Etwa 70 % von BF16 | Gleiche Gewichte, Summen in anderer Reihenfolge |

Gemessen auf einer RTX 3050 Laptop (PCIe 4.0 x8) mit einem i5-11400H und DDR4-3200 im Dual-Channel:

| Modell | In VRAM | `pcie` | `cpu` | `cpu-hz` |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B `--hz`, alle 28 Schichten ausgelagert | 142 tok/s | 17.2 tok/s | 29–32 tok/s | 9.0 tok/s |
| LFM3-1.7B BF16, `--ctx 4096`, Schichten von `--offload` gewählt | nicht gemessen | 20.0 tok/s | 32.6 tok/s | nicht gemessen |

**So liest man die Zahlen**

- 🔌 **Die Geschwindigkeit hängt von den pro Token gelesenen Bytes ab.** `pcie` ist durch die PCIe-Verbindung begrenzt, `cpu` durch die RAM-Bandbreite.
- 🐢 **`cpu-hz` ist eine Nische.** Es braucht so viel RAM wie `pcie --hz` und war hier langsamer; einen Versuch ist es nur bei langsamer PCIe-Verbindung und schneller CPU wert.
- 🧹 Schließe für `cpu` und `cpu-hz` andere CPU-lastige Programme.

**Gut zu wissen**

- 📥 Gebündelte Prompts laufen immer auf der GPU. Jede ausgelagerte Matrix wird einmal pro Block in den VRAM kopiert.
- 🎯 Die Länge der Prompt-Blöcke richtet sich nach Gewichtsformat und freiem VRAM und kann die letzten Bits der Logits ändern. Setze `AMAF_PREFILL_T` für einen bitweisen Vergleich in beiden Läufen auf denselben Wert.
- ⚡ `--spec`, `--mtp`, `--dflash` und `--parallel` brauchen `pcie`. Sie lesen die ausgelagerten Gewichte einmal für mehrere Tokens.
- 💾 Das Laden bricht mit einem Fehler ab, wenn die ausgelagerten Schichten weniger als 1 GiB Host-RAM frei ließen (Linux).
- 🧱 Nicht verfügbar mit `--gpus`, `--variant`, 8-Bit-Gewichten, SenseNova-Loop oder Dory 2.0. Qwen4 MoE lagert stattdessen seine Experten aus (`--expert-vram`, `--expert-cache`).

<a id="half-the-vram-for-the-weights---bit-split"></a>

## ✂️ Halber VRAM für die Gewichte: `--bit-split`

`--bit-split` schneidet jedes BF16-Gewicht in zwei Teile. Vorzeichen, Exponent und die oberen 3 Mantissenbits bleiben im VRAM, entropiekodiert wie bei `--hz`. Die anderen 4 Bits wandern in seitenfixierten Host-RAM.

> [!IMPORTANT]
> Das ist ein Modus zum VRAM-Sparen, keine bessere Kompressionsrate. Die Bits verlassen die GPU, sie verschwinden nicht: VRAM und Host-RAM zusammen enthalten etwa so viel, wie `--hz` allein im VRAM hält. Passt das Modell mit `--hz`, nimm `--hz`: Das ist schneller.

```bash
target/release/amafloat run ./models/my-model --bit-split
target/release/amafloat run ./models/my-model --bit-split grid   # a third of the BF16 size
target/release/amafloat-run --model ./models/my-model --bit-split 3 --split-draft 11 --prompt "Hello"
```

**So funktioniert es**

1. Die Gewichte im VRAM ergeben allein ein gekürztes Modell. Es entwirft die nächsten Tokens (standardmäßig 11).
2. Dann führt die GPU das exakte Modell über alle auf einmal aus. Sie kopiert die unteren Bits in Blöcken von bis zu 64 MiB BF16 aus dem Host-RAM (mehr, wenn eine Matrix größer ist), fügt sie mit den Bits im VRAM zusammen und verwirft jeden Block nach Gebrauch.
3. Tokens werden bis zum ersten behalten, bei dem das exakte Modell widerspricht, und dieses wird durch die Wahl des exakten Modells ersetzt.

Jedes Token stammt aus den exakten Gewichten, daher ist die Greedy-Ausgabe die eines normalen BF16-Laufs. Ein falscher Entwurf kostet nur Zeit.

| Option | Standard | Bedeutung |
| :--- | :--- | :--- |
| `--bit-split [MODE]` | aus, `3` ohne Wert | Was im VRAM bleibt: die oberen `3` oder `4` Mantissenbits (`4` belegt mehr als die Hälfte der BF16-Größe und war hier langsamer) oder ein [Raster](#smaller-still---bit-split-grid): `grid`, `grid-small` |
| `--split-draft N` | `11` | Entworfene Tokens pro Prüfung: 3, 7, 11, … 31 (nur `amafloat-run`) |

Gemessen auf einer RTX 3050 Laptop 4 GB (PCIe 4.0 x8) mit einem i5-11400H. Mittel aus 3 Prompts, Läufe verschränkt. Der Spitzen-VRAM gilt für die ganze GPU: Gewichte, KV-Cache, Puffer und CUDA-Kontext.

**Qwen3-0.6B**, 160 Tokens, Gewichte 1136.8 MiB in BF16:

| Modus | Gewichte im VRAM | Spitzen-VRAM | Decoding | Exakte Gewichte und Summen |
| :--- | ---: | ---: | ---: | :--- |
| BF16 | 1136.8 MiB | 1750 MiB | 122.1 tok/s | ja |
| `--hz` | 785.8 MiB | 1430 MiB | 142.4 tok/s | ja |
| **`--bit-split`** | **501.6 MiB (44.1 %)** | **1206 MiB** | **80.7 tok/s** | **ja** |
| `--bit-split 4` | 572.7 MiB (50.4 %) | 1270 MiB | 74.8 tok/s | ja |
| `--hz --offload 11` | 557.6 MiB | 1206 MiB | 36.3 tok/s | ja |
| `--hz --offload 11 --offload-mode cpu` | 557.6 MiB | 1206 MiB | 53.4 tok/s | nein, Summen in anderer Reihenfolge |

**Gemma 4 E2B**, 96 Tokens, `--ctx 1024`, Gewichte 4384 MiB in BF16 (sie passen nicht in 4 GB):

| Modus | Gewichte im VRAM | Spitzen-VRAM | Decoding | Exakte Gewichte und Summen |
| :--- | ---: | ---: | ---: | :--- |
| `--hz` | 2924.7 MiB | 3350 MiB | 42.4 tok/s | ja |
| **`--bit-split`** | **1895.4 MiB (43.2 %)** | **2328 MiB** | **24.5 tok/s** | **ja** |
| `--hz --offload 3` | 2670.1 MiB | 3094 MiB | 21.0 tok/s | ja |
| `--hz --offload 3 --offload-mode cpu` | 2670.1 MiB | 3094 MiB | 29.4 tok/s | nein, Summen in anderer Reihenfolge |
| `--hz --offload 6` | 2415.9 MiB | 2998 MiB | 13.7 tok/s | ja |
| `--hz --offload 6 --offload-mode cpu` | 2415.9 MiB | 2998 MiB | 21.6 tok/s | nein, Summen in anderer Reihenfolge |

**So liest man die Zahlen**

- 🚀 **×2.2 gegenüber `--offload`.** Bei gleichem Spitzen-VRAM dekodiert `--bit-split` Qwen3-0.6B 2.2-mal so schnell wie `--offload` über PCIe, weil ein Weg über den Bus bis zu 12 Tokens bedient.
- 🎯 **Die Geschwindigkeit folgt dem Anteil angenommener Entwürfe**, hängt also vom Text ab: 77–89 % und 74–89 tok/s bei den drei Prompts für Qwen3, 80–97 % und 23–25 tok/s bei Gemma 4.
- ⚖️ ***Ehrliche Grenze:*** Nur zwei oder drei Schichten mit `--offload-mode cpu` zu verschieben kann schneller sein, wenn das schon genügt.
- 💾 **Host-RAM:** ein halbes Byte pro Gewicht, für den ganzen Lauf seitenfixiert: 284 MiB für Qwen3-0.6B, 1.1 GiB für Gemma 4 E2B. Der gesamte Prozess belegte beim Decoding etwa 0.6–0.9 GiB und 1.5–1.6 GiB RAM und beim Laden bis zu 1.2 GiB und 3.1 GiB. Er bricht mit einem Fehler ab, wenn weniger als 1 GiB frei bliebe (Linux).
- 🧮 **Prüfpuffer:** 103 MiB VRAM für Qwen3-0.6B, 122 MiB für Gemma 4 E2B, zusätzlich zu den Gewichten und in der Spitze enthalten. Sie wachsen mit der größten Matrix: 397 MiB mit den Matrizen von Qwen2.5-7B.
- 📄 **Gemma 4:** Das Embedding pro Schicht (4.4 GiB bei E2B) bleibt in der `.safetensors`-Datei und wird mit einer Zeile pro Token gelesen, daher werden `.amaf`-Gewichte abgelehnt, und eine langsame Platte bremst das Decoding.
- 🎲 **API-Server:** `amafloat serve ./models/my-model --bit-split` funktioniert mit Sampling, Penalties, strukturierter Ausgabe, Tool-Aufrufen, Logprobs und dem Gesprächs-Cache. Die Antworten sind die des BF16-Servers bei gleichem Seed. Der Entwurf wählt seine Tokens mit einer Kopie des Samplers und der Zufallszahlen der Anfrage, daher treffen die meisten Vermutungen weiterhin: Qwen3-0.6B schaffte 80 tok/s greedy, 59–69 tok/s bei Temperatur 0.6 und 45 tok/s bei 1.0 (BF16: 116–123).
- ⏱️ Tokens kommen in Schüben von bis zu 12, und Prompts dauern etwa 1.4-mal so lange wie in BF16.
- 🧱 **Umfang:** eine GPU mit dem CUDA-Megakernel, dichte Modelle, im Server auch mit `--parallel`. Alles andere bricht mit einem Fehler ab: `--hz`, `--kvz`, `--offload`, `--gpus`, `--variant`, `--spec`, `--mtp`, `--dflash`, `--profile` und Qwen4 MoE (dort liest `--expert-cache` weniger über PCIe).

<a id="smaller-still---bit-split-grid"></a>

### 🔬 Noch kleiner: `--bit-split grid`

`--bit-split grid` hält **etwa 34 % der BF16-Größe** im VRAM statt 44 %, `grid-small` 30–31 %. Beide dekodieren langsamer als `--bit-split 3` und brauchen mehr Host-RAM; nimm sie also, wenn der Standard nicht passt.

- **Im VRAM:** jedes Gewicht abgerundet auf ein Raster mit einer Schrittweite pro Zeile, einer Zweierpotenz nahe 0.12 (`grid`) oder 0.18 (`grid-small`) des RMS der Zeile. Die hohen Bits der Rasterposition sind Huffman-kodiert, die 2 niedrigsten werden unverändert gespeichert.
- **Im Host-RAM:** was das Raster auslässt. Wenige Bits für große Gewichte, bis zu 10 für die nahe null, im Mittel 5.7 (`grid`) oder 6.1 (`grid-small`) Bits pro Gewicht. Zusammen ergeben sie jedes BF16-Muster wieder, auch Nullen, Subnormale, Inf und NaN.
- **Die Prüfung ist dieselbe:** Die GPU stellt die exakten BF16-Gewichte Block für Block wieder her, und sie entscheiden über jedes Token.

> [!IMPORTANT]
> Das komprimiert nicht besser, es verschiebt mehr Bits in den Host-RAM. VRAM und RAM zusammen enthalten etwa 70 % der BF16-Größe, etwas mehr, als `--hz` allein im VRAM hält.

Gemessen auf demselben Laptop, alle Modi verschränkt, Mittel aus 3 Prompts. Der Host-RAM ist für den ganzen Lauf seitenfixiert.

**Qwen3-0.6B**, 160 Tokens:

| Modus | Gewichte im VRAM | Spitzen-VRAM | Host-RAM | Decoding | Angenommene Entwürfe | Laden |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1136.8 MiB | 1766 MiB | – | 121.0 tok/s | – | 1.2 s |
| `--bit-split 3` | 501.6 MiB (44.1 %) | 1222 MiB | 284 MiB | 76.2 tok/s | 79 % | 1.7 s |
| **`--bit-split grid`** | **386.5 MiB (34.0 %)** | **1126 MiB** | **403 MiB** | **64.8 tok/s** | 79 % | 3.0 s |
| `--bit-split grid-small` | 353.8 MiB (31.1 %) | 1094 MiB | 435 MiB | 58.1 tok/s | 68 % | 3.4 s |
| `--hz --offload 14` | 495.3 MiB | 1158 MiB | 291 MiB | 30.5 tok/s | – | 1.5 s |
| `--hz --offload 17` | 433.1 MiB | 1094 MiB | 353 MiB | 25.7 tok/s | – | 1.6 s |

**Gemma 4 E2B**, 96 Tokens, `--ctx 1024`:

| Modus | Gewichte im VRAM | Spitzen-VRAM | Host-RAM | Decoding | Angenommene Entwürfe | Laden |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--hz` | 2982.4 MiB | 3374 MiB | – | 41.1 tok/s | – | 11.7 s |
| `--bit-split 3` | 1895.4 MiB (43.2 %) | 2346 MiB | 1087 MiB | 25.6 tok/s | 96 % | 8.3 s |
| **`--bit-split grid`** | **1471.0 MiB (33.6 %)** | **1930 MiB** | **1527 MiB** | **21.1 tok/s** | 92 % | 13.4 s |
| `--bit-split grid-small` | 1316.0 MiB (30.0 %) | 1770 MiB | 1690 MiB | 19.9 tok/s | 86 % | 13.8 s |
| `--hz --offload 10` | 2145.3 MiB | 2704 MiB | 837 MiB | 9.4 tok/s | – | 11.8 s |

**Gemma 4 E4B**, 96 Tokens, `--ctx 1024`, Gewichte 8859 MiB in BF16, mehr als das Doppelte des Kartenspeichers:

| Modus | Gewichte im VRAM | Spitzen-VRAM | Host-RAM | Decoding | Angenommene Entwürfe | Laden |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--bit-split 3` | passt nicht | – | – | – | – | – |
| **`--bit-split grid`** | **3001.5 MiB (33.9 %)** | **3439 MiB** | **3100 MiB** | **10.4 tok/s** | 83 % | 23.9 s |
| `--bit-split grid-small` | 2671.3 MiB (30.2 %) | 3215 MiB | 3397 MiB | 9.4 tok/s | 72 % | 23.7 s |

**So liest man die Zahlen**

- 💾 Gegenüber `--bit-split 3` spart `grid` 96 MiB Spitzen-VRAM bei Qwen3-0.6B und 416 MiB bei Gemma 4 E2B, für 15–18 % der Geschwindigkeit.
- 💎 **8.7 GiB BF16-Gewichte auf einer 4-GB-Karte.** Gemma 4 E4B dekodiert mit `grid` bei 10.0–11.1 tok/s. `grid-small` spart 224 MiB Spitzen-VRAM, aber mehr seiner Entwürfe sind falsch: 8.4–11.3 tok/s. Beide lieferten bei allen drei Prompts denselben Text; einen BF16-Lauf zum Vergleich gab es nicht, da er nicht passt.
- 🚀 Gegenüber `--offload` über PCIe ist es mehr als doppelt so schnell, bei weniger VRAM.
- 📏 Die Gewichtsgrößen von Gemma 4 enthalten seine kleinen Matrizen pro Schicht, die in den Zeilen `--hz` und `--offload` der älteren Tabelle oben fehlen (58 MiB mit `--hz`).
- ⏱️ **Wohin die Zeit geht:** Eine Prüfung von Qwen3-0.6B kopiert 40 % mehr Daten über PCIe als mit `--bit-split 3` und braucht doppelt so lange, um die Gewichte wiederherzustellen: 29 statt 14 ms, etwa 40 GB BF16 pro Sekunde. Bei Gemma 4 E2B sind es 99 statt 58 ms.
- 📈 **RAM beim Laden:** Der Prozess erreichte in der Spitze 1.2 GiB für Qwen3-0.6B, 3.2 GiB für Gemma 4 E2B und 5.6 GiB für Gemma 4 E4B (`grid`), ohne die eingeblendete Modelldatei.
- 🧮 **Prüfpuffer:** 117 MiB VRAM für Qwen3-0.6B, 136 MiB für Gemma 4 E2B, 187 MiB für Gemma 4 E4B, in der Spitze enthalten.

<a id="kv-rings"></a>

### 🛟 Längere Kontexte: KV-Ringe

Schichten mit Attention über ein gleitendes Fenster lesen nur die letzten Tokens (512 bei Gemma 4 E4B). Auf CUDA ist ihr KV-Cache ein Ring: Er fasst das Fenster und einen Prompt-Block, egal wie groß `--ctx` ist. Er ist standardmäßig aktiv, mit jedem Gewichtsformat, für Gemma 4, Muse Glimmer, LFM3 und Mistral-Modelle mit Fenster.

**Gemma 4 E4B**, `--bit-split`, RTX 3050 4 GB:

| `--ctx` | KV-Cache, vollständig | KV-Cache, Ringe | Spitzen-VRAM mit Ringen |
| ---: | ---: | ---: | ---: |
| 4096 | 224 MiB | **96.5 MiB** | 3439 MiB (`grid`) |
| 8192 | 448 MiB, passt nicht | **170.5 MiB** | 3503 MiB (`grid`) |
| 20480 | 1120 MiB, passt nicht | **362.5 MiB** | 3681 MiB (`grid`) |
| 36864 | 2016 MiB, passt nicht | **618.5 MiB** | 3631 MiB (`grid-small`) |

**So liest man die Zahlen**

- 🎯 **Gleiche Ausgabe.** Tokens und Logits sind bei gleicher Prompt-Blocklänge (`AMAF_PREFILL_T`) bitidentisch zum vollständigen Cache, geprüft an E4B über das Ringende hinaus und an synthetischen Modellen aller vier Familien.
- 🚀 **Gleiche Geschwindigkeit:** Gemma 4 E2B `--hz` dekodiert mit Ringen bei 37.1 tok/s und ohne bei 37.0.
- 🐢 **Lange Prompts sind langsam, wenn der VRAM fast voll ist.** Der Prompt-Block schrumpft mit dem freien VRAM, und `--bit-split` kopiert die Gewichte einmal pro Block: E4B mit `grid` liest einen Prompt mit 124 tok/s bei `--ctx 4096` und Blöcken von höchstens 64 und mit 33 tok/s bei Blöcken von 16. Die Zeilen 20480 und 36864 liefen mit einem kurzen Prompt: Sie zeigen, dass der Kontext passt, nicht, wie schnell er sich füllt.
- 🗜️ **`--kvz` schaltet die Ringe ab.** Es hält den ganzen Kontext komprimiert, was bei diesen Modellen mehr VRAM braucht als Ringe, sobald der Kontext viel länger als das Fenster ist.
- 🔧 `AMAF_KV_RING=0` holt die vollständigen Caches zurück. Mit `--gpus`, Vulkan oder Metal werden keine Ringe genutzt.

<a id="bit-split-recurrent"></a>

### 🔁 Rekurrente Modelle und Schleifenmodelle

`--bit-split` führt auch LFM3, Qwen3.5, Nanbeige, SenseNova-Loop und Dory 2.0 aus. Ein Entwurf ändert die rekurrenten Zustände von LFM3, Qwen3.5, SenseNova-Loop und Dory 2.0, daher behält AmaFloat eine Kopie von vor dem Entwurf und spielt nach der Entscheidung der Prüfung nur die angenommenen Tokens erneut ab. Schleifenmodelle lesen in jedem Durchlauf dieselbe Matrix, und eine Prüfung kopiert deren untere Bits jedes Mal über PCIe.

Mittel aus 3 Prompts, 160 Tokens, `--ctx 1024`. **RTX 3050 Laptop 4 GB:**

| Modell | Modus | Gewichte im VRAM | Spitzen-VRAM | Host-RAM | Decoding | Angenommene Entwürfe |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **LFM3-1.7B** | BF16 | 3296.7 MiB | 3527 MiB | – | 46.9 tok/s | – |
| | `--hz` | 2250.0 MiB | 2631 MiB | – | 57.6 tok/s | – |
| | **`--bit-split 3`** | **1425.8 MiB (43 %)** | **1769 MiB** | **824 MiB** | **31.9 tok/s** | 81 % |
| | `--bit-split grid` | 1163.7 MiB (35 %) | 1515 MiB | 1097 MiB | 28.3 tok/s | 86 % |
| **Qwen3.5-0.8B** | BF16 | 1434.1 MiB | 1735 MiB | – | 99.8 tok/s | – |
| | `--hz` | 988.6 MiB | 1351 MiB | – | 117.4 tok/s | – |
| | **`--bit-split 3`** | **630.0 MiB (44 %)** | **1063 MiB** | **359 MiB** | **68.2 tok/s** | 82 % |
| | `--bit-split grid` | 499.5 MiB (35 %) | 935 MiB | 492 MiB | 52.8 tok/s | 73 % |

**Tesla T4 16 GB** (Colab):

| Modell | Modus | Gewichte im VRAM | Spitzen-VRAM | Host-RAM | Decoding | Angenommene Entwürfe |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Dory 2.0 4B** | BF16 | 7665.8 MiB | 8053 MiB | – | 14.1 tok/s | – |
| | `--hz` | 5267.4 MiB | 5909 MiB | – | 10.7 tok/s | – |
| | **`--bit-split 3`** | **3350.9 MiB (44 %)** | **3993 MiB** | **1916 MiB** | **6.9 tok/s** | 80 % |
| | `--bit-split grid` | 2665.1 MiB (35 %) | 3321 MiB | 2631 MiB | 6.2 tok/s | 77 % |
| **Nanbeige4.3-3B** | BF16 | 7953.0 MiB | 8405 MiB | – | 18.6 tok/s | – |
| | `--hz` | 5435.6 MiB | 6133 MiB | – | 13.6 tok/s | – |
| | **`--bit-split 3`** | **3447.4 MiB (43 %)** | **4091 MiB** | **1988 MiB** | **7.1 tok/s** | 65 % |
| | `--bit-split grid` | 2619.5 MiB (33 %) | 3293 MiB | 2828 MiB | 6.9 tok/s | 60 % |
| **SenseNova-Loop 9B** | `--hz` | 11549.3 MiB | 12757 MiB | – | 9.1 tok/s | – |
| | **`--bit-split 3`** | **7280.3 MiB (43 %)** | **8575 MiB** | **4269 MiB** | **5.5 tok/s** | 88 % |
| | `--bit-split grid` | 5763.1 MiB (34 %) | 7107 MiB | 5942 MiB | 4.2 tok/s | 86 % |

**So liest man die Zahlen**

- 🎯 **Bitidentisch:** 96 Greedy-Tokens des ersten Prompts und alle ihre Logits stimmen bei jedem Modell und in beiden Modi mit dem BF16-Lauf überein. SenseNova-Loop wurde mit `--hz` verglichen, da seine BF16-Gewichte nicht auf eine T4 passen.
- 💾 **Man gewinnt VRAM und zahlt mit Geschwindigkeit.** Das Decoding läuft mit 37–68 % der BF16-Geschwindigkeit. Der größte Teil der Zeit geht in die Entwürfe, nicht in PCIe: 57 % einer Runde bei LFM3-1.7B auf der RTX 3050, etwa 65 % bei Dory 2.0 und Nanbeige auf der T4.
- 🧮 **Die Prüfpuffer** samt Kopien der Zustände belegen 106–151 MiB bei den Modellen auf der 3050, 198–225 MiB bei Dory 2.0 und Nanbeige und 424–466 MiB bei SenseNova-Loop. Sie sind in der Spitze enthalten.

<a id="several-gpus"></a>

## 🔗 Ein Modell auf CUDA-GPUs aufteilen: `--gpus`

`--gpus` führt ein Modell auf mehreren NVIDIA-Karten aus, für Modelle, die größer sind als jede einzelne davon.

```bash
target/release/amafloat run Qwen/Qwen3-0.6B --gpus 0,1
target/release/amafloat benchmark Qwen/Qwen3-0.6B --gpus 0,1 --gpu-layers 10,18
```

Dieselben Optionen funktionieren mit `serve`, `amafloat-run` und `amafloat-serve`. Gib mindestens zwei verschiedene CUDA-Nummern in Ausführungsreihenfolge an, relativ zu `CUDA_VISIBLE_DEVICES`. Standardmäßig teilt die Engine aufeinanderfolgende Schichten gleichmäßig auf. Bei ungleichen Karten gib pro GPU eine positive Schichtzahl an, in Summe die Schichtzahl des Modells. Die erste GPU hält das Embedding und etwaige gebundene Ausgabegewichte. Ein ungebundener Ausgabekopf liegt auf der letzten GPU, außer MTP braucht ihn auf der ersten. Jede Karte braucht außerdem Platz für ihren eigenen Cache und Arbeitsspeicher.

Die Stufen laufen für jedes Token nacheinander. Das erhöht die Modellkapazität und kann Übertragungslatenz hinzufügen. Mit `AMAF_GPU_HOST_COPY=1` laufen die Übertragungen über den Host-RAM. Für einen bitweisen Vergleich mit einer einzelnen GPU setze in beiden Läufen `AMAF_PREFILL=0` und nutze gleiche GPUs. Einen Trace-Vergleich zeigt das [Kaggle-Notebook](../../../notebooks/amafloat_kaggle.ipynb).

Die CUDA-Pipeline unterstützt BF16- und `--hz`-Gewichte, optional mit `--kvz`, für Llama-artige Modelle, Qwen3.5, SenseNova-Loop, LFM3, Muse Glimmer, Gemma 4 und Qwen4 MoE.

- 💎 **Gemma 4:** Geteilte KV-Zeilen überqueren bei Bedarf GPU-Grenzen. Mit `--kvz` hält die automatische Aufteilung die geteilten Schichten und ihre KV-Quellen auf der letzten GPU. Eine manuelle Aufteilung muss das ebenso tun.
- 🔁 **Schleifenmodelle** wie Nanbeige und SenseNova-Loop: Zähle in `--gpu-layers` jede physische Schicht einmal. Jeder Durchlauf nutzt die Gewichte erneut und hat seinen eigenen KV-Zustand. Dory 2.0 läuft nur auf einer GPU.
- 🧩 **Qwen4 MoE:** `--expert-vram` und `--reserve` gelten pro GPU. Jede Stufe verwaltet ihre eigenen Experten und ihren Cache.

**Spekulatives Decoding.** Nutze `--spec` mit den Engine-Programmen für spekulatives Decoding mit Suche im Prompt. Zum Beispiel:

```bash
target/release/amafloat-run --model /path/to/model --gpus 0,1 --hz --spec
```

Modelle vom Typ Qwen3.5 und SenseNova-Loop mit MTP-Gewichten können `--mtp` nutzen. Kompatible Llama-artige Pre-Norm-Modelle sowie Muse Glimmer und Qwen4 (eine GPU) können `--dflash /path/to/draft` nutzen (CUDA oder `--backend vulkan`; nicht Metal). Beide Entwurfsverfahren nutzen die erste GPU und verlangen, dass `--kvz` aus ist. Gemma 4 hat ein eigenes Entwurfsmodell: `--assistant /path/to/gemma-4-E2B-it-assistant` (CUDA, eine GPU; BF16 oder `--hz`). Schleifenmodelle und MTP verarbeiten Prompts auf mehreren GPUs Token für Token.

Die Ausführung auf mehreren GPUs schließt 8-Bit-Gewichte, Profiling pro Operation und `--no-mega` aus.

<details>
<summary><b>Tests für Mitwirkende</b></summary>

Um die spekulative Prüfung und das Zurückrollen aus einem CUDA-Checkout zu testen, führe die synthetischen Tests für Gemma 4 und die Schleifenmodelle aus. Sie nutzen die CUDA-Geräte 0 und 1, wenn vorhanden. Auf einer einzelnen GPU durchlaufen beide Stufen dasselbe Gerät, prüfe also die ausgegebenen Nummern.

```bash
AMAF_PREFILL=0 cargo test --release -p amafloat-engine --lib split_ -- \
  --ignored --nocapture --test-threads=1 --skip split_logits --skip split_qwen4
```

Setze für Qwen4 MoE `AMAF_TEST_MODEL` auf den absoluten Pfad eines kleinen BF16-Checkpoints und führe `cargo test --release -p amafloat-engine --lib split_qwen4 -- --ignored --nocapture` mit `AMAF_PREFILL=0` aus. Das Referenzmodell muss mit Expertenauslagerung auf eine GPU passen.

</details>

---

# 🗜️ Teil 3 · Mit Dateien arbeiten

<a id="codec-commands"></a>

## 📦 Codec-Befehle

Diese Befehle arbeiten direkt auf lokalen Dateien und brauchen keine GPU. `compress`, `decompress`, `check` und `info` nehmen auch ein Verzeichnis mit Shards.

```bash
amafloat analyze model.safetensors
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat info model.amaf
amafloat check model.amaf
amafloat decompress model.amaf restored.safetensors
```

> [!TIP]
> Behalte das Original, bis `verify` bestanden ist.

`verify` vergleicht mit dem Original. `check` dekodiert die Datei und prüft vorhandene Tensor-Prüfsummen. Für den GEMV-Vergleich auf der CPU nutze `amafloat bench model.safetensors`.

Für ein Modell, das eine kleine Abwandlung eines anderen ist, speichert `--base` nur den Unterschied (einzelne Dateien; zum Dekodieren wird die Basis benötigt):

```bash
amafloat compress --base base.safetensors derived.safetensors derived.amaf
amafloat verify derived.safetensors derived.amaf --base base.safetensors
amafloat decompress derived.amaf restored.safetensors --base base.safetensors
```

<a id="pattern-scan"></a>

## 🔎 Mustersuche

`amafloat scan` sucht in `.gguf`-, `.safetensors`- und `.amaf`-Modellen nach Struktur, die verlustfreie Kodierung nutzen kann, und zählt die Netto-Ersparnis an VRAM in Bytes. Das Modell wird nie verändert.

```bash
amafloat scan model.gguf                  # or .amaf, .safetensors, or a directory of shards
amafloat scan a.gguf b/ --json scan.json  # several models, JSON report
amafloat scan model.gguf --codecs-only    # just the implemented lossless codecs
cargo run --release -p amafloat-cli --features cuda -- scan model.gguf --gpu   # also check on the GPU
```

`--codecs-only` kodiert die Gewichte, dekodiert sie und zählt die Ersparnis, ohne die statistische Suche. Ein einfaches `scan` macht dasselbe und sucht zusätzlich nach Mustern, die künftige Codecs tragen könnten.

Die VRAM-Vergleichsbasis folgt der wirksamen Einstellung `tie_word_embeddings` aus der danebenliegenden `config.json`, mit denselben Standardwerten wie die Engine. Ohne diese Metadaten zählt jeder gespeicherte Tensor einzeln. Gleiche Bytes von Embedding und Ausgabekopf sind eine eigene Möglichkeit zur Deduplizierung auf der Platte; Gleichheit allein bedeutet keinen gemeinsamen VRAM. Der JSON-Bericht hält diese Annahme in `detectorConfig.allocationPolicy` fest.

| Status | Was es bedeutet |
| :--- | :--- |
| `encoded` | Jeder Tensor wurde auf der CPU Bit für Bit kodiert und dekodiert |
| `measured` | Mit `--gpu`: auch auf der GPU dekodiert und verglichen, und der Zähler des Treibers für freien Speicher zeigt an einer Stichprobe von bis zu 1 GiB mindestens 90 % der berechneten Ersparnis |
| `potential` | Struktur mit geschätzter Ersparnis und noch ohne Codec: getrennt aufgeführt, nie zur VRAM-Summe addiert |
| `disk` | Spart nur Dateigröße, etwa indem gleiche Bytes von Embedding und `lm_head` einmal gespeichert werden; ob sie zur Laufzeit geteilt werden, wird getrennt bestimmt |

> [!NOTE]
> Das ist ein Forschungswerkzeug: Noch nutzt keine Laufzeit diese Codecs für die Inferenz, und eine kleinere Darstellung kann länger zum Dekodieren brauchen.

### 🧩 Codecs, die in die VRAM-Summe eingehen

| Codec | Was er tut |
| :--- | :--- |
| `shared_dict` | Ein gemeinsames Wörterbuch für F32-Tensoren gleicher Rolle über die Schichten hinweg |
| `block_huffman` | Huffman-Tabellen, die Tensoren desselben Typs gemeinsam nutzen |
| `block_rans` | Bereichsbasierte asymmetrische Zahlensysteme (rANS) mit einem Kontext pro Gewichtsgruppe |
| `lo_given_hi` | Die oberen fünf Bits jedes rohen unteren Bytes eines BF16-Tensors in `.amaf`, mit einer vom oberen Byte gewählten Tabelle |

### 🔭 Als Potenzial gemeldete Muster

| Muster | Wonach es sucht |
| :--- | :--- |
| `row_formula` | Zeilen oder Spalten, die eine kurze gewichtete Summe anderer sind, etwa dieselbe Dimension in den beiden Abfrageköpfen einer GQA-Gruppe. Gemessen an Positionen, an denen die Formel nicht angepasst wurde, abzüglich ihrer Koeffizienten. Deshalb dauert der Scan eines 0.6B-Modells etwa drei Minuten |
| `head_pair` | Dieselbe Struktur direkt geprüft: Bei Attention mit gruppierten Abfragen haben die Köpfe `2i` und `2i+1` ähnliche Zeilen in `q_proj` und Spalten in `o_proj`, daher wird nur eine Skala pro Zeile und kein Index gespeichert |
| `prev_layer` | Jeder Tensor aus demselben Tensor eine Schicht tiefer (`a · previous + b`), gezählt wird nur, was das über die Vorhersage durch den Mittelwert hinaus spart: LayerNorm-Gewichte folgen einander |
| `neuron_link` | MLP-Matrizen, Neuron für Neuron zugeordnet (Zeile `i` von `gate_proj` und `up_proj`, Spalte `i` von `down_proj`), wobei jeder Vektor aus den zuvor dekodierten vorhergesagt wird |

Bei Gleitkomma-Tensoren (safetensors und GGUF), quantisierten GGUF-Tensoren und den gespeicherten Abschnitten von `.amaf`-Tensoren führt der Scan auch die Detektoren von AmaBits aus und vergleicht Tensoren miteinander (Duplikate, korrelierte Paare, ähnliche Zeilenbänder). IDs und Bytezahlen entsprechen dem Tiefenscan von AmaBits. `row_formula` stammt nicht aus AmaBits.

<details>
<summary><b>Unter der Haube: Codec-Details und was die Zahlen enthalten</b></summary>

- **`block_huffman`** vergleicht für jedes Feld längenbegrenzte Huffman-Tabellen verschiedener Größe mit Speicherung in fester Breite. Q2_K kodiert das Minimum des Superblocks getrennt von seiner Skala. Q4_K und Q5_K kodieren benachbarte Paare mit dem Nullpunkt, der aus den Skalen und Minima jeder Gruppe abgeleitet wird. Die Unterskalen von Q3_K und die Gewichte von Q6_K werden aus getrennten Bitebenen zusammengesetzt und paarweise kodiert. Bei ungepacktem BF16 und F16 wählen vier Bits des oberen Bytes eine Tabelle für das untere.
- **`block_huffman` bei TQ1_0:** Für kanonische Blöcke mit fester Zahl von Nullen ordnet es den Nullpositionen über alle 256 Trits gemeinsam einen Rang zu. Mit 84 Nullen brauchen zwei Blöcke 803 Bits einschließlich Vorzeichen, plus Skalen. Jeder Strom beginnt mit einer unabhängig kodierten FP16-Skala neu und speichert die folgenden als Differenzen ihrer Bitmuster.
- **`block_rans`:** Für Q4_0, Q5_0, Q8_0, Q4_K und Q5_K hält es die Position des ersten Extremcodes in jeder Gruppe aus 32 Gewichten fest, mit einem eigenen Fall für Gruppen ohne einen solchen. Positionen davor und danach nutzen verschiedene Verteilungen. Q6_K nutzt die Skala seines Unterblocks. Bei BF16, F16, I8 und FP8 teilt der Encoder Gruppen von 256 Werten nach mittlerem Betrag in Klassen ein und speichert die Klasse im Strom.
- **Ein Ergebnis pro Typ.** Wo beide Block-Codecs laufen, prüft der Scanner beide und zählt nur den kleineren. Die GPU dekodiert den für jeden Typ gewählten Codec.
- **Alles wird gezählt.** Die JSON-Werte `huffmanBytes` und `ransBytes` enthalten Tabellen, Offsets, Ausrichtung und Auffüllung. Die Stromlänge beträgt 16 Blöcke für Q2_K und Q3_K, 32 für Q4_K bis Q6_K, 128 für die übrigen unterstützten Quantisierungen und 2048 Werte für Skalare. Die Stücke sind höchstens 32 MiB groß. Alle Blocktypen teilen sich ein Dekodierfenster von bis zu 8 MiB, das in `summary.vramNetBytes` und `summary.vramNetPct` enthalten ist. Die GPU-Stichprobe misst die gespeicherten Puffer getrennt vom Fenster.
- **Nichts wird doppelt gezählt.** F32-Tensoren, die nur BF16- oder FP16-Werte enthalten, bleiben bei `shared_dict` außen vor: AmaFloat speichert sie bereits als 16-Bit-Gewichte. Identische Tensoren speichert `compress` nur einmal. Andere Dtypes werden übersprungen.

</details>

---

# 🛠️ Teil 4 · Bauen und beheben

<a id="source-builds"></a>

## 🔨 Aus den Quellen bauen

### 🌋 Vulkan

Installiere Rust und `glslc` und führe dann diese Befehle im Wurzelverzeichnis des Repositorys aus.

```bash
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan --bin amafloat --bin amafloat-run --bin amafloat-serve
target/release/amafloat doctor
```

### ⚡ CUDA-Megakernel

Installiere das CUDA-Toolkit und einen Treiber, der dessen Version unterstützt. Siehe die [CUDA-Bauanleitung](serving.md#2-build), einschließlich der Einrichtung unter Windows und des eigenen Builds für [GTX 10xx / P100](older-gpus.md). Baue CLI und Engine mit ihren Standard-Features.

```bash
cargo build --release -p amafloat-cli -p amafloat-engine
target/release/amafloat run ./models/my-model
```

### 🦀 mistral.rs

Die separate [mistral.rs-Integration](README.md#mistralrs) nutzt ein eigenes Programm. Baue im Integrations-Workspace `mistral.rs-amafloat` mit CUDA und ohne Flash Attention.

```bash
cargo build --release -p mistralrs-cli --bin mistralrs --features cuda
./target/release/mistralrs run --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
./target/release/mistralrs run --cpu --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
```

<a id="troubleshooting"></a>

## 🩹 Fehlerbehebung

| Symptom | Abhilfe |
| :--- | :--- |
| **No matching distribution** | Prüfe Betriebssystem und CPU-Architektur. Unter Linux zeigt `ldd --version` die glibc-Version. Für andere Umgebungen [baue aus den Quellen](#source-builds) |
| **GPU check failed** | Führe `amafloat doctor` aus und prüfe deinen Vulkan-Treiber. Die PyPI-Wheels nutzen Vulkan auch auf NVIDIA-GPUs. `--backend` kann nur ein Backend wählen, das in die installierte Engine einkompiliert ist |
| **Speicher reicht nicht** | Probiere `amafloat run owner/model --ctx 1024` oder ein kleineres Modell. Mit einem CUDA-Build siehe [Teil 2](#fit-a-bigger-model) |
| **Kontext voll** | Nutze `/clear` oder erhöhe `--ctx`, wenn der Speicher es zulässt. Dieselbe Option gilt für `serve` und `benchmark` |
| **Programm fehlt** | Halte die drei Programme zusammen. Bei einer pip-Installation aktiviere die Umgebung, in der du das Paket installiert hast |

Etwas anderes? [Eröffne ein Issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose) mit der vollständigen Ausgabe.

---

⬅️ [Überblick](README.md) · [🌐 Alle Sprachen](../README.md) · [Server](serving.md) ➡️
