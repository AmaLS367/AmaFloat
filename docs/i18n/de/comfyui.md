🌐 [English](../../../comfyui/README.md) · [Русский](../ru/comfyui.md) · [简体中文](../zh-CN/comfyui.md) · [日本語](../ja/comfyui.md) · [한국어](../ko/comfyui.md) · [Español](../es/comfyui.md) · [Português (Brasil)](../pt-BR/comfyui.md) · [Français](../fr/comfyui.md) · **Deutsch** · [Italiano](../it/comfyui.md) · [Türkçe](../tr/comfyui.md)

[Überblick](README.md) · [Kommandozeile](cli.md) · [Server](serving.md) · [Diffusion](diffusion.md) · **ComfyUI** · [Ältere GPUs](older-gpus.md) · [Versteckte Quantisierung](hidden-quantization.md) · [Beliebige Bitbreite und 8 Bit](varbit-and-8bit.md) · [Modell-Benchmarks](model-benchmarks.md) · [Community-Benchmarks](community-benchmarks.md)

> Diese Seite ist eine Übersetzung. Bei Abweichungen gilt das [englische Original](../../../comfyui/README.md).

---

# 🧩 AmaFloat-Nodes für ComfyUI

**Dieselben Bilder mit weniger VRAM.** AmaFloat hält die großen Schichten eines Diffusionsmodells komprimiert auf der GPU und dekodiert jede direkt vor ihrer Ausführung. Die Kompression ist verlustfrei: Nichts wird quantisiert, und das Ergebnis stimmt **Pixel für Pixel** mit dem Originalmodell überein.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/compress.webp" alt="Ein ComfyUI-Workflow mit dem Node AmaFloat Compress Model zwischen Load Checkpoint und KSampler und das erzeugte Bild eines Fuchses" width="900">

**Loslegen:** [Installieren](#-install) · [Erster Workflow](#-first-workflow) · [Speichern und wieder laden](#-save-once-load-compressed)

**Abstimmen:** [Was du sparst](#-what-you-save) · [Einstellungen](#-settings) · [LoRA](#-lora) · [Einschränkungen](#-limitations) · [Fehlerbehebung](#-troubleshooting)

> [!TIP]
> **In einer Zeile:** Setze **AmaFloat Compress Model** zwischen deinen Modell-Lader und den Sampler. Modelle in **BF16** gewinnen am meisten, etwa ein Drittel ihrer Gewichte.

<a id="-install"></a>

## 📦 Installieren

Ein Befehl, ausgeführt **in deinem ComfyUI-Ordner**. Kein Rust, kein CUDA-Toolkit, nichts zu kompilieren.

**Linux** (und Windows bei manueller Installation, in der aktivierten Umgebung: `python -` statt `python3 -`)

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

**Windows portable**, im Ordner mit `run_nvidia_gpu.bat`:

```bat
curl.exe -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | .\python_embeded\python.exe -
```

Starte ComfyUI neu: Die Nodes stehen in der Kategorie **AmaFloat**. Zum Aktualisieren führe denselben Befehl erneut aus.

Der Installer findet ComfyUI und sein Python (`.venv`, `venv`, `python_embeded` oder die aktive Umgebung), fügt das fertige `amafloat-torch`-Wheel hinzu, kopiert die Nodes nach `custom_nodes/ComfyUI-AmaFloat` und prüft auf deiner GPU, dass die Ausgaben bitidentisch sind. ComfyUIs PyTorch rührt er nicht an.

> [!IMPORTANT]
> Braucht eine NVIDIA-GPU mit Treiber 550 oder neuer, unter Windows oder Linux x86-64 (glibc 2.28+). GTX 10xx: mit einem PyTorch-Build, der Pascal noch unterstützt (CUDA 12.6); noch auf keiner getestet.
> AMD-GPUs: experimentell, mit PyTorch für ROCm und `amafloat-torch` 0.4.0 oder neuer. Der Decoder wird beim ersten Gebrauch für deine Karte kompiliert. Getestet auf einer RX 7900 XTX (bitidentisch) und, [von einem Nutzer](https://github.com/AmaLS367/AmaFloat/blob/master/docs/community-benchmarks.md#comfyui-results), auf einer RX 9070 XT (identisches Bild); bitte andere Karten in [#45](https://github.com/AmaLS367/AmaFloat/issues/45) melden.
>

<details>
<summary><b>Wenn etwas schiefgeht</b></summary>

| Meldung | Abhilfe |
| :--- | :--- |
| *ComfyUI not found* | Ergänze `--comfyui /path/to/ComfyUI` nach dem letzten `-`. |
| *no Python with PyTorch found* | Aktiviere zuerst die Umgebung von ComfyUI oder ergänze `--python /path/to/python`. |
| *the package install failed* unter Windows | Schließe ComfyUI und führe den Befehl erneut aus. |
| *the GPU check failed* | Aktualisiere den NVIDIA-Treiber. |
| `IMPORT FAILED` im Log von ComfyUI | Die Logzeile darüber enthält den genauen Befehl. |

</details>

<details>
<summary><b>Aus den Quellen bauen</b></summary>

Braucht Rust und `nvcc` (CUDA 12 oder 13):

```bash
cd AmaFloat/crates/amafloat-torch
uvx "maturin>=1.7,<2" build --release --out dist
python3 ../../comfyui/install.py --comfyui /path/to/ComfyUI --wheel dist/amafloat_torch-*.whl
```

</details>

Nutze für reproduzierbare Installationen oder Benchmarks einen vollständigen Checkout beim gewählten Tag oder Commit und ein ausdrücklich ausgewähltes, geprüftes Wheel aus denselben Quellen (oder einem passenden Release). Halte den Commit des Checkouts sowie Version und SHA-256 des Wheels getrennt fest. Führe den Installer des Checkouts mit ausdrücklichen Pfaden aus, zum Beispiel:

```bash
python3 /path/to/AmaFloat/comfyui/install.py --comfyui /path/to/ComfyUI --python /path/to/python --wheel /path/to/amafloat_torch-0.4.1-cp39-abi3-manylinux_2_28_x86_64.whl
```

Der Installer kopiert dann die Node-Dateien, die neben ihm liegen, statt sie von GitHub zu holen. Nur die URL des per Pipe ausgeführten Installers festzulegen, legt die Nodes nicht fest: mit `--wheel` lädt der Netzwerk-Fallback sie von master, sonst die für das veröffentlichte Wheel. Ohne `--wheel` geben die Anforderungen eine Mindestversion des Pakets an, kein exaktes Wheel. Prüfe die installierte Paketversion und die Node-Dateien, bevor du Benchmark-Ergebnisse vergleichst.

<a id="-first-workflow"></a>

## 🚀 Erster Workflow

**1. Finde den Node.** Doppelklicke auf eine leere Stelle der Arbeitsfläche und tippe `AmaFloat`.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/search.webp" alt="Die Node-Suche von ComfyUI mit den drei AmaFloat-Nodes" width="800">

**2. Verbinde ihn.** Führe den Ausgang `MODEL` von *Load Checkpoint* oder *Load Diffusion Model* (mit `weight_dtype` auf `default`) durch **AmaFloat Compress Model** und weiter zum Sampler. CLIP und VAE bleiben verbunden wie zuvor, wie im Bild ganz oben.

**3. Drücke Run.** Der erste Lauf kodiert die Gewichte auf der CPU, ein paar Sekunden pro GB. Danach zeigt die Konsole von ComfyUI, was gespart wurde:

```text
AmaFloat: 280 layers, 1639 -> 1435 MiB
```

**Ist es wirklich dasselbe Bild?** Gleicher Seed und gleiche Einstellungen, Stable Diffusion 1.5, mit und ohne AmaFloat:

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/identical.webp" alt="Das Originalbild, das AmaFloat-Bild und ihre Differenz, die schwarz ist: null in jedem Pixel" width="900">

<a id="-save-once-load-compressed"></a>

## 💾 Einmal speichern, komprimiert laden

Spar dir beim nächsten Mal das Kodieren und behalte eine kleinere Datei auf der Platte. Führe das einmal aus:

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/save.webp" alt="Load Checkpoint, AmaFloat Compress Model und AmaFloat Save Compressed Model hintereinander" width="900">

Es schreibt `models/diffusion_models/<filename>.amaf.safetensors`. Nimm ab dann **AmaFloat Load Compressed Model** anstelle des ursprünglichen Laders. Die Gewichte in voller Größe werden nie als Ganzes entpackt, weder im RAM noch im VRAM.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/load.webp" alt="Ein Workflow, in dem AmaFloat Load Compressed Model den KSampler speist, während CLIP und VAE aus Load Checkpoint kommen" width="900">

> [!NOTE]
> Die Datei enthält nur das Diffusionsmodell. CLIP und VAE kommen weiterhin aus ihren eigenen Ladern oder wie oben aus dem ursprünglichen Checkpoint. Fehlt eine neue Datei in der Liste, drücke `R`, um die Nodes zu aktualisieren.

<details>
<summary><b>Ohne ComfyUI oder GPU komprimieren</b></summary>

Die [Kommandozeile `amafloat`](https://github.com/AmaLS367/AmaFloat/blob/master/docs/cli.md) erzeugt `.amaf`-Dateien, die derselbe Lader liest:

```bash
pip install amafloat
amafloat compress model.safetensors models/diffusion_models/model.amaf
```

Der Lader kodiert eine solche Datei für die GPU um, sie lädt also langsamer als eine `.amaf.safetensors`. Der Checkpoint muss das Schlüssel-Layout von ComfyUI nutzen, nicht das von diffusers.

</details>

**Text-Encoder** haben ebenfalls einen Loader: **AmaFloat Load Compressed CLIP** (braucht `amafloat-torch` 0.4.1) liest eine `.amaf.safetensors`-Datei aus `models/text_encoders`. Bisher wurde er mit dem Encoder von MiniMax H3 getestet.

> [!TIP]
> **Video mit Ton auf einem 4-GB-Laptop:** MiniMax H3 mit seinem 32B-Text-Encoder, als [fertiger Workflow](https://github.com/AmaLS367/AmaFloat/blob/master/docs/big-models-laptop.md#minimax-h3).

> [!TIP]
> **Probiere eine fertige Datei:** [Wan2.1 T2V 1.3B](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat), 1.95 GB statt 2.84 GB. Lege sie in `models/diffusion_models/` ab.

<a id="-what-you-save"></a>

## 📊 Was du sparst

Das hängt vom Format des Checkpoints ab, nicht von der Art des Modells:

| Gewichte in der Datei | Typische Ersparnis | |
| :--- | ---: | :--- |
| **BF16** | **etwa 31 %** | ✅ Der beste Fall: Wan2.1, MOSS Image und die meisten neueren Modelle, die in BF16 erscheinen |
| **FP16** | etwa 12 % | 🟡 Ein kleiner Gewinn: Stable Diffusion 1.5 und andere ältere Checkpoints |
| **F32** mit BF16- oder FP16-Werten | ab etwa 45 % | ✅ Automatisch erkannt |
| **int8** im `int8_tensorwise`-Format von ComfyUI | etwa 11 % | 🟡 Zusätzlich zur Quantisierung komprimiert (`amafloat-torch` 0.3.0) |
| FP8, GGUF, NF4 | keine | ❌ Bereits quantisiert, nicht unterstützt |

Gemessen auf einer RTX 3050 Laptop GPU mit 4 GB:

| | Wan2.1 1.3B, **BF16** | Stable Diffusion 1.5, **FP16** |
| :--- | ---: | ---: |
| Modellgewichte im VRAM | 2704 → **1922 MiB** | 1639 → **1435 MiB** ¹ |
| Spitzen-VRAM | 3370 → **2474 MiB** | 2934 → **2710 MiB** |
| Zeit | +2.4 % pro Schritt | 6.0 → 6.9 s pro Bild |
| Ausgabe | ✅ identische Latents | ✅ identische Pixel, 6 von 6 Seeds |

<sub>¹ Ohne die Dekodierpuffer, die in der Zahl für Wan2.1 enthalten sind. Wan2.1: 480×320, 17 Frames. SD 1.5: 512×512, 20 Schritte, spätere Läufe mit geladenem Modell.</sub>

**So liest man die Zahlen**

- 💾 **Bei BF16 zahlt es sich aus:** fast 900 MiB weniger auf einer 4-GB-Karte, Platz für einen längeren Clip oder eine höhere Auflösung.
- 🟡 **Bei FP16 gibt es weniger herauszupressen.** Seine Werte nutzen mehr ihrer Bits, ein verlustfreier Kodierer findet also weniger zum Entfernen. Mit SD 1.5 gewinnst du etwa 220 MiB und wartest pro Bild etwa eine Sekunde länger. Passt das Modell bereits, brauchst du AmaFloat dafür nicht.
- ⏱️ **Kleine, schnelle Schritte zeigen das Dekodieren stärker** als große: Die Arbeit pro Schritt ist dieselbe, und es gibt weniger Rechenarbeit, hinter der sie sich verstecken kann.

Weitere Benchmarks und die Funktionsweise: [Diffusions-Anleitung](https://github.com/AmaLS367/AmaFloat/blob/master/docs/diffusion.md).

<a id="-settings"></a>

## 🎛️ Einstellungen

| Einstellung | Standard | Was er tut |
| :--- | :--- | :--- |
| `budget_mb` | `0` | Zusätzlicher VRAM in MiB für Schichten, die dekodiert bleiben. Sie kosten keine Dekodierzeit. |
| `reserve_mb` | `1024` | Mit `budget_mb = -1`: wie viel VRAM für das VAE und andere Arbeit frei bleiben soll. |
| `host_streaming` | `auto` | Die komprimierten Gewichte im RAM halten und zur GPU streamen. `auto` schaut nur auf die Größe der Gewichte: Bei großen Videos `on` setzen, wenn die Konsole warnt, dass das Modell wahrscheinlich nicht passt. |
| `min_numel` | `65536` | Gewichte mit weniger Werten bleiben, wie sie sind. Das musst du nicht ändern. |

**Welches `budget_mb`?**

| Du willst | Stelle ein |
| :--- | :--- |
| 💾 So wenig VRAM wie möglich | `0` |
| ⚖️ Etwas mehr Geschwindigkeit | zum Beispiel `768`: Wan2.1 geht von +2.4 % auf +1.0 % pro Schritt |
| 🏎️ Nutzen, was frei ist | `-1`: nach dem ersten Schritt gemessen, minus `reserve_mb` |

Erhöhe das Budget nur, wenn das Modell bereits passt: Der Spitzen-VRAM wächst mit. Die Bilder bleiben bei jedem Wert identisch.

**Modell größer als dein VRAM?** Lass `host_streaming` auf `auto`. Passt das komprimierte Modell nicht, werden seine Schichten bei jedem Schritt aus dem RAM gestreamt. Das ist langsamer, weil alles über den PCIe-Bus geht, aber es läuft. `on` erzwingt diesen Modus, und `off` hält die Gewichte im VRAM. Unter Linux werden sie, wenn sie auch nicht in den freien RAM passen, in jedem Schritt von der SSD gelesen (`amafloat-torch` 0.4.1). Dieser Modus pinnt die komprimierten Gewichte im RAM, außer ComfyUI läuft mit `--disable-pinned-memory` (weniger RAM, langsameres Streaming).

ComfyUI verwaltet den Speicher weiterhin: Die komprimierten Gewichte verlassen die GPU, wenn es Platz für den Text-Encoder oder das VAE braucht. Nicht benutzte Modelle machen ihnen Platz. Gewichte mit eingemergtem LoRA warten im RAM auf den nächsten Lauf, wenn genug frei ist.

<a id="-lora"></a>

## 🎨 LoRA

Lade LoRAs **nach** dem AmaFloat-Node. Verkette mehrere, um sie zu kombinieren:

```text
AmaFloat Compress Model  →  AmaFloat LoRA  →  AmaFloat LoRA  →  KSampler
```

**AmaFloat LoRA** (braucht `amafloat-torch` 0.3.0) hält auch das LoRA komprimiert:

| Einstellung | Standard | Was er tut |
| :--- | :--- | :--- |
| `strength` | `1.0` | Wie in *Load LoRA*. |
| `keep` | `ram` | Wo das LoRA wartet, solange es nicht genutzt wird. `vram`: Das Zurückwechseln braucht keine Übertragung. |
| `precision` | `exact` | `bf16` rundet FP16- und F32-LoRAs, damit sie weniger Speicher brauchen. |

- Ein ungenutztes LoRA braucht keinen VRAM. Kürzlich genutzte bleiben komprimiert im RAM, bis zu 2 GiB pro Modell.
- Ein einfaches LoRA läuft neben seiner Schicht, statt bei jedem Schritt in sie eingerechnet zu werden. Mit einem LoRA vom Rang 128 auf Wan2.1 1.3B lief ein kleiner Test in 1.05 s statt 1.29 s. Das LoRA liegt dann im VRAM: 313 MB oder 251 MB mit `bf16`.
- Das Bild kann leicht von *Load LoRA* abweichen, das die zusammengeführten Gewichte rundet. DoRA, LoHa und LoKr ergeben genau dasselbe Bild.
- Es ändert den Text-Encoder nicht. Hat das LoRA einen Teil dafür, nimm dafür *Load LoRA*.

ComfyUIs eigenes **Load LoRA (Model Only)** funktioniert auch, und beide lassen sich mischen:

- Es wird beim Dekodieren in jede Schicht eingemergt. Während der ersten Schritte werden die gemergten Gewichte im Hintergrund komprimiert und ersetzen dann die ursprünglichen im VRAM: Diese Schritte sind langsamer, spätere dekodieren nur. Die ursprünglichen Gewichte warten im RAM, du kannst LoRAs also frei wechseln. Ohne genug freien RAM wird in jedem Schritt gemergt.
- Speichere das komprimierte Modell, **bevor** du ein LoRA hinzufügst: *AmaFloat Save Compressed Model* legt nur die Basisgewichte ab und lehnt ein Modell mit LoRA ab.
- Das experimentelle *Load LoRA (Bypass, Model Only)* funktioniert für Adapter, die auf ganze Gewichtsmatrizen zielen. Nimm den normalen Lader für solche, die auf Ausschnitte verschmolzener QKV-Gewichte zielen.

> [!TIP]
> **Was ist schneller?** Für ein, zwei Videos der Node **AmaFloat LoRA**, für eine längere Sitzung mit demselben LoRA *Load LoRA*. MiniMax H3 int8 mit einem 8-Schritt-LoRA auf einer RX 7900 XTX (864x480, 124 Frames), gemessen in [#45](https://github.com/AmaLS367/AmaFloat/issues/45): 12.1 s pro Schritt in jedem Lauf mit AmaFloat LoRA; mit *Load LoRA* 13.1 s im ersten und 11.5 s im zweiten Lauf (11.3 s ohne AmaFloat).

<a id="-limitations"></a>

## ⚠️ Einschränkungen

- NVIDIA-GPUs unter Windows und Linux. AMD-GPUs über ROCm sind experimentell.
- Checkpoints in BF16, FP16, F32 mit solchen Werten oder int8 im `int8_tensorwise`-Format von ComfyUI. Andere quantisierte Dateien werden nicht unterstützt.
- Mit `--disable-dynamic-vram` wandelt ComfyUI BF16-Checkpoints auf manchen GPUs beim Laden nach FP16 um, und der größte Teil der Ersparnis geht verloren. Starte es in dem Fall mit `--bf16-unet`.
- Kein LoRA oder Patch, der die Form eines Gewichts ändert oder gebundene Gewichte getrennt verändert.
- Kein `torch.compile` auf den komprimierten Schichten.

<a id="-troubleshooting"></a>

## 🩹 Fehlerbehebung

| Was du siehst | Was zu tun ist |
| :--- | :--- |
| Keine AmaFloat-Nodes in der Suche | Starte ComfyUI neu. Fehlen sie weiterhin, suche in der Konsole nach `AmaFloat`: Die Meldung enthält den nötigen Befehl. |
| *the model has no compressible weights* | Der Checkpoint ist quantisiert (FP8, GGUF, …), oder `weight_dtype` steht nicht auf `default`. |
| *the model is not compressed* beim Speichern | Setze **AmaFloat Compress Model** vor den Speicher-Node. |
| Wenig oder kein VRAM gespart | Prüfe, ob der Checkpoint BF16 ist und `budget_mb` auf `0` steht. |
| Trotzdem reicht der Speicher nicht | Stelle `host_streaming` auf `on` und senke dann die Auflösung oder die Zahl der Frames. |

Etwas anderes? [Eröffne ein Issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose) mit der Konsolenausgabe von ComfyUI.

---

⬅️ [Diffusion](diffusion.md) · [🌐 Alle Sprachen](../README.md) · [Ältere GPUs](older-gpus.md) ➡️
