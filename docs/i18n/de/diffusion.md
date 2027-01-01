🌐 [English](../../../docs/diffusion.md) · [Русский](../ru/diffusion.md) · [简体中文](../zh-CN/diffusion.md) · [日本語](../ja/diffusion.md) · [한국어](../ko/diffusion.md) · [Español](../es/diffusion.md) · [Português (Brasil)](../pt-BR/diffusion.md) · [Français](../fr/diffusion.md) · **Deutsch** · [Italiano](../it/diffusion.md) · [Türkçe](../tr/diffusion.md)

[Überblick](README.md) · [Kommandozeile](cli.md) · [Server](serving.md) · **Diffusion** · [ComfyUI](comfyui.md) · [Ältere GPUs](older-gpus.md) · [Versteckte Quantisierung](hidden-quantization.md) · [Beliebige Bitbreite und 8 Bit](varbit-and-8bit.md) · [Modell-Benchmarks](model-benchmarks.md) · [Community-Benchmarks](community-benchmarks.md)

> Diese Seite ist eine Übersetzung. Bei Abweichungen gilt das [englische Original](../../diffusion.md).

---

# 🎨 Diffusionsmodelle: diffusers und ComfyUI

AmaFloat hält die Gewichte eines Bild- oder Video-Diffusionsmodells **Huffman-kodiert im VRAM, bei etwa 2/3 ihrer BF16-Größe**, und dekodiert jede Schichtgruppe direkt vor ihrer Ausführung. Das Dekodieren ist exakt, daher sind die erzeugten Latents und Bilder **Bit für Bit identisch zu BF16**. Es funktioniert mit jedem PyTorch-Modell: DiTs, UNets und Videomodelle brauchen keinen eigenen Code pro Architektur.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB: Gewichte des Denoisers im VRAM und Spitzen-VRAM während der Generierung, BF16 gegen AmaFloat, für SANA 600M in diffusers und Wan2.1 1.3B in ComfyUI" width="900">
</picture>

**Teil 1 · Benutzen:** [diffusers](#diffusers) · [ComfyUI](#comfyui) · [VRAM-Budget](#vram-budget) · [LoRA](#lora)

**Teil 2 · Ergebnisse:** [SANA 600M](#sana-600m) · [Wan2.1 1.3B in ComfyUI](#wan21-13b-in-comfyui) · [Geschwindigkeit und VRAM-Budget](#speed-vs-vram-budget)

**Teil 3 · Unter der Haube:** [Funktionsweise](#how-it-works) · [ComfyUI-Integration](#comfyui-integration) · [Wohin die Zeit geht](#where-the-time-goes) · [Einschränkungen](#limitations) · [Nachmessen](#reproduce)

> [!TIP]
> **In einer Zeile:** `amafloat.compress(pipe.transformer)` in diffusers oder ein Node **AmaFloat Compress Model** nach *Load Diffusion Model* in ComfyUI. Gleiche Bilder, **−280 bis −896 MiB VRAM** auf einer 4-GB-Karte und ein VRAM-Budget, das die BF16-Geschwindigkeit zurückkauft, wenn Speicher frei ist.

---

# 🚀 Teil 1 · Benutzen

<a id="diffusers"></a>

## 🧨 diffusers

Fertige Wheels für Windows und Linux x86-64 (glibc 2.28+), NVIDIA-Treiber 550 oder neuer, nichts zu kompilieren. PyTorch muss ein CUDA-Build sein oder für AMD-GPUs ein ROCm-Build (experimentell, getestet auf einer RX 7900 XTX und, [von einem Nutzer](community-benchmarks.md#comfyui-results), auf einer RX 9070 XT, siehe [#45](https://github.com/AmaLS367/AmaFloat/issues/45)):

```bash
pip install amafloat-torch torch diffusers transformers accelerate
```

<details>
<summary><b>Aus den Quellen bauen</b></summary>

Das Paket liegt in [`crates/amafloat-torch`](../../../crates/amafloat-torch) und wird mit maturin gebaut (braucht Rust und `nvcc`, CUDA 12 oder 13):

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin torch diffusers transformers accelerate
cd crates/amafloat-torch && maturin develop --release
```

</details>

```python
import torch, amafloat
from diffusers import SanaPipeline

pipe = SanaPipeline.from_pretrained("Efficient-Large-Model/Sana_600M_1024px_diffusers",
                                    variant="fp16", torch_dtype=torch.bfloat16)
amafloat.compress(pipe.transformer)   # encodes on the CPU, compressed weights go to the GPU
pipe.to("cuda")                       # the rest of the model (norms, biases, VAE, ...)
image = pipe("a cat").images[0]       # bit-identical to the BF16 pipeline
```

Einmal speichern, dann laden, ohne je die BF16-Gewichte aufzubauen:

```python
amafloat.save(pipe.transformer, "transformer.amaf.safetensors")   # compressed + every other tensor
# later: build the model on the meta device, then
amafloat.load(model, "transformer.amaf.safetensors")
```

| Aufruf | Was er tut |
| :--- | :--- |
| `compress(module, min_numel=65536, exclude=(), offloaded=False, dtypes=(bf16, f16, f32), grid=True, pin_large=True, budget=None)` | Komprimiert das `weight` jedes Untermoduls mit mindestens `min_numel` Werten (`Linear`, `Conv1d/2d/3d`, `Embedding`, ...): BF16, FP16 und F32-Gewichte mit BF16/FP16-Werten (≤1% Ausnahmen, direkt nach F32 dekodiert). Gebundene Gewichte teilen sich einen Eintrag, `grid` packt vorquantisierte Gewichte (`int`/`FP8`/`FP4`-Codes + Skalen, siehe [hidden-quantization.md](hidden-quantization.md)), und `pin_large` hält die größten Gewichte dekodiert, wenn ihr Streaming mehr VRAM kosten würde, als es spart. |
| `set_budget(module, nbytes=None, reserve=1 << 30)` | Hält Schichten im Rahmen eines VRAM-Budgets dekodiert, siehe [unten](#vram-budget). |
| `save(module, path)` / `load(module, path)` | Eine `.safetensors`-Datei mit den komprimierten Gewichten und allem anderen. |
| `cm.offload()` / `cm.onload()` | Verschiebt die komprimierten Gewichte in den Host-RAM und zurück; `offload()` gibt ihren gesamten VRAM frei. Mit `offloaded=True` aus einer Datei geladene Gewichte gehen in die Dateieinblendung zurück, die das OS freigeben kann. |
| `cm.set_dtype(torch.float16)` | Dekodiert direkt nach FP16, genau so gerundet wie `weight.to(torch.float16)`, für Pipelines, die in FP16 rechnen. Nimmt auch eine Funktion des Moduls, für einen Dtype pro Schicht. |

`cm` ist das `CompressedModel`, das `compress` / `load` zurückgeben (auch `module._amafloat`). Nur Inferenz: unter `torch.no_grad()` ausführen.

<a id="comfyui"></a>

## 🧩 ComfyUI

Die Nodes liegen in [`comfyui/`](../../../comfyui), Kategorie **AmaFloat**. Die **[bebilderte Anleitung](comfyui.md)** behandelt Installation, Workflows, Einstellungen und LoRA.

<img src="../../assets/comfyui/compress.webp" alt="Ein ComfyUI-Workflow mit dem Node AmaFloat Compress Model zwischen Load Checkpoint und KSampler" width="900">

| Node | |
| :--- | :--- |
| 🗜️ **AmaFloat Compress Model** | `MODEL` → `MODEL`. Setze ihn direkt hinter *Load Diffusion Model* (BF16-Checkpoint, `weight_dtype` auf Standard). Kodiert in wenigen Sekunden auf der CPU. |
| 💾 **AmaFloat Save Compressed Model** | Schreibt `models/diffusion_models/<name>.amaf.safetensors`. |
| 📂 **AmaFloat Load Compressed Model** | Lädt diese Datei: Die BF16-Gewichte existieren nie, weder im RAM noch im VRAM. |
| 🎨 **AmaFloat LoRA** | Wendet ein LoRA an, das ebenfalls komprimiert bleibt. Verkette mehrere, um sie zu kombinieren, siehe [LoRA](#lora). |

Installation mit einem Befehl im ComfyUI-Ordner (NVIDIA-Treiber 550+, nichts zu kompilieren):

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

Windows portable, Updates und Fehlerbehebung: [comfyui/README.md](comfyui.md#-install).

Die komprimierten Gewichte folgen der Modellverwaltung von ComfyUI: Sie gehen auf die GPU, wenn ComfyUI das Modell lädt, und zurück in den Host-RAM, wenn es das Modell entlädt, z. B. um Platz für den Text-Encoder oder das VAE zu schaffen.

<a id="vram-budget"></a>

## 🎚️ VRAM-Budget

Kompression lässt ein Modell passen; freier VRAM kauft die Geschwindigkeit zurück. Schichten innerhalb des Budgets werden einmal dekodiert und bleiben es (*resident*), kosten also gar keine Dekodierarbeit mehr:

```python
amafloat.set_budget(pipe.transformer)              # all free VRAM, minus 1 GiB for activations
amafloat.set_budget(pipe.transformer, 256 << 20)   # at most 256 MiB more than fully compressed
amafloat.set_budget(pipe.transformer, 0)           # fully compressed again
```

In ComfyUI ist derselbe Regler die Eingabe `budget_mb` der Nodes: `0` = vollständig komprimiert, `-1` = was nach dem ersten Sampling-Schritt frei ist, minus `reserve_mb`.

- 🎯 Schichten mit der geringsten Rechenarbeit pro Gewichtsbyte kommen zuerst (gemessen beim ersten Vorwärtsdurchlauf, z. B. K/V der Cross-Attention über den Prompt): Ihr Dekodieren lässt sich am schwersten verstecken.
- 🔁 Das Budget lässt sich jederzeit ändern, die Ausgaben bleiben bitidentisch.
- ⚡ Mit dem vollen Budget läuft das Modell mit BF16-Geschwindigkeit und BF16-Speicher. Auf der 4-GB-Karte macht die volle SANA-Pipeline mit `set_budget()` alle 285 Schichten resident: 7.28 s pro Bild gegen 7.24 s bei BF16, innerhalb der Schwankung zwischen Läufen.

<a id="lora"></a>

## 🎨 LoRA

Lade beliebig viele LoRAs auf ein komprimiertes Modell und wähle für jedes Bild die aktiven:

```python
amafloat.load_lora(pipe.transformer, "style.safetensors", "style", pipeline=pipe)
amafloat.load_lora(pipe.transformer, "lcm.safetensors", "lcm", pipeline=pipe)
amafloat.set_loras(pipe.transformer, {"style": 0.8, "lcm": 1.0})   # both at once
amafloat.set_loras(pipe.transformer, {"style": 0.5})               # one of them, weaker
amafloat.set_loras(pipe.transformer, {})                           # the base model, bit for bit
amafloat.loras(pipe.transformer)                                   # strength, layers, RAM and VRAM of each
amafloat.unload_lora(pipe.transformer, "lcm")
```

- 💾 **Auch LoRAs werden komprimiert**, ohne Verlust. Ein inaktives wartet im RAM und braucht keinen VRAM. Ein aktives liegt im VRAM, weiterhin komprimiert, und wird zusammen mit seinen Schichten dekodiert. `keep="vram"` hält ein inaktives auf der GPU.
- ➕ **Ein einfaches LoRA läuft neben seiner Schicht** (`Wx + s·B(Ax)`): Die Basisgewichte werden nicht angetastet.
- 🔀 **DoRA, LoHa, LoKr und Gewichtsdifferenzen** werden in jedes Gewicht nach dem Dekodieren eingerechnet.
- 🔑 `pipeline=` lässt diffusers die Schlüsselnamen anderer Trainingswerkzeuge übersetzen. PEFT ist nicht nötig. Schlüssel ohne Entsprechung werden gemeldet, nicht stillschweigend übergangen.
- ✂️ `dtype=torch.bfloat16` rundet ein FP16- oder F32-LoRA zuerst. Das ist verlustbehaftet, braucht aber weniger Speicher.

| Sechs öffentliche LoRAs | Format | Komprimierte Größe |
| :--- | :--- | ---: |
| Z-Image (zwei Stile), FLUX.1 realism | BF16 | 71 % |
| Destillation von Wan2.1 14B, Rang 4 | BF16 | 78 % |
| LCM SD 1.5, SDXL cereal box | FP16 | 86-87 % |

Gemessen an den ersten 40 MB jeder Datei (FLUX.1: vollständig).

SANA 600M, 1024 px, RTX 3050, ein LoRA vom Rang 32 auf allen 224 Attention-Projektionen (31.5 MiB in der Datei, 22.8 MiB im RAM):

| Aktive LoRAs | Schritt | VRAM |
| :--- | ---: | ---: |
| 0 | 365 ms | |
| 1 | 393 ms (+7 %) | +23 MiB |
| 3 | 407 ms (+10 %) | +69 MiB |

- Das erste LoRA kostet am meisten: Alle aktiven werden in einem einzigen Durchgang über die Ausgabe der Schicht addiert.
- Den aktiven Satz zu wechseln dauert etwa 20 ms; nur die Stärken zu ändern baut nichts neu auf.
- Ein Satz LoRAs gilt für den ganzen Batch.

Um ein LoRA, DoRA oder andere Änderungen dauerhaft in eine `.amaf`-Datei zu schreiben, siehe [Änderungen](../../modifications.md).

---

# 📊 Teil 2 · Ergebnisse

Alles auf einer **RTX 3050 Laptop GPU** (4 GB, sm_86, 40 W), PyTorch 2.14.1 + CUDA 13.0.

<a id="sana-600m"></a>

## 🖼️ SANA 600M · diffusers

[SANA 600M 1024px](https://hf.co/Efficient-Large-Model/Sana_600M_1024px_diffusers), diffusers 0.43.0, 1024×1024, 20 Schritte, CFG, Seed 42.

📦 **Zum Download bereit:** [Sana-600M-1024px-AmaFloat](https://huggingface.co/AmaLS367/Sana-600M-1024px-AmaFloat), 0.81 GB.

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| Endgültige Latents | `f38b0fb58a80e1a3…` | `f38b0fb58a80e1a3…` | ✅ **identisch** (max. abs. Abweichung 0.0) |
| Dekodiertes PNG | | | ✅ **byteidentisch** |
| Transformer-Gewichte im VRAM (285 Schichten) | 1124 MiB | **835 MiB** | 68.6 % komprimiert + 63 MiB Arbeitsspeicher |
| Belegt nach dem Laden (Transformer + VAE) | 1735 MiB | **1453 MiB** | −282 MiB |
| Spitze beim Entrauschen | 1815 MiB | **1535 MiB** | −280 MiB |
| Spitze mit VAE-Dekodierung, ohne Kacheln | 3416 MiB | **3136 MiB** | −280 MiB |
| Entrauschzeit pro Bild | 7.19 s | 7.50 s | +4.3 % |
| Laden (`from_pretrained` + compress + `.to`) | 0.75 s | 1.41 s | +0.66 s, Kodierung auf der CPU |

Nur der Transformer-Schritt (CFG-Batch 2), ms, Mittel aus 3 verschränkten Runden:

| Auflösung | BF16 | AmaFloat | gegen BF16 |
| :--- | ---: | ---: | ---: |
| 512² | 101.2 | 112.9 | +11.6 % |
| 1024² | 348.8 | 356.4 | +2.2 % |
| 2048² | 1352.2 | 1361.5 | **+0.7 %** |

**So liest man die Zahlen**

- ✅ **Dasselbe Bild.** Der Decoder stellt jedes Gewicht exakt wieder her, die ganze Pipeline ist also die BF16-Pipeline: dieselben Latents, dieselben PNG-Bytes.
- 💾 **−280 MiB bei einem Denoiser von 1.1 GB.** Die komprimierten Schichten belegen 68.6 % ihrer BF16-Größe.
- 📈 **Je größer das Bild, desto billiger das Dekodieren.** Den ganzen Transformer zu dekodieren kostet bei jeder Auflösung etwa 13 ms pro Schritt, während die Rechenarbeit mit der Pixelzahl wächst: +11.6 % bei 512², +0.7 % bei 2048². Videomodelle mit Tausenden Tokens pro Schritt liegen am günstigen Ende.

<a id="wan21-13b-in-comfyui"></a>

## 🎬 Wan2.1 1.3B in ComfyUI

ComfyUI 0.48.0 mit seinem standardmäßigen dynamischen VRAM, [`wan2.1_t2v_1.3B_bf16.safetensors`](https://hf.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged), Text zu Video, 480×320, 17 Frames, 10 Schritte, CFG 5, euler.

📦 **Zum Download bereit:** [Wan2.1-T2V-1.3B-AmaFloat](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat), 1.95 GB.

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| Latents | `361fad6c…` | `361fad6c…` | ✅ **identisch** |
| Denoiser-Gewichte im VRAM (307 Schichten) | 2704 MiB | **1922 MiB** | 68.8 % komprimiert + Arbeitsspeicher |
| **Spitzen-VRAM beim Sampling** (`nvidia-smi`) | 3370 MiB | **2474 MiB** | **−896 MiB** |
| Transformer-Schritt, ms (Mittel aus 12) | 1829.6 | 1873.2 | +2.4 % |
| … mit `budget_mb = 768` | | 1847.6 | +1.0 % |

Ebenfalls bitidentisch: *Save* → *Load Compressed Model*, `budget_mb = -1` und der alte Modell-Patcher (`--disable-dynamic-vram --bf16-unet`, Latents in beiden Fällen `4755b2fb…`).

**So liest man die Zahlen**

- 💾 **Fast 900 MiB frei auf einer 4-GB-Karte**, ein Viertel davon: Platz für einen längeren Clip, eine höhere Auflösung oder das VAE neben dem Modell.
- ⚖️ **+2.4 % pro Schritt** bei vollständiger Kompression, +1.0 % mit 768 MiB Budget.
- 🏎️ **Schneller als BF16, wenn BF16 nicht passt.** Mit dem alten Patcher passt das BF16-Modell nicht neben seine Aktivierungen, daher hält ComfyUI einen Teil davon im Host-RAM: Dort läuft AmaFloat mit **1.77 s pro Schritt gegen 1.91 s** und liegt in der Spitze 508 MiB niedriger (2474 gegen 2982 MiB).
- 🧠 **ComfyUI rechnet dieses Modell in FP16** auf GPUs wie dieser. AmaFloat dekodiert direkt nach FP16, genau so gerundet wie ComfyUIs eigene Umwandlung, es gibt also keine zusätzliche Umwandlung pro Schritt, und das Ergebnis bleibt bitidentisch.

<a id="speed-vs-vram-budget"></a>

## 🎚️ Geschwindigkeit und VRAM-Budget

SANA 600M, Transformer-Schritt, ms, Mittel aus 3 verschränkten Runden. *Gewichte* = VRAM der komprimierten Schichten: komprimiert + resident + Arbeitsspeicher. Bei der BF16-Referenz ist `requires_grad` hier aus (derselbe Matmul-Pfad wie bei AmaFloat), daher sind die Unterschiede etwas größer als in der Tabelle oben.

| Budget | Residente Schichten (512² / 1024²) | Gewichte | 512² | 1024² |
| :--- | :--- | ---: | ---: | ---: |
| BF16 | — | 1124 MiB | 102.2 | 359.3 |
| 0 (vollständig komprimiert) | 0 / 0 | **835 MiB** | 114.1 (+11.7 %) | 371.9 (+3.5 %) |
| 64 MiB | 18 / 66 | 899 MiB | 112.6 (+10.2 %) | 370.6 (+3.1 %) |
| 128 MiB | 37 / 82 | 963 MiB | 109.9 (+7.5 %) | 369.1 (+2.7 %) |
| 256 MiB | 163 / 162 | 1088 MiB | 105.2 (+3.0 %) | 364.2 (+1.4 %) |
| alle | 285 / 285 | 1124 MiB | **102.2 (+0.0 %)** | **361.5 (+0.6 %)** |

Die Schrittzeit sinkt etwa linear mit den resident gehaltenen Bytes: Auf einer speicherbegrenzten GPU bezahlt man das Dekodieren als Speicherverkehr, egal wohin es geplant wird. Wähle den Punkt auf der Geraden, der zu deiner Karte passt.

---

# 🔧 Teil 3 · Unter der Haube

<a id="how-it-works"></a>

## ⚙️ Funktionsweise

1. **Einmal kodieren, auf der CPU.** Jedes große BF16-Gewicht wird auf Zeilen von 256 Werten aufgefüllt und im selben Layout gespeichert wie im GEMV-Pfad von AmaFloat: Das obere Byte (Vorzeichen und die oberen 7 Exponentenbits) ist pro Tensor Huffman-kodiert, das untere bleibt roh. Kleine Gewichte (< 65536 Werte) bleiben BF16.
2. **Pro Schichtgruppe dekodieren.** Aufeinanderfolgende Schichten werden zu *Einheiten* von bis zu 16 M Werten gruppiert. Ein Forward-Pre-Hook dekodiert eine Einheit mit einem einzigen Kernelstart in einen von zwei Arbeitsplätzen ([`kernels/flat.cu`](../../../crates/amafloat-torch/kernels/flat.cu)): ein Thread pro Huffman-Strom, ein Warp schreibt 512 zusammenhängende Bytes pro Zeilengruppe. Auf der RTX 3050 schreibt er BF16 mit **~93 GB/s**, schneller als ein einfaches `copy_` desselben Tensors.
3. **Prefetch auf einem Nebenstream.** Während Einheit *i* aus einem Platz rechnet, wird Einheit *i + 1* in den anderen dekodiert. Die Reihenfolge der Einheiten wird beim ersten Vorwärtsdurchlauf gelernt. Dekodierblöcke mit 64 Threads passen neben die GEMM-Blöcke von cuBLAS auf demselben SM.
4. **Gleiches Layout wie das Original.** Dekodierte Views behalten die ursprünglichen Strides (cuBLAS und cuDNN wählen Kernel nach Stride), daher läuft jedes GEMM und jede Faltung genau wie beim BF16-Modell.

<a id="comfyui-integration"></a>

## 🧩 ComfyUI-Integration

- 🔌 **Außerhalb von ComfyUIs Gewichtslader.** Die komprimierten Schichten werden zu einfachen `torch.nn`-Modulen, deren Forward Gewicht und Bias in den Dtype der Eingabe umwandelt, wie `comfy.ops`. ComfyUIs Lader für dynamischen VRAM bereitet ihre Gewichte dann weder vor noch wandelt er sie um; Biases und alle anderen Parameter bleiben unter seiner Kontrolle.
- 🎯 **In ComfyUIs Dtype dekodiert.** Jede Schicht wird direkt in den Dtype dekodiert, in den ComfyUI sie umwandeln würde (`weight_comfy_model_dtype`): FP16 für die meisten Schichten, wenn ComfyUI in FP16 rechnet, BF16 für den Rest. Die FP16-Ausgabe des Kernels rundet zur nächsten geraden Zahl, geprüft gegen `weight.to(torch.float16)` an allen 65 280 BF16-Werten außer NaN.
- 🔄 **Wird mit dem Modell geladen und entladen.** Die Callbacks `ON_LOAD` / `ON_DETACH` des `ModelPatcher` verschieben die komprimierten Gewichte auf die GPU und zurück. Beim Entladen wird ihr gesamter VRAM frei (2.2 GB → 17 MB bei Wan2.1 1.3B).
- 📏 **Gemessenes automatisches Budget.** `budget_mb = -1` wird nach dem ersten Sampling-Schritt aufgelöst: freier VRAM, minus der in diesem Schritt gemessene Arbeitsspeicher, minus `reserve_mb`.

<a id="where-the-time-goes"></a>

## ⏱️ Wohin die Zeit geht

Ein Denoiser ist durch die Rechenleistung begrenzt (Tausende Tokens pro Gewicht), komprimierte Gewichte können seine GEMMs also nicht schneller machen. BF16 liest jedes Gewicht einmal pro Schritt; AmaFloat liest zusätzlich die komprimierte Kopie und schreibt die dekodierte, etwa 1.7× die Gewichtsbytes. Der Nebenstream verdeckt einen Teil davon, nicht alles:

- Bei Wan2.1 1.3B brauchen die Dekodier-Kernel 31 ms eines Schritts von 1.9 s; die GEMMs laufen ~3 % länger, solange sie sich die Speicherbandbreite mit dem Decoder teilen, und der Rechenstream wartet pro Schritt ~30 ms auf Dekodierungen.
- Bei SANA dauert das Dekodieren des ganzen Transformers 13.2 ms pro Schritt, deshalb sinkt sein Anteil mit der Auflösung.

Was auf der 3050 ausprobiert wurde:

| Variante | Schritt bei 1024² gegen BF16 |
| :--- | ---: |
| Dekodieren auf dem Rechenstream, Blöcke mit 256 Threads | +2.6 % |
| Prefetch auf Nebenstream, Blöcke mit 256 Threads | +1.9 bis +2.3 % |
| **Prefetch auf Nebenstream, Blöcke mit 64 Threads (Standard)** | **+1.6 bis +2.5 %** |
| Dekodieren auf Nebenstream, begrenzt auf 1 / 2 / 4 Blöcke pro SM | +8.4 / +5.1 / +3.4 % |

- Begrenzt man das Dekodieren im Hintergrund auf wenige Blöcke pro SM, wird es zu spät fertig: Der Rechenstream wartet darauf.
- Eine höhere Priorität des Nebenstreams machte keinen Unterschied.
- Parameter in diffusers haben `requires_grad=True`, daher faltet `torch.matmul` bei BF16 3-D-Eingaben mit einer zusätzlichen Kopie; die dekodierten Views von AmaFloat verlangen kein grad und sparen sie sich (~4 ms pro Schritt bei SANA). Die diffusers-Tabellen oben enthalten diesen Effekt.

<a id="limitations"></a>

## ⚠️ Einschränkungen

- 🔤 **Gewichtsformate.** Native `BF16`- und `FP16`-Gewichte werden immer komprimiert; `F32`-Gewichte mit `BF16`- oder `FP16`-Werten (≤1% Ausnahmen) werden direkt nach `F32` zurückdekodiert, echte `F32`-Gewichte bleiben unangetastet. In ComfyUI werden auch `int8_tensorwise`-Schichten komprimiert, andere quantisierte Dateien nicht. Vorquantisierte Raster brauchen zusammenhängende, zeilenweise abgelegte Tensoren.
- 🧩 **ComfyUIs alter Patcher** (`--disable-dynamic-vram`) wandelt BF16-Checkpoints beim Laden nach FP16 um, wenn er auf der GPU in FP16 rechnet: Starte es dann mit `--bf16-unet`. Der standardmäßige dynamische VRAM-Modus braucht nichts.
- 🩹 **ComfyUIs eigene LoRA-Lader:** Wende sie nach dem Kompressions-Node oder dem Lade-Node für komprimierte Modelle an. ComfyUIs Patch-Berechnung läuft auf einzelnen dekodierten Gewichten, auch auf Ausschnitten verschmolzener QKV. Der experimentelle Bypass-Lader unterstützt Adapter, die auf vollständige Gewichtsmatrizen zielen. Patches, die die Form ändern oder gebundene Gewichte betreffen, brauchen zusätzliche Unterstützung; beim Speichern komprimierter Checkpoints werden die Basisgewichte abgelegt.
- 🐍 **Kein `torch.compile`, keine CUDA graphs**: Der Dekodierplan läuft in Forward-Hooks in Python.
- 🧪 **Nur Inferenz** (`torch.no_grad()`).

Als Nächstes: FLUX.1, Wan2.1 14B und SD3.5 auf größeren GPUs, Wan2.1 1.3B mit seinem echten Text-Encoder.

### Loader- und Adapter-API

Eigene Integrationen verwenden `amafloat.integration`, statt `_model` oder die Kodierungskonstanten des Checkpoints zu importieren. `cm.weights()` liefert unveränderliche `WeightInfo`-Beschreibungen: Namen, Module, Formen, ursprünglicher und Ausgabe-dtype und gekoppelte Gewichte. `CompressedCheckpoint(path).empty_state()` stellt Meta-Tensoren zur Modellerkennung bereit; `.state()` liest die gewöhnlichen Tensoren, während `amafloat.load` die komprimierten Gewichte besitzt.

Umhülle einen Callback für dekodierte Gewichte mit `weight_transform`, um `WeightInfo` statt Scheduler-Einträgen zu erhalten. `LoraFactor`, `LoraBranch` und `add_lora_branches` unterstützen Faktoren, die über `cm.set_factors` zusammen mit ihrer Schicht dekodiert werden. `cm.profile_budget(callback)` misst einen Durchlauf und wendet dann sein Speicherbudget an, `cm.baking` zeigt die Neukompression, und `cm.reset_weight(name)` stellt nach einem Modell-Loader einen ausgelagerten Platzhalter wieder her. Integrationsspezifische Hooks und Klonzustände bleiben in der Integration. Sowohl die ComfyUI-Nodes als auch ihr AmaFloat-Wheel müssen diese API enthalten; nur die Nodes zu installieren aktualisiert kein älteres Wheel.

Für einen Speicherzähler, der vor dem Durchlauf eine Basis erfasst, nutze `cm.profile_budget(budget_factory=make_meter)`: AmaFloat gibt die residenten Gewichte frei, bevor es `make_meter` aufruft, und wertet danach den zurückgegebenen Budget-Callback nach dem Durchlauf aus.

<a id="reproduce"></a>

## 🔁 Nachmessen

SANA, volle Pipeline ([`scripts/diffusion_bench.py`](../../../scripts/diffusion_bench.py)):

```bash
python scripts/diffusion_bench.py embed   --model models/sana-600m-1024 --out out/diff  # text encoder once, on the CPU
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode bf16
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode amaf  # --budget auto | MiB
python scripts/diffusion_bench.py compare --out out/diff                                     # latents identical?
```

Methodik:

- Die Prompt-Embeddings werden einmal berechnet, auf der GPU liegen also nur Denoiser und VAE: SANAs Text-Encoder Gemma 2 2.6B passt nicht neben sie in 4 GB. In den Wan-Läufen ist die Konditionierung zufällig (der 11 GB große UMT5-XXL-Encoder passte nicht auf die Platte des Testrechners), was die Kosten eines Entrauschschritts nicht ändert.
- Die GPU wird vor jedem Lauf auf ≤ 55 °C gekühlt, BF16- und AmaFloat-Läufe sind verschränkt. Die Laptop-GPU verliert beim Aufheizen über 12 Schritte ~5 %, daher stammen die Schrittzeiten von Wan aus 12 aufeinanderfolgenden Schritten ab gekühlter GPU, in derselben Abfolge für beide.
- SANAs Checkpoint ist die als BF16 geladene fp16-Variante: Die BF16-Pipeline ist die Referenz.

LoRAs ([`scripts/bench_lora.py`](../../../scripts/bench_lora.py)):

```bash
python scripts/bench_lora.py models/sana-600m-1024/transformer
```

---

⬅️ [Server](serving.md) · [🌐 Alle Sprachen](../README.md) · [ComfyUI](comfyui.md) ➡️
