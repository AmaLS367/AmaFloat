🌐 [English](../../../docs/modifications.md) · [Русский](../ru/modifications.md) · [简体中文](../zh-CN/modifications.md) · [日本語](../ja/modifications.md) · [한국어](../ko/modifications.md) · [Español](../es/modifications.md) · [Português (Brasil)](../pt-BR/modifications.md) · [Français](../fr/modifications.md) · **Deutsch** · [Italiano](../it/modifications.md) · [Türkçe](../tr/modifications.md)

[Überblick](README.md) · [Kommandozeile](cli.md) · [Server](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Ältere GPUs](older-gpus.md) · [Versteckte Quantisierung](hidden-quantization.md) · [Beliebige Bitbreite und 8 Bit](varbit-and-8bit.md) · [Modell-Benchmarks](model-benchmarks.md) · [Community-Benchmarks](community-benchmarks.md)

> Dies ist eine Übersetzung. Weicht sie vom [englischen Original](../../modifications.md) ab, gilt das Original.

---

# 🧩 LoRA und andere Änderungen komprimierter Modelle

[Schnellstart](#quick-start) · [Was unterstützt wird](#what-is-supported) · [Merge oder Overlay?](#merge-or-overlay) · [Kombinieren](#combining) · [Ergebnisse](#results) · [Python und Rust](#python-and-rust) · [Was abgelehnt wird](#what-is-refused) · [Unter der Haube](#under-the-hood)

Wende ein LoRA, ein DoRA oder eine Heretic-Bearbeitung **direkt auf ein `.amaf`-Modell** an. AmaFloat dekodiert einen Tensor
nach dem anderen, ändert ihn in float32 auf der GPU, rundet ihn auf seinen eigenen dtype zurück und kodiert ihn neu. Das Modell
wird nie entpackt, die Originaldateien werden nur gelesen, und jedes Gewicht, das die Änderung nicht berührt, behält seine Bits.

> [!TIP]
> **In einer Zeile:** `amafloat mod merge model/ new-model/ -m my-lora` schreibt ein neues Modell;
> `amafloat mod overlay model/ my-overlay/ -m my-lora` legt die Änderung daneben, in der Größe des LoRA.

<a id="quick-start"></a>

## 🚀 Schnellstart

```bash
# What would change, does it fit, how much disk does a merge need? Writes nothing.
amafloat mod info ./qwen3-amaf -m ./my-lora

# A new .amaf model
amafloat mod merge ./qwen3-amaf ./qwen3-styled -m ./my-lora@0.8

# Or an overlay: the model stays as it is
amafloat mod overlay ./qwen3-amaf ./styled -m ./my-lora@0.8
amafloat run ./qwen3-amaf --overlay ./styled      # serve and benchmark take it too

# Change an overlay later
amafloat mod list ./styled
amafloat mod set ./styled my-lora --scale 0.5     # or --off, --on
```

Eine Änderung wird als `[ART:]PFAD[@SKALA]` geschrieben. Der Pfad ist eine Datei oder ein Verzeichnis, wie PEFT es speichert. Die
Skala ist standardmäßig 1: die Änderung wie veröffentlicht.

<a id="what-is-supported"></a>

## 📋 Was unterstützt wird

| Änderung | Wird selbst erkannt | Dateien | Geprüft gegen |
| :--- | :---: | :--- | :--- |
| **LoRA** | ja | Schlüsselnamen von PEFT, diffusers, kohya / ComfyUI | PEFT 0.22: gleiche Bits |
| **rsLoRA** | ja (`use_rslora`) | PEFT | PEFT 0.22: gleiche Bits |
| **DoRA** | ja | PEFT (`lora_magnitude_vector`), `dora_scale` | PEFT 0.22: BF16 gleiche Bits, FP16 höchstens 1 Einheit an der letzten Stelle |
| **IA³** | ja | PEFT | PEFT 0.22: gleiche Bits |
| **Heretic** | ja | `edit_basis.safetensors` | Das `apply_edit_basis.py` des Herausgebers auf Qwen4-35B-A3B ([Ergebnisse](#results)) |
| **Delta** | nein: `delta:PFAD` | Zu addierende Tensoren, unter den Namen des Modells (auch `.diff`, `.diff_b`) | Direkte Arithmetik |
| **Replacement** | nein: `replace:PFAD` | Neue Werte, unter den Namen des Modells, jeder dtype, wenn es der des Modells ist | Byte für Byte |

Alle lesen `.safetensors` und auch `.amaf`-Dateien.

- 🧱 **Schichten:** lineare, Embedding- und Faltungsschichten, GPT-2-`Conv1D` (`fan_in_fan_out`), trainierte Biases,
  `modules_to_save`, `rank_pattern` und `alpha_pattern`.
- 🧠 **MoE:** ein Adapter für einen ganzen Expertenstapel (PEFT `target_parameters`) und einer für einen einzelnen Experten
  (`experts.17.down_proj`), auch wenn das Modell alle Experten in einem Tensor speichert oder ihre Gate- und Up-Projektionen fusioniert.
- 🖼️ **Jedes Modell:** Tensornamen und -formen entscheiden, nicht die Architektur. Textmodelle passen zu ihren multimodalen
  Versionen (`model.layers…` und `model.language_model.layers…`), und Diffusionspräfixe sind bekannt.
- 🔢 **Dtypes:** BF16-, FP16- und F32-Gewichte. Quantisierte Gewichte können nur ersetzt werden.

<a id="merge-or-overlay"></a>

## ⚖️ Merge oder Overlay?

| | Merge | Overlay |
| :--- | :--- | :--- |
| Ergebnis | Ein neues `.amaf`-Modell | Ein kleines Verzeichnis mit den Änderungsdateien |
| Platte | Jeder Shard mit geändertem Tensor ganz; die übrigen sind Hardlinks | Die Größe der Änderungen |
| Inferenz | Wie bei jedem Modell | Gleiche Geschwindigkeit und gleiche Bits wie das gemergte Modell |
| Laden | Wie bei jedem Modell | Die Bearbeitungen werden bei jedem Laden berechnet |
| Funktioniert in | Allem, was `.amaf` liest | `run`, `serve`, `benchmark` und `amafloat.AmafFile` |

> [!NOTE]
> **Hardlinks:** Shards ohne Änderungen sind dieselbe Datei auf der Platte unter zwei Namen. Lösche jedes der Modelle bedenkenlos;
> bearbeite die Dateien nicht an Ort und Stelle. `--copy` erstellt getrennte Kopien.

> [!NOTE]
> **Experten von der SSD** ([Qwen4 auf einem Laptop](big-models-laptop.md#qwen4)): Der erste Lauf mit einem Overlay schreibt die
> geänderten Experten in `<Expertendatei>.overlay`, einmal je Overlay und Skala. Das nächste Overlay ersetzt diese Datei.

Ein Overlay merkt sich, für welches Modell es gemacht wurde, und lehnt ein anderes ab, auch bei gleicher Form. Ein Overlay mergt
man mit `amafloat mod merge model/ out/ --overlay ./styled`.

<a id="combining"></a>

## 🔗 Kombinieren

Wiederhole `-m`. Die Änderungen werden **in der angegebenen Reihenfolge** angewendet, jede auf das, was die vorigen hinterlassen
haben, und das Ergebnis wird am Ende einmal gerundet.

```bash
amafloat mod merge ./model ./out -m heretic/edit_basis.safetensors -m ./style-lora@0.6 -m delta:fix.safetensors@-1
```

**Was die Skala bedeutet:** Ein LoRA, ein Delta und die Stärken einer Heretic-Bearbeitung werden damit multipliziert. IA³-Faktoren
gehen von 1 zu ihrem Wert. Bei DoRA und Replacement ist es der Anteil des Weges vom alten zum neuen Gewicht. Bei 0 ändert sich nichts.

<a id="results"></a>

## 📊 Ergebnisse

**Qwen4-35B-A3B Heretic**, auf einem Laptop mit RTX 3050 4 GB, 16 GB RAM und NVMe-SSD: 52 von 1466 Tensoren ändern sich, 14.4 GB
BF16-Gewichte in 17 von 33 Shards.

| | Merge | Overlay |
| :--- | ---: | ---: |
| Erstellungszeit | 68.9 s (davon 19.9 s für das Zurücklesen) | unter 0.1 s |
| Neue Daten auf der Platte | 37 GB: 17 Shards ganz geschrieben, davon 9.7 GB geändert; 16 sind Hardlinks | 0.7 MB, und 9.8 GB geänderte Experten, sobald sie von der SSD gestreamt werden |
| Spitzen-RAM (anonym) | 1.1 GB | – |
| VRAM für die Bearbeitung | 384 MiB | 384 MiB |
| Laden mit Experten auf der SSD | – | 46 s, beim ersten Mal 89 s; das Basismodell 34 s |
| Dekodieren mit Experten auf der SSD | – | 6.97 und 6.99 tok/s; das Basismodell 6.88 und 6.94 |

**Gegen das Skript des Herausgebers** auf drei Shards (1.23 Milliarden geänderte Gewichte): 99.967 % der BF16-Werte sind gleich.
Der Rest ist Rundung:

| Verglichen mit exakter (float64) Arithmetik, Stichprobe der Experten einer Schicht | In die andere Richtung gerundete Werte |
| :--- | ---: |
| **AmaFloat, CPU und CUDA** | **0.0013 %** |
| `apply_edit_basis.py` auf CUDA | 0.0051 % |
| `apply_edit_basis.py` auf der CPU | 0.0338 % |

**Die Zahlen lesen**

- 🎯 **Auch das Skript wiederholt seine eigenen Bits nicht:** Seine Ergebnisse auf CPU und CUDA weichen in 0.035 % der Werte ab.
- 🔒 **Sonst bewegt sich nichts.** Die 1414 anderen Tensoren behalten ihre kodierten Bytes, und die Quelldateien wurden vorher und
  nachher verglichen.
- ⚡ **Die Bearbeitung selbst läuft mit 1.4 GB/s** auf der RTX 3050. Die Hälfte eines Merge ist Kodieren und Schreiben der neuen Gewichte.
- 🚀 **Keine Kosten bei der Inferenz:** Ein Overlay ändert die Gewichte beim Laden, die Kernel laufen wie zuvor. Auf synthetischen
  Modellen aus sechs Familien sind die Logits eines Overlays Bit für Bit die des gemergten Modells.

<a id="python-and-rust"></a>

## 🐍 Python und Rust

```python
import amafloat   # amafloat-torch

amafloat.merge("model-amaf", "styled", [("style-lora", 0.8), "delta:fix.safetensors"])

amafloat.create_overlay("model-amaf", "overlay", ["style-lora@0.8"])
f = amafloat.AmafFile("model-amaf/model.amaf", overlay="overlay")
f.tensor("model.norm.weight")          # decoded, with the overlay applied
```

Für einen Shard eines größeren Modells übergib `model=<Verzeichnis>`: Änderungen werden gegen alle seine Tensoren geprüft.
Um LoRAs einer laufenden Diffusions-Pipeline zu wechseln, nutze [`amafloat.load_lora`](diffusion.md).

```rust
use amafloat_mods::{Device, Executor, Limits, MergeOptions, ModSpec, Model, Plan, Registry, merge};

let model = Model::open("model-amaf".as_ref())?;
let plan = Plan::new(&model.space, &[ModSpec::new("style-lora").scale(0.8)], &Registry::default())?;
let exec = Executor::new(Device::Auto, Limits::default())?;
merge(&model, &plan, "styled".as_ref(), &exec, &MergeOptions::default(), |line| println!("{line}"))?;
```

**Ein eigenes Format** implementiert `Format`: Es liest seine Datei und beschreibt die Änderung in wenigen Operationen (ein
Niedrigrangprodukt addieren, projizieren, Normen halten oder setzen, Zeilen skalieren, addieren, ersetzen, mischen) oder bringt
eine eigene Operation mit. Übergib es mit `Registry::default().with(MyFormat)`. Codec und GPU-Code ändern sich nicht.

<a id="what-is-refused"></a>

## 🚫 Was abgelehnt wird

Nichts wird stillschweigend übersprungen. AmaFloat bricht ab, nennt die Tensoren und hinterlässt keine Teilausgabe, wenn:

- ein Schlüssel der Datei keinen Platz im Modell hat oder mehrere Tensoren meinen kann;
- eine Form, ein Rang oder ein Konfigurationsfeld nicht passt;
- ein Gewicht unendlich oder NaN würde;
- die Platte keinen Platz für das Ergebnis hat.

Nicht unterstützt: LoHa, LoKr, OFT, VeRA, trainable tokens, LoCon mit mittlerem Tensor, mit PiSSA, OLoRA, CorDA, LoftQ oder
LoRA-GA initialisierte Adapter (sie ändern auch die Basisgewichte), Schichtreplikation und pickle-Dateien (`adapter_model.bin`).
Ein Overlay kann die schichtweise Embedding-Tabelle von Gemma 4 nicht ändern, die zeilenweise aus ihrer Datei gelesen wird: merge stattdessen.

> [!IMPORTANT]
> Ein Adapter hält nicht fest, auf welchen Gewichten er trainiert wurde. Namen, Formen und Konfiguration werden geprüft und der
> Name des Basismodells wird angezeigt, aber ein LoRA für ein anderes Fine-Tune derselben Architektur passt ebenfalls.

<a id="under-the-hood"></a>

## 🔍 Unter der Haube

- **Merge** kopiert die kodierten Bytes unveränderter Tensoren, wie sie sind, in eine Datei, die ihren Namen erst bekommt, wenn sie
  vollständig ist, und liest dann das Ergebnis zurück: Geänderte Tensoren müssen zum Berechneten dekodieren, die anderen müssen
  dieselben Bytes sein. `--no-verify` überspringt das.
- **Speicher:** Ein Tensor wird in Blöcken bearbeitet, die in den freien VRAM passen (`--vram` setzt eine Grenze). Ohne CUDA-Build,
  GPU oder genug VRAM erledigt die CPU dieselbe Arbeit (`--device cpu`).
- **CPU und CUDA liefern dieselben Bits.** Reihenfolge und Genauigkeit jeder Summe sind festgelegt, ein Merge auf einem Rechner
  gleicht also einem Overlay auf einem anderen.
- **CUDA** braucht einen Build aus dem Quellcode: `cargo build --release -p amafloat-cli --features cuda`. Die `amafloat`-Wheels bearbeiten auf der CPU, `amafloat-torch` auf beiden.
- `python scripts/verify_mods.py` wiederholt den Vergleich mit PEFT.
