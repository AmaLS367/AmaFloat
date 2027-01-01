🌐 [English](../../../docs/older-gpus.md) · [Русский](../ru/older-gpus.md) · [简体中文](../zh-CN/older-gpus.md) · [日本語](../ja/older-gpus.md) · [한국어](../ko/older-gpus.md) · [Español](../es/older-gpus.md) · [Português (Brasil)](../pt-BR/older-gpus.md) · [Français](../fr/older-gpus.md) · **Deutsch** · [Italiano](../it/older-gpus.md) · [Türkçe](../tr/older-gpus.md)

[Überblick](README.md) · [Kommandozeile](cli.md) · [Server](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · **Ältere GPUs** · [Versteckte Quantisierung](hidden-quantization.md) · [Beliebige Bitbreite und 8 Bit](varbit-and-8bit.md) · [Modell-Benchmarks](model-benchmarks.md) · [Community-Benchmarks](community-benchmarks.md)

> Diese Seite ist eine Übersetzung. Bei Abweichungen gilt das [englische Original](../../older-gpus.md).

---

# 🕰️ Alte GPU, Gewichte in voller Präzision: GTX 10xx, P100 und Freunde

**Deine GTX 1060 gehört noch nicht zum alten Eisen.** Auf einer Karte mit 3, 6 oder 8 GB macht ein Drittel weniger VRAM den Unterschied zwischen *out of memory* und einem Modell, das läuft. AmaFloat gibt dir dieses Drittel zurück, **ohne etwas zu quantisieren**: Die Gewichte bleiben verlustfrei komprimiert auf der GPU, und die Antworten sind Bit für Bit dieselben wie bei BF16.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/older-gpus-vram-dark.svg">
  <img src="../../assets/older-gpus-vram-light.svg" alt="Gesamter VRAM von BF16 und AmaFloat --hz im Vergleich zur Kartengröße: LFM3-1.7B passt nur mit --hz auf eine 3-GB-Karte und Phi-3.5-mini nur mit --hz auf eine 8-GB-Karte" width="900">
</picture>

**Loslegen:** [Finde deine Karte](#find-your-card) · [Was passt](#what-fits) · [Start in zwei Minuten](#vulkan) · [CUDA auf Pascal](#cuda) · [Fermi, mit OpenGL](#opengl)

**Danach:** [Berichte über deine Karte](#report) · [Fehlerbehebung](#troubleshooting) · [ComfyUI](#comfyui) · [Unter der Haube](#under-the-hood)

> [!IMPORTANT]
> ✅ **Läuft auf einer echten GTX 1080.** Ein Bericht aus der Community unter Linux ([#52](https://github.com/AmaLS367/AmaFloat/issues/52)) zeigt denselben Text mit BF16, `--hz` und `--spec`, und auch die schnelle Prompt-Verarbeitung funktioniert. Noch offen: Windows, die P100 und ComfyUI auf diesen Karten. Du hast eine? [Vier Befehle](#report) helfen dem nächsten Besitzer.

---

<a id="find-your-card"></a>

## 🔍 Finde deine Karte

| Deine GPU | Familie | ⚡ CUDA-Megakernel | 🌋 Vulkan |
| :--- | :--- | :--- | :--- |
| **GTX 16xx, RTX 20xx und neuer**, T4 | Turing+ · `sm_75+` | ✅ [normaler Build](serving.md#2-build) | ✅ `pip install amafloat` |
| **Titan V, V100** | Volta · `sm_70` | 🧪 normaler Build mit CUDA 12 | 🧪 ausprobieren |
| **GTX 1050 – 1080 Ti**, Titan Xp, P4, P40, P100 | Pascal · `sm_60` / `sm_61` | ✅ [**Pascal-Build**](#cuda) | 🧪 ausprobieren |
| **GTX 750 Ti, 9xx** | Maxwell · `sm_5x` | — | 🧪 ausprobieren |
| **GTX 6xx / 7xx**, GT 730 (GK208) | Kepler · `sm_3x` | — | 🎲 [wenn der Treiber es zulässt](#vulkan) |
| **GTX 4xx / 5xx**, GT 730 (GF108) | Fermi · `sm_2x` | — | — kein Vulkan-Treiber, aber ✅ [**OpenGL**](#opengl) |

✅ gemessen · 🧪 sollte gehen, noch hat niemand einen Lauf gemeldet · 🎲 eher unwahrscheinlich

Ja, die GT 730 steht zweimal da: Zwei verschiedene Chips wurden unter einem Namen verkauft. So siehst du, welche Familie du hast:

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv     # 6.1 means sm_61, Pascal
```

<a id="what-fits"></a>

## 🎒 Was passt

| Deine Karte | Modell | BF16 | AmaFloat `--hz` | |
| :--- | :--- | ---: | ---: | :--- |
| **2–3 GB** · GTX 1050, 1060 3 GB | Qwen3-0.6B | 1672 MiB | **1320 MiB** | Platz für einen längeren Chat |
| | Qwen3.5-0.8B | 1640 MiB | **1192 MiB** | Platz für einen längeren Chat |
| **3 GB** · GTX 1060 3 GB | **LFM3-1.7B** | 3496 MiB ❌ | **2440 MiB** ✅ | **nur mit AmaFloat** |
| **4–6 GB** · GTX 1050 Ti, 1060 6 GB | **Gemma 4 E2B** | 4384 MiB allein für die Gewichte | **3144 MiB** ✅ | auf 4 GB **nur mit AmaFloat** |
| **8 GB** · GTX 1070, 1080 | Phi-4-mini | 8050 MiB, randvoll | **5938 MiB** ✅ | 2 GB Reserve |
| | **Phi-3.5-mini** | 9042 MiB ❌ | **6930 MiB** ✅ | **nur mit AmaFloat** |
| **16 GB** · P100 | **Qwen2.5-7B** | Speicher reicht nicht | **10344 MiB** ✅ | **nur mit AmaFloat** |

**So liest man die Zahlen**

- 💾 **Die Ersparnis reist mit.** Die Gewichte sind auf jeder GPU exakt gleich groß, daher sind diese auf einer RTX 3050 und einer T4 gemessenen Summen ein guter Anhaltspunkt für deine Karte. Lass etwas Platz, wenn dieselbe GPU den Desktop anzeigt.
- 🏎️ **Eine alte Karte ist hier keine langsame.** Beim Decoding kommt es vor allem auf das Speichertempo an, und eine GTX 1060 6 GB hat auf dem Papier **192 GB/s**, auf Augenhöhe mit der RTX 3050 Laptop (~172 GB/s gemessen), auf der wir messen.
- ⚖️ ***Ehrliche Grenze:*** Das Entpacken der Gewichte kostet auch Rechenleistung, und Pascal hat weniger davon. Auf manchen GPUs ist `--hz` langsamer als BF16, wenn beide passen. Eine auf 130 W begrenzte GTX 1080 schafft bei LFM3-1.7B **69.7 tok/s** mit `--hz` gegenüber 62.5 mit BF16, bei Qwen3-0.6B 139.9 gegenüber 143.2 und **273 mit `--hz --spec`** ([#52](https://github.com/AmaLS367/AmaFloat/issues/52)).

<a id="vulkan"></a>

## 🌋 Start in zwei Minuten: Vulkan

Kein Rust, kein CUDA-Toolkit, nichts zu kompilieren. **Probier das zuerst:**

```bash
pip install amafloat
amafloat doctor                  # does it see your card?
amafloat run Qwen/Qwen3-0.6B     # chat
```

<details>
<summary><b>Etwas Älteres als Pascal? Prüfe zuerst den Treiber</b></summary>

AmaFloat braucht Vulkan 1.2 mit diesen Funktionen auf `true` und Subgroups der Größe 32:

```bash
vulkaninfo | grep -E 'deviceName|apiVersion|shaderInt64|bufferDeviceAddress |scalarBlockLayout|storageBuffer16BitAccess|subgroupSize '
```

Unter Linux steckt `vulkaninfo` im Paket `vulkan-tools`.

</details>

<a id="cuda"></a>

## ⚡ Volle Kraft: der CUDA-Megakernel auf Pascal

Du willst `--mtp` und den Megakernel? NVIDIA hat Pascal aus CUDA 13 gestrichen, aber **CUDA 12 baut noch dafür**, und wir auch.

**Du brauchst:** [Rust](https://rustup.rs), ein CUDA-Toolkit **12.4–12.9** und einen NVIDIA-Treiber, der es unterstützt (die 580er-Reihe ist die letzte für Pascal).

### 🐧 Linux

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
AMAF_PTX_ARCH=60 CUDA_COMPUTE_CAP=70 CUDARC_CUDA_VERSION=12060 \
  cargo build --release -p amafloat-cli -p amafloat-engine
```

Das gilt für CUDA 12.6. Mit 12.4 schreib `12040`, mit 12.8 `12080`. Das Toolkit liegt an einem ungewöhnlichen Ort? Ergänze `CUDA_ROOT=/path/to/cuda`.

<a id="windows"></a>

### 🪟 Windows

**Zuerst installieren:**

- 🧰 [Visual Studio 2022 Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) mit **Desktop development with C++**
- 🦀 [Rust](https://rustup.rs), [Git](https://git-scm.com) und Python
- 🟩 [CUDA Toolkit 12.6](https://developer.nvidia.com/cuda-toolkit-archive), **nicht 13**. Wähle *Custom* und nimm den Haken beim Treiber weg, wenn deiner neuer ist

Öffne dann **x64 Native Tools Command Prompt for VS 2022** aus dem Startmenü (nicht PowerShell):

```bat
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat

set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
set "CUDA_ROOT=%CUDA_PATH%"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "NVCC_APPEND_FLAGS=-allow-unsupported-compiler"
set "AMAF_PTX_ARCH=60"
set "CUDA_COMPUTE_CAP=70"
set "CUDARC_CUDA_VERSION=12060"

nvcc --version
cargo build --release -p amafloat-cli -p amafloat-engine
```

`nvcc --version` sollte 12.6 melden. Der erste Build dauert eine Weile, setz also schon mal Kaffee auf. ☕

> [!NOTE]
> 🧪 **Doppeltes Pionierland.** Weder dieser Build noch der Megakernel unter Windows + Pascal wurde bisher ausprobiert. Der Megakernel braucht einen *cooperative launch*, und wir wissen nicht, ob der Windows-Treiber ihn auf diesen Karten erlaubt. Wenn er sich weigert, [sag uns Bescheid](#report). Die [Vulkan-Engine](#vulkan) braucht ihn nicht.

> [!TIP]
> **Nimm diesen Build nur für Pascal.** Er läuft auch auf neueren Karten, nur langsamer: um etwa 5 % auf einer RTX 3050 (Qwen3-0.6B `--hz`) und 16–18 % mit `--spec`. Sie haben den [normalen Build](serving.md#2-build) verdient.

<details>
<summary><b>Kein Rust auf dem alten PC? Baue mit Docker auf einem anderen</b></summary>

```bash
scripts/build_colab.sh --pascal      # → target/colab-pascal/amafloat-<commit>-pascal.tar.gz
```

Kopiere das Archiv hinüber und entpacke es. Der alte PC braucht nur seinen Treiber und die CUDA-12-Bibliotheken, keinen Compiler.

</details>

<a id="opengl"></a>

## 🧟 Kein Vulkan, kein CUDA? OpenGL

Früher stand hier bei Fermi «Zeit für den Ruhestand». Dann hat eine **GT 730 2 GB** (GF108, ein Chip von 2010)
SmolLM2-135M in voller BF16-Präzision mit **18 tok/s** ausgeführt, mit dem offenen Treiber, der bei Linux dabei ist.

Die OpenGL-Engine braucht **Linux und OpenGL 4.3**. Kein Toolkit, kein proprietärer Treiber, kein Shader-Compiler:

```bash
cargo build --release -p amafloat-engine --no-default-features --features opengl --bin amafloat-run --bin amafloat-serve

hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir models/smollm2-135m
target/release/amafloat-run --backend opengl --model models/smollm2-135m --chat --prompt "Why is the sky blue?"
```

| GT 730 (GF108, 2 GB DDR3, nouveau), SmolLM2-135M-Instruct | Prompt | Generierung |
| :--- | ---: | ---: |
| Kurzer Chat (16 Tokens Eingabe) | 46 tok/s | **17.8 tok/s** |
| Langer Prompt (713 Tokens Eingabe) | 45 tok/s | **13.4 tok/s** |

**So liest man die Zahlen**

- 🐌 **Die Karte lief nicht einmal mit vollem Takt.** nouveau lässt sie bei 405 MHz statt 700, und wir haben das nicht geändert.
- 🧩 **Was läuft:** Llama-artige Modelle mit BF16-Gewichten (Llama, SmolLM2, Mistral, Qwen2, Qwen3), aus `.safetensors` oder
  `.amaf`, in `amafloat-run` und `amafloat-serve`.
- ⚖️ ***Ehrliche Grenze:*** Die Gewichte liegen **unkomprimiert** im VRAM. Hier gibt es kein `--hz`, `--kvz` und kein spekulatives Decoding:
  `.amaf` spart nur Plattenplatz. Auf allem, was Vulkan hat, nimm [Vulkan](#vulkan).
- 🎯 **Gegen die CPU geprüft:** Über 32 Schritte mit dem echten Modell weichen die Logits höchstens um 0.38 ab, und das wahrscheinlichste Token
  ändert sich nur, wo zwei fast gleichauf lagen. Dieselben Tests bestehen auf einer RTX 3050 und einer Intel UHD.

Mehrere GPUs? Wähle eine mit `--device N`. `AMAF_GL_PROFILE=1` zeigt, wo die Zeit bleibt.

<a id="report"></a>

## 🏁 Berichte über deine Karte: vier Befehle

```bash
pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

P="$(printf 'The history of computing began long before electronics. %.0s' {1..30})"
run() { target/release/amafloat-run --model models/qwen3-0.6b --ctx 1024 --max-tokens 100 --ignore-eos --prompt "$P" "$@"; }

nvidia-smi
run                        # 1️⃣ plain BF16
run --hz                   # 2️⃣ compressed weights
run --hz --spec            # 3️⃣ compressed + speculative decoding
AMAF_PREFILL=0 run --hz    # 4️⃣ the prompt token by token
```

<details>
<summary><b>🪟 Dasselbe unter Windows</b></summary>

Im Eingabeaufforderungsfenster, in dem du gebaut hast:

```bat
pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

set "P=The history of computing began long before electronics. People used tables, gears and looms to calculate. Then came relays, vacuum tubes and transistors, and every step made machines smaller and faster."
set "R=target\release\amafloat-run --model models/qwen3-0.6b --ctx 1024 --max-tokens 100 --ignore-eos"

nvidia-smi
%R% --prompt "%P%"
%R% --prompt "%P%" --hz
%R% --prompt "%P%" --hz --spec
set "AMAF_PREFILL=0"
%R% --prompt "%P%" --hz
```

</details>

- 🎯 **1, 2 und 3 geben denselben Text aus?** Das ist verlustfrei in Aktion, und deine GTX wandert von 🧪 zu ✅.
- 🔁 **4 weicht um ein oder zwei Wörter ab?** In Ordnung: Es addiert dieselben Zahlen in anderer Reihenfolge.
- 🚨 **Unsinn, oder zwei gleiche Läufe widersprechen sich?** Du hast einen echten Pascal-Fehler gefunden. Den wollen wir am allermeisten.

**[📬 Eröffne ein Issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose)** mit der ganzen Ausgabe, ob es geflogen oder abgestürzt ist. Beides bringt diese Seite voran.

<a id="troubleshooting"></a>

## 🛠️ Fehlerbehebung

<details>
<summary><b>Wenn etwas schiefgeht</b></summary>

| Meldung | Abhilfe |
| :--- | :--- |
| `... is sm_61, this build needs sm_75+` | Das ist der normale Build. Baue neu mit `AMAF_PTX_ARCH=60` und CUDA 12. |
| `nvcc cannot target sm_60, use a CUDA 12 toolkit` | `nvcc` stammt aus CUDA 13. Richte `CUDA_ROOT` auf ein CUDA-12-Toolkit. |
| `the NVIDIA driver is older than the CUDA toolkit` | Aktualisiere den Treiber (bis zur 580er-Reihe) oder nimm ein älteres CUDA 12. |
| `batched prefill off (...)` | Die Antworten bleiben korrekt, lange Prompts sind nur langsamer. Sag uns bitte Bescheid: Wir wollen wissen, ob Pascal das tut. |
| `--dflash` bricht mit einem cuBLAS-Fehler ab | Gleiche Ursache. `--spec` braucht es nicht. |
| `need ... shared bytes per block, device limit ...` | Das MLP dieses Modells ist in BF16 zu breit für die Karte. Probiere `--hz`: Es packt diese Eingabe auf den halben Platz. |
| `NOT_SUPPORTED` beim ersten Lauf unter Windows | Der Treiber erlaubt auf dieser Karte womöglich keine kooperativen Starts. Nimm [Vulkan](#vulkan) und melde es bitte. |
| `--engine candle` schlägt fehl | Erwartet, sie braucht `sm_70`. Die Standard-Engine ist ohnehin die schnelle. |

</details>

<a id="comfyui"></a>

## 🎨 ComfyUI auf einer GTX 10xx

Bilder auch: Die `amafloat-torch`-Wheels **ab 0.2.1** sind für `sm_60` kompiliert, ein einziges Wheel deckt also alles ab Pascal ab. PyTorch selbst muss deine Karte noch unterstützen, nimm also seinen CUDA-12.6-Build. Zu ComfyUI auf Pascal gibt es noch keinen Bericht.

👉 [Die Nodes installieren](comfyui.md#-install)

<a id="under-the-hood"></a>

## 🔬 Unter der Haube: was Pascal brauchte

- 🚦 **Eine neue Ampel.** Der Megakernel ist ein einziges langes GPU-Programm, dessen Blöcke nach jedem Schritt aufeinander warten. Neuere GPUs haben dafür spezielle Befehle; auf Pascal erledigen das Speicherbarrieren und ein atomarer Zähler.
- 🧠 **Caches, die nicht miteinander reden.** Auf Pascal bemerkt der L1-Cache eines Kerns nicht, was ein anderer Kern gerade geschrieben hat, ein Block konnte also unbemerkt einen alten Wert lesen und Unsinn antworten. Der Pascal-Build liest solche Daten aus dem gemeinsamen L2. Die Gewichte ändern sich nie, sie behalten also den schnellen Weg.
- 🧮 **Vertrauen ist gut, Kontrolle ist besser.** Die schnelle Prompt-Verarbeitung stützt sich auf ein BF16-Matrixprodukt von cuBLAS. Auf Pascal probiert die Engine zuerst ein winziges und prüft das Ergebnis; ist es falsch oder fehlt es, laufen Prompts Token für Token.
- 🤖 **Es bleibt funktionsfähig.** Die CI kompiliert und assembliert jeden Kernel für `sm_60`, eine Änderung für neue GPUs kann den Build für alte also nicht unbemerkt kaputt machen.

---

⬅️ [ComfyUI](comfyui.md) · [🌐 Alle Sprachen](../README.md) · [Versteckte Quantisierung](hidden-quantization.md) ➡️
