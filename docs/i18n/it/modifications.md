🌐 [English](../../../docs/modifications.md) · [Русский](../ru/modifications.md) · [简体中文](../zh-CN/modifications.md) · [日本語](../ja/modifications.md) · [한국어](../ko/modifications.md) · [Español](../es/modifications.md) · [Português (Brasil)](../pt-BR/modifications.md) · [Français](../fr/modifications.md) · [Deutsch](../de/modifications.md) · **Italiano** · [Türkçe](../tr/modifications.md)

[Panoramica](README.md) · [Riga di comando](cli.md) · [Server](serving.md) · [Diffusione](diffusion.md) · [ComfyUI](comfyui.md) · [GPU più vecchie](older-gpus.md) · [Quantizzazione nascosta](hidden-quantization.md) · [Qualsiasi larghezza di bit e 8 bit](varbit-and-8bit.md) · [Benchmark dei modelli](model-benchmarks.md) · [Benchmark della comunità](community-benchmarks.md)

> Questa è una traduzione. Se differisce dall'[originale inglese](../../modifications.md), vale l'originale.

---

# 🧩 LoRA e altre modifiche di modelli compressi

[Avvio rapido](#quick-start) · [Cosa è supportato](#what-is-supported) · [Unione o sovrapposizione?](#merge-or-overlay) · [Combinare](#combining) · [Risultati](#results) · [Python e Rust](#python-and-rust) · [Cosa viene rifiutato](#what-is-refused) · [Dietro le quinte](#under-the-hood)

Applica un LoRA, un DoRA o una modifica Heretic **direttamente a un modello `.amaf`**. AmaFloat decodifica un tensore alla volta,
lo modifica in float32 sulla GPU, lo arrotonda al suo dtype e lo ricodifica. Il modello non viene mai spacchettato, i file
originali vengono solo letti, e ogni peso che la modifica non tocca mantiene i suoi bit esatti.

> [!TIP]
> **In una riga:** `amafloat mod merge model/ new-model/ -m my-lora` scrive un nuovo modello;
> `amafloat mod overlay model/ my-overlay/ -m my-lora` tiene la modifica accanto, grande quanto il LoRA.

<a id="quick-start"></a>

## 🚀 Avvio rapido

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

Una modifica si scrive `[TIPO:]PERCORSO[@SCALA]`. Il percorso è un file o una cartella come quelle salvate da PEFT. La scala è 1
di base: la modifica così com'è pubblicata.

<a id="what-is-supported"></a>

## 📋 Cosa è supportato

| Modifica | Riconosciuta da sola | File | Verificata contro |
| :--- | :---: | :--- | :--- |
| **LoRA** | sì | Nomi delle chiavi di PEFT, diffusers, kohya / ComfyUI | PEFT 0.22: stessi bit |
| **rsLoRA** | sì (`use_rslora`) | PEFT | PEFT 0.22: stessi bit |
| **DoRA** | sì | PEFT (`lora_magnitude_vector`), `dora_scale` | PEFT 0.22: BF16 stessi bit, FP16 al massimo 1 unità sull'ultima cifra |
| **IA³** | sì | PEFT | PEFT 0.22: stessi bit |
| **Heretic** | sì | `edit_basis.safetensors` | Il `apply_edit_basis.py` dell'autore su Qwen4-35B-A3B ([risultati](#results)) |
| **Delta** | no: `delta:PERCORSO` | Tensori da sommare, con i nomi del modello (anche `.diff`, `.diff_b`) | Aritmetica diretta |
| **Replacement** | no: `replace:PERCORSO` | Nuovi valori, con i nomi del modello, qualsiasi dtype se è quello del modello | Byte per byte |

Tutte leggono `.safetensors`, e anche file `.amaf`.

- 🧱 **Layer:** lineari, di embedding e di convoluzione, `Conv1D` di GPT-2 (`fan_in_fan_out`), bias addestrati,
  `modules_to_save`, `rank_pattern` e `alpha_pattern`.
- 🧠 **MoE:** un adapter per l'intera pila di esperti (PEFT `target_parameters`) e uno per un singolo esperto
  (`experts.17.down_proj`), anche se il modello tiene tutti gli esperti in un tensore o ne fonde le proiezioni gate e up.
- 🖼️ **Qualsiasi modello:** decidono nomi e forme dei tensori, non l'architettura. I modelli di testo corrispondono alle loro
  versioni multimodali (`model.layers…` e `model.language_model.layers…`), e i prefissi di diffusione sono noti.
- 🔢 **Dtype:** pesi BF16, FP16 e F32. I pesi quantizzati si possono solo sostituire.

<a id="merge-or-overlay"></a>

## ⚖️ Unione o sovrapposizione?

| | Unione (merge) | Sovrapposizione (overlay) |
| :--- | :--- | :--- |
| Risultato | Un nuovo modello `.amaf` | Una piccola cartella con i file della modifica |
| Disco | Ogni shard con un tensore cambiato, per intero; gli altri sono hard link | La dimensione delle modifiche |
| Inferenza | Come ogni modello | La stessa velocità e gli stessi bit del modello unito |
| Caricamento | Come ogni modello | Le modifiche si calcolano a ogni caricamento |
| Funziona in | Tutto ciò che legge `.amaf` | `run`, `serve`, `benchmark` e `amafloat.AmafFile` |

> [!NOTE]
> **Hard link:** gli shard senza cambiamenti sono lo stesso file su disco con due nomi. Cancella pure uno dei due modelli; non
> modificare i file sul posto. `--copy` fa copie separate.

> [!NOTE]
> **Esperti dall'SSD** ([Qwen4 su un portatile](big-models-laptop.md#qwen4)): la prima esecuzione con una sovrapposizione scrive
> gli esperti cambiati in `<file degli esperti>.overlay`, una volta per sovrapposizione e scala. La sovrapposizione successiva
> sostituisce quel file.

Una sovrapposizione ricorda per quale modello è stata fatta e ne rifiuta un altro, anche con la stessa forma. Si unisce con
`amafloat mod merge model/ out/ --overlay ./styled`.

<a id="combining"></a>

## 🔗 Combinare

Ripeti `-m`. Le modifiche si applicano **nell'ordine dato**, ciascuna a ciò che hanno lasciato le precedenti, e il risultato si
arrotonda una sola volta alla fine.

```bash
amafloat mod merge ./model ./out -m heretic/edit_basis.safetensors -m ./style-lora@0.6 -m delta:fix.safetensors@-1
```

**Cosa significa la scala:** un LoRA, un delta e le intensità di una modifica Heretic sono moltiplicati per essa. I fattori IA³
vanno da 1 al loro valore. Per DoRA e replacement è la quota del percorso dal peso vecchio a quello nuovo. A 0 non cambia nulla.

<a id="results"></a>

## 📊 Risultati

**Qwen4-35B-A3B Heretic**, su un portatile con RTX 3050 4 GB, 16 GB di RAM e SSD NVMe: cambiano 52 tensori su 1466, 14.4 GB di
pesi BF16 in 17 shard su 33.

| | Unione | Sovrapposizione |
| :--- | ---: | ---: |
| Tempo di creazione | 68.9 s (di cui 19.9 s per rileggere il risultato) | meno di 0.1 s |
| Nuovi dati su disco | 37 GB: 17 shard scritti per intero, di cui 9.7 GB cambiati; 16 sono hard link | 0.7 MB, e 9.8 GB di esperti cambiati quando si leggono dall'SSD |
| Picco di RAM (anonima) | 1.1 GB | – |
| VRAM per la modifica | 384 MiB | 384 MiB |
| Caricamento con esperti su SSD | – | 46 s, la prima volta 89 s; il modello base 34 s |
| Decodifica con esperti su SSD | – | 6.97 e 6.99 tok/s; il modello base 6.88 e 6.94 |

**Contro lo script dell'autore** su tre shard (1.23 miliardi di pesi cambiati): il 99.967 % dei valori BF16 è uguale. Il resto è
arrotondamento:

| Rispetto all'aritmetica esatta (float64), un campione degli esperti di un layer | Valori arrotondati dall'altra parte |
| :--- | ---: |
| **AmaFloat, CPU e CUDA** | **0.0013 %** |
| `apply_edit_basis.py` su CUDA | 0.0051 % |
| `apply_edit_basis.py` su CPU | 0.0338 % |

**Leggere i numeri**

- 🎯 **Nemmeno lo script ripete i propri bit:** i suoi risultati su CPU e CUDA differiscono nello 0.035 % dei valori.
- 🔒 **Nient'altro si muove.** Gli altri 1414 tensori conservano i byte codificati, e i file sorgente sono stati confrontati prima e dopo.
- ⚡ **La modifica in sé gira a 1.4 GB/s** sulla RTX 3050. Metà di un'unione è codificare e scrivere i nuovi pesi.
- 🚀 **Nessun costo in inferenza:** una sovrapposizione cambia i pesi al caricamento, quindi i kernel girano come prima. Su modelli
  sintetici di sei famiglie i logits di una sovrapposizione sono uguali bit per bit a quelli del modello unito.

<a id="python-and-rust"></a>

## 🐍 Python e Rust

```python
import amafloat   # amafloat-torch

amafloat.merge("model-amaf", "styled", [("style-lora", 0.8), "delta:fix.safetensors"])

amafloat.create_overlay("model-amaf", "overlay", ["style-lora@0.8"])
f = amafloat.AmafFile("model-amaf/model.amaf", overlay="overlay")
f.tensor("model.norm.weight")          # decoded, with the overlay applied
```

Per un solo shard di un modello grande passa `model=<cartella>`: le modifiche sono verificate contro tutti i suoi tensori.
Per cambiare i LoRA di una pipeline di diffusione in esecuzione, usa [`amafloat.load_lora`](diffusion.md).

```rust
use amafloat_mods::{Device, Executor, Limits, MergeOptions, ModSpec, Model, Plan, Registry, merge};

let model = Model::open("model-amaf".as_ref())?;
let plan = Plan::new(&model.space, &[ModSpec::new("style-lora").scale(0.8)], &Registry::default())?;
let exec = Executor::new(Device::Auto, Limits::default())?;
merge(&model, &plan, "styled".as_ref(), &exec, &MergeOptions::default(), |line| println!("{line}"))?;
```

**Un formato tuo** implementa `Format`: legge il proprio file e descrive il cambiamento in poche operazioni (sommare un prodotto
a basso rango, proiettare, mantenere o impostare norme, scalare righe, sommare, sostituire, miscelare), oppure porta
un'operazione propria. Passalo con `Registry::default().with(MyFormat)`. Il codec e il codice GPU non cambiano.

<a id="what-is-refused"></a>

## 🚫 Cosa viene rifiutato

Nulla viene saltato in silenzio. AmaFloat si ferma, nomina i tensori e non lascia output parziale quando:

- una chiave del file non ha posto nel modello, o può indicare più tensori;
- una forma, un rango o un campo di configurazione non va bene;
- un peso diventerebbe infinito o NaN;
- il disco non ha spazio per il risultato.

Non supportati: LoHa, LoKr, OFT, VeRA, trainable tokens, LoCon con tensore intermedio, adapter inizializzati con PiSSA, OLoRA,
CorDA, LoftQ o LoRA-GA (cambiano anche i pesi base), replica dei layer e file pickle (`adapter_model.bin`). Una sovrapposizione
non può cambiare la tabella di embedding per layer di Gemma 4, letta dal file riga per riga: usa l'unione.

> [!IMPORTANT]
> Un adapter non registra i pesi su cui è stato addestrato. Nomi, forme e configurazione vengono controllati e il nome del modello
> base viene mostrato, ma anche un LoRA per un altro fine-tune della stessa architettura si adatta.

<a id="under-the-hood"></a>

## 🔍 Dietro le quinte

- **L'unione** copia così come sono i byte codificati dei tensori invariati, in un file che riceve il nome solo quando è completo,
  poi rilegge il risultato: i tensori cambiati devono decodificare in ciò che è stato calcolato, gli altri devono essere gli
  stessi byte. `--no-verify` salta questo passo.
- **Memoria:** un tensore viene modificato a blocchi che stanno nella VRAM libera (`--vram` fissa un limite). Senza build CUDA,
  senza GPU o senza abbastanza VRAM la CPU fa lo stesso lavoro (`--device cpu`).
- **CPU e CUDA danno gli stessi bit.** Ordine e precisione di ogni somma sono fissati, quindi un'unione su una macchina equivale a
  una sovrapposizione su un'altra.
- **CUDA** richiede la compilazione dai sorgenti: `cargo build --release -p amafloat-cli --features cuda`. I wheel `amafloat` modificano su CPU, `amafloat-torch` su entrambi.
- `python scripts/verify_mods.py` ripete il confronto con PEFT.
