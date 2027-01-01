🌐 [English](../../../docs/modifications.md) · [Русский](../ru/modifications.md) · [简体中文](../zh-CN/modifications.md) · [日本語](../ja/modifications.md) · [한국어](../ko/modifications.md) · [Español](../es/modifications.md) · [Português (Brasil)](../pt-BR/modifications.md) · **Français** · [Deutsch](../de/modifications.md) · [Italiano](../it/modifications.md) · [Türkçe](../tr/modifications.md)

[Présentation](README.md) · [Ligne de commande](cli.md) · [Serveur](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Anciens GPU](older-gpus.md) · [Quantification cachée](hidden-quantization.md) · [Toute largeur de bits et 8 bits](varbit-and-8bit.md) · [Benchmarks des modèles](model-benchmarks.md) · [Benchmarks de la communauté](community-benchmarks.md)

> Ceci est une traduction. En cas d'écart avec l'[original anglais](../../modifications.md), l'original fait foi.

---

# 🧩 LoRA et autres modifications de modèles compressés

[Démarrage rapide](#quick-start) · [Ce qui est pris en charge](#what-is-supported) · [Fusion ou surcouche ?](#merge-or-overlay) · [Combiner](#combining) · [Résultats](#results) · [Python et Rust](#python-and-rust) · [Ce qui est refusé](#what-is-refused) · [Sous le capot](#under-the-hood)

Appliquez un LoRA, un DoRA ou une édition Heretic **directement à un modèle `.amaf`**. AmaFloat décode un tenseur à la fois, le
modifie en float32 sur le GPU, l'arrondit à son propre dtype et le recode. Le modèle n'est jamais décompressé en entier, les
fichiers d'origine sont seulement lus, et chaque poids que la modification ne touche pas garde ses bits exacts.

> [!TIP]
> **En une ligne :** `amafloat mod merge model/ new-model/ -m my-lora` écrit un nouveau modèle ;
> `amafloat mod overlay model/ my-overlay/ -m my-lora` garde le changement à côté, à la taille du LoRA.

<a id="quick-start"></a>

## 🚀 Démarrage rapide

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

Une modification s'écrit `[TYPE:]CHEMIN[@ÉCHELLE]`. Le chemin est un fichier ou un dossier comme ceux qu'enregistre PEFT.
L'échelle vaut 1 par défaut : la modification telle que publiée.

<a id="what-is-supported"></a>

## 📋 Ce qui est pris en charge

| Modification | Reconnue seule | Fichiers | Vérifiée contre |
| :--- | :---: | :--- | :--- |
| **LoRA** | oui | Noms de clés PEFT, diffusers, kohya / ComfyUI | PEFT 0.22 : mêmes bits |
| **rsLoRA** | oui (`use_rslora`) | PEFT | PEFT 0.22 : mêmes bits |
| **DoRA** | oui | PEFT (`lora_magnitude_vector`), `dora_scale` | PEFT 0.22 : BF16 mêmes bits, FP16 au plus 1 unité sur le dernier chiffre |
| **IA³** | oui | PEFT | PEFT 0.22 : mêmes bits |
| **Heretic** | oui | `edit_basis.safetensors` | Le `apply_edit_basis.py` de l'auteur sur Qwen4-35B-A3B ([résultats](#results)) |
| **Delta** | non : `delta:CHEMIN` | Tenseurs à ajouter, sous les noms du modèle (aussi `.diff`, `.diff_b`) | Arithmétique directe |
| **Replacement** | non : `replace:CHEMIN` | Nouvelles valeurs, sous les noms du modèle, tout dtype s'il est celui du modèle | Octet pour octet |

Toutes lisent les `.safetensors`, et aussi les fichiers `.amaf`.

- 🧱 **Couches :** linéaires, d'embedding et de convolution, `Conv1D` de GPT-2 (`fan_in_fan_out`), biais entraînés,
  `modules_to_save`, `rank_pattern` et `alpha_pattern`.
- 🧠 **MoE :** un adaptateur pour toute une pile d'experts (PEFT `target_parameters`), et un pour un seul expert
  (`experts.17.down_proj`), même si le modèle stocke tous les experts dans un tenseur ou fusionne leurs projections gate et up.
- 🖼️ **N'importe quel modèle :** ce sont les noms et les formes des tenseurs qui décident, pas l'architecture. Les modèles de
  texte correspondent à leurs versions multimodales (`model.layers…` et `model.language_model.layers…`), et les préfixes de
  diffusion sont connus.
- 🔢 **Dtypes :** poids BF16, FP16 et F32. Les poids quantifiés ne peuvent qu'être remplacés.

<a id="merge-or-overlay"></a>

## ⚖️ Fusion ou surcouche ?

| | Fusion (merge) | Surcouche (overlay) |
| :--- | :--- | :--- |
| Résultat | Un nouveau modèle `.amaf` | Un petit dossier avec les fichiers de la modification |
| Disque | Chaque shard contenant un tenseur modifié, en entier ; les autres sont des liens physiques | La taille des modifications |
| Inférence | Comme tout modèle | La même vitesse et les mêmes bits que le modèle fusionné |
| Chargement | Comme tout modèle | Les éditions sont calculées à chaque chargement |
| Fonctionne dans | Tout ce qui lit `.amaf` | `run`, `serve`, `benchmark` et `amafloat.AmafFile` |

> [!NOTE]
> **Liens physiques :** les shards inchangés sont le même fichier sur le disque sous deux noms. Supprimez librement l'un ou
> l'autre modèle ; ne modifiez pas les fichiers sur place. `--copy` fait des copies séparées.

> [!NOTE]
> **Experts sur le SSD** ([Qwen4 sur un portable](big-models-laptop.md#qwen4)) : la première exécution avec une surcouche écrit
> les experts modifiés dans `<fichier d'experts>.overlay`, une fois par surcouche et par échelle. La surcouche suivante remplace ce fichier.

Une surcouche se souvient du modèle pour lequel elle a été faite et en refuse un autre, même de même forme. Fusionnez une
surcouche avec `amafloat mod merge model/ out/ --overlay ./styled`.

<a id="combining"></a>

## 🔗 Combiner

Répétez `-m`. Les modifications s'appliquent **dans l'ordre donné**, chacune à ce que les précédentes ont laissé, et le résultat
est arrondi une seule fois à la fin.

```bash
amafloat mod merge ./model ./out -m heretic/edit_basis.safetensors -m ./style-lora@0.6 -m delta:fix.safetensors@-1
```

**Ce que signifie l'échelle :** un LoRA, un delta et les intensités d'une édition Heretic sont multipliés par elle. Les facteurs
IA³ vont de 1 à leur valeur. Pour DoRA et replacement, c'est la part du chemin de l'ancien poids vers le nouveau. À 0 rien ne change.

<a id="results"></a>

## 📊 Résultats

**Qwen4-35B-A3B Heretic**, sur un portable avec RTX 3050 4 GB, 16 GB de RAM et un SSD NVMe : 52 tenseurs sur 1466 changent,
14.4 GB de poids BF16 dans 17 shards sur 33.

| | Fusion | Surcouche |
| :--- | ---: | ---: |
| Temps de création | 68.9 s (dont 19.9 s à relire le résultat) | moins de 0.1 s |
| Nouvelles données sur disque | 37 GB : 17 shards écrits en entier, dont 9.7 GB modifiés ; 16 sont des liens physiques | 0.7 MB, et 9.8 GB d'experts modifiés quand ils sont lus depuis le SSD |
| Pic de RAM (anonyme) | 1.1 GB | – |
| VRAM pour l'édition | 384 MiB | 384 MiB |
| Chargement avec experts sur SSD | – | 46 s, la première fois 89 s ; le modèle de base 34 s |
| Décodage avec experts sur SSD | – | 6.97 et 6.99 tok/s ; le modèle de base 6.88 et 6.94 |

**Face au script de l'auteur** sur trois shards (1.23 milliard de poids modifiés) : 99.967 % des valeurs BF16 sont identiques.
Le reste est de l'arrondi :

| Comparé à l'arithmétique exacte (float64), un échantillon des experts d'une couche | Valeurs arrondies de l'autre côté |
| :--- | ---: |
| **AmaFloat, CPU et CUDA** | **0.0013 %** |
| `apply_edit_basis.py` sur CUDA | 0.0051 % |
| `apply_edit_basis.py` sur CPU | 0.0338 % |

**Lire les chiffres**

- 🎯 **Le script ne reproduit pas non plus ses propres bits :** ses résultats CPU et CUDA diffèrent sur 0.035 % des valeurs.
- 🔒 **Rien d'autre ne bouge.** Les 1414 autres tenseurs gardent leurs octets codés, et les fichiers sources ont été comparés avant et après.
- ⚡ **L'édition elle-même tourne à 1.4 GB/s** sur la RTX 3050. La moitié d'une fusion consiste à coder et écrire les nouveaux poids.
- 🚀 **Aucun coût à l'inférence :** une surcouche change les poids au chargement, les noyaux tournent comme avant. Sur des modèles
  synthétiques de six familles, les logits d'une surcouche égalent bit pour bit ceux du modèle fusionné.

<a id="python-and-rust"></a>

## 🐍 Python et Rust

```python
import amafloat   # amafloat-torch

amafloat.merge("model-amaf", "styled", [("style-lora", 0.8), "delta:fix.safetensors"])

amafloat.create_overlay("model-amaf", "overlay", ["style-lora@0.8"])
f = amafloat.AmafFile("model-amaf/model.amaf", overlay="overlay")
f.tensor("model.norm.weight")          # decoded, with the overlay applied
```

Pour un seul shard d'un grand modèle, passez `model=<dossier>` : les modifications sont vérifiées contre tous ses tenseurs.
Pour changer les LoRA d'un pipeline de diffusion en cours, utilisez [`amafloat.load_lora`](diffusion.md).

```rust
use amafloat_mods::{Device, Executor, Limits, MergeOptions, ModSpec, Model, Plan, Registry, merge};

let model = Model::open("model-amaf".as_ref())?;
let plan = Plan::new(&model.space, &[ModSpec::new("style-lora").scale(0.8)], &Registry::default())?;
let exec = Executor::new(Device::Auto, Limits::default())?;
merge(&model, &plan, "styled".as_ref(), &exec, &MergeOptions::default(), |line| println!("{line}"))?;
```

**Un format à vous** implémente `Format` : il lit son fichier et décrit le changement en quelques opérations (ajouter un produit
de rang faible, projeter, conserver ou fixer des normes, mettre des lignes à l'échelle, ajouter, remplacer, mélanger), ou apporte
sa propre opération. Passez-le avec `Registry::default().with(MyFormat)`. Le codec et le code GPU ne changent pas.

<a id="what-is-refused"></a>

## 🚫 Ce qui est refusé

Rien n'est ignoré en silence. AmaFloat s'arrête, nomme les tenseurs et ne laisse aucune sortie partielle quand :

- une clé du fichier n'a pas de place dans le modèle, ou peut désigner plusieurs tenseurs ;
- une forme, un rang ou un champ de configuration ne convient pas ;
- un poids deviendrait infini ou NaN ;
- le disque n'a pas la place pour le résultat.

Non pris en charge : LoHa, LoKr, OFT, VeRA, trainable tokens, LoCon avec tenseur intermédiaire, adaptateurs initialisés avec
PiSSA, OLoRA, CorDA, LoftQ ou LoRA-GA (ils changent aussi les poids de base), réplication de couches et fichiers pickle
(`adapter_model.bin`). Une surcouche ne peut pas modifier la table d'embeddings par couche de Gemma 4, lue ligne par ligne depuis
son fichier : fusionnez.

> [!IMPORTANT]
> Un adaptateur n'enregistre pas les poids sur lesquels il a été entraîné. Les noms, les formes et la configuration sont vérifiés,
> et le nom du modèle de base est affiché, mais un LoRA destiné à un autre fine-tune de la même architecture convient aussi.

<a id="under-the-hood"></a>

## 🔍 Sous le capot

- **La fusion** copie tels quels les octets codés des tenseurs inchangés, dans un fichier qui ne reçoit son nom qu'une fois
  complet, puis relit le résultat : les tenseurs modifiés doivent décoder ce qui a été calculé, les autres doivent être les mêmes
  octets. `--no-verify` saute cette étape.
- **Mémoire :** un tenseur est édité par blocs qui tiennent dans la VRAM libre (`--vram` fixe une limite). Sans build CUDA, sans
  GPU ou sans assez de VRAM, le CPU fait le même travail (`--device cpu`).
- **CPU et CUDA donnent les mêmes bits.** L'ordre et la précision de chaque somme sont fixés, donc une fusion sur une machine
  égale une surcouche sur une autre.
- **CUDA** demande une compilation depuis les sources : `cargo build --release -p amafloat-cli --features cuda`. Les wheels `amafloat` éditent sur CPU, `amafloat-torch` sur les deux.
- `python scripts/verify_mods.py` refait la comparaison avec PEFT.
