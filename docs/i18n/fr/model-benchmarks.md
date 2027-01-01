🌐 [English](../../../docs/model-benchmarks.md) · [Русский](../ru/model-benchmarks.md) · [简体中文](../zh-CN/model-benchmarks.md) · [日本語](../ja/model-benchmarks.md) · [한국어](../ko/model-benchmarks.md) · [Español](../es/model-benchmarks.md) · [Português (Brasil)](../pt-BR/model-benchmarks.md) · **Français** · [Deutsch](../de/model-benchmarks.md) · [Italiano](../it/model-benchmarks.md) · [Türkçe](../tr/model-benchmarks.md)

[Présentation](README.md) · [Ligne de commande](cli.md) · [Serveur](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Anciens GPU](older-gpus.md) · [Quantification cachée](hidden-quantization.md) · [Toute largeur de bits et 8 bits](varbit-and-8bit.md) · **Benchmarks des modèles** · [Benchmarks de la communauté](community-benchmarks.md)

> Cette page est une traduction. En cas de différence avec l'[original anglais](../../model-benchmarks.md), c'est l'original qui fait foi.

---

# 📊 Benchmarks des modèles

Le mégakernel autonome (`amafloat-run`) fait tourner chaque modèle ci-dessous de trois façons, à partir des mêmes poids. Ce sont des résultats mesurés pour ces modèles et ces GPU, pas une promesse générale d'accélération.

[RTX 3050](#rtx-3050) · [Spéculatif et MTP](#speculative-decoding) · [Gemma 4 dans 4 GB](#gemma-4-e2b-in-4-gb) · [T4](#t4) · [Nanbeige4.3-3B](#nanbeige43-3b-looped-layers) · [Phi-4-mini / Phi-3.5-mini](#phi-4-mini-and-phi-35-mini) · [Qwen4-35B-A3B](#qwen4-35b-a3b-routed-experts-in-host-ram) · [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b-full-precision-in-48-gb) · [Dory 2.0 4B](#dory-20-4b-four-loops-on-a-t4) · [Taille sur disque](#size-on-disk) · [Qualité](#quality) · [Méthodologie](#methodology) · [Reproduire](#reproduce)

## ⚙️ Trois façons de faire tourner les mêmes poids

| Variante | Commande | Sur disque | In VRAM |
| :--- | :--- | :--- | :--- |
| **safetensors → BF16** | `amafloat-run --model DIR` | checkpoint d'origine | BF16 |
| **`.amaf` → BF16** | `--weights model.amaf` | ~67 % | BF16, décodé au chargement |
| **`.amaf` → `--hz`** | `--weights model.amaf --hz` | ~67 % | Codé en Huffman, décodé à l'intérieur des GEMV |

<a id="rtx-3050"></a>

## 💻 RTX 3050 Laptop · 4 GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-3050-benchmarks-dark.svg">
  <img src="../../assets/rtx-3050-benchmarks-light.svg" alt="RTX 3050 : VRAM totale et vitesse de décodage, BF16 contre AmaFloat --hz, pour SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B, LFM3-1.7B et Gemma-4-E2B-it" width="900">
</picture>

| Modèle | Variante | Chargement | VRAM (totale) | Poids GEMV | Décodage, tok/s | contre BF16 | PPL | Logits par rapport à BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **SmolLM2-360M** | safetensors → BF16 | 0.54 s | 936 MiB | 690 MiB | 195.5 (195.2–195.6) | — | 9.1807 | — |
| | `.amaf` → BF16 | 0.73 s | 936 MiB | 690 MiB | 195.1 (194.7–195.6) | −0.2 % | — | identiques |
| | `.amaf` → `--hz` | 1.03 s | **744 MiB** | 510 MiB | **201.9** (201.2–202.6) | +3.3 % | 9.1807 | identiques |
| **Qwen2.5-0.5B** | safetensors → BF16 | 0.65 s | 1064 MiB | 942 MiB | 153.0 (152.9–153.0) | — | 8.6705 | — |
| | `.amaf` → BF16 | 0.92 s | 1064 MiB | 942 MiB | 152.9 (152.8–153.0) | −0.1 % | — | identiques |
| | `.amaf` → `--hz` | 1.26 s | **776 MiB** | 649 MiB | **174.3** (173.8–174.6) | +13.9 % | 8.6705 | identiques |
| **Qwen3-0.6B** | safetensors → BF16 | 0.86 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | — | 12.5496 | — |
| | `.amaf` → BF16 | 1.10 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | 0.0 % | — | identiques |
| | `.amaf` → `--hz` | 1.51 s | **1320 MiB** | 786 MiB | **147.1** (146.8–147.4) | +15.9 % | 12.5496 | identiques |
| **Qwen3.5-0.8B** | safetensors → BF16 | 1.00 s | 1640 MiB | 1434 MiB | 101.9 (101.8–101.9) | — | 10.8164 | — |
| | `.amaf` → BF16 | 1.38 s | 1640 MiB | 1434 MiB | 101.9 (101.9–102.0) | 0.0 % | — | identiques |
| | `.amaf` → `--hz` | 1.85 s | **1192 MiB** | 989 MiB | **121.3** (120.9–121.7) | +19.0 % | 10.8164 | identiques |
| **LFM3-1.7B** | safetensors → BF16 | 2.39 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | — | 9.6590 | — |
| | `.amaf` → BF16 | 3.12 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | 0.0 % | — | identiques |
| | `.amaf` → `--hz` | 3.89 s | **2440 MiB** | 2250 MiB | **58.2** (57.8–58.6) | +23.3 % | 9.6590 | identiques |
| **Gemma-4-E2B-it** | safetensors → BF16 | — | ne tient pas | 4384 MiB | — | — | — | — |
| | `.amaf` → BF16 | — | ne tient pas | 4384 MiB | — | — | — | — |
| | `.amaf` → `--hz` | 7.47 s | **3144 MiB** | 2925 MiB | **42.5** (42.4–42.6) | — | 62.23 | [voir Qualité](#quality) |

Les *poids GEMV* sont les matrices que le mégakernel lit à chaque token (couches, plus l'embedding / `lm_head`). La *VRAM (totale)* ajoute le cache KV (4096 tokens pour les modèles de type Llama), les activations et le contexte CUDA. Le décodage est la moyenne de 3 tours, min–max entre parenthèses.

**Lire les chiffres**

- 💾 **`.amaf` → BF16 n'économise que le disque**, environ 33 %. Après le chargement, l'exécution est la même que depuis safetensors : même VRAM, même vitesse. Le chargement est 0.2–0.7 s plus lent que depuis un fichier safetensors en cache : les poids sont décodés à 1–4 GB/s sur le CPU.
- ⚡ **`.amaf` → `--hz` économise aussi la VRAM** : 192–1056 MiB, les poids GEMV rétrécissent de 26–32 %. Le décodage accélère parce que chaque token lit moins d'octets, et le gain croît avec la taille du modèle : +3 % sur SmolLM2-360M, +14 % sur Qwen2.5-0.5B, +16 % sur Qwen3-0.6B, +19 % sur Qwen3.5-0.8B, **+23 % sur LFM3-1.7B**. Le chargement est 0.5–1.5 s plus lent : les matrices sont réencodées dans la disposition GEMV.
- 🐢 **SmolLM2-360M gagne le moins** : ses GEMV sont courts, donc les coûts fixes (barrières, attention, normes) dominent l'étape.
- 🆕 **Mesuré sur le moteur actuel** (2026-12-18, `fad432e`) : disposition HZ2 par défaut (flux avant/arrière appariés, hauteurs par paire, indications de prefetch `L2::128B`) et le travail sur les noyaux depuis la première suite. Face à cette exécution (HZ v1), `--hz` est 3–7 % plus rapide sur chaque modèle (Qwen3.5-0.8B `117.7 → 121.3`, LFM3-1.7B `56.4 → 58.2`, Qwen2.5-0.5B `163.2 → 174.3 tok/s`), BF16 a bougé de 0–2 %, les poids GEMV `--hz` sont ~2 % plus petits, et Gemma-4-E2B-it se charge en 7.5 s au lieu de 11 s.

<a id="speculative-decoding"></a>

### ⚡ Décodage spéculatif (`--spec` / `--mtp`) sur RTX 3050

Le mégakernel CUDA prend en charge la vérification de T tokens (`SPEC_T = 4`, BF16, `--hz`, `--kvz` et split-K) avec une **sortie gloutonne identique à l'octet près** au décodage ordinaire : `--spec` ébauche par recherche dans le prompt à partir du contexte sur tous les modèles pris en charge sauf Dory 2.0, et `--mtp` (Qwen3.5 et SenseNova-Loop, implique `--spec`, pas avec `--kvz`) ébauche avec la tête `mtp.*` intégrée au modèle.

| Modèle et mode | Charge | Ordinaire | Spéculatif | Gain |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | Modification de code | 127 tok/s | **226 tok/s** | ×1.78 |
| **Qwen3-0.6B** (`BF16 --spec`) | Liste répétée | 127 tok/s | **345 tok/s** | ×2.71 |
| **Qwen3-0.6B** (`--hz --spec`) | Modification de code / Liste répétée | 147 / 149 tok/s | **194 / 304 tok/s** | ×1.33 / ×2.03 |
| **Qwen3.5-0.8B** (`BF16 --spec`) | Modification de code | 102 tok/s | **277 tok/s** | ×2.72 |
| **Qwen3.5-0.8B** (`--hz --spec`) | Modification de code | 121 tok/s | **246 tok/s** | ×2.04 |
| **Qwen3.5-0.8B** (`BF16 --mtp`, 400 tok) | Récit / Résumé / Code / Modification de code | 102 tok/s | **129 / 133 / 189 / 253 tok/s** | ×1.27 – ×2.49 |
| **Qwen3.5-0.8B** (`--hz --mtp`, 400 tok) | Récit / Résumé / Code / Modification de code | 121 tok/s | 116 / 121 / **171 / 229 tok/s** | jusqu'à ×1.90 |

Glouton, `--chat`, jusqu'à 400 tokens, moyenne de 3 tours ordinaires / spéculatifs entrelacés ; la sortie est identique à l'octet près à chaque tour. Avec `--hz`, l'étape de vérification est limitée par l'ALU, donc les brouillons rapportent moins sur de la prose. Le modèle de brouillon DFlash 2 (`--dflash`) est mesuré sur la T4 : [Nanbeige4.3-3B avec DFlash 2](#nanbeige-dflash2).

<a id="gemma-4-e2b-in-4-gb"></a>

### 💎 Gemma 4 E2B dans 4 GB

"E2B" compte les paramètres *effectifs*, environ 2 B par token. Le décodeur de texte en contient environ 4.7 B :

| Partie | Paramètres | BF16 | AmaFloat `--hz` |
| :--- | ---: | ---: | ---: |
| 35 couches du décodeur | ~1.9 B | 3590 MiB | |
| Embedding (262144 × 1536, `lm_head` lié) | ~0.4 B | 768 MiB | |
| Projection d'entrée par couche | ~14 M | 26 MiB | |
| **Poids GEMV lus à chaque token (VRAM)** | | **4384 MiB** | **2925 MiB** |
| Table d'embedding par couche (une ligne par token) | ~2.35 B | 4.7 GB, RAM épinglée de l'hôte | idem |
| **VRAM totale** | | **ne tient pas dans 4 GB** | **3144 MiB** (≈ 600 MiB libres) |

La table d'embedding par couche est lue par PCIe à raison d'une ligne de 17.5 KB par token, elle reste donc dans la RAM de l'hôte dans les deux cas. Même sans elle, BF16 dépasse la carte de 4 GB avant tout cache KV ou activation. Avec `--hz`, les mêmes poids tiennent avec de la marge et décodent à **42.5 tok/s**.

<a id="t4"></a>

## 🖥️ Tesla T4 · 16 GB : des modèles 7–9B qui ne tiennent qu'avec AmaFloat

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/t4-benchmarks-dark.svg">
  <img src="../../assets/t4-benchmarks-light.svg" alt="Tesla T4 : VRAM totale et vitesse de décodage avec AmaFloat --hz pour Qwen2.5-7B, Qwen3-8B et Qwen3.5-9B ; BF16 manque de mémoire" width="900">
</picture>

| Modèle | Poids GEMV BF16 | BF16 | Poids GEMV `--hz` | VRAM `--hz` (totale) | Décodage `--hz`, tok/s | PPL (`--hz`) |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| **Qwen2.5-7B-Instruct** | 14525 MiB | **ne tient pas** | 9990 MiB | **10344 MiB** | **16.7** (16.5–16.9) | 5.6715 |
| **Qwen3-8B** | ~15620 MiB | **ne tient pas** (mémoire insuffisante) | 10834 MiB | **11528 MiB** | **15.4** (15.35–15.36) | 6.9200 |
| **Qwen3.5-9B** | ~17076 MiB | **ne tient pas** (mémoire insuffisante) | 11681 MiB | **12104 MiB** | **15.2** (une exécution) | 5.5244 |
| **SenseNova-Loop-9B** ³ | ~17076 MiB | **ne tient pas** | 11549 MiB | **12754 MiB** | **8.3** (une exécution) | — |

Les tailles GEMV BF16 marquées ~ sont calculées à partir des formes : l'exécution BF16 s'arrête avant de les afficher.

³ [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) exécute deux fois 24 de ses 32 couches, donc un token demande 56 passes de couche, et sa VRAM inclut un cache KV par passe (448 MiB). 250 tokens ; mesuré sur la compilation juste avant le changement de répartition de `--kvz` du [journal des modifications](../../../CHANGELOG.md). Avec `--mtp` (13556 MiB), le texte est le même. Face au code `transformers` du modèle (BF16), le moteur choisit le même token glouton à 64 étapes sur 64. `--kvz` prend 347 MiB au lieu de 448 MiB, avec des logits identiques au bit près sur 100 tokens.

- ⏱️ **Le chargement prend 130–150 s** sur la VM T4 : les poids sont réencodés dans la disposition GEMV sur 2 cœurs CPU. La RAM de l'hôte culmine à 7–8 GB : les tenseurs sont lus directement dans le `.safetensors` mappé, ou décodés un par un depuis le `.amaf`, donc un modèle plus grand que la RAM se charge quand même.
- 🐢 **Là où BF16 tient, `--hz` est environ 10 % plus lent sur une T4** (Qwen3-0.6B : 171 → 153 tok/s ; Qwen3.5-0.8B : 144 → 132). La T4 a peu de calcul par octet de bande passante, donc c'est le décodage du flux Huffman, et non la lecture de la mémoire, qui devient la limite. Sur la RTX 3050, les mêmes noyaux sont 3–23 % plus rapides que BF16. Sur une T4, le gain est la mémoire : des modèles 7–9B qui ne tiendraient pas autrement.

<a id="nanbeige43-3b-looped-layers"></a>

### 🔁 Nanbeige4.3-3B : couches en boucle

[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) exécute ses 22 couches Llama **deux fois par token** (`num_loops: 2`) : les mêmes poids, un cache KV par passe, la norme finale appliquée au résidu entre les passes. Chaque token parcourt les couches deux fois, donc il lit par token à peu près autant qu'un modèle 6–7B.

| Variante | Chargement | VRAM (totale) | Poids GEMV | Décodage, tok/s | contre BF16 | PPL | Logits par rapport à BF16 |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16 | 43.1 s | 8914 MiB | 7953 MiB | 18.7 (18.70–18.73) | — | 21.5205 | — |
| `.amaf` → BF16 | 41.3 s | 8914 MiB | 7953 MiB | 18.7 (18.69–18.70) | −0.1 % | — | identiques |
| `.amaf` → `--hz` | 76.9 s | **6706 MiB** | 5487 MiB | 15.0 (15.00–15.04) | −19.8 % | 21.5205 | identiques |

- 💾 **`--hz` économise 2.2 GB de VRAM** (poids GEMV −31 %). Le décodage est 20 % plus lent sur la T4 : chaque poids est décodé deux fois par token, et la T4 est limitée par le calcul sur le flux Huffman (voir ci-dessus). Sur les GPU avec plus de calcul par octet, les mêmes noyaux battent BF16 sur d'autres modèles (RTX 3050 : +3–23 %) ; ce modèle 3B ne tient pas dans 4 GB même avec `--hz` (6.7 GB), il n'a donc été mesuré que sur la T4.
- 🧾 **`transformers` sur la même T4** (BF16, attention eager) : les mêmes 5 tokens suivants les plus probables pour le prompt par défaut (le 4e et le 5e inversés), logits à moins de 0.83 (moyenne 0.19) pour un logit maximal de 26.9, perplexité 21.5536 contre 21.5205 sur les mêmes 1023 tokens (NLL −0.05 %), après 44 passes de couche avec un ordre de sommation différent. Sur un petit Nanbeige aléatoire (3 couches × 2 boucles), le mégakernel est aussi proche du modèle `fp32` que le BF16 de `transformers` lui-même (NLL 12.8998 contre fp32 12.8995, BF16 12.9024), en décodage, prefill par lots, `--hz` et `--kvz`.
- 🧩 Les variantes FP8 / INT8 / INT4 / GGUF sont déjà quantifiées : AmaFloat ne compresse que BF16.

<a id="nanbeige-dflash2"></a>

#### ⚡ Décodage spéculatif avec le modèle de brouillon DFlash 2 (T4)

[Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2) est un générateur de brouillons par diffusion de blocs à 5 couches (1.745 GB → **1.173 GB** en `.amaf`, 67.2 %). Avec `--dflash`, il lit les états cachés de la cible depuis le mégakernel et ébauche un bloc de 7 tokens ; la vérification à 4 tokens contrôle les 3 premiers. `--spec` (recherche dans le prompt) et `--dflash` sont des modes séparés, chacun face au décodage ordinaire de la même cible :

| Cible | Charge | Ordinaire | `--spec` (recherche dans le prompt) | `--dflash` (DFlash 2) |
| :--- | :--- | ---: | ---: | ---: |
| `.amaf` → BF16 | Chat (couleurs du ciel) | 18.7 tok/s | 19.0 tok/s · ×1.01 · 1.30 tok/verify | **24.7 tok/s · ×1.32** · 2.19 tok/verify |
| `.amaf` → BF16 | Code (analyseur ISO 8601) | 18.7 tok/s | 24.3 tok/s · ×1.30 · 1.92 tok/verify | **33.4 tok/s · ×1.79** · 2.85 tok/verify |
| `.amaf` → BF16 | Maths (deux trains) | 18.6 tok/s | 23.4 tok/s · ×1.26 · 1.79 tok/verify | **35.3 tok/s · ×1.90** · 3.05 tok/verify |
| `.amaf` → `--hz` | Chat | 16.2 tok/s | 15.5 tok/s · ×0.96 · 1.29 tok/verify | **20.1 tok/s · ×1.24** · 2.17 tok/verify |
| `.amaf` → `--hz` | Code | 16.1 tok/s | 20.3 tok/s · ×1.26 · 1.93 tok/verify | **28.5 tok/s · ×1.77** · 2.85 tok/verify |
| `.amaf` → `--hz` | Maths | 16.1 tok/s | 19.2 tok/s · ×1.19 · 1.80 tok/verify | **28.8 tok/s · ×1.79** · 3.05 tok/verify |

> [!NOTE]
> **Lire les chiffres.** "tok/verify" est le nombre de tokens que produit une étape de vérification (les brouillons acceptés plus le token suivant de la cible elle-même, 4 au plus). Un cycle DFlash sur la T4 coûte environ **18 ms d'ébauche + 68 ms de vérification** (BF16 ; 82–87 ms avec `--hz`) contre une étape ordinaire de 53 ms ; il est donc rentable à partir d'environ 1.6 token par vérification. La recherche dans le prompt ébauche gratuitement et s'équilibre vers 1.3, seuil qu'elle ne dépasse que sur le code et les maths. La sortie est **identique à l'octet près** au décodage ordinaire dans les 6 exécutions (et dans 6 autres d'une compilation antérieure), et les brouillons concordent avec le générateur PyTorch de référence de z-lab sur 95 % des positions.

- 📏 Glouton, `--chat`, 400 tokens, `--ctx 2048`, fréquence graphique verrouillée à 1590 MHz, une exécution par cellule (ordinaire et `--spec` concordent à 1 % près avec une série antérieure de 2 tours). VRAM : 8.4 GB en ordinaire, 12.1 GB avec le modèle de brouillon (BF16). Depuis, le modèle de brouillon ne copie plus l'embedding ni `lm_head` : 10.6 GB en BF16, 7.9 GB avec `--hz`.
- 🔩 **Deux corrections pour la T4 ont rendu cela possible :** la vérification à 4 tokens de la projection down du MLP (4 × 10752 entrées BF16, 86 KB) dépassait les 64 KB de mémoire partagée de la T4, donc les tokens qui n'y tiennent pas sont préparés en mémoire globale (les compilations de vérification `_xg`, même ordre de sommation) ; et les GEMM BF16 de cuBLAS sur `sm_75` (sans tensor cores BF16) tournaient à 30–55 GB/s, donc les GEMM à 8 lignes du modèle de brouillon utilisent un noyau GEMV maison (une ébauche 78 ms → 18 ms).
- 🧪 **Une vérification à 8 tokens** (les 7 brouillons) produit plus de tokens par vérification (2.44 / 3.84 / 4.16) mais prend 108–111 ms sur la T4 ; elle est donc plus lente sur les trois prompts (18.8 / 29.7 / 32.4 tok/s) : la vérification à 4 tokens reste.

<a id="phi-4-mini-and-phi-35-mini"></a>

### 🔷 Phi-4-mini et Phi-3.5-mini

Tous deux sont des décodeurs Phi-3 de 3.8 B (`model_type` `phi3`, `qkv_proj` / `gate_up_proj` fusionnées, `longrope`). [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) a une attention à requêtes groupées, un RoPE sur 96 de ses 128 dimensions de tête et un vocabulaire de 200k avec embedding lié. [Phi-3.5-mini-instruct](https://huggingface.co/microsoft/Phi-3.5-mini-instruct) a 32 têtes KV de 96 dimensions, donc son cache KV prend 1.5 GB à un contexte de 4096.

| Modèle | Variante | Chargement | VRAM (totale) | Poids GEMV | Décodage, tok/s | contre BF16 | PPL | Logits par rapport à BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **Phi-4-mini-instruct** | safetensors → BF16 | 24–36 s | 8050 MiB | 7316 MiB | 33.7 (33.61–33.70) | — | 6.5479 | — |
| | `.amaf` → BF16 | 31–36 s | 8050 MiB | 7316 MiB | 33.6 (33.59–33.69) | 0.0 % | — | identiques |
| | `.amaf` → `--hz` | 50–62 s | **5938 MiB** | 5024 MiB | 29.1 (28.91–29.40) | −13.4 % | 6.5479 | identiques |
| | `.amaf` → `--hz --kvz` | 59 s | **5874 MiB** | 5024 MiB | 28.3 (une exécution) | | | même argmax ¹ |
| **Phi-3.5-mini-instruct** | safetensors → BF16 | 27–35 s | 9042 MiB | 7288 MiB | 34.5 (34.51–34.54) | — | 4.4566 | — |
| | `.amaf` → BF16 | 32–35 s | 9042 MiB | 7288 MiB | 34.5 (34.50–34.51) | 0.0 % | — | identiques |
| | `.amaf` → `--hz` | 48–53 s | **6930 MiB** | 4977 MiB | 29.8 (29.70–29.92) | −13.7 % | 4.4566 | identiques |
| | `.amaf` → `--hz --kvz` | 48 s | **6642 MiB** | 4977 MiB | 29.0 (une exécution) | | | identiques |

¹ Mesuré avant la 0.3.0, quand `--kvz` répartissait autrement les clés d'attention (logits à moins de 0.25). Depuis la 0.3.0, les deux utilisent la même répartition et les logits sont identiques au bit près ([journal des modifications](../../../CHANGELOG.md)).

- 💾 **`--hz` économise 2.1 GB de VRAM** sur les deux (poids GEMV −31 %) ; `--kvz` réduit le cache KV à un contexte de 4096 `512 → 406 MiB` (Phi-4-mini) et `1536 → 1222 MiB` (Phi-3.5-mini). Le décodage est 13–14 % plus lent sur la T4, comme pour les autres modèles : la limite est le flux Huffman, pas la mémoire. Aucun ne tient dans 4 GB même avec `--hz`, donc les deux n'ont été mesurés que sur la T4.
- 🧾 **`transformers` 5.27.1 sur la même T4** (BF16, attention eager) : le même token suivant (` Paris`) pour le prompt par défaut, logits à moins de 0.375 / 0.25 (moyenne 0.045 / 0.058), perplexité `6.5616` contre `6.5479` (Phi-4-mini, NLL −0.11 %) et `4.4608` contre `4.4566` (Phi-3.5-mini, NLL −0.06 %) sur les mêmes 1023 tokens. Le moteur utilise les facteurs longrope courts jusqu'à `--ctx 4096` (par défaut), comme le fait `transformers` pour de telles séquences ; un `--ctx` plus grand utilise les facteurs longs pour tout le contexte.
- 📥 Prêts à télécharger : [AmaLS367/Phi-4-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-4-mini-instruct-AmaFloat), [AmaLS367/Phi-3.5-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-3.5-mini-instruct-AmaFloat).

<a id="kvz-t4"></a>

### 🗜️ Cache KV sans perte (`--kvz`) sur la T4

Cache BF16 contre `--kvz`, `--ctx 8192`, un prompt WikiText-2 de 3255 tokens (prefill par lots), puis 256 tokens de décodage. Fréquence SM verrouillée à 1590 MHz (`nvidia-smi -lgc 1590`) ; sans verrouillage, la même exécution variait jusqu'à 35 % entre les tours. Décodage : exécutable `95f6fc7` ; perplexité remesurée sur `wiki.test.raw` avec `cf90abe`.

| Modèle | Cache KV avec `--ctx 8192` | Décodage à ~3.3k de contexte, ms/token | PPL cache BF16 → `--kvz` | Réserve de débordement |
| :--- | ---: | :--- | :--- | ---: |
| Qwen3-0.6B | 896 → 704 MiB (0.79×) | 8.33 → 9.63 (+15.6 %) | 15.175 → 15.152 | 0.24 MiB |
| Llama-3.2-3B-Instruct | 896 → 705 MiB (0.79×) | 30.93 → 31.81 (+2.9 %) | 9.022 → 9.022 | 0 |
| Qwen2.5-7B-Instruct (`--hz`) | 448 → 356 MiB (0.80×) | 70.91 → 71.17 (+0.4 %) | 4.557 → 4.556 | 0.03 MiB |
| Qwen3-8B (`--hz`) | 1152 → 909 MiB (0.79×) | 76.79 → 77.51 (+0.9 %) | 7.271 → 7.271 | 0.67 MiB |
| Qwen3.5-9B (`--hz`) | 256 → 198 MiB (0.77×) | 75.25 → 76.42 (+1.6 %) | 6.640 → 6.631 | 0.01 MiB |

- 📉 **Plus le modèle est grand, moins `--kvz` coûte** : l'attention est une part plus petite de l'étape, donc le décodage des lignes du cache se perd dans les lectures de poids (+0.4–1.6 % sur 7–9B, +15.6 % sur Qwen3-0.6B).
- 📦 **La réserve de débordement reste presque vide** sur les cinq modèles (0.67 MiB au plus, < 0.1 % du cache) : leurs lignes K/V entrent dans le format à pas fixe. Llama 3.2 et Qwen2.5-7B (7 têtes q par tête KV, donc une tête de chaque groupe tourne sans paire) sont de nouvelles familles pour KVZ.
- 🎯 **Perplexité à 0.2 % près** : le cache lui-même est exact au bit près ; la différence venait de l'ordre de sommation de l'attention de décodage répartie. Depuis la 0.3.0, `--kvz` utilise la même répartition que le cache ordinaire, donc les logits sont identiques au bit près (voir le [README](README.md#kvz)).

Décodage : médiane de 4 tours, BF16 et `--kvz` entrelacés. Perplexité : test WikiText-2, les 1024 premiers tokens en prefill, les 1024 suivants évalués (`--ppl-tokens 2048 --ppl-prefill 1024`), donc non comparable à la colonne PPL ci-dessus.

<a id="qwen4-35b-a3b-routed-experts-in-host-ram"></a>

## 🧩 Qwen4-35B-A3B : experts routés dans la RAM de l'hôte

Qwen4 MoE : 40 couches (Gated DeltaNet + attention clairsemée QSA), 4 flux d'hyperconnexion, 256 experts (top 8) + un expert partagé, embeddings de n-grammes. 114 GB en BF16, dont 64 GB d'experts routés. Le mégakernel garde tout sauf les experts en VRAM et place ceux-ci couche par couche : en VRAM tant que dure `--expert-vram` (MiB), le reste dans la RAM de l'hôte verrouillée en pages, que le GPU lit par PCIe, seulement les 8 experts choisis par couche et par token. Les tables de n-grammes (~40 GB) ne sont pas chargées : les 16 lignes dont un token a besoin sont lues dans le checkpoint mappé ; depuis un `.amaf`, seuls les blocs codés qui contiennent ces lignes sont décodés.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="Qwen4-35B-A3B sur une L40S : RAM de l'hôte utilisée par les experts routés et vitesse de décodage pour les placements d'experts en BF16 et --hz" width="900">
</picture>

**"Budget RTX 5090"** émule la carte de 32 GB : `--expert-vram 24000` donne 24000 MiB aux experts, et le reste du modèle, le cache et le contexte CUDA portent le total à ~28 GB.

| Variante | Experts : VRAM + RAM de l'hôte | VRAM (notre processus) | RAM de l'hôte (notre processus) | Chargement | Décodage, tok/s | contre BF16 | PPL | Logits par rapport à BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16, budget 5090 | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 34 s | 15.3 (14.3–15.9) | — | 3.9453 | — |
| `.amaf` → BF16, budget 5090 | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 47 s | 15.4 (14.6–15.8) | +0.5 % | — | identiques |
| safetensors → `--hz`, budget 5090 | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 60 s | **22.3** (22.31–22.35) | +46 % | — | identiques |
| `.amaf` → `--hz`, budget 5090 | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 62 s | **22.3** (22.27–22.29) | +45 % | 3.9453 | identiques |
| `.amaf` → `--hz`, VRAM pleine (85 % des experts) | 38179 + 6741 MiB | 42308 MiB | 6741 MiB | 61 s | **42.6** (42.52–42.62) | | | identiques |
| `.amaf` → `--hz`, tous les experts dans la RAM de l'hôte | 0 + 44920 MiB | **4129 MiB** | 44920 MiB | 67 s | 12.6 (12.57–12.59) | | | identiques |

- 🗜️ **Les experts se compressent à 73 %** : 44920 MiB au lieu de 61440 MiB. À budget de VRAM égal, c'est 17 GB de RAM de l'hôte en moins (sur une machine de 64 GB : un cache KV pour ~800k tokens de plus à ~20 KB par token, car QSA ne lit que les ~2k tokens choisis par étape) et un décodage 45 % plus rapide, puisque moins d'octets traversent le PCIe.
- 🔌 **La limite, ce sont les lectures PCIe.** Les GEMV d'experts dans la RAM de l'hôte prennent l'essentiel de l'étape ; les lectures sans copie atteignent environ 10 GB/s sur les 25 du PCIe 4.0 (`AMAF_Q4_PROFILE=1` affiche le temps par opération). Avec 85 % des experts en VRAM, le même modèle décode à 42.6 tok/s.
- 📄 **`.amaf` → `--hz` va aussi vite que safetensors → `--hz`** : lire les lignes de n-grammes dans le fichier codé n'a aucun coût mesurable. `.amaf` → BF16 se charge 13 s plus lentement (décodage au chargement).
- 💬 **Le chat** (`--chat`, raisonnement désactivé) répond de façon cohérente ; p. ex. "Explain in two sentences why the sky is blue." donne l'explication de la diffusion de Rayleigh en deux phrases.

### ⚡ Cache d'experts : `--expert-cache`

Avec `--expert-cache`, la VRAM des experts devient un cache des experts utilisés le plus récemment. Après chaque token, l'hôte lit la fréquence de choix de chaque expert (compteurs à décroissance), puis copie jusqu'à 32 experts chauds en VRAM par DMA (~2.5x plus rapide que les lectures sans copie) sur un flux secondaire, à la place des plus froids. Les copies se font pendant le token suivant et servent à partir de celui d'après. Une conversation continue à choisir les mêmes quelques experts, donc le cache en contient vite la plupart.

**Sur CUDA, chaque expert est gardé une seule fois**, en VRAM ou dans la RAM de l'hôte : celui qui entre en VRAM échange sa place avec celui qui en sort. Avant cela, la RAM de l'hôte contenait une copie de tous (c'est encore le cas sur Vulkan et Metal, et sur CUDA avec `AMAF_EC_COPIES=1`).

L40S, `.amaf` → `--hz`, un seul exécutable et un seul conteneur, le prompt de chat ci-dessous, 400 tokens :

| VRAM des experts | RAM de l'hôte, copie unique | RAM de l'hôte, copies de tous | Décodage, copie unique | Décodage, copies de tous |
| ---: | ---: | ---: | ---: | ---: |
| 24000 MiB | **22217 MiB** | 44920 MiB | 57.6 tok/s | 58.8, 59.0 tok/s |
| 24000 MiB, prompt de 2337 tokens | **22217 MiB** | 44920 MiB | 49.1 tok/s | 48.8 tok/s |
| 10500 MiB | **35670 MiB** | 44920 MiB | 35.9 tok/s | 37.0 tok/s |

- 💾 **Moitié moins de RAM de l'hôte avec un budget de 24 GB**, pour 0–3 % de la vitesse de décodage. À 10500 MiB, les logits des 400 tokens sont identiques au bit près. Le prompt de 2337 tokens prend 3.0 s au lieu de 2.8 s. Une première exécution, avec un cache disque froid pour les lignes de n-grammes, a décodé à 48.1 tok/s et n'est pas retenue.
- ↔️ Les experts évincés traversent le PCIe dans l'autre sens pendant que les nouveaux arrivent. 64 emplacements libres de chaque côté (~1 % des experts) contiennent les copies en transit.

Les mesures ci-dessous viennent de la version qui gardait des copies de tous les experts.

L40S, budget 5090 (`--expert-vram 24000`), `.amaf` → `--hz`, `--chat` avec *"Write a detailed technical explanation of how a CPU cache hierarchy works, with code examples in C."*, 400 tokens, 2 tours, variantes entrelacées :

| Placement | Experts : VRAM + RAM de l'hôte | RAM de l'hôte (notre processus) | Sélections servies par la VRAM | Décodage, tok/s | contre statique | Texte |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| Statique : couches entières en VRAM | 23583 + 21337 MiB | 21337 MiB | 52.5 % | 21.8 (21.0–22.7) | — | — |
| `--expert-cache` | 23998 (cache) + 44920 MiB | 44920 MiB | **89.8 %** | **57.1** (57.11–57.13) | **×2.6** | identiques |

Le cache apprend aussi du prompt : tous les 16 tokens de prompt (`AMAF_EC_PREFILL`), il lit les compteurs et copie des experts, donc la réponse démarre avec un cache chaud et le prompt lui-même va plus vite (Qwen4 traite le prompt token par token). Même configuration, un prompt de 2146 tokens (les 6000 premiers caractères du README de ce projet, puis *"Summarize the document above in detail, section by section."*), 400 tokens, 2 tours :

| Placement | Prompt, s | Prompt, tok/s | Décodage, tok/s | Sélections servies par la VRAM | Texte |
| :--- | ---: | ---: | :--- | ---: | :--- |
| Statique : couches entières en VRAM | 94.2 | 22.8 | 20.9 (20.4–21.4) | 52.5 % | — |
| `--expert-cache`, sans apprendre du prompt | 99.6 | 21.6 | 45.9 (45.7–46.1) | 57.5 % | identiques |
| `--expert-cache` | **42.2** | **50.9** | **51.6** (51.4–51.7) | **90.6 %** | identiques |

- 🎯 **Le cache chauffe en ~100 tokens.** En rejouant la trace de routage : ~80 % de succès dans les 100 premiers tokens, ~95 % ensuite. 5701 experts copiés sur les 400 tokens (~14 par token, ~60 MiB).
- 💾 **Le prix était la RAM de l'hôte** : 44920 MiB, 23.6 GB de plus qu'avec le placement statique. Sur CUDA, c'est maintenant 22217 MiB, à peu près comme le placement statique (tableau ci-dessus).
- ✅ **Même sortie** : le placement ne change que l'endroit où les octets sont lus. Le texte de 400 tokens est identique à celui de l'exécution statique.
- 🎛️ Réglages (variables d'environnement) : `AMAF_EC_SWAPS`, copies par token (32) ; `AMAF_EC_DECAY`, décroissance des compteurs par token (0.95) ; `AMAF_EC_MARGIN`, de combien un nouvel expert doit être plus chaud que l'évincé (0.5). `AMAF_EC_COPIES=1` garde une copie de chaque expert dans la RAM de l'hôte. `AMAF_Q4_ROUTES=file` écrit le routage de chaque étape.


📥 Prêt à télécharger : [AmaLS367/Qwen4-35B-A3B-AmaFloat](https://huggingface.co/AmaLS367/Qwen4-35B-A3B-AmaFloat).

<a id="muse-glimmer-15-30b-full-precision-in-48-gb"></a>

## 🌟 Muse Glimmer 1.5 30B : pleine précision dans 48 GB

Muse Glimmer 1.5 (`muse_glimmer`, décodeur de texte) : dense, 52 couches de hidden 6656, 39 couches RoPE à fenêtre glissante (2048) et 13 couches NoPE globales, GQA 32 / 2 avec une porte sigmoïde par canal sur la sortie de l'attention, normes q / k sans poids (q multiplié par 3.87), normes sandwich `(1 + w)`, une norme sans poids sur les embeddings, logits multipliés par 0.196 sous un softcap de 20. 59.6 GB en BF16, dont 53126 MiB dans les matrices du décodeur de texte : avec le cache KV et le contexte CUDA, BF16 demande une carte de 80 GB. Avec `--hz`, les matrices prennent 36343 MiB et le modèle tourne sur une carte de 48 GB. Les chiffres ci-dessous sont pour CUDA ; `--backend vulkan` / `metal` font tourner le même modèle (vérifié sur de petits modèles Muse Glimmer aléatoires face à CUDA et `transformers` ; le 30B lui-même n'a pas encore été lancé sur un GPU Vulkan ni un Mac).

NVIDIA A100-SXM4 80 GB et L40S 48 GB (Modal), pilote 620.70, CUDA 12.8 ; décodage : lot de 1, glouton, prompt par défaut, 400 tokens, 3 tours, variantes entrelacées.

| GPU | Variante | VRAM (utilisée) | Chargement | Décodage, tok/s | contre BF16 | PPL | Logits par rapport à BF16 |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| A100 80 GB | safetensors → BF16 | 54747 MiB | 64–105 s | 25.82 (25.82–25.82) | — | 4.8861 | — |
| A100 80 GB | `.amaf` → BF16 | 54747 MiB | 73–94 s | 25.82 (25.81–25.82) | 0.0 % | — | identiques |
| A100 80 GB | safetensors → `--hz` | **38683 MiB** | 69–83 s | 24.69 (24.68–24.71) | −4.4 % | — | identiques |
| A100 80 GB | `.amaf` → `--hz` | **38683 MiB** | 80–98 s | 24.70 (24.70–24.71) | −4.3 % | 4.8861 | identiques |
| A100 80 GB | `.amaf` → `--hz --kvz` | 38683 MiB | | 22.53 (1 tour) | −12.7 % | — | identiques |
| **L40S 48 GB** | **`.amaf` → `--hz`** | **38551 MiB** | 46–79 s | **17.59** (17.59–17.59) | BF16 ne tient pas | 4.8882 | |

- 💾 **16064 MiB de VRAM en moins** pour les mêmes logits : le passage d'un GPU de 80 GB à un GPU de 48 GB (L40S, RTX 6000 Ada, A6000) pour le modèle non quantifié.
- 🧮 **Sur l'A100, `--hz` est 4 % plus lent.** Sa HBM à 2 TB/s lit les 53 GB de poids BF16 si vite que le décodage Huffman coûte plus que les octets économisés (25.8 tok/s, c'est 70 % du plafond de l'A100 pour 53 GB par token). Avec une mémoire plus lente, la balance penche de l'autre côté, comme sur les modèles plus petits ci-dessus.
- 🔁 **PPL 4.8861 sur l'A100, 4.8882 sur la L40S** : sur un même GPU, BF16 et `--hz` additionnent dans le même ordre ; d'un GPU à l'autre, la répartition du travail entre les SM diffère.
- 🗜️ `--kvz` : cache KV 208.0 → 175.5 MiB au contexte par défaut de 4096 (0.84×), logits identiques, aucune ligne débordée.
- ✅ Vérifié face à `transformers` 5.28.0.dev0 (BF16, A100) sur le vrai checkpoint : perplexité 4.8935 contre 4.8861 sur les mêmes 1023 tokens (0.1 % de NLL), les mêmes 4 tokens suivants les plus probables du prompt par défaut, logits de dernière position à 0.020 près en moyenne (max 0.19). Sur de petits modèles Muse Glimmer aléatoires (`scripts/make_tiny_muse.py`, hidden 512 et 6656), le mégakernel est aussi proche du modèle `f32` de `transformers` que le BF16 de `transformers` lui-même.
- 💬 `--chat` produit le template propre au modèle (le même texte que l'`apply_chat_template` de `transformers`) ; à l'effort de raisonnement par défaut (`xhigh`), le modèle raisonne en privé avant de répondre.
- Les fragments `.amaf` contiennent tout le checkpoint, encodeur de perception compris ; le mégakernel ne charge que le décodeur de texte.

📥 Prêt à télécharger : [AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat](https://huggingface.co/AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat).

<a id="dory-20-4b-four-loops-on-a-t4"></a>

## 🐟 Dory 2.0 4B : quatre boucles sur une T4

NVIDIA Nemotron-Labs-Dory2.0-4B (`dory2`) : 52 couches à bloc unique de hidden 3072, dont les 24 du milieu s'exécutent jusqu'à quatre fois par token avec des poids partagés. À 4 boucles, cela fait 124 passes de bloc : 56 Gated DeltaProduct, 53 MLP ReLU² et 15 d'attention. Chaque passe a son propre état récurrent ou cache KV et sa propre modulation.

Tesla T4 16 GB (Colab gratuit), pilote 580.82, fréquences réglées à 1590 MHz ; lot de 1, glouton, un prompt de chat, 177 tokens (le modèle s'arrête de lui-même), 5 exécutions par variante, entrelacées, depuis le `.safetensors` d'origine.

| Variante | VRAM (utilisée) | Matrices | Chargement | Décodage, tok/s (médiane, plage) | contre BF16 | Logits par rapport à BF16 |
| :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| BF16 | 8242 MiB | 7666 MiB | 15–16 s | **13.9** (13.86–14.28) | — | — |
| `--hz` | **6066 MiB** | 5267 MiB | 35–37 s | 10.7 (10.57–11.85) | −23 % | identiques |

| Boucles (`AMAF_LOOPS`, `--hz`, une exécution) | 1 | 2 | 3 | 4 (par défaut) |
| :--- | ---: | ---: | ---: | ---: |
| Décodage, tok/s | 24.7 | 16.5 | 13.3 | 10.7 |

### 📖 Lire les chiffres

- 💾 **`--hz` économise 2176 MiB, pas du temps.** Sur la T4, il est 23 % plus lent que BF16 ; utilisez-le donc quand la mémoire manque : une carte plus petite, ou un autre modèle sur le même GPU. BF16 tient tel quel sur une carte de 16 GB.
- 🔁 **Moins de boucles, c'est plus rapide.** Le modèle est entraîné pour 1 à 4 boucles, et NVIDIA en recommande deux pour commencer : `AMAF_LOOPS=2`. Sa [fiche](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) compare la qualité ; nous n'avons mesuré que la vitesse.
- 📥 **Prefill par lots :** un prompt de 1956 tokens prend 16.1 s avec `--hz` (15.8 s en BF16) au lieu de 172 s token par token, ×10.7.
- ✅ **Vérifié face à llama.cpp** (la pull request Dory ouverte, GGUF BF16, CPU) sur le 4B à 4 boucles : le même token suivant à 39 positions sur 41, KL moyenne 8.8e-4. Le moteur garde les activations en BF16 et llama.cpp arrondit d'autres valeurs, donc les derniers chiffres diffèrent.
- 🧱 CUDA sur un seul GPU. Pas encore : `--kvz`, décodage spéculatif, `--offload`, Vulkan, Metal.

📥 Prêt à télécharger : [AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat).

<a id="size-on-disk"></a>

## 📦 Taille sur disque

`amafloat compress`, puis `amafloat verify` : chaque fichier se décode en `.safetensors` d'origine, octet pour octet.

| Modèle | `.safetensors` | `.amaf` | Rapport | Décodage de `verify` |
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
| SenseNova-Loop-9B (12 fichiers) | 19.319 GB | 12.915 GB | 66.9 % | |
| Dory2.0-4B (2 fragments) | 8.232 GB | 5.548 GB | 67.4 % | |
| Nanbeige4.3-3B (2 fragments) | 8.340 GB | 5.616 GB | 67.3 % | 54.0 s ¹ |
| Nanbeige4.3-3B-Dflash2 | 1.745 GB | 1.173 GB | 67.2 % | 10.9 s ¹ |
| Phi-4-mini-instruct (2 fragments) | 7.672 GB | 5.193 GB | 67.7 % | 31.7 s ¹ |
| Phi-3.5-mini-instruct (2 fragments) | 7.642 GB | 5.142 GB | 67.3 % | 52.1 s ¹ |
| Qwen4-35B-A3B (33 fragments) | 113.647 GB | 76.309 GB | 67.1 % | 20.8 s |
| Muse-Glimmer-1.5-30B (12 fragments) | 59.553 GB | 40.126 GB | 67.4 % | 9.9 s ² |

¹ Sur la VM T4 de Colab (2 cœurs CPU) ; ² sur Modal (16 vCPU) ; les autres temps viennent du portable.

³ Avant la détection de la [quantification cachée](hidden-quantization.md) : ses tours audio et vision sont quantifiées, et `compress` écrit maintenant 6.494 GB (63.4 %).

Le fichier Gemma 4 inclut les tours vision et audio, les fragments Muse Glimmer l'encodeur de perception ; le mégakernel n'en charge que le décodeur de texte.

<a id="quality"></a>

## 🔍 Qualité

- ✅ **RTX 3050, tous les modèles qui tiennent en BF16** (SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B, LFM3-1.7B) : avec `--hz` et avec `.amaf` → BF16, les logits de dernière position coïncident au bit près avec l'exécution BF16, et la perplexité `--hz` est égale à celle de BF16.
- ✅ **Qwen4-35B-A3B** : chaque variante donne les logits BF16 au bit près et la même perplexité. L'implémentation de référence sur CPU (`qwen4.rs`, vérifiée face à `transformers` sur un petit Qwen4 aléatoire : moyenne de
  |diff| des logits 0.005 contre fp32, comme le BF16 de `transformers` lui-même) diffère du mégakernel
  de 0.11 en moyenne (max 0.73) après 40 couches d'ordre de sommation différent, avec le même argmax.
- 🔬 **Gemma-4-E2B-it** n'a pas d'exécution BF16 à laquelle se comparer sur une carte de 4 GB. Le mégakernel a été vérifié face à une implémentation NumPy `f32` indépendante du modèle `transformers` : les mêmes 5 tokens suivants les plus probables sur des prompts de test, des log-probabilités dans la limite de l'arrondi BF16 des logits, et une perplexité de 93.6 contre 93.2 sur les mêmes 64 tokens (du fichier WikiText-2 antérieur, voir [Méthodologie](#methodology)). La perplexité WikiText élevée (62.23) vient du checkpoint ajusté aux instructions qui évalue du texte brut, pas du noyau.
- 🔬 **T4, modèles 7–9B** : chaque fragment `.amaf` a été vérifié octet pour octet, et `--hz` depuis le `.amaf` donne les mêmes logits que `--hz` depuis le `.safetensors` d'origine. Qwen3.5-9B utilise des têtes DeltaNet groupées (32 têtes de valeur sur 16 têtes de clé) ; le même chemin du noyau a été vérifié sur Qwen3.5-4B, qui a le même groupement et tient en BF16, face à `transformers` sur la T4 : les mêmes 5 tokens suivants les plus probables, logits à moins de 0.16 (arrondi BF16 à un logit de ~18), perplexité 6.4536 contre 6.4487 (`transformers` 5.27.1) sur les mêmes 1023 tokens.

<a id="methodology"></a>

## 🧪 Méthodologie

| | RTX 3050 Laptop | Tesla T4 | NVIDIA L40S | NVIDIA A100 |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** | 4 GB, `sm_86` | 15360 MiB, `sm_75`, ~320 GB/s | 48 GB, `sm_89`, PCIe 4.0 x16 | SXM4 80 GB, `sm_80`, ~2 TB/s |
| **Où** | portable local | Colab gratuit | Modal | Modal |
| **Pilote, CUDA** | 620.85, 13.5 | 580.82, 13.0 | 620.70, 12.8 | 620.70, 12.8 |
| **CPU, RAM de l'hôte** | | 2 cœurs, 12 GB | 16 vCPU | 8 vCPU, 96 GB |
| **Tours** | 3, variantes entrelacées | 3 (Qwen3.5-9B : 1), dispersion < 2.5 % | 3, variantes entrelacées | 3, variantes entrelacées |

- **Décodage** : lot de 1, glouton, prompt par défaut, 400 tokens (`--ignore-eos`). Moyenne, min–max entre parenthèses. Sur la RTX 3050, le GPU refroidit jusqu'à 55 °C avant chaque exécution (90 s au plus, son minimum au repos est ~56 °C) : le GPU du portable ralentit de ~10 % à chaud. La suite RTX 3050 a été lancée pour la dernière fois le 2026-12-18 (`fad432e`).
- **Perplexité** : test WikiText-2 tel que publié (`wiki.test.raw` de wikitext-2-raw-v1, SHA-256 `173c87a5…7dd08`, le fichier qu'évalue llama.cpp), 1024 premiers tokens, 1023 évalués (`--ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024` ; `scripts/benchmark.py --ppl wikitext2` le télécharge et le contrôle). Jusqu'au 2026-12-19, la suite utilisait une copie de la même partition de test avec les articles dans un autre ordre (le même texte, d'autres 1024 premiers tokens) ; chaque perplexité de cette page est remesurée sur `wiki.test.raw` (T4 : Colab, `cf90abe` ; L40S : Modal), les chiffres de décodage et de VRAM sont inchangés.
- **Logits** : logits de dernière position du prompt par défaut, comparés à l'exécution BF16 depuis safetensors (`--dump-logits` / `--ref-logits`). Pour Qwen4, l'exécution BF16 utilise le même placement des experts.

<a id="reproduce"></a>

## 🔁 Reproduire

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

Pour mesurer votre propre GPU ou CPU en une commande, voir les [benchmarks de la communauté](community-benchmarks.md).

Les graphiques sont dessinés à partir d'[`assets/benchmarks.json`](../../assets/benchmarks.json) par `python3 scripts/render_benchmarks.py` (bibliothèque standard seulement). Changez ensemble les chiffres de ce fichier et ceux des tableaux ci-dessus : la CI lance le script avec `--check`, qui échoue quand un graphique ou un tableau ne correspond plus au JSON.

---

⬅️ [Toute largeur de bits et 8 bits](varbit-and-8bit.md) · [🌐 Toutes les langues](../README.md) · [Benchmarks de la communauté](community-benchmarks.md) ➡️
