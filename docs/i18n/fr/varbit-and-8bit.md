🌐 [English](../../../docs/varbit-and-8bit.md) · [Русский](../ru/varbit-and-8bit.md) · [简体中文](../zh-CN/varbit-and-8bit.md) · [日本語](../ja/varbit-and-8bit.md) · [한국어](../ko/varbit-and-8bit.md) · [Español](../es/varbit-and-8bit.md) · [Português (Brasil)](../pt-BR/varbit-and-8bit.md) · **Français** · [Deutsch](../de/varbit-and-8bit.md) · [Italiano](../it/varbit-and-8bit.md) · [Türkçe](../tr/varbit-and-8bit.md)

[Présentation](README.md) · [Ligne de commande](cli.md) · [Serveur](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Anciens GPU](older-gpus.md) · [Quantification cachée](hidden-quantization.md) · **Toute largeur de bits et 8 bits** · [Benchmarks des modèles](model-benchmarks.md) · [Benchmarks de la communauté](community-benchmarks.md)

> Cette page est une traduction. En cas de différence avec l'[original anglais](../../varbit-and-8bit.md), c'est l'original qui fait foi.

---

# 🔢 Toute largeur de bits, et inférence en 8 bits

Le codage entropique sans perte d'AmaFloat ne se limite pas au `BF16` 16 bits : il gère **toute largeur de bits de 1 à 64** (`4`, `8`, `12`, `16`, `24`, `32`, `64`, ...). Le conteneur `.amaf` les compresse toutes, et les GEMV CPU et CUDA décodent à la volée des poids 8 bits (`FP8 E4M3`, `FP8 E5M2`, `INT8`, `UINT8`), 16 bits (`BF16`, `F16`) et 32 bits (`F32`).

[Fonctionnement](#how-it-works) · [Compression](#compression) · [Inférence sur GPU](#gpu-inference) · [Microbenchmark de noyaux](#kernel-microbenchmark) · [Analyse](#analysis)

<a id="how-it-works"></a>

## ⚙️ Fonctionnement

### 1. Codec universel de largeur de bits (`amafloat-core::varbit`, `.amaf` v2 et plus récent)

- **Plans, MSB d'abord.** Chaque valeur de `W` bits (`1..=64`) est découpée du MSB au LSB en plans de 8 bits au plus : `8 → [8]`, `12 → [8, 4]`, `16 → [8, 8]`, `32 → [8, 8, 8, 8]`, `64 → 8 × [8]`.
- **Un mode par plan.** Pour chaque plan, l'encodeur compte les fréquences des symboles et choisit la plus petite représentation sans perte :

  | Mode | Quand | Contenu |
  | :--- | :--- | :--- |
  | `Constant` | toutes les valeurs identiques | 0 octet ; supprime les octets bas nuls des `F32` / `I32` / `I64` élargis |
  | `Huffman` | distribution déséquilibrée | Huffman canonique à longueur limitée (`MAX_LEN = 12`), coupé en blocs `block_size` indépendants aux limites de mots `u32` pour un décodage parallèle |
  | `Raw` | entropie trop haute pour gagner | valeurs exactes compactées en bits |

- **Conteneur.** `amafloat analyze`, `compress`, `decompress` et `verify` gèrent chaque dtype standard de `.safetensors` (`BF16`, `F16`, `F32`, `F64`, `F8_E4M3`, `F8_E5M2`, `I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`, `BOOL`) et lisent toujours les fichiers `.amaf` v1.

### 2. `LB = 8 / 10 / 12`, choisi par matrice pour le GEMV

Dans la disposition `HgemvLayout` / `Hgemv8Layout`, entrelacée par warps, la limite de longueur des codes de Huffman `LB` est choisie **par matrice** par `hgemv::choose_lb(&hist)` :

| Poids | `LB` | LUT | Symboles par contrôle de recharge | Pourquoi |
| :--- | ---: | ---: | ---: | :--- |
| `BF16` 16 bits | 8 | 256 entrées | 4 | le plus rapide |
| `FP8` / `INT8` 8 bits | 10 | 1024 entrées | 3 | un alphabet dense de 256 symboles atteint la limite de Kraft à `LB = 8` ($2^8 = 256$) et reste à 8 bits/symbole (100 % de la taille) ; `LB = 10` garde presque toute la réduction (+0.6–1.3 pp de taille par rapport à `LB = 12`) et décode ~15 % plus vite |
| 8 bits, très déséquilibré | 12 | 4096 entrées | 2 | seulement quand `LB = 12` économise encore > 2 % par rapport à `LB = 10` |

`hgemv8_lb8`, `hgemv8_lb10` et `hgemv8_lb12` sont tous compilés dans le même PTX (`kernels/hgemv.cu`) et choisis à l'exécution d'après le `lb` de chaque matrice, donc les poids 16 bits et 8 bits cohabitent sans recompiler. Avec `LB = 10`, les 8 poids d'un bloc sont décodés par groupes de 3, 3, 2 ; le flux de bits lui-même ne dépend pas du groupement. Les décodeurs Vulkan, Metal et CPU prennent en charge les trois.

## 📊 Benchmarks

Toutes les mesures : **NVIDIA GeForce RTX 3050 Laptop GPU** (4 GB, `sm_86`, limite de 40 W). Les modèles 8 bits ont été faits à partir des poids BF16 d'origine par quantification absmax symétrique par ligne (`I8` et OCP `F8_E4M3`) avec des échelles `F32` par ligne (`*_scale`) ; les tenseurs 1D de normes / biais sont laissés tels quels.

<a id="compression"></a>

### 🗜️ 1. `.safetensors` → `.amaf` sans perte (modèles 8 bits)

| Modèle | Format 8 bits | Source | `.amaf` | Rapport | Bits / poids | Aller-retour |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3.5-0.8B** | `INT8 (I8)` | 0.878 GB | 0.782 GB | **89.04 %** | 7.127 | identique au bit près (734/734 tenseurs, 2.39 GB/s) |
| **Qwen3.5-0.8B** | `FP8 (F8_E4M3)` | 0.878 GB | 0.725 GB | **82.56 %** | 6.610 | identique au bit près (734/734 tenseurs, 2.45 GB/s) |
| **LFM3-1.7B** | `INT8 (I8)` | 1.732 GB | 1.530 GB | **88.33 %** | 7.067 | identique au bit près (440/440 tenseurs, 1.41 GB/s) |
| **LFM3-1.7B** | `FP8 (F8_E4M3)` | 1.732 GB | 1.434 GB | **82.82 %** | 6.628 | identique au bit près (440/440 tenseurs, 1.59 GB/s) |

- **`FP8 (F8_E4M3)`** rétrécit encore de **17.2–17.4 %** en plus de la quantification 8 bits (6.61–6.63 bits/poids) : son exposant de 4 bits est fortement déséquilibré.
- **`INT8 (I8)`** rétrécit encore de **11.0–11.7 %** (7.07–7.13 bits/poids).
- Les tenseurs d'échelle `F32` des mêmes checkpoints se compressent à **43–71 %**.

<a id="gpu-inference"></a>

### ⚡ 2. Inférence GPU de bout en bout (`amafloat-run`, Qwen3.5-0.8B)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/8bit-benchmarks-dark.svg">
  <img src="../../assets/8bit-benchmarks-light.svg" alt="Qwen3.5-0.8B sur une RTX 3050 : VRAM des poids GEMV et vitesse de décodage pour BF16, FP8 E4M3 et INT8, ordinaire et avec AmaFloat --hz" width="900">
</picture>

Prompt `"The capital of France is"`, glouton, 64 tokens, moyenne de 3 tours entrelacés (2026-12-18). Les poids 8 bits passent par le chemin par opération avec CUDA Graphs (`--no-mega`) ; BF16 `--hz` ne tourne que dans le mégakernel persistant, donc les lignes BF16 montrent les deux chemins.

| Mode | Poids GEMV | VRAM du processus | VRAM libre | Décodage | Sortie |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **BF16** (par opération) | 1434.1 MiB | 1638 MiB | 2139 / 4096 MiB | 94.47 tok/s (10.59 ms/tok) | `Paris.` (identique) |
| **BF16** (mégakernel) | 1434.1 MiB | 1640 MiB | 2137 / 4096 MiB | 103.02 tok/s (9.71 ms/tok) | `Paris.` (identique) |
| **BF16 + `--hz`** (mégakernel, `lb=8`) | 988.6 MiB (**−446 MiB**) | 1192 MiB (**−448 MiB**) | 2585 / 4096 MiB | **126.30 tok/s** (**+22.6 %**) | `Paris.` (identique) |
| **FP8 E4M3** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 167.15 tok/s (5.98 ms/tok) | `Paris.` (identique) |
| **FP8 E4M3 + `--hz`** (`lb=10`) | 634.9 MiB (**−84.7 MiB / −11.8 %**) | 838 MiB (**−96 MiB**) | 2939 / 4096 MiB | 125.21 tok/s (7.99 ms/tok) | `Paris.` (identique) |
| **INT8** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 165.40 tok/s (6.05 ms/tok) | `Paris.` (identique) |
| **INT8 + `--hz`** (`lb=10`) | 683.0 MiB (**−36.6 MiB / −5.1 %**) | 902 MiB (**−32 MiB**) | 2875 / 4096 MiB | 124.66 tok/s (8.02 ms/tok) | `Paris.` (identique) |

<a id="kernel-microbenchmark"></a>

### 🔬 3. Microbenchmark des noyaux CUDA par matrice

`gemv-bench hg8`, Qwen3.5-0.8B `F8_E4M3`, `lb=10` (par défaut) :

| Matrice | Forme | Compressé | `pgemv8` (ordinaire) | `hgemv8_lb10` (Huffman) | Différences |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `embed_tokens.weight` | 248320 × 1024 | 85.7 % | 1580.3 µs (160.9 GB/s) | 2362.1 µs (92.3 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_qkv` | 6144 × 1024 | 88.9 % | 43.2 µs (145.7 GB/s) | 56.6 µs (98.9 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_z` | 2048 × 1024 | 96.3 % | 17.6 µs (119.5 GB/s) | 25.0 µs (80.8 GB/s eff.) | 0 |
| `layers.0.linear_attn.out_proj` | 1024 × 2048 | 95.9 % | 16.6 µs (126.7 GB/s) | 20.9 µs (96.1 GB/s eff.) | 0 |
| `layers.0.mlp.down_proj` | 1024 × 3584 | 89.8 % | 26.5 µs (138.8 GB/s) | 32.7 µs (100.7 GB/s eff.) | 0 |

<a id="analysis"></a>

## 🧠 Analyse et prochaine étape

- ✅ **Exact.** Les 7 exécutions de bout en bout donnent la même sortie gloutonne, et `hgemv8_lb10` coïncide avec `pgemv8` avec **0 différence** sur chaque matrice.
- 💾 **VRAM.** En `FP8 E4M3`, AmaFloat économise **96 MiB** de VRAM active sur un modèle 0.8B (~0.5–0.9 GiB sur des modèles FP8 de 4B–7B), sans perte au-delà de celle de FP8.
- 🐢 **Pourquoi le 8 bits Huffman est plus lent que le 8 bits ordinaire :**
  1. Le 8 bits ordinaire (`pgemv8`) divise déjà par deux le trafic mémoire de BF16 (~167 tok/s).
  2. Des codes plus longs veulent dire plus de recharges : `LB = 12` contrôle tous les 2 symboles, `LB = 10` tous les 3, `LB = 8` tous les 4.
  3. Le décodage est limité par l'ALU / la mémoire partagée : même `LB = 8` (4 symboles par recharge, aucun gain de taille) n'atteint que x0.77–0.87 de `pgemv8`.
- ⚡ **LUT fusionnée (fait).** Chaque entrée `u32` de la LUT contient désormais la valeur décodée et la longueur du code (`bf16_bits << 16 | len`, exact pour chaque format 8 bits), donc un poids coûte une lecture en mémoire partagée au lieu de deux dépendantes (`lut` → `val_lut`). La vitesse du noyau par rapport à `pgemv8` est passée de x0.50–0.60 à **x0.59–0.67** (0 différence) ; Qwen3.5-0.8B FP8 `--hz` décode à 111 tok/s contre 163 tok/s en ordinaire.
- 🚀 **`LB = 10` (fait).** 3 symboles par contrôle de recharge au lieu de 2 : vitesse du noyau x0.67–0.79 de `pgemv8` (CUDA, LUT fusionnée comprise), x0.58–0.62 sous Vulkan (contre x0.45 avec `LB = 12`) ; Qwen3.5-0.8B `--hz` décode à **125 tok/s** (FP8 et INT8), contre 167 / 165 tok/s en ordinaire, avec la même sortie. `LB = 10` cède un peu de taille (FP8 `627.0 → 634.9 MiB` de poids GEMV par rapport à `LB = 12`). Les tableaux ci-dessus incluent les deux changements.

Les graphiques sont dessinés à partir d'[`assets/benchmarks.json`](../../assets/benchmarks.json) par `python3 scripts/render_benchmarks.py` ; la CI le lance avec `--check`, qui échoue quand un graphique ou un tableau ci-dessus ne correspond plus au JSON.

---

⬅️ [Quantification cachée](hidden-quantization.md) · [🌐 Toutes les langues](../README.md) · [Benchmarks des modèles](model-benchmarks.md) ➡️
