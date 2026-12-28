🌐 [English](../../../docs/hidden-quantization.md) · [Русский](../ru/hidden-quantization.md) · [简体中文](../zh-CN/hidden-quantization.md) · [日本語](../ja/hidden-quantization.md) · [한국어](../ko/hidden-quantization.md) · [Español](../es/hidden-quantization.md) · [Português (Brasil)](../pt-BR/hidden-quantization.md) · **Français** · [Deutsch](../de/hidden-quantization.md) · [Italiano](../it/hidden-quantization.md) · [Türkçe](../tr/hidden-quantization.md)

[Présentation](README.md) · [Ligne de commande](cli.md) · [Serveur](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Anciens GPU](older-gpus.md) · **Quantification cachée** · [Toute largeur de bits et 8 bits](varbit-and-8bit.md) · [Benchmarks des modèles](model-benchmarks.md) · [Benchmarks de la communauté](community-benchmarks.md)

> Cette page est une traduction. En cas de différence avec l'[original anglais](../../hidden-quantization.md), c'est l'original qui fait foi.

---

# 🕵️ Quantification cachée : des poids quantifiés livrés en BF16 / F32

Beaucoup de checkpoints du Hub ressemblent à du `BF16` ou du `F32` ordinaire sans l'être : ils ont été quantifiés (GPTQ, QAT, FP8, MXFP4) puis **déquantifiés** vers un dtype large avant l'envoi, ou un modèle `BF16` a été enregistré en `F32`. Chaque valeur est toujours exactement `bf16(code × scale)` ou une valeur `BF16` complétée à 32 bits, donc la plupart des bits stockés ne portent aucune information.

AmaFloat trouve ces poids **automatiquement, sans métadonnées**, et les stocke pour ce qu'ils sont vraiment : de petits codes plus des échelles partagées. Le décodage reconstruit chaque valeur au bit près, sur disque (`.amaf` v4) comme en VRAM (`amafloat-torch`).

> [!NOTE]
> Les benchmarks GPU de modèles complets pour les checkpoints de plus de 4 GB restent à venir ; les chiffres ici concernent des fichiers entiers sur disque, des tenseurs isolés tirés de grands checkpoints, et de petits modèles lancés sur une RTX 3050 Laptop GPU (4 GB).

[Ce qu'il trouve](#what-it-finds) · [Résultats sur disque](#results-on-disk) · [Résultats en VRAM](#results-in-vram) · [Sous le capot](#under-the-hood) · [Limites](#limitations) · [Reproduire](#reproduce)

<a id="what-it-finds"></a>

## 🔎 Ce qu'il trouve

| Cas | Vu dans | Mode de stockage |
| :--- | :--- | :--- |
| **Codes entiers × échelle** par ligne, colonne ou groupe de 32 / 64 / 128 (symétriques ou avec point zéro, int2 … int8) | Tours audio / vision de Gemma 4 E2B, UNet de diffusion GPTQ, checkpoints QAT int4 | `row_int`, `col_int`, `group_int` |
| **FP8 E4M3 × échelle** par bloc de 128 × 128 ou par ligne | Checkpoints FP8 déquantifiés en BF16 (style FP8 de DeepSeek / Qwen) | `tile_e4m3`, `row_e4m3` |
| **FP4 E2M1 × 2^e** tous les 32 poids le long d'une ligne ou en descendant une colonne | Checkpoints MXFP4 / NVFP4 déquantifiés en BF16 (gpt-oss) | `group_e2m1`, `tile_e2m1` |
| **Valeurs BF16 stockées en F32** (les 16 bits bas sont nuls) | Transformer de Z-Image-Turbo | `f32_wide+…` (les moitiés hautes passent par tous les codecs BF16) |
| **Valeurs FP16 stockées en F32** | Whisper, CLIP (en VRAM) | décodées directement en F32 dans `amafloat-torch` |

Les poids `BF16` ordinaires restent au codec Huffman habituel (`bf16_hi_huff`). Le détecteur ne change de codec que si la grille est plus petite et se redécode exactement. Sur de vrais poids entraînés, il ne se déclenche jamais : LFM3-1.7B et Qwen3.5-0.8B sont inchangés, et le décodeur `F32` de taesd est laissé tel quel.

<a id="results-on-disk"></a>

## 🗜️ Résultats sur disque (`.safetensors` → `.amaf`)

**Économie** désigne la part du fichier d'origine qui a disparu (plus c'est haut, mieux c'est).

### Fichiers entiers

| Modèle | Ce qui est caché dedans | Original | Avant (Huffman) | **Avec détection** | **Économie** | Aller-retour |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Gemma 4 E2B-it** | tour audio int2 / int4 par ligne, tour vision int8 par ligne (232 tenseurs) | 10.246 GB | 6.868 GB (33.0%) | **6.494 GB** | **36.6%** | identique au bit près |
| **EdgeDiffusion UNet** (SD-Turbo, GPTQ) | 107 couches int8 + 45 int4, groupes de 128 avec points zéro : les 152 trouvées | 1.284 GB | 0.867 GB (32.5%) | **0.805 GB** | **37.3%** | identique au bit près |
| Transformer **Z-Image-Turbo**, fragment 3/3 | `BF16` stocké en `F32` (98 tenseurs, moitiés basses 100% nulles) | 4.672 GB | 1.585 GB (66.1%) | **1.585 GB** | **66.1%** | identique au bit près, 98/98 |
| LFM3-1.7B | rien (contrôle) | 3.458 GB | 2.325 GB | 2.325 GB | 32.8% | — |
| Qwen3.5-0.8B | rien (contrôle) | 1.747 GB | 1.177 GB | 1.177 GB | 32.6% | — |

### Tenseurs isolés de checkpoints entièrement quantifiés

| Checkpoint | Tenseur | Trouvé | BF16 | Huffman | **Grille** | **Économie** | Exceptions |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **gpt-oss-20b** (MXFP4 → BF16) | `layers.0.mlp.experts.down_proj` `[32, 2880, 2880]` | `tile_e2m1`, 32 × 1 | 530.8 MB | 367.1 MB · 11.07 b/w | **163.1 MB · 4.92 b/w** | **69.3%** | 0 |
| **Gemma 4 12B QAT** (int4 → BF16) | `layers.0.self_attn.k_proj` `[2048, 3840]` | `group_int`, 32 | 15.7 MB | 10.4 MB · 10.62 b/w | **4.6 MB · 4.69 b/w** | **71%** | 0.038% |
| **Qwen3-32B** (FP8 → BF16) | `layers.0.self_attn.k_proj` `[1024, 5120]` | `tile_e4m3`, 128 × 128 | 10.5 MB | 7.1 MB · 10.77 b/w | **4.5 MB · 6.79 b/w** | **57%** | 0.239% |
| gpt-oss-20b | `layers.0.self_attn.k_proj` (l'attention n'est pas quantifiée) | — | 2.9 MB | Huffman | — | — | — |

Dans les tours de Gemma 4 E2B : les lignes int2 coûtent **1.9–2.0 b/w** (Huffman : ~10.5), les lignes int4 **~3.6**, les lignes int8 **~6.35** (Huffman : 10.8) ; 0–0.08% d'exceptions.

**Lire les chiffres**

- 🧩 **Les modèles partiellement quantifiés gagnent quelques points.** Gemma 4 E2B n'a quantifié que ses encodeurs audio et vision (~1 GB sur 10) ; le modèle de langage est du `BF16` ordinaire aux ~33% habituels. Dans EdgeDiffusion, la plupart des couches sont en int8, qui demande environ 8 bits.
- 🚀 **Les modèles entièrement quantifiés gagnent le plus.** Quand chaque matrice vient d'un checkpoint int4 / FP4 / FP8 déquantifié, l'économie bondit de ~33% à **57–71%** : le fichier rétrécit à peu près à la taille du modèle quantifié d'origine, tout en restituant les octets `BF16` exacts.
- 📦 **Le `BF16` stocké en `F32`** était déjà ~66% plus petit avec le codec par plans (des moitiés basses nulles ne coûtent rien). `f32_wide` ne s'active que s'il bat strictement `var_bit` (par exemple, des exceptions dans la moitié basse ou une grille dans les moitiés hautes), tandis que le BF16-en-F32 simple à 0 exception reste en `.amaf` v3. Son gain en VRAM est montré plus bas.
- ✅ **Chaque fichier est vérifié.** Chaque grille est redécodée et comparée avant d'être écrite ; un CRC-32 par tenseur est contrôlé à chaque lecture.

<a id="results-in-vram"></a>

## 🎮 Résultats en VRAM (`amafloat-torch`)

`amafloat.compress(module)` accepte maintenant aussi les poids `F32` et `FP16` et trouve les grilles tout seul. Les poids `F32` contenant des valeurs `BF16` / `FP16` sont décodés **directement en `F32`**, donc le modèle continue à calculer dans sa propre précision et ses sorties restent **identiques au bit près**. Les poids de grille vivent en VRAM sous forme de codes compactés de 2 / 4 / 8 bits plus des échelles, et un noyau de déquantification reconstruit le poids exact juste avant chaque couche.

### Modèles entiers (RTX 3050 Laptop GPU, 4 GB)

| Modèle | Poids | Poids de référence → AmaFloat | VRAM de pointe | Temps du forward | Sortie |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **CLIP ViT-L/14** | Valeurs `FP16` en `F32` (219 couches) | 1631 → **881 MiB** (−46%) | 1707 → **955 MiB** | 311.9 → 340.8 ms (+9%) | **identique au bit près** |
| **whisper-tiny** | Valeurs `FP16` en `F32` (69 couches, embedding lié) | 144 → **123 MiB** | 214 → **191 MiB** | 26.8 → 28.6 ms (+7%) | **identique au bit près** |
| **Qwen3-0.6B** | `BF16` (197 couches, embedding lié) | 1137 → **957 MiB** | 1396 → **1216 MiB** | 48.9 → 58.5 ms | **identique au bit près** |
| taesd (contrôle) | vrai `F32` | non touché | 273 = 273 MiB | 47.6 ≈ 47.3 ms | identiques |

### Une couche, vrais tenseurs : décodage + GEMM contre un GEMM `BF16` ordinaire

| Tenseur | Stocké en | VRAM (BF16 → Huffman → **grille**) | Décodage | 4096 tokens (GEMM) | 1 token (GEMV) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-32B FP8 `k_proj` | `tile_e4m3` | 10.0 → 6.9 → **5.1 MiB** | 0.12 ms | **1.01×** | 2.6× |
| Gemma 12B QAT `k_proj` | `group_int` / 32 | 15.0 → 10.1 → **4.7 MiB** | 0.13 ms | **1.01×** | 2.4× |
| `down_proj` d'un expert de gpt-oss-20b | `tile_e2m1` 32 × 1 | 15.8 → 11.1 → **4.9 MiB** | 0.19 ms | **1.03×** | 2.5× |

Les sorties sont identiques au bit près à celles de la couche `BF16` sur chaque ligne des deux tableaux.

**Lire les chiffres**

- 🎯 **La diffusion exécute des GEMM, et là le décodage se cache.** À 4096 tokens, un décodage coûte 0.12–0.19 ms face à un GEMM de 4–5 ms : **1.01–1.03×** la couche ordinaire (Huffman : 0.98–1.04×), tandis que le poids de grille prend **3× moins de VRAM que `BF16`** et jusqu'à 2.3× moins que Huffman.
- 🧮 **Les modèles `F32` ont la plus forte baisse de VRAM.** CLIP-L continue à calculer en `F32` avec 46% de mémoire de poids en moins. Pour Z-Image-Turbo (24.6 GB de poids `F32`), cela veut dire à peu près 8.4 GB en VRAM (pas encore lancé de bout en bout).
- 🐢 **Un token à la fois n'est pas encore la cible.** Décoder un poids entier avant un GEMV à un seul token coûte 2.4–2.6×. Le décodage des LLM demande de lire les codes à l'intérieur même du GEMV (le mégakernel du moteur le fait pour les poids Huffman) ; un GEMV de grille fusionné est la prochaine étape.

<a id="under-the-hood"></a>

## 🔧 Sous le capot

### Le codec de grille (`amafloat-core::rowint`)

Chaque valeur est reconstruite par

```
bf16_rne( value(code) × scale[unit] )         then the exceptions are written over it
```

avec une multiplication IEEE `f32` et un arrondi au pair le plus proche, la même règle sur le CPU et dans le noyau CUDA. `value(code)` est l'entier `code + base` (base = `code_min`, ou un décalage `i16` par unité pour les groupes GPTQ asymétriques), ou une entrée d'un dictionnaire de codes flottant (FP8 E4M3 : 256 motifs ; FP4 E2M1 : 16).

- **Les unités sont des tuiles de la matrice.** Ligne (`1 × cols`), colonne (`rows × 1`), groupe (`1 × g`, g = 32 / 64 / 128, avec un dernier groupe plus court quand g ne divise pas la ligne) et tuile (`h × w` : blocs FP8 de 128 × 128, groupes MXFP4 de 32 × 1). Les tenseurs 3D sont essayés à la fois comme `[d0, d1·d2]` (convolution) et `[d0·d1, d2]` (experts empilés).
- **Ajuster l'échelle.** Chaque valeur avec son code autorise un intervalle d'échelles (son intervalle d'arrondi BF16 divisé par le code) ; l'échelle est placée là où le plus d'intervalles se chevauchent. Les valeurs isolées deviennent alors des exceptions au lieu de fausser l'ajustement. Les ajustements sont classés par leur coût en bits (une grille plus fine ne rate jamais davantage, donc un classement par échecs choisirait `s/2` et doublerait les codes).
- **Rejet bon marché.** Chaque disposition / dictionnaire est d'abord essayé sur 16 unités échantillonnées (avec un décompte rapide des valeurs distinctes). Les poids ordinaires y échouent, donc un modèle entier sans rien à trouver coûte quelques secondes (LFM3-1.7B : 2 s).
- **`-0.0`.** Il a son propre symbole dans les codes entiers (les tenseurs à quantification simulée en sont remplis) ; les dictionnaires flottants l'ont nativement.
- **Exceptions.** Au plus 1% d'un tenseur (index `u32` + bits d'origine) ; 0–0.24% sur les checkpoints ci-dessus.
- **Deux métriques.** Sur disque, les codes ont un codage entropique (`Metric::Coded`) ; en VRAM, ils sont compactés à 2 / 4 / 8 bits fixes (`Metric::Packed`), ce qui peut choisir une autre disposition (experts de gpt-oss : le `col_int` du disque coûterait des codes de 8 bits en VRAM, `tile_e2m1` en coûte 4).

### `.amaf` v4

Nouveaux formats de données `row_int` / `col_int` / `group_int` / `tile_int`, `row_e4m3` / `tile_e4m3`, `group_e2m1` / `tile_e2m1` et `f32_wide` (un tenseur `F32` dont les moitiés hautes sont un contenu `BF16` interne, plus des exceptions de moitié basse). Un fichier n'est écrit en v4 que s'il utilise l'un d'eux ; sinon il reste en v3, lisible par les compilations plus anciennes. (v5 et v6 ajoutent les deltas par rapport à un modèle de base et les tables par groupe pour les poids quantifiés compactés.)

### `amafloat-torch`

| Poids source | In VRAM | Décodé en |
| :--- | :--- | :--- |
| `BF16` | Données Huffman, ou codes de grille quand le poids est une grille | `BF16` (ou `FP16` avec `set_dtype`) |
| `FP16` | Données Huffman des valeurs 16 bits | `FP16` |
| `F32` contenant des valeurs `BF16` (≤ 1% d'exceptions) | Données Huffman des moitiés hautes + exceptions | `F32` (exact) |
| `F32` contenant des valeurs `FP16` (≤ 1% d'exceptions) | Données Huffman des valeurs `FP16` + exceptions | `F32` (exact) |
| vrai `F32` | non touché | — |

Les poids liés (embedding + tête LM) sont une seule entrée pour tous leurs modules. Les emplacements de travail sont dimensionnés selon le modèle, et les plus gros poids restent décodés quand les transmettre coûterait plus de VRAM qu'ils n'en économisent (`pin_large=True`).

<a id="limitations"></a>

## ⚠️ Limites

- **Les checkpoints entièrement quantifiés ont été mesurés sur des tenseurs isolés**, pas des fichiers entiers (gpt-oss-20b, Gemma 4 12B QAT, Qwen3-32B FP8). Z-Image-Turbo a été vérifié sur le fragment 3 de 3.
- **Pas encore de benchmark GPU de modèle complet** pour les grands cas (Z-Image-Turbo `F32`, gpt-oss-20b) : les références ne tiennent pas sur un GPU de 4 GB.
- **Le moteur LLM n'utilise pas encore de grilles en VRAM.** `amafloat-run` décode exactement les fichiers `.amaf` v4, mais les tenseurs de grille sont dépliés en `BF16` / Huffman au chargement ; un GEMV de grille fusionné est prévu.
- **Les grilles d'`amafloat-torch` demandent des poids contigus rangés par lignes** ; les autres dispositions se replient sur Huffman.
- Les poids FP8 déquantifiés avec une règle d'échelle autre que `f32`, ou FP4 avec des échelles de groupe `E4M3` (NVFP4) qui ne sont pas exactes en `f32`, peuvent montrer plus d'exceptions ou ne pas être détectés.

<a id="reproduce"></a>

## 🔁 Reproduire

```bash
# On disk: compress, verify bit for bit, inspect the encodings
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat info model.amaf

# What the detector finds in a file (no file written)
cargo run --release -p amafloat-core --example rowint_scan -- model.safetensors

# In VRAM: baseline vs amafloat (bit-identical outputs, peak VRAM, time)
python scripts/bench_torch_wide.py clip models/clip-vit-large-patch14
python scripts/bench_torch_wide.py whisper models/whisper-tiny
python scripts/bench_torch_wide.py taesd models/taesd
python scripts/bench_torch_wide.py lm models/qwen3-0.6b

# One layer: decode + GEMM / GEMV vs BF16, grid vs Huffman (one tensor per file)
python scripts/bench_grid_layers.py tensor.safetensors --tokens 4096,1
```

Mesuré sur une NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, `sm_86`), CUDA 13, PyTorch 2.14. Les temps par couche sont des moyennes sur 50 exécutions après échauffement ; la première configuration mesurée dans un processus peut paraître quelques pour cent plus lente (fréquences froides), donc les exécutions ont été répétées dans les deux ordres.

---

⬅️ [Anciens GPU](older-gpus.md) · [🌐 Toutes les langues](../README.md) · [Toute largeur de bits et 8 bits](varbit-and-8bit.md) ➡️
