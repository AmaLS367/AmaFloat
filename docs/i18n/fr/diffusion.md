🌐 [English](../../../docs/diffusion.md) · [Русский](../ru/diffusion.md) · [简体中文](../zh-CN/diffusion.md) · [日本語](../ja/diffusion.md) · [한국어](../ko/diffusion.md) · [Español](../es/diffusion.md) · [Português (Brasil)](../pt-BR/diffusion.md) · **Français** · [Deutsch](../de/diffusion.md) · [Italiano](../it/diffusion.md) · [Türkçe](../tr/diffusion.md)

[Présentation](README.md) · [Ligne de commande](cli.md) · [Serveur](serving.md) · **Diffusion** · [ComfyUI](comfyui.md) · [Anciens GPU](older-gpus.md) · [Quantification cachée](hidden-quantization.md) · [Toute largeur de bits et 8 bits](varbit-and-8bit.md) · [Benchmarks des modèles](model-benchmarks.md) · [Benchmarks de la communauté](community-benchmarks.md)

> Cette page est une traduction. En cas de différence avec l'[original anglais](../../diffusion.md), c'est l'original qui fait foi.

---

# 🎨 Modèles de diffusion : diffusers et ComfyUI

AmaFloat garde les poids d'un modèle de diffusion d'image ou de vidéo **codés en Huffman dans la VRAM, à environ 2/3 de leur taille BF16**, et décode chaque groupe de couches juste avant son exécution. Le décodage est exact, donc les latents et les images générés sont **identiques à BF16, au bit près**. Cela marche avec tout modèle PyTorch : les DiT, les UNet et les modèles vidéo n'ont besoin d'aucun code par architecture.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB : poids du débruiteur en VRAM et VRAM de pointe pendant la génération, BF16 contre AmaFloat, pour SANA 600M dans diffusers et Wan2.1 1.3B dans ComfyUI" width="900">
</picture>

**Partie 1 · Utiliser :** [diffusers](#diffusers) · [ComfyUI](#comfyui) · [Budget de VRAM](#vram-budget) · [LoRA](#lora)

**Partie 2 · Résultats :** [SANA 600M](#sana-600m) · [Wan2.1 1.3B dans ComfyUI](#wan21-13b-in-comfyui) · [Vitesse selon le budget de VRAM](#speed-vs-vram-budget)

**Partie 3 · Sous le capot :** [Fonctionnement](#how-it-works) · [Intégration à ComfyUI](#comfyui-integration) · [Où passe le temps](#where-the-time-goes) · [Limites](#limitations) · [Reproduire](#reproduce)

> [!TIP]
> **En une ligne :** `amafloat.compress(pipe.transformer)` dans diffusers, ou un nœud **AmaFloat Compress Model** après *Load Diffusion Model* dans ComfyUI. Mêmes images, **de −280 à −896 MiB de VRAM** sur une carte de 4 GB, et un budget de VRAM qui rend la vitesse BF16 quand il reste de la mémoire.

---

# 🚀 Partie 1 · Utiliser

<a id="diffusers"></a>

## 🧨 diffusers

Wheels précompilés pour Windows et Linux x86-64 (glibc 2.28+), pilote NVIDIA 550 ou plus récent, rien à compiler. PyTorch doit être une version CUDA, ou ROCm pour les GPU AMD (expérimental, testé sur une RX 7900 XTX et, [par un utilisateur](community-benchmarks.md#comfyui-results), sur une RX 9070 XT, voir [#45](https://github.com/AmaLS367/AmaFloat/issues/45)) :

```bash
pip install amafloat-torch torch diffusers transformers accelerate
```

<details>
<summary><b>Compiler depuis les sources</b></summary>

Le paquet se trouve dans [`crates/amafloat-torch`](../../../crates/amafloat-torch) et se compile avec maturin (demande Rust et `nvcc`, CUDA 12 ou 13) :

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

Enregistrez une fois, puis chargez sans jamais reconstituer les poids BF16 :

```python
amafloat.save(pipe.transformer, "transformer.amaf.safetensors")   # compressed + every other tensor
# later: build the model on the meta device, then
amafloat.load(model, "transformer.amaf.safetensors")
```

| Appel | Ce qu'il fait |
| :--- | :--- |
| `compress(module, min_numel=65536, exclude=(), offloaded=False, dtypes=(bf16, f16, f32), grid=True, pin_large=True, budget=None)` | Compresse le `weight` de chaque sous-module d'au moins `min_numel` valeurs (`Linear`, `Conv1d/2d/3d`, `Embedding`, ...) : BF16, FP16 et poids F32 contenant des valeurs BF16/FP16 (≤1% d'exceptions, décodés directement en F32). Les poids liés partagent une seule entrée, `grid` compacte les poids préquantifiés (codes `int`/`FP8`/`FP4` + échelles, voir [hidden-quantization.md](hidden-quantization.md)), et `pin_large` garde décodés les plus gros poids quand les transmettre coûterait plus de VRAM qu'ils n'en économisent. |
| `set_budget(module, nbytes=None, reserve=1 << 30)` | Garde des couches décodées dans la limite d'un budget de VRAM, voir [ci-dessous](#vram-budget). |
| `save(module, path)` / `load(module, path)` | Un fichier `.safetensors` avec les poids compressés et tout le reste. |
| `cm.offload()` / `cm.onload()` | Déplace les poids compressés vers la RAM de l'hôte et retour ; `offload()` libère toute leur VRAM. Les poids chargés d'un fichier avec `offloaded=True` retournent au mappage du fichier, que l'OS peut récupérer. |
| `cm.set_dtype(torch.float16)` | Décode directement en FP16, exactement comme `weight.to(torch.float16)` l'arrondirait, pour les pipelines qui calculent en FP16. Accepte aussi une fonction du module, pour un dtype par couche. |

`cm` est le `CompressedModel` que renvoient `compress` / `load` (aussi `module._amafloat`). Inférence seulement : lancez sous `torch.no_grad()`.

<a id="comfyui"></a>

## 🧩 ComfyUI

Les nœuds sont dans [`comfyui/`](../../../comfyui), catégorie **AmaFloat**. Le **[guide illustré](comfyui.md)** couvre l'installation, les workflows, les réglages et les LoRA.

<img src="../../assets/comfyui/compress.webp" alt="Un workflow ComfyUI avec le nœud AmaFloat Compress Model entre Load Checkpoint et KSampler" width="900">

| Nœud | |
| :--- | :--- |
| 🗜️ **AmaFloat Compress Model** | `MODEL` → `MODEL`. Placez-le juste après *Load Diffusion Model* (checkpoint BF16, `weight_dtype` par défaut). Encode sur le CPU en quelques secondes. |
| 💾 **AmaFloat Save Compressed Model** | Écrit `models/diffusion_models/<name>.amaf.safetensors`. |
| 📂 **AmaFloat Load Compressed Model** | Charge ce fichier : les poids BF16 n'existent jamais, ni en RAM ni en VRAM. |
| 🎨 **AmaFloat LoRA** | Applique un LoRA qui reste compressé lui aussi. Enchaînez-en plusieurs pour les combiner, voir [LoRA](#lora). |

Installez-les avec une commande dans le dossier de ComfyUI (pilote NVIDIA 550+, rien à compiler) :

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

Windows portable, mises à jour et dépannage : [comfyui/README.md](comfyui.md#-install).

Les poids compressés suivent la gestion des modèles de ComfyUI : ils vont sur le GPU quand ComfyUI charge le modèle et retournent dans la RAM de l'hôte quand il le décharge, p. ex. pour faire de la place à l'encodeur de texte ou au VAE.

<a id="vram-budget"></a>

## 🎚️ Budget de VRAM

La compression fait tenir un modèle ; la VRAM libre rachète la vitesse. Les couches comprises dans le budget sont décodées une fois et le restent (*resident*), elles ne coûtent donc plus aucun décodage :

```python
amafloat.set_budget(pipe.transformer)              # all free VRAM, minus 1 GiB for activations
amafloat.set_budget(pipe.transformer, 256 << 20)   # at most 256 MiB more than fully compressed
amafloat.set_budget(pipe.transformer, 0)           # fully compressed again
```

Dans ComfyUI, le même réglage est l'entrée `budget_mb` des nœuds : `0` = entièrement compressé, `-1` = ce qui est libre après la première étape d'échantillonnage, moins `reserve_mb`.

- 🎯 Les couches avec le moins de calcul par octet de poids passent d'abord (mesuré à la première passe avant, p. ex. K/V de l'attention croisée sur le prompt) : leur décodage est le plus difficile à masquer.
- 🔁 Le budget peut changer à tout moment, les sorties restent identiques au bit près.
- ⚡ Avec tout le budget, le modèle tourne à la vitesse BF16 avec la mémoire BF16. Sur la carte de 4 GB, le pipeline complet de SANA avec `set_budget()` rend résidentes les 285 couches : 7.28 s par image contre 7.24 s pour BF16, dans la variation entre exécutions.

<a id="lora"></a>

## 🎨 LoRA

Chargez autant de LoRA que vous voulez sur un modèle compressé et choisissez les actifs pour chaque image :

```python
amafloat.load_lora(pipe.transformer, "style.safetensors", "style", pipeline=pipe)
amafloat.load_lora(pipe.transformer, "lcm.safetensors", "lcm", pipeline=pipe)
amafloat.set_loras(pipe.transformer, {"style": 0.8, "lcm": 1.0})   # both at once
amafloat.set_loras(pipe.transformer, {"style": 0.5})               # one of them, weaker
amafloat.set_loras(pipe.transformer, {})                           # the base model, bit for bit
amafloat.loras(pipe.transformer)                                   # strength, layers, RAM and VRAM of each
amafloat.unload_lora(pipe.transformer, "lcm")
```

- 💾 **Les LoRA sont compressés aussi**, sans perte. Un LoRA inactif attend en RAM et ne prend pas de VRAM. Un actif est en VRAM, toujours compressé, et se décode avec ses couches. `keep="vram"` garde un inactif sur le GPU.
- ➕ **Un LoRA simple tourne à côté de sa couche** (`Wx + s·B(Ax)`) : les poids de base ne sont pas touchés.
- 🔀 **DoRA, LoHa, LoKr et les différences de poids** sont fusionnés dans chaque poids après son décodage.
- 🔑 `pipeline=` laisse diffusers traduire les noms de clés des autres outils d'entraînement. PEFT n'est pas nécessaire. Les clés sans correspondance sont signalées, pas ignorées en silence.
- ✂️ `dtype=torch.bfloat16` arrondit d'abord un LoRA FP16 ou F32. C'est avec perte, mais cela prend moins de mémoire.

| Six LoRA publics | Format | Taille compressée |
| :--- | :--- | ---: |
| Z-Image (deux styles), FLUX.1 realism | BF16 | 71 % |
| Distillation de Wan2.1 14B, rang 4 | BF16 | 78 % |
| LCM SD 1.5, SDXL cereal box | FP16 | 86-87 % |

Mesuré sur les 40 premiers MB de chaque fichier (FLUX.1 : en entier).

SANA 600M, 1024 px, RTX 3050, un LoRA de rang 32 sur les 224 projections d'attention (31.5 MiB dans le fichier, 22.8 MiB en RAM) :

| LoRA actifs | Étape | VRAM |
| :--- | ---: | ---: |
| 0 | 365 ms | |
| 1 | 393 ms (+7 %) | +23 MiB |
| 3 | 407 ms (+10 %) | +69 MiB |

- Le premier LoRA coûte le plus : tous les actifs sont ajoutés en une seule passe sur la sortie de la couche.
- Changer l'ensemble actif prend environ 20 ms ; ne changer que les intensités ne reconstruit rien.
- Un ensemble de LoRA s'applique à tout le lot.

Pour inscrire définitivement une LoRA, une DoRA ou d'autres changements dans un fichier `.amaf`, voir les [modifications](../../modifications.md).

---

# 📊 Partie 2 · Résultats

Tout sur une **RTX 3050 Laptop GPU** (4 GB, sm_86, 40 W), PyTorch 2.14.1 + CUDA 13.0.

<a id="sana-600m"></a>

## 🖼️ SANA 600M · diffusers

[SANA 600M 1024px](https://hf.co/Efficient-Large-Model/Sana_600M_1024px_diffusers), diffusers 0.43.0, 1024×1024, 20 étapes, CFG, graine 42.

📦 **Prêt à télécharger :** [Sana-600M-1024px-AmaFloat](https://huggingface.co/AmaLS367/Sana-600M-1024px-AmaFloat), 0.81 GB.

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| Latents finaux | `f38b0fb58a80e1a3…` | `f38b0fb58a80e1a3…` | ✅ **identiques** (écart abs. max 0.0) |
| PNG décodé | | | ✅ **identique à l'octet près** |
| Poids du transformer en VRAM (285 couches) | 1124 MiB | **835 MiB** | 68.6 % compressé + 63 MiB d'espace de travail |
| Alloué après le chargement (transformer + VAE) | 1735 MiB | **1453 MiB** | −282 MiB |
| Pointe pendant le débruitage | 1815 MiB | **1535 MiB** | −280 MiB |
| Pointe avec le décodage du VAE, sans tuiles | 3416 MiB | **3136 MiB** | −280 MiB |
| Temps de débruitage par image | 7.19 s | 7.50 s | +4.3 % |
| Chargement (`from_pretrained` + compress + `.to`) | 0.75 s | 1.41 s | +0.66 s, encodage sur CPU |

Étape du transformer seule (lot CFG 2), ms, moyenne de 3 tours entrelacés :

| Résolution | BF16 | AmaFloat | contre BF16 |
| :--- | ---: | ---: | ---: |
| 512² | 101.2 | 112.9 | +11.6 % |
| 1024² | 348.8 | 356.4 | +2.2 % |
| 2048² | 1352.2 | 1361.5 | **+0.7 %** |

**Lire les chiffres**

- ✅ **La même image.** Le décodeur reconstruit chaque poids exactement, donc tout le pipeline est le pipeline BF16 : mêmes latents, mêmes octets PNG.
- 💾 **−280 MiB sur un débruiteur de 1.1 GB.** Les couches compressées prennent 68.6 % de leur taille BF16.
- 📈 **Plus l'image est grande, moins le décodage coûte.** Décoder tout le transformer coûte environ 13 ms par étape à toute résolution, tandis que le calcul croît avec le nombre de pixels : +11.6 % à 512², +0.7 % à 2048². Les modèles vidéo, avec des milliers de tokens par étape, sont du côté bon marché.

<a id="wan21-13b-in-comfyui"></a>

## 🎬 Wan2.1 1.3B dans ComfyUI

ComfyUI 0.48.0 avec sa VRAM dynamique par défaut, [`wan2.1_t2v_1.3B_bf16.safetensors`](https://hf.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged), texte vers vidéo, 480×320, 17 images, 10 étapes, CFG 5, euler.

📦 **Prêt à télécharger :** [Wan2.1-T2V-1.3B-AmaFloat](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat), 1.95 GB.

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| Latents | `361fad6c…` | `361fad6c…` | ✅ **identiques** |
| Poids du débruiteur en VRAM (307 couches) | 2704 MiB | **1922 MiB** | 68.8 % compressé + espace de travail |
| **VRAM de pointe pendant l'échantillonnage** (`nvidia-smi`) | 3370 MiB | **2474 MiB** | **−896 MiB** |
| Étape du transformer, ms (moyenne de 12) | 1829.6 | 1873.2 | +2.4 % |
| … avec `budget_mb = 768` | | 1847.6 | +1.0 % |

Également identiques au bit près : *Save* → *Load Compressed Model*, `budget_mb = -1` et l'ancien gestionnaire de patchs (`--disable-dynamic-vram --bf16-unet`, latents `4755b2fb…` dans les deux cas).

**Lire les chiffres**

- 💾 **Presque 900 MiB libérés sur une carte de 4 GB**, un quart : de la place pour un clip plus long, une résolution plus haute ou le VAE à côté du modèle.
- ⚖️ **+2.4 % par étape** entièrement compressé, +1.0 % avec 768 MiB de budget.
- 🏎️ **Plus rapide que BF16 quand BF16 ne tient pas.** Avec l'ancien gestionnaire de patchs, le modèle BF16 ne tient pas à côté de ses activations, donc ComfyUI en garde une partie dans la RAM de l'hôte : là, AmaFloat tourne à **1.77 s par étape contre 1.91 s** et culmine 508 MiB plus bas (2474 contre 2982 MiB).
- 🧠 **ComfyUI calcule ce modèle en FP16** sur des GPU comme celui-ci. AmaFloat décode directement en FP16, arrondi exactement comme la conversion de ComfyUI, donc il n'y a pas de conversion en plus par étape et le résultat reste identique au bit près.

<a id="speed-vs-vram-budget"></a>

## 🎚️ Vitesse selon le budget de VRAM

SANA 600M, étape du transformer, ms, moyenne de 3 tours entrelacés. *Poids* = VRAM des couches compressées : compressé + résident + espace de travail. La référence BF16 a ici `requires_grad` désactivé (le même chemin de matmul qu'AmaFloat), donc les écarts sont un peu plus grands que dans le tableau ci-dessus.

| Budget | Couches résidentes (512² / 1024²) | Poids | 512² | 1024² |
| :--- | :--- | ---: | ---: | ---: |
| BF16 | — | 1124 MiB | 102.2 | 359.3 |
| 0 (entièrement compressé) | 0 / 0 | **835 MiB** | 114.1 (+11.7 %) | 371.9 (+3.5 %) |
| 64 MiB | 18 / 66 | 899 MiB | 112.6 (+10.2 %) | 370.6 (+3.1 %) |
| 128 MiB | 37 / 82 | 963 MiB | 109.9 (+7.5 %) | 369.1 (+2.7 %) |
| 256 MiB | 163 / 162 | 1088 MiB | 105.2 (+3.0 %) | 364.2 (+1.4 %) |
| tout | 285 / 285 | 1124 MiB | **102.2 (+0.0 %)** | **361.5 (+0.6 %)** |

Le temps par étape baisse à peu près linéairement avec les octets gardés résidents : sur un GPU limité par la mémoire, le décodage se paie en trafic mémoire, où qu'il soit planifié. Choisissez le point de la droite qui convient à votre carte.

---

# 🔧 Partie 3 · Sous le capot

<a id="how-it-works"></a>

## ⚙️ Fonctionnement

1. **Encoder une fois, sur le CPU.** Chaque grand poids BF16 est complété en lignes de 256 valeurs et stocké dans la même disposition que le chemin GEMV d'AmaFloat : l'octet haut (le signe et les 7 bits hauts de l'exposant) est codé en Huffman par tenseur, l'octet bas reste brut. Les petits poids (< 65536 valeurs) restent en BF16.
2. **Décoder par groupe de couches.** Les couches consécutives sont regroupées en *unités* de 16 M de valeurs au plus. Un pre-hook de forward décode une unité dans l'un de deux emplacements de travail en un seul lancement de noyau ([`kernels/flat.cu`](../../../crates/amafloat-torch/kernels/flat.cu)) : un thread par flux Huffman, un warp écrit 512 octets contigus par groupe de lignes. Il écrit du BF16 à **~93 GB/s** sur la RTX 3050, plus vite qu'un simple `copy_` du même tenseur.
3. **Précharger sur un flux secondaire.** Pendant que l'unité *i* calcule depuis un emplacement, l'unité *i + 1* est décodée dans l'autre. L'ordre des unités est appris à la première passe avant. Les blocs de décodage de 64 threads tiennent à côté des blocs GEMM de cuBLAS sur le même SM.
4. **La même disposition que l'original.** Les vues décodées gardent les strides d'origine (cuBLAS et cuDNN choisissent leurs noyaux selon le stride), donc chaque GEMM et chaque convolution tourne exactement comme sur le modèle BF16.

<a id="comfyui-integration"></a>

## 🧩 Intégration à ComfyUI

- 🔌 **Hors du chargeur de poids de ComfyUI.** Les couches compressées deviennent de simples modules `torch.nn` dont le forward convertit poids et biais vers le dtype de l'entrée, comme `comfy.ops`. Le chargeur à VRAM dynamique de ComfyUI ne prépare ni ne convertit alors leurs poids ; les biais et tous les autres paramètres restent sous son contrôle.
- 🎯 **Décodé dans le dtype de ComfyUI.** Chaque couche est décodée directement dans le dtype vers lequel ComfyUI la convertirait (`weight_comfy_model_dtype`) : FP16 pour la plupart des couches quand ComfyUI calcule en FP16, BF16 pour le reste. La sortie FP16 du noyau arrondit au pair le plus proche, vérifiée face à `weight.to(torch.float16)` sur les 65 280 valeurs BF16 non NaN.
- 🔄 **Se charge et se décharge avec le modèle.** Les callbacks `ON_LOAD` / `ON_DETACH` du `ModelPatcher` déplacent les poids compressés vers le GPU et retour. Le déchargement libère toute leur VRAM (2.2 GB → 17 MB sur Wan2.1 1.3B).
- 📏 **Budget automatique mesuré.** `budget_mb = -1` est résolu après la première étape d'échantillonnage : la VRAM libre, moins la mémoire de travail mesurée pendant cette étape, moins `reserve_mb`.

<a id="where-the-time-goes"></a>

## ⏱️ Où passe le temps

Un débruiteur est limité par le calcul (des milliers de tokens par poids), donc des poids compressés ne peuvent pas accélérer ses GEMM. BF16 lit chaque poids une fois par étape ; AmaFloat lit en plus la copie compressée et écrit la copie décodée, environ 1.7× les octets des poids. Le flux secondaire en masque une partie, pas tout :

- Sur Wan2.1 1.3B, les noyaux de décodage prennent 31 ms d'une étape de 1.9 s ; les GEMM durent ~3 % de plus tant qu'ils partagent la bande passante mémoire avec le décodeur, et le flux de calcul attend ~30 ms par étape les décodages.
- Sur SANA, le décodage de tout le transformer prend 13.2 ms par étape, c'est pourquoi sa part baisse avec la résolution.

Ce qui a été essayé sur la 3050 :

| Variante | Étape à 1024² contre BF16 |
| :--- | ---: |
| Décoder sur le flux de calcul, blocs de 256 threads | +2.6 % |
| Préchargement sur flux secondaire, blocs de 256 threads | de +1.9 à +2.3 % |
| **Préchargement sur flux secondaire, blocs de 64 threads (par défaut)** | **de +1.6 à +2.5 %** |
| Décodage sur flux secondaire limité à 1 / 2 / 4 blocs par SM | +8.4 / +5.1 / +3.4 % |

- Limiter le décodage en arrière-plan à quelques blocs par SM le fait finir trop tard : le flux de calcul l'attend.
- Une priorité plus haute pour le flux secondaire n'a rien changé.
- Les paramètres de diffusers ont `requires_grad=True`, donc avec BF16 `torch.matmul` replie les entrées 3-D avec une copie en plus ; les vues décodées d'AmaFloat ne demandent pas de grad et l'évitent (~4 ms par étape sur SANA). Les tableaux diffusers ci-dessus incluent cet effet.

<a id="limitations"></a>

## ⚠️ Limites

- 🔤 **Formats de poids.** Les poids natifs `BF16` et `FP16` sont toujours compressés ; les poids `F32` contenant des valeurs `BF16` ou `FP16` (≤1% d'exceptions) sont décodés directement en `F32`, et les vrais poids `F32` ne sont pas touchés. Dans ComfyUI, les couches `int8_tensorwise` sont compressées aussi ; les autres fichiers quantifiés ne le sont pas. Les grilles préquantifiées demandent des tenseurs contigus rangés par lignes.
- 🧩 **L'ancien gestionnaire de patchs de ComfyUI** (`--disable-dynamic-vram`) convertit les checkpoints BF16 en FP16 au chargement sur les GPU où il calcule en FP16 : démarrez-le alors avec `--bf16-unet`. Le mode à VRAM dynamique par défaut n'a besoin de rien.
- 🩹 **Les chargeurs de LoRA de ComfyUI :** appliquez-les après le nœud de compression ou de chargement du modèle compressé. Le calculateur de patchs de ComfyUI opère sur des poids décodés individuels, y compris des tranches QKV fusionnées. Le chargeur bypass expérimental accepte les adaptateurs qui visent des matrices de poids complètes. Les patchs qui changent la forme et ceux des poids liés demandent une prise en charge supplémentaire ; l'enregistrement des checkpoints compressés stocke les poids de base.
- 🐍 **Pas de `torch.compile` ni de CUDA graphs** : la planification du décodage tourne dans des hooks de forward Python.
- 🧪 **Inférence seulement** (`torch.no_grad()`).

Ensuite : FLUX.1, Wan2.1 14B et SD3.5 sur de plus gros GPU, Wan2.1 1.3B avec son vrai encodeur de texte.

### API de chargement et d'adaptation

Les intégrations personnalisées utilisent `amafloat.integration` au lieu d'importer `_model` ou les constantes d'encodage du checkpoint. `cm.weights()` renvoie des descriptions `WeightInfo` immuables : noms, modules, formes, dtypes d'origine et de sortie et poids liés. `CompressedCheckpoint(path).empty_state()` fournit des tenseurs meta pour la détection du modèle ; `.state()` lit les tenseurs ordinaires tandis que `amafloat.load` détient les poids compressés.

Enveloppez un callback de poids décodés avec `weight_transform` pour recevoir un `WeightInfo` au lieu d'entrées de l'ordonnanceur. `LoraFactor`, `LoraBranch` et `add_lora_branches` gèrent des facteurs décodés avec leur couche via `cm.set_factors`. Utilisez `cm.profile_budget(callback)` pour mesurer une passe puis appliquer son budget mémoire, `cm.baking` pour inspecter la recompression, et `cm.reset_weight(name)` pour restaurer un substitut déchargé après un chargeur de modèle. Gardez dans l'intégration les hooks et l'état des clones qui lui sont propres. Les nœuds ComfyUI et leur wheel AmaFloat doivent tous deux inclure cette API ; installer seulement les nœuds ne met pas à jour un ancien wheel.

Pour un compteur mémoire qui prend une référence avant la passe, utilisez `cm.profile_budget(budget_factory=make_meter)` : AmaFloat libère les poids résidents avant d'appeler `make_meter`, puis évalue le callback de budget renvoyé après la passe.

<a id="reproduce"></a>

## 🔁 Reproduire

SANA, pipeline complet ([`scripts/diffusion_bench.py`](../../../scripts/diffusion_bench.py)) :

```bash
python scripts/diffusion_bench.py embed   --model models/sana-600m-1024 --out out/diff  # text encoder once, on the CPU
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode bf16
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode amaf  # --budget auto | MiB
python scripts/diffusion_bench.py compare --out out/diff                                     # latents identical?
```

Méthodologie :

- Les embeddings du prompt sont calculés une seule fois, donc seuls le débruiteur et le VAE sont sur le GPU : l'encodeur de texte Gemma 2 2.6B de SANA ne tient pas à côté d'eux dans 4 GB. Dans les exécutions Wan, le conditionnement est aléatoire (l'encodeur UMT5-XXL de 11 GB ne tenait pas sur le disque de la machine de test), ce qui ne change pas le coût d'une étape de débruitage.
- Le GPU est refroidi à ≤ 55 °C avant chaque exécution, et les exécutions BF16 et AmaFloat sont entrelacées. Le GPU du portable perd ~5 % sur 12 étapes en chauffant, donc les temps par étape de Wan viennent de 12 étapes consécutives depuis un GPU refroidi, dans la même séquence pour les deux.
- Le checkpoint de SANA est la variante fp16 chargée en BF16 : le pipeline BF16 est la référence.

LoRAs ([`scripts/bench_lora.py`](../../../scripts/bench_lora.py)):

```bash
python scripts/bench_lora.py models/sana-600m-1024/transformer
```

---

⬅️ [Serveur](serving.md) · [🌐 Toutes les langues](../README.md) · [ComfyUI](comfyui.md) ➡️
