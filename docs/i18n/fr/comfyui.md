🌐 [English](../../../comfyui/README.md) · [Русский](../ru/comfyui.md) · [简体中文](../zh-CN/comfyui.md) · [日本語](../ja/comfyui.md) · [한국어](../ko/comfyui.md) · [Español](../es/comfyui.md) · [Português (Brasil)](../pt-BR/comfyui.md) · **Français** · [Deutsch](../de/comfyui.md) · [Italiano](../it/comfyui.md) · [Türkçe](../tr/comfyui.md)

[Présentation](README.md) · [Ligne de commande](cli.md) · [Serveur](serving.md) · [Diffusion](diffusion.md) · **ComfyUI** · [Anciens GPU](older-gpus.md) · [Quantification cachée](hidden-quantization.md) · [Toute largeur de bits et 8 bits](varbit-and-8bit.md) · [Benchmarks des modèles](model-benchmarks.md) · [Benchmarks de la communauté](community-benchmarks.md)

> Cette page est une traduction. En cas de différence avec l'[original anglais](../../../comfyui/README.md), c'est l'original qui fait foi.

---

# 🧩 Nœuds AmaFloat pour ComfyUI

**Les mêmes images avec moins de VRAM.** AmaFloat garde les grandes couches d'un modèle de diffusion compressées sur le GPU et décode chacune juste avant son exécution. La compression est sans perte : rien n'est quantifié, et le résultat correspond au modèle d'origine **au pixel près**.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/compress.webp" alt="Un workflow ComfyUI avec le nœud AmaFloat Compress Model entre Load Checkpoint et KSampler, et l'image générée d'un renard" width="900">

**Commencer :** [Installer](#-install) · [Premier workflow](#-first-workflow) · [Enregistrer et recharger](#-save-once-load-compressed)

**Régler :** [Ce que vous économisez](#-what-you-save) · [Réglages](#-settings) · [LoRA](#-lora) · [Limites](#-limitations) · [Dépannage](#-troubleshooting)

> [!TIP]
> **En une ligne :** placez **AmaFloat Compress Model** entre votre chargeur de modèle et le sampler. Les modèles en **BF16** gagnent le plus, environ un tiers de leurs poids.

<a id="-install"></a>

## 📦 Installer

Une commande, lancée **dans votre dossier ComfyUI**. Pas de Rust, pas de toolkit CUDA, rien à compiler.

**Linux** (et Windows avec une installation manuelle, dans son environnement activé : `python -` au lieu de `python3 -`)

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

**Windows portable**, dans le dossier contenant `run_nvidia_gpu.bat` :

```bat
curl.exe -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | .\python_embeded\python.exe -
```

Redémarrez ComfyUI : les nœuds sont dans la catégorie **AmaFloat**. Relancez la même commande pour mettre à jour.

L'installateur trouve ComfyUI et son Python (`.venv`, `venv`, `python_embeded` ou l'environnement actif), ajoute le wheel précompilé `amafloat-torch`, copie les nœuds dans `custom_nodes/ComfyUI-AmaFloat` et vérifie sur votre GPU que les sorties sont identiques au bit près. Il ne touche pas au PyTorch de ComfyUI.

> [!IMPORTANT]
> Demande un GPU NVIDIA avec pilote 550 ou plus récent, sous Windows ou Linux x86-64 (glibc 2.28+). GTX 10xx : avec une compilation de PyTorch qui prend encore en charge Pascal (CUDA 12.6) ; pas encore testé sur l'une d'elles.
> GPU AMD : expérimental, avec PyTorch pour ROCm et `amafloat-torch` 0.4.0 ou plus récent. Le décodeur est compilé pour votre carte à la première utilisation. Testé sur une RX 7900 XTX (identique au bit près) et, [par un utilisateur](https://github.com/AmaLS367/AmaFloat/blob/master/docs/community-benchmarks.md#comfyui-results), sur une RX 9070 XT (image identique) ; signalez les autres cartes dans [#45](https://github.com/AmaLS367/AmaFloat/issues/45).
>

<details>
<summary><b>Si quelque chose se passe mal</b></summary>

| Message | Solution |
| :--- | :--- |
| *ComfyUI not found* | Ajoutez `--comfyui /path/to/ComfyUI` après le `-` final. |
| *no Python with PyTorch found* | Activez d'abord l'environnement de ComfyUI, ou ajoutez `--python /path/to/python`. |
| *the package install failed* sous Windows | Fermez ComfyUI et relancez la commande. |
| *the GPU check failed* | Mettez à jour le pilote NVIDIA. |
| `IMPORT FAILED` dans le journal de ComfyUI | La ligne du journal juste au-dessus contient la commande exacte à lancer. |

</details>

<details>
<summary><b>Compiler depuis les sources</b></summary>

Demande Rust et `nvcc` (CUDA 12 ou 13) :

```bash
cd AmaFloat/crates/amafloat-torch
uvx "maturin>=1.7,<2" build --release --out dist
python3 ../../comfyui/install.py --comfyui /path/to/ComfyUI --wheel dist/amafloat_torch-*.whl
```

</details>

Pour des installations ou des benchmarks reproductibles, utilisez un checkout complet au tag ou au commit choisi et un wheel sélectionné explicitement et vérifié, issu des mêmes sources (ou une version publiée correspondante). Notez séparément le commit du checkout et la version et le SHA-256 du wheel. Lancez l'installateur du checkout avec des chemins explicites, par exemple :

```bash
python3 /path/to/AmaFloat/comfyui/install.py --comfyui /path/to/ComfyUI --python /path/to/python --wheel /path/to/amafloat_torch-0.4.1-cp39-abi3-manylinux_2_28_x86_64.whl
```

L'installateur copie alors les fichiers des nœuds situés à côté de lui, au lieu de les récupérer sur GitHub. Figer seulement l'URL de l'installateur passé par pipe ne fige pas les nœuds : avec `--wheel` le repli réseau les télécharge depuis master, sinon ceux faits pour le wheel publié. Sans `--wheel`, les prérequis indiquent une version minimale du paquet plutôt qu'un wheel exact. Contrôlez la version du paquet installé et les fichiers des nœuds avant de comparer des résultats.

<a id="-first-workflow"></a>

## 🚀 Premier workflow

**1. Trouvez le nœud.** Double-cliquez sur un endroit vide du canevas et tapez `AmaFloat`.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/search.webp" alt="La recherche de nœuds de ComfyUI avec les trois nœuds AmaFloat" width="800">

**2. Connectez-le.** Prenez la sortie `MODEL` de *Load Checkpoint* ou *Load Diffusion Model* (avec `weight_dtype` sur `default`), faites-la passer par **AmaFloat Compress Model** puis vers le sampler. CLIP et VAE restent connectés comme avant, comme sur l'image en haut.

**3. Appuyez sur Run.** La première exécution encode les poids sur le CPU, quelques secondes par GB. La console de ComfyUI montre ensuite ce qui a été économisé :

```text
AmaFloat: 280 layers, 1639 -> 1435 MiB
```

**Est-ce vraiment la même image ?** Même graine et mêmes réglages, Stable Diffusion 1.5, avec et sans AmaFloat :

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/identical.webp" alt="L'image d'origine, l'image AmaFloat et leur différence, qui est noire : zéro à chaque pixel" width="900">

<a id="-save-once-load-compressed"></a>

## 💾 Enregistrer une fois, charger compressé

Évitez l'encodage la prochaine fois et gardez un fichier plus petit sur disque. Lancez ceci une fois :

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/save.webp" alt="Load Checkpoint, AmaFloat Compress Model et AmaFloat Save Compressed Model à la suite" width="900">

Il écrit `models/diffusion_models/<filename>.amaf.safetensors`. Ensuite, utilisez **AmaFloat Load Compressed Model** à la place du chargeur d'origine. Les poids en taille réelle ne sont jamais décompressés en entier, ni en RAM ni en VRAM.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/load.webp" alt="Un workflow où AmaFloat Load Compressed Model alimente le KSampler, tandis que CLIP et VAE viennent de Load Checkpoint" width="900">

> [!NOTE]
> Le fichier ne contient que le modèle de diffusion. CLIP et VAE viennent toujours de leurs propres chargeurs, ou du checkpoint d'origine comme ci-dessus. Si un nouveau fichier manque dans la liste, appuyez sur `R` pour rafraîchir les nœuds.

<details>
<summary><b>Compresser sans ComfyUI ni GPU</b></summary>

La [ligne de commande `amafloat`](https://github.com/AmaLS367/AmaFloat/blob/master/docs/cli.md) crée des fichiers `.amaf` que lit le même chargeur :

```bash
pip install amafloat
amafloat compress model.safetensors models/diffusion_models/model.amaf
```

Le chargeur réencode un tel fichier pour le GPU, donc il se charge plus lentement qu'un `.amaf.safetensors`. Le checkpoint doit utiliser l'organisation de clés de ComfyUI, pas celle de diffusers.

</details>

**Les encodeurs de texte** ont aussi un chargeur : **AmaFloat Load Compressed CLIP** (nécessite `amafloat-torch` 0.4.1) lit un fichier `.amaf.safetensors` dans `models/text_encoders`. Pour l'instant il a été testé avec l'encodeur de MiniMax H3.

> [!TIP]
> **Vidéo avec son sur un portable de 4 GB :** MiniMax H3 avec son encodeur de texte de 32B, en [workflow prêt à l'emploi](https://github.com/AmaLS367/AmaFloat/blob/master/docs/big-models-laptop.md#minimax-h3).

> [!TIP]
> **Essayez un fichier tout prêt :** [Wan2.1 T2V 1.3B](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat), 1.95 GB au lieu de 2.84 GB. Placez-le dans `models/diffusion_models/`.

<a id="-what-you-save"></a>

## 📊 Ce que vous économisez

Cela dépend du format du checkpoint, pas du genre de modèle :

| Poids dans le fichier | Économie typique | |
| :--- | ---: | :--- |
| **BF16** | **environ 31 %** | ✅ Le meilleur cas : Wan2.1, MOSS Image et la plupart des modèles récents publiés en BF16 |
| **FP16** | environ 12 % | 🟡 Un petit gain : Stable Diffusion 1.5 et d'autres checkpoints plus anciens |
| **F32** contenant des valeurs BF16 ou FP16 | à partir d'environ 45 % | ✅ Détecté automatiquement |
| **int8** au format `int8_tensorwise` de ComfyUI | environ 11 % | 🟡 Compressé en plus de la quantification (`amafloat-torch` 0.3.0) |
| FP8, GGUF, NF4 | aucune | ❌ Déjà quantifié, non pris en charge |

Mesuré sur une RTX 3050 Laptop GPU de 4 GB :

| | Wan2.1 1.3B, **BF16** | Stable Diffusion 1.5, **FP16** |
| :--- | ---: | ---: |
| Poids du modèle en VRAM | 2704 → **1922 MiB** | 1639 → **1435 MiB** ¹ |
| VRAM de pointe | 3370 → **2474 MiB** | 2934 → **2710 MiB** |
| Temps | +2.4 % par étape | 6.0 → 6.9 s par image |
| Sortie | ✅ latents identiques | ✅ pixels identiques, 6 graines sur 6 |

<sub>¹ Sans les tampons de décodage, que le chiffre de Wan2.1 inclut. Wan2.1 : 480×320, 17 images. SD 1.5 : 512×512, 20 étapes, exécutions suivantes avec le modèle chargé.</sub>

**Lire les chiffres**

- 💾 **C'est en BF16 que ça paie :** presque 900 MiB de moins sur une carte de 4 GB, de la place pour un clip plus long ou une résolution plus haute.
- 🟡 **Il y a moins à presser en FP16.** Ses valeurs utilisent davantage leurs bits, donc un codeur sans perte trouve moins à retirer. Avec SD 1.5, vous libérez environ 220 MiB et attendez environ une seconde de plus par image. Si le modèle tient déjà, vous n'avez pas besoin d'AmaFloat pour lui.
- ⏱️ **Les petites étapes rapides laissent plus voir le décodage** que les grandes : le travail par étape est le même, et il y a moins de calcul derrière lequel le cacher.

Plus de benchmarks et fonctionnement : [guide de diffusion](https://github.com/AmaLS367/AmaFloat/blob/master/docs/diffusion.md).

<a id="-settings"></a>

## 🎛️ Réglages

| Réglage | Par défaut | Ce qu'il fait |
| :--- | :--- | :--- |
| `budget_mb` | `0` | VRAM supplémentaire, en MiB, pour des couches qui restent décodées. Elles ne coûtent aucun temps de décodage. |
| `reserve_mb` | `1024` | Avec `budget_mb = -1` : la quantité de VRAM à laisser libre pour le VAE et d'autres tâches. |
| `host_streaming` | `auto` | Garder les poids compressés en RAM et les transmettre au GPU. `auto` ne regarde que la taille des poids : pour de grandes vidéos, mettez `on` si la console prévient que le modèle ne tiendra probablement pas. |
| `min_numel` | `65536` | Les poids avec moins de valeurs restent tels quels. Inutile d'y toucher. |

**Quel `budget_mb` ?**

| Vous voulez | Réglez |
| :--- | :--- |
| 💾 Le moins de VRAM possible | `0` |
| ⚖️ Un peu plus de vitesse | par exemple `768` : Wan2.1 passe de +2.4 % à +1.0 % par étape |
| 🏎️ Utiliser tout ce qui est libre | `-1` : mesuré après la première étape, moins `reserve_mb` |

N'augmentez le budget que si le modèle tient déjà : la VRAM de pointe croît avec lui. Les images restent identiques avec toute valeur.

**Modèle plus grand que votre VRAM ?** Laissez `host_streaming` sur `auto`. Quand le modèle compressé ne tient pas, ses couches sont transmises depuis la RAM à chaque étape. C'est plus lent, car tout traverse le bus PCIe, mais ça tourne. `on` force ce mode et `off` garde les poids en VRAM. Sous Linux, quand ils ne tiennent pas non plus dans la RAM libre, ils sont lus depuis le SSD à chaque pas (`amafloat-torch` 0.4.1). Ce mode épingle les poids compressés en RAM, sauf si ComfyUI tourne avec `--disable-pinned-memory` (moins de RAM, transmission plus lente).

ComfyUI gère toujours la mémoire : les poids compressés quittent le GPU quand il a besoin de place pour l'encodeur de texte ou le VAE. Les modèles inutilisés leur font de la place. Les poids avec une LoRA fusionnée attendent en RAM le lancement suivant, s'il en reste assez.

<a id="-lora"></a>

## 🎨 LoRA

Chargez les LoRA **après** le nœud AmaFloat. Enchaînez-en plusieurs pour les combiner :

```text
AmaFloat Compress Model  →  AmaFloat LoRA  →  AmaFloat LoRA  →  KSampler
```

**AmaFloat LoRA** (demande `amafloat-torch` 0.3.0) garde aussi le LoRA compressé :

| Réglage | Par défaut | Ce qu'il fait |
| :--- | :--- | :--- |
| `strength` | `1.0` | Comme dans *Load LoRA*. |
| `keep` | `ram` | Où le LoRA attend quand il ne sert pas. `vram` : y revenir ne demande aucun transfert. |
| `precision` | `exact` | `bf16` arrondit les LoRA FP16 et F32 pour prendre moins de mémoire. |

- Un LoRA inutilisé ne prend pas de VRAM. Ceux utilisés récemment restent compressés en RAM, jusqu'à 2 GiB par modèle.
- Un LoRA simple tourne à côté de sa couche au lieu d'y être fusionné à chaque étape. Avec un LoRA de rang 128 sur Wan2.1 1.3B, un petit test a tourné en 1.05 s au lieu de 1.29 s. Le LoRA est alors en VRAM : 313 MB, ou 251 MB avec `bf16`.
- L'image peut différer légèrement de *Load LoRA*, qui arrondit les poids fusionnés. DoRA, LoHa et LoKr donnent exactement la même image.
- Il ne change pas l'encodeur de texte. Si le LoRA a une partie pour lui, utilisez *Load LoRA* pour cela.

Le **Load LoRA (Model Only)** de ComfyUI marche aussi, et les deux peuvent se mélanger :

- Elle est fusionnée dans chaque couche au décodage. Pendant les premiers pas, les poids fusionnés sont compressés en arrière-plan puis remplacent les originaux en VRAM : ces pas sont plus lents, les suivants ne font que décoder. Les poids originaux attendent en RAM, vous pouvez donc changer de LoRA librement. Sans assez de RAM libre, les couches sont fusionnées à chaque pas.
- Enregistrez le modèle compressé **avant** d'ajouter un LoRA : *AmaFloat Save Compressed Model* ne stocke que les poids de base et refuse un modèle qui porte un LoRA.
- Le *Load LoRA (Bypass, Model Only)* expérimental marche pour les adaptateurs qui visent des matrices de poids entières. Utilisez le chargeur standard pour ceux qui visent des tranches de poids QKV fusionnés.

> [!TIP]
> **Lequel est le plus rapide ?** Pour une ou deux vidéos le nœud **AmaFloat LoRA**, pour une longue session avec la même LoRA *Load LoRA*. MiniMax H3 int8 avec une LoRA 8 pas sur une RX 7900 XTX (864x480, 124 images), mesuré dans [#45](https://github.com/AmaLS367/AmaFloat/issues/45) : 12.1 s par pas à chaque lancement avec AmaFloat LoRA ; avec *Load LoRA* 13.1 s au premier et 11.5 s au second (11.3 s sans AmaFloat).

<a id="-limitations"></a>

## ⚠️ Limites

- GPU NVIDIA sous Windows et Linux. Les GPU AMD via ROCm sont expérimentaux.
- Checkpoints en BF16, FP16, F32 contenant de telles valeurs, ou int8 au format `int8_tensorwise` de ComfyUI. Les autres fichiers quantifiés ne sont pas pris en charge.
- Avec `--disable-dynamic-vram`, ComfyUI convertit les checkpoints BF16 en FP16 au chargement sur certains GPU, et l'essentiel de l'économie est perdu. Démarrez-le alors avec `--bf16-unet`.
- Aucun LoRA ni patch qui change la forme d'un poids, ou qui modifie séparément des poids liés.
- Pas de `torch.compile` sur les couches compressées.

<a id="-troubleshooting"></a>

## 🩹 Dépannage

| Ce que vous voyez | Que faire |
| :--- | :--- |
| Aucun nœud AmaFloat dans la recherche | Redémarrez ComfyUI. S'ils manquent toujours, cherchez `AmaFloat` dans la console : le message contient la commande à lancer. |
| *the model has no compressible weights* | Le checkpoint est quantifié (FP8, GGUF, …), ou `weight_dtype` n'est pas sur `default`. |
| *the model is not compressed* à l'enregistrement | Placez **AmaFloat Compress Model** avant le nœud d'enregistrement. |
| Peu ou pas de VRAM économisée | Vérifiez que le checkpoint est en BF16 et que `budget_mb` vaut `0`. |
| Mémoire insuffisante malgré tout | Réglez `host_streaming` sur `on`, puis baissez la résolution ou le nombre d'images. |

Autre chose ? [Ouvrez une issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose) avec la sortie console de ComfyUI.

---

⬅️ [Diffusion](diffusion.md) · [🌐 Toutes les langues](../README.md) · [Anciens GPU](older-gpus.md) ➡️
