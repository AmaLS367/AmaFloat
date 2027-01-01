🌐 [English](../../../docs/older-gpus.md) · [Русский](../ru/older-gpus.md) · [简体中文](../zh-CN/older-gpus.md) · [日本語](../ja/older-gpus.md) · [한국어](../ko/older-gpus.md) · [Español](../es/older-gpus.md) · [Português (Brasil)](../pt-BR/older-gpus.md) · **Français** · [Deutsch](../de/older-gpus.md) · [Italiano](../it/older-gpus.md) · [Türkçe](../tr/older-gpus.md)

[Présentation](README.md) · [Ligne de commande](cli.md) · [Serveur](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · **Anciens GPU** · [Quantification cachée](hidden-quantization.md) · [Toute largeur de bits et 8 bits](varbit-and-8bit.md) · [Benchmarks des modèles](model-benchmarks.md) · [Benchmarks de la communauté](community-benchmarks.md)

> Cette page est une traduction. En cas de différence avec l'[original anglais](../../older-gpus.md), c'est l'original qui fait foi.

---

# 🕰️ Vieux GPU, poids en pleine précision : GTX 10xx, P100 et compagnie

**Votre GTX 1060 n'a pas dit son dernier mot.** Sur une carte de 3, 6 ou 8 GB, un tiers de VRAM en moins fait la différence entre *out of memory* et un modèle qui tourne. AmaFloat vous rend ce tiers **sans rien quantifier** : les poids restent compressés sans perte sur le GPU, et les réponses sont les mêmes qu'en BF16, au bit près.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/older-gpus-vram-dark.svg">
  <img src="../../assets/older-gpus-vram-light.svg" alt="VRAM totale de BF16 et d'AmaFloat --hz face à la taille de la carte : LFM3-1.7B tient sur une carte de 3 GB et Phi-3.5-mini sur une carte de 8 GB seulement avec --hz" width="900">
</picture>

**Commencer :** [Trouvez votre carte](#find-your-card) · [Ce qui tient](#what-fits) · [Démarrage en deux minutes](#vulkan) · [CUDA sur Pascal](#cuda) · [Fermi, avec OpenGL](#opengl)

**Ensuite :** [Signalez votre carte](#report) · [Dépannage](#troubleshooting) · [ComfyUI](#comfyui) · [Sous le capot](#under-the-hood)

> [!IMPORTANT]
> ✅ **Ça tourne sur une vraie GTX 1080.** Un rapport de la communauté sous Linux ([#52](https://github.com/AmaLS367/AmaFloat/issues/52)) a obtenu le même texte avec BF16, `--hz` et `--spec`, et le traitement rapide du prompt fonctionne aussi. Restent à tester Windows, la P100 et ComfyUI sur ces cartes. Vous en avez une ? [Quatre commandes](#report) aideront les suivants.

---

<a id="find-your-card"></a>

## 🔍 Trouvez votre carte

| Votre GPU | Famille | ⚡ Mégakernel CUDA | 🌋 Vulkan |
| :--- | :--- | :--- | :--- |
| **GTX 16xx, RTX 20xx et plus récents**, T4 | Turing+ · `sm_75+` | ✅ [compilation normale](serving.md#2-build) | ✅ `pip install amafloat` |
| **Titan V, V100** | Volta · `sm_70` | 🧪 compilation normale avec CUDA 12 | 🧪 à essayer |
| **GTX 1050 – 1080 Ti**, Titan Xp, P4, P40, P100 | Pascal · `sm_60` / `sm_61` | ✅ [**compilation Pascal**](#cuda) | 🧪 à essayer |
| **GTX 750 Ti, 9xx** | Maxwell · `sm_5x` | — | 🧪 à essayer |
| **GTX 6xx / 7xx**, GT 730 (GK208) | Kepler · `sm_3x` | — | 🎲 [si le pilote le permet](#vulkan) |
| **GTX 4xx / 5xx**, GT 730 (GF108) | Fermi · `sm_2x` | — | — pas de pilote Vulkan, mais ✅ [**OpenGL**](#opengl) |

✅ mesuré · 🧪 devrait marcher, personne n'a encore signalé d'essai · 🎲 peu probable

Oui, la GT 730 y est deux fois : deux puces différentes ont été vendues sous un même nom. Pour voir quelle famille vous avez :

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv     # 6.1 means sm_61, Pascal
```

<a id="what-fits"></a>

## 🎒 Ce qui tient

| Votre carte | Modèle | BF16 | AmaFloat `--hz` | |
| :--- | :--- | ---: | ---: | :--- |
| **2–3 GB** · GTX 1050, 1060 3 GB | Qwen3-0.6B | 1672 MiB | **1320 MiB** | de la place pour un chat plus long |
| | Qwen3.5-0.8B | 1640 MiB | **1192 MiB** | de la place pour un chat plus long |
| **3 GB** · GTX 1060 3 GB | **LFM3-1.7B** | 3496 MiB ❌ | **2440 MiB** ✅ | **seulement avec AmaFloat** |
| **4–6 GB** · GTX 1050 Ti, 1060 6 GB | **Gemma 4 E2B** | 4384 MiB rien que pour les poids | **3144 MiB** ✅ | sur 4 GB **seulement avec AmaFloat** |
| **8 GB** · GTX 1070, 1080 | Phi-4-mini | 8050 MiB, à ras bord | **5938 MiB** ✅ | 2 GB de marge |
| | **Phi-3.5-mini** | 9042 MiB ❌ | **6930 MiB** ✅ | **seulement avec AmaFloat** |
| **16 GB** · P100 | **Qwen2.5-7B** | mémoire insuffisante | **10344 MiB** ✅ | **seulement avec AmaFloat** |

**Lire les chiffres**

- 💾 **L'économie vous suit partout.** Les poids ont exactement la même taille sur tout GPU, donc ces totaux, mesurés sur une RTX 3050 et une T4, sont un bon repère pour votre carte. Laissez un peu de place si le même GPU affiche le bureau.
- 🏎️ **Ici, une vieille carte n'est pas une carte lente.** Le décodage dépend surtout de la vitesse de la mémoire, et une GTX 1060 6 GB a **192 GB/s** sur le papier, au niveau de la RTX 3050 Laptop (~172 GB/s mesurés) qui nous sert de banc d'essai.
- ⚖️ ***Limite honnête :*** déballer les poids demande aussi du calcul, et Pascal en a moins. Sur certains GPU, `--hz` est plus lent que BF16 quand les deux tiennent. Une GTX 1080 limitée à 130 W fait tourner LFM3-1.7B à **69.7 tok/s** avec `--hz` contre 62.5 en BF16, et Qwen3-0.6B à 139.9 contre 143.2, ou **273 avec `--hz --spec`** ([#52](https://github.com/AmaLS367/AmaFloat/issues/52)).

<a id="vulkan"></a>

## 🌋 Démarrage en deux minutes : Vulkan

Pas de Rust, pas de toolkit CUDA, rien à compiler. **Essayez d'abord ceci :**

```bash
pip install amafloat
amafloat doctor                  # does it see your card?
amafloat run Qwen/Qwen3-0.6B     # chat
```

<details>
<summary><b>Une carte plus ancienne que Pascal ? Contrôlez d'abord le pilote</b></summary>

AmaFloat demande Vulkan 1.2 avec ces fonctions à `true`, et des sous-groupes de 32 :

```bash
vulkaninfo | grep -E 'deviceName|apiVersion|shaderInt64|bufferDeviceAddress |scalarBlockLayout|storageBuffer16BitAccess|subgroupSize '
```

Sous Linux, `vulkaninfo` vient avec le paquet `vulkan-tools`.

</details>

<a id="cuda"></a>

## ⚡ Pleine puissance : le mégakernel CUDA sur Pascal

Vous voulez `--mtp` et le mégakernel ? NVIDIA a retiré Pascal de CUDA 13, mais **CUDA 12 compile encore pour lui**, et nous aussi.

**Il vous faut :** [Rust](https://rustup.rs), un toolkit CUDA **12.4–12.9** et un pilote NVIDIA qui le prend en charge (la série 580 est la dernière pour Pascal).

### 🐧 Linux

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
AMAF_PTX_ARCH=60 CUDA_COMPUTE_CAP=70 CUDARC_CUDA_VERSION=12060 \
  cargo build --release -p amafloat-cli -p amafloat-engine
```

C'est pour CUDA 12.6. Avec 12.4 écrivez `12040`, avec 12.8 `12080`. Le toolkit est à un endroit inhabituel ? Ajoutez `CUDA_ROOT=/path/to/cuda`.

<a id="windows"></a>

### 🪟 Windows

**À installer d'abord :**

- 🧰 [Visual Studio 2022 Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) avec **Desktop development with C++**
- 🦀 [Rust](https://rustup.rs), [Git](https://git-scm.com) et Python
- 🟩 [CUDA Toolkit 12.6](https://developer.nvidia.com/cuda-toolkit-archive), **pas 13**. Choisissez *Custom* et décochez le pilote si le vôtre est plus récent

Ouvrez ensuite **x64 Native Tools Command Prompt for VS 2022** depuis le menu Démarrer (pas PowerShell) :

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

`nvcc --version` devrait indiquer 12.6. La première compilation prend un moment, alors lancez la cafetière. ☕

> [!NOTE]
> 🧪 **Territoire doublement pionnier.** Ni cette compilation ni le mégakernel sous Windows + Pascal n'ont encore été essayés. Le mégakernel demande un *cooperative launch*, et nous ne savons pas si le pilote Windows l'autorise sur ces cartes. S'il refuse, [dites-le-nous](#report). Le [moteur Vulkan](#vulkan) n'en a pas besoin.

> [!TIP]
> **Gardez cette compilation pour Pascal.** Elle tourne aussi sur des cartes plus récentes, mais moins vite : d'environ 5 % sur une RTX 3050 (Qwen3-0.6B `--hz`) et de 16–18 % avec `--spec`. Elles méritent la [compilation normale](serving.md#2-build).

<details>
<summary><b>Pas de Rust sur ce vieux PC ? Compilez sur un autre avec Docker</b></summary>

```bash
scripts/build_colab.sh --pascal      # → target/colab-pascal/amafloat-<commit>-pascal.tar.gz
```

Copiez l'archive et décompressez-la. Le vieux PC n'a besoin que de son pilote et des bibliothèques CUDA 12, pas d'un compilateur.

</details>

<a id="opengl"></a>

## 🧟 Ni Vulkan ni CUDA ? OpenGL

Nous écrivions ici, à propos de Fermi, « l'heure de la retraite ». Puis une **GT 730 2 Go** (GF108, une puce de 2010) a exécuté
SmolLM2-135M en pleine précision BF16 à **18 tok/s**, avec le pilote libre fourni avec Linux.

Le moteur OpenGL demande **Linux et OpenGL 4.3**. Pas de toolkit, pas de pilote propriétaire, pas de compilateur de shaders :

```bash
cargo build --release -p amafloat-engine --no-default-features --features opengl --bin amafloat-run --bin amafloat-serve

hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir models/smollm2-135m
target/release/amafloat-run --backend opengl --model models/smollm2-135m --chat --prompt "Why is the sky blue?"
```

| GT 730 (GF108, 2 GB DDR3, nouveau), SmolLM2-135M-Instruct | Prompt | Génération |
| :--- | ---: | ---: |
| Petit chat (16 tokens en entrée) | 46 tok/s | **17.8 tok/s** |
| Long prompt (713 tokens en entrée) | 45 tok/s | **13.4 tok/s** |

**Comment lire les chiffres**

- 🐌 **La carte n'était même pas à pleine vitesse.** nouveau la laisse à 405 MHz sur ses 700, et nous n'y avons pas touché.
- 🧩 **Ce qui tourne :** les modèles de type Llama avec des poids BF16 (Llama, SmolLM2, Mistral, Qwen2, Qwen3), depuis `.safetensors` ou
  `.amaf`, dans `amafloat-run` et `amafloat-serve`.
- ⚖️ ***Limite honnête :*** les poids sont **non compressés** en VRAM. Ici, pas de `--hz`, de `--kvz` ni de décodage spéculatif :
  `.amaf` n'économise que du disque. Sur tout ce qui a Vulkan, prenez [Vulkan](#vulkan).
- 🎯 **Vérifié contre le CPU :** sur 32 pas avec le vrai modèle, les logits diffèrent d'au plus 0.38, et le token le plus probable ne change
  que là où deux étaient presque à égalité. Les mêmes tests passent sur une RTX 3050 et une Intel UHD.

Plusieurs GPU ? Choisissez-en un avec `--device N`. `AMAF_GL_PROFILE=1` montre où passe le temps.

<a id="report"></a>

## 🏁 Signalez votre carte : quatre commandes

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
<summary><b>🪟 La même chose sous Windows</b></summary>

Dans la fenêtre d'invite de commandes où vous avez compilé :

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

- 🎯 **1, 2 et 3 affichent le même texte ?** C'est le sans-perte à l'œuvre, et votre GTX passe de 🧪 à ✅.
- 🔁 **4 diffère d'un mot ou deux ?** Normal : il additionne les mêmes nombres dans un autre ordre.
- 🚨 **Du charabia, ou deux exécutions identiques en désaccord ?** Vous avez trouvé un vrai bug Pascal. C'est celui-là que nous voulons le plus.

**[📬 Ouvrez une issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose)** avec toute la sortie, que ça ait volé ou que ça se soit écrasé. Les deux font avancer cette page.

<a id="troubleshooting"></a>

## 🛠️ Dépannage

<details>
<summary><b>Si quelque chose se passe mal</b></summary>

| Message | Solution |
| :--- | :--- |
| `... is sm_61, this build needs sm_75+` | C'est la compilation normale. Recompilez avec `AMAF_PTX_ARCH=60` et CUDA 12. |
| `nvcc cannot target sm_60, use a CUDA 12 toolkit` | `nvcc` vient de CUDA 13. Faites pointer `CUDA_ROOT` vers un toolkit CUDA 12. |
| `the NVIDIA driver is older than the CUDA toolkit` | Mettez à jour le pilote (jusqu'à la série 580) ou prenez un CUDA 12 plus ancien. |
| `batched prefill off (...)` | Les réponses restent correctes, les longs prompts sont juste plus lents. Dites-le-nous : nous voulons savoir si Pascal fait cela. |
| `--dflash` s'arrête avec une erreur cuBLAS | Même cause. `--spec` n'en a pas besoin. |
| `need ... shared bytes per block, device limit ...` | Le MLP de ce modèle est trop large pour la carte en BF16. Essayez `--hz` : il compacte cette entrée dans la moitié de la place. |
| `NOT_SUPPORTED` au premier lancement sous Windows | Le pilote n'autorise peut-être pas les lancements coopératifs sur cette carte. Utilisez [Vulkan](#vulkan) et signalez-le, s'il vous plaît. |
| `--engine candle` échoue | Attendu, il demande `sm_70`. Le moteur par défaut est de toute façon le rapide. |

</details>

<a id="comfyui"></a>

## 🎨 ComfyUI sur une GTX 10xx

Des images aussi : les wheels `amafloat-torch` **à partir de 0.2.1** sont compilés pour `sm_60`, donc un seul wheel couvre tout à partir de Pascal. PyTorch lui-même doit encore prendre en charge votre carte ; choisissez donc sa compilation CUDA 12.6. Personne n'a encore signalé d'essai de ComfyUI sur Pascal.

👉 [Installer les nœuds](comfyui.md#-install)

<a id="under-the-hood"></a>

## 🔬 Sous le capot : ce qu'il a fallu pour Pascal

- 🚦 **Un nouveau feu tricolore.** Le mégakernel est un seul long programme GPU dont les blocs s'attendent après chaque étape. Les GPU plus récents ont des instructions spéciales pour cela ; sur Pascal, des barrières mémoire et un compteur atomique font le travail.
- 🧠 **Des caches qui ne se parlent pas.** Sur Pascal, le cache L1 d'un cœur ne remarque pas ce qu'un autre cœur vient d'écrire, donc un bloc pouvait lire en silence une ancienne valeur et répondre n'importe quoi. La compilation Pascal lit ces données dans la L2 partagée. Les poids ne changent jamais, ils gardent donc le chemin rapide.
- 🧮 **Faire confiance, mais vérifier.** Le traitement rapide des prompts s'appuie sur un produit de matrices BF16 de cuBLAS. Sur Pascal, le moteur en essaie d'abord un minuscule et contrôle la réponse ; si elle est fausse ou absente, les prompts passent token par token.
- 🤖 **Ça continue de marcher.** La CI compile et assemble chaque noyau pour `sm_60`, donc un changement pour les nouveaux GPU ne peut pas casser en silence la compilation pour les anciens.

---

⬅️ [ComfyUI](comfyui.md) · [🌐 Toutes les langues](../README.md) · [Quantification cachée](hidden-quantization.md) ➡️
