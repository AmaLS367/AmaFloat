🌐 [English](../../../README.md) · [Русский](../ru/README.md) · [简体中文](../zh-CN/README.md) · [日本語](../ja/README.md) · [한국어](../ko/README.md) · [Español](../es/README.md) · [Português (Brasil)](../pt-BR/README.md) · **Français** · [Deutsch](../de/README.md) · [Italiano](../it/README.md) · [Türkçe](../tr/README.md)

**Présentation** · [Ligne de commande](cli.md) · [Serveur](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Anciens GPU](older-gpus.md) · [Quantification cachée](hidden-quantization.md) · [Toute largeur de bits et 8 bits](varbit-and-8bit.md) · [Benchmarks des modèles](model-benchmarks.md) · [Benchmarks de la communauté](community-benchmarks.md)

> Cette page est une traduction. En cas de différence avec l'[original anglais](../../../README.md), c'est l'original qui fait foi.

---

<p align="center">
  <img src="../../readme/amafloat-avatar.webp" width="260" height="260" alt="Emblème du projet AmaFloat">
</p>

<h1 align="center">AmaFloat</h1>

<p align="center"><strong>Compression sans perte des poids BF16 et moteur d'inférence : poids exacts au bit près, ~33% de VRAM en moins, décodage plus rapide</strong></p>

<p align="center">
  <a href="https://github.com/AmaLS367/AmaFloat/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/AmaLS367/AmaFloat/ci.yml?branch=master&style=flat-square&logo=githubactions&logoColor=white&label=CI" alt="CI"></a>
  <a href="https://pypi.org/project/amafloat/"><img src="https://img.shields.io/badge/PyPI-pip%20install%20amafloat-3775A9?style=flat-square&logo=pypi&logoColor=white" alt="PyPI"></a>
  <a href="https://github.com/AmaLS367/AmaFloat"><img src="https://img.shields.io/badge/Rust-2024%20Edition-000000?style=flat-square&logo=rust&logoColor=white" alt="Rust"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/CUDA-sm__75%2B-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA sm_75+"></a>
  <a href="#vulkan-engine"><img src="https://img.shields.io/badge/Vulkan-1.2-AC162C?style=flat-square&logo=vulkan&logoColor=white" alt="Vulkan 1.2"></a>
  <a href="#metal-engine"><img src="https://img.shields.io/badge/Metal-3%20(Apple%20Silicon)-000000?style=flat-square&logo=apple&logoColor=white" alt="Metal 3"></a>
  <a href="#cpu-benchmarks"><img src="https://img.shields.io/badge/CPU-x86__64%2FARM64-0EA5E9?style=flat-square" alt="CPU"></a>
  <a href="#mistralrs"><img src="https://img.shields.io/badge/mistral.rs---isq%20amaf-38BDF8?style=flat-square" alt="mistral.rs ISQ amaf"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Precision-Lossless%20BF16-4F46E5?style=flat-square" alt="Lossless BF16"></a>
  <a href="../../../LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0 License"></a>
</p>

<p align="center">
  <a href="https://hf.co/collections/AmaLS367/amafloat"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Ready--to--run%20.amaf%20models-FFD21E?style=for-the-badge" alt="AmaFloat models on Hugging Face"></a>
  <a href="https://modelscope.ai/profile/AmaLs367"><img src="https://img.shields.io/badge/ModelScope-Ready--to--run%20.amaf%20models-624AFF?style=for-the-badge" alt="AmaFloat models on ModelScope"></a>
  <br>
  <sub>SmolLM2 · Qwen2.5 / 3 / 3.5 / 4 · LFM3 · Gemma 4 · Phi-3.5 / 4-mini · Nanbeige 4.3 · SenseNova-Loop · Dory 2.0 · Muse Glimmer 1.5 : des portables de 4 GB jusqu'à Qwen3.5-9B sur une T4 de 16 GB, Qwen4-35B-A3B et Muse Glimmer 1.5 30B</sub>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_colab.ipynb"><img src="https://img.shields.io/badge/Colab-Run%20on%20a%20free%20T4-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
  <a href="https://kaggle.com/kernels/welcome?src=https://github.com/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_kaggle.ipynb"><img src="https://img.shields.io/badge/Kaggle-Run%20on%20a%20free%20T4-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Open in Kaggle"></a>
  <br>
  <sub>Essayez dans le navigateur : archive CUDA précompilée sur Colab, comparez BF16 et <code>--hz</code> sur une T4 gratuite</sub>
</p>

<p align="center">
  <a href="#quick-start">Démarrage rapide</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#speculative-decoding">Spéculatif et MTP</a> ·
  <a href="#bit-split">Bit-Split</a> ·
  <a href="#qwen4-moe">Qwen4 MoE</a> ·
  <a href="#variants">Variantes de modèle</a> ·
  <a href="#diffusion">Diffusion et ComfyUI</a> ·
  <a href="#speech">Voix</a> ·
  <a href="#vulkan-engine">Vulkan &amp; Metal</a> ·
  <a href="#mistralrs">mistral.rs</a> ·
  <a href="serving.md">Serveur</a> ·
  <a href="older-gpus.md">Anciens GPU</a> ·
  <a href="#how-it-works">Fonctionnement</a> ·
  <a href="#roadmap">Feuille de route</a>
</p>

**AmaFloat** est un codec de compression sans perte et un moteur d'inférence multi-backend pour les LLM et les modèles de diffusion en BF16, écrit en Rust pur, CUDA, Vulkan et Metal : **sorties identiques au bit près, ~33% de VRAM en moins, décodage plus rapide**.

Chaque poids BF16 ne reçoit que les bits dont son exposant a réellement besoin, au lieu de 16 bits fixes. Les poids restent codés en Huffman dans la VRAM et sont décodés à la volée, dans les registres, à l'intérieur du noyau GEMV, sans données de calibration, sans perte de perplexité et sans erreur de quantification.

- 🎯 **BF16 sans perte, exact au bit près (~67% de la taille).** Compresse les poids à **66.9–67.7%** de leur taille BF16 en `.amaf` (CRC-32 par tenseur ; les fichiers sont en v3, et en v4–v6 seulement quand la [quantification cachée](hidden-quantization.md), un delta par rapport à un modèle de base ou des poids quantifiés compactés l'exigent) avec un aller-retour **identique au bit près selon SHA-256**, sans perte de perplexité ni jeu de calibration.
- 🚀 **Décodage plus rapide, et des modèles qui ne tenaient pas tournent désormais à pleine vitesse.**
  - **RTX 5080 16 GB :** de **+16.8% à +27.2%** plus rapide sur les modèles 4B–7B en VRAM (`Qwen3-4B` `108.5 → 131.2`, `Gemma 4 E4B` `83.7 → 97.8`, `Mistral-7B-v0.2` `65.7 → 83.6 tok/s`, avec **2.0–3.7 GiB** économisés), et de **×15.0 à ×27.1** sur les modèles 8B–9B, en gardant tous les poids en VRAM au lieu de déborder (`Llama-3.1-8B` `5.3 → 79.4`, `Qwen3-8B` `2.6 → 70.6`, `Qwen3.5-9B` `3.0 → 71.1 tok/s`).
  - **RTX 3050 4 GB :** **Gemma 4 E2B** tourne sans perte à **42.5 tok/s** dans `3144 MiB` (BF16 demande `4384 MiB` rien que pour les poids et ne tient pas) ; **LFM3-1.7B** est **+23.3%** plus rapide dans le mégakernel (`47.2 → 58.2 tok/s`) et **×16.7** plus rapide dans `mistral.rs`, car ses 24 couches restent toutes sur le GPU.
  - *Limite honnête :* les tout petits modèles 0.6B peuvent être limités par l'ALU sur les GPU très rapides ou pauvres en ALU (`+15.9%` RTX 3050, `+2.0%` RTX 4080M, `−8.3%` RTX 5080, `−34.8%` RTX 2050, `~−10%` T4) ; les plus gros gains viennent sur les modèles de 1.7B+ ou dès que la VRAM est juste.
- ⚡ **Pile d'accélération complète sans perte.** Le **décodage spéculatif (`--spec` / `--mtp`)** atteint **×2.5–×2.7** (`102 → 277 tok/s` sur des modifications de code avec Qwen3.5-0.8B, sortie identique à l'octet près), le **cache KV sans perte (`--kvz`)** ramène la VRAM KV à **0.77–0.81×**, et le **cache d'experts MoE (`--expert-cache`)** fait tourner les 114 GB de **Qwen4-35B-A3B** à **57.1 tok/s** (**×2.6**) avec un budget GPU de 32 GB.
- 🎨 **Diffusion identique au bit près dans `diffusers` et ComfyUI.** `amafloat-torch` s'intègre sans rien changer et économise **−280 MiB** sur SANA 600M (`+0.7%` par étape à 2048²) et **−896 MiB** de VRAM de pointe sur Wan2.1 1.3B avec une carte de 4 GB, avec un budget de VRAM adaptatif (`set_budget`).
- 🗣️ **La voix sur un portable de 4 GB.** Qwen3-TTS parle 10 langues via `amafloat-tts` ou l'API vocale d'OpenAI ; le modèle 1.7B tourne à **1.8× le temps réel** là où BF16 ne tient pas ([détails](#speech)).
- 🌐 **Installation en une ligne et large écosystème.** `pip install amafloat` (Vulkan sous Windows et Linux), mégakernel CUDA portable (`sm_75+`), Metal 3 pour Apple Silicon, serveur d'API OpenAI / Ollama / Anthropic (`amafloat serve`), `mistral.rs --isq amaf` et codec `.amaf` en Rust pur (`amafloat-core`, sans dépendance ML ni GPU).

---

<a id="quick-start"></a>

## 🚀 Démarrage rapide

Installez [AmaFloat depuis PyPI](https://pypi.org/project/amafloat/) et lancez un chat dans le terminal. Les wheels PyPI embarquent le moteur **Vulkan** pour **Windows x64** et **Linux x86-64 (glibc 2.39+)** : ni compilateur Rust ni toolkit CUDA (juste un pilote GPU Vulkan et `curl`).

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

Remplacez l'exemple par **n'importe quel identifiant de modèle Hugging Face compatible, un raccourci (`amafloat models`) ou un dossier local**. Au premier lancement depuis le Hub, AmaFloat télécharge des poids `.amaf` prêts à l'emploi s'il y en a, sinon il télécharge les `.safetensors` BF16 et les compresse sans perte, fragment par fragment, dans le cache local (`~/.amafloat/models`).

Tapez un message et appuyez sur Entrée. Utilisez `/clear` pour commencer une nouvelle conversation ou `/exit` pour quitter.

### Démarrer un serveur d'API OpenAI / Ollama / Anthropic

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

Pointez n'importe quel client OpenAI vers `http://127.0.0.1:8080/v1` (le même serveur gère aussi `/api/chat` d'Ollama et `/v1/messages` d'Anthropic).

> [!TIP]
> **Vous voulez le mégakernel CUDA (`--mtp`, `--offload`, `--bit-split`, plusieurs GPU, débit NVIDIA maximal) ?** Compilez depuis les sources avec `cargo build --release -p amafloat-cli -p amafloat-engine` ; voir [Compiler depuis les sources](cli.md#source-builds).
>
> 🕰️ **Une GTX 1060 ou une autre carte plus ancienne ?** Voyez ce qui tient et comment le lancer : [Vieux GPU, poids en pleine précision](older-gpus.md).
>
> 🧟 **Même Fermi tourne.** Une GT 730 de 2010, sans Vulkan ni CUDA, discute à 18 tok/s avec des poids BF16 en pleine précision : [backend OpenGL](older-gpus.md#opengl).
>
> **[Guide du paquet CLI](cli.md)** · [Téléchargements ZIP autonomes](https://github.com/AmaLS367/AmaFloat/releases/latest) · [Guide du serveur et des clients](serving.md) · [vLLM](vllm.md) · [Synthèse vocale](speech.md) · [Diffusion et ComfyUI](diffusion.md) · [Quantification cachée](hidden-quantization.md)

---

### Prise en charge des backends

| Backend | État | Remarques |
| :--- | :--- | :--- |
| **CUDA** (`sm_75+`) | ✅ Pris en charge | Mégakernel persistant (`amafloat-run` / `amafloat-serve`), décodage spéculatif (`--spec` / `--mtp` / `--dflash` ; `--spec` / `--dflash` aussi sur Vulkan) et `mistral.rs --isq amaf`. Une seule compilation tourne sur tout GPU NVIDIA à partir de Turing (T4, A10/A10G, A100, L4, H100, B200, RTX 20xx–50xx) grâce au PTX `sm_75` (`sm_70` V100 non testée avec CUDA 12). **Pascal** (GTX 10xx, P100) a sa propre compilation : [`sm_60` avec CUDA 12](older-gpus.md), 🧪 pas encore lancée sur un tel GPU. |
| **Vulkan** (`1.2`) | ✅ Pris en charge | Sert de base à `pip install amafloat` et aux ZIP autonomes (`--backend vulkan` sur AMD, Intel, NVIDIA) : modèles de type Llama, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer 1.5, Qwen4 MoE avec experts en mémoire visible par l'hôte ; BF16, `--hz`, `--kvz`, prefill par lots, instantanés ([détails](#vulkan-engine)). |
| **Metal** (`Metal 3`) | ✅ Pris en charge | Apple Silicon (`--backend metal`) : même moteur et noyaux MSL générés (`ops.comp` → SPIR-V → MSL), tous les modèles et options de Vulkan ([détails](#metal-engine)). Sur un M3 Max, BF16 et `--hz` donnent des logits identiques ([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50)). Pas encore optimisé en vitesse. |
| **OpenGL** (`4.3`) | ✅ Pris en charge | Linux, `--backend opengl`, compilation depuis les sources : GPU sans Vulkan ni CUDA actuel. Modèles de type Llama en BF16 (sans `--hz`). Une GT 730 de la famille Fermi exécute SmolLM2-135M à 18 tok/s ([guide](older-gpus.md#opengl)). Nouveau, destiné aux très vieux GPU. |
| **CPU** | ✅ Pris en charge | `mistral.rs --cpu --dtype bf16 --isq amaf` (~46% de RAM en moins grâce au `HgemvLayout` partagé), `amafloat-run --engine candle --cpu` et `amafloat bench`. |
| **PyTorch / ComfyUI** | ✅ Pris en charge | `amafloat-torch` (`crates/amafloat-torch`, `import amafloat`) + nœuds [`comfyui/`](../../../comfyui) pour `diffusers` / Wan2.1 / SANA ([détails](#diffusion)). |

---

<a id="benchmarks"></a>

## 📊 Benchmarks

Sauf mention contraire, les mesures GPU du mainteneur ont été faites sur une **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, `sm_86`, ~172 GB/s de pointe mesurés, limite de 40 W)**.

> [!TIP]
> **Mesurez sur votre machine :** lancez `python3 scripts/benchmark.py` (GPU ou CPU seul, une commande) et partagez le résultat. Tous les envois de la communauté : [docs/community-benchmarks.md](community-benchmarks.md).
>
> **Vous voulez un autre modèle ?** [Demandez sa compression ou ses benchmarks](https://github.com/AmaLS367/AmaFloat/issues/new?template=model_request.yml) : il suffit d'écrire le nom du modèle.

### RTX 5080 16 GB (4B–9B) : plus rapide en VRAM, ×15–×27 quand BF16 déborde

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="Benchmarks de la communauté sur RTX 5080 16 GB : VRAM totale et vitesse de décodage, BF16 contre AmaFloat --hz, pour Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B et Qwen3.5-9B" width="900">
</picture>

Décodage glouton en lot de 1, 400 tokens, Windows 11 ([exécutions de la communauté #4–#9](community-benchmarks.md#rtx-5080-4b-9b)) :

| Modèle | Décodage BF16 | Décodage `--hz` | Gain | VRAM Δ | Logits par rapport à BF16 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3-4B-Instruct-2507** | `108.5 tok/s` | **`131.2 tok/s`** | **+21.0%** | `−2080 MiB` | identiques |
| **Gemma-4-E4B-it** | `83.7 tok/s` | **`97.8 tok/s`** | **+16.8%** | `−2142 MiB` | identiques |
| **Mistral-7B-Instruct-v0.2** | `65.7 tok/s` | **`83.6 tok/s`** | **+27.2%** | `−3808 MiB` | `\|diff\|` ≤ 0.094 |
| **Llama-3.1-8B-Instruct** | `5.3 tok/s` *(déborde)* | **`79.4 tok/s`** | **×15.0** | `−2838 MiB` | `\|diff\|` ≤ 0.109 |
| **Qwen3-8B** | `2.6 tok/s` *(déborde)* | **`70.6 tok/s`** | **×27.1** | `−2541 MiB` | `\|diff\|` ≤ 0.188 |
| **Qwen3.5-9B** | `3.0 tok/s` *(déborde)* | **`71.1 tok/s`** | **×23.4** | `−2160 MiB` | `\|diff\|` ≤ 0.125 |

### Compression des poids sans perte (`.safetensors` → `.amaf`)

<p align="center">
  <img src="../../readme/compression.webp" width="960" alt="Poids .safetensors BF16 compressés en .amaf : Qwen3.5-0.8B 1.747 → 1.177 GB, LFM3-1.7B 3.458 → 2.325 GB, aller-retour identique au bit près selon SHA-256">
</p>

| Modèle | Taille BF16 | Taille `.amaf` | Rapport | Vérification aller-retour |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3.5-0.8B** | `1.747 GB` | `1.177 GB` | **67.4 %** | Identique au bit près (SHA-256) |
| **LFM3-1.7B** | `3.458 GB` | `2.325 GB` | **67.2 %** | Identique au bit près |

Tableau complet de la compression sur disque (jusqu'à **Qwen4-35B-A3B** : `113.647 → 76.309 GB`, **67.1%** ; **Muse Glimmer 1.5 30B** : `59.553 → 40.126 GB`, **67.4%**) : [docs/model-benchmarks.md#size-on-disk](model-benchmarks.md#size-on-disk).

> [!TIP]
> **8 bits (`FP8` / `INT8`), largeurs de bits arbitraires (`1..=64`) et quantification cachée** : `.amaf` gère tous les dtypes de `.safetensors` (`~82.6%` sur `FP8 E4M3`, `~88.3–89.0%` sur `INT8`, CRC-32 par tenseur ; voir [docs/varbit-and-8bit.md](varbit-and-8bit.md)) et détecte automatiquement les grilles déquantifiées (`int2`–`int8`, `FP8 E4M3`, `FP4 E2M1`) et les poids BF16 stockés en F32 (`57–71%` économisés sur les checkpoints entièrement quantifiés ; voir [docs/hidden-quantization.md](hidden-quantization.md)). Les fichiers qui n'ont pas besoin d'un encodage plus récent restent en v3.

<a id="mistralrs"></a>

### De bout en bout dans `mistral.rs` (`--features cuda`, sans `flash-attn`)

Intégré sous le nom `IsqType::AmaFloat` (`--isq amaf`) : compresse les projections linéaires et les embeddings liés, et se replie automatiquement sur `UnquantLinear` quand la forme ou le dtype est incompatible.

#### Qwen3.5-0.8B (`ISQ AmaFloat x187`, 0 ignorée, CUDA Graphs actif)

<p align="center">
  <img src="../../readme/mistral-qwen.webp" width="960" alt="Qwen3.5-0.8B dans mistral.rs : 512 MiB de VRAM en moins, 420 MiB libres de plus, contexte du cache KV 2.2–2.6x plus grand, décodage 6.8% plus rapide">
</p>

| Mesure | BF16 pur (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Écart |
| :--- | :--- | :--- | :--- |
| **Occupation de la VRAM (démarrage)** | `2031 MiB` | `1519 MiB` | **−512 MiB** |
| **VRAM libre après le démarrage (`run`)** | `1751 MiB` | `2171 MiB` | **+420 MiB** |
| **Budget automatique du cache KV** | `48 MiB` (`4,096` tok) | `107–127 MiB` (`9,056–10,784` tok) | **×2.2–2.6 de contexte** |
| **Décodage (`bench`, 128 tok @ d4, 3 itérations)** | `100.0 ± 0.1 T/s` (`10.00 ms/tok`) | `106.8 ± 0.1 T/s` (`9.36 ms/tok`) | **+6.8 % plus rapide** |
| **Prefill / TTFT (`bench`, 64 tok)** | `21.07 ms` (`3037.4 T/s`) | `39.84 ms` (`1606.4 T/s`) | +18.77 ms (décompression temporaire) |
| **Prefill / TTFT (`bench`, 256 tok)** | `58.53 ms` (`4374.3 T/s`) | `76.94 ms` (`3327.2 T/s`) | +18.41 ms (décompression temporaire) |

#### LFM3-1.7B (`3.3 GB` en BF16 : démonstration dans 4 GB de VRAM)

<p align="center">
  <img src="../../readme/mistral-lfm3.webp" width="960" alt="LFM3-1.7B sur un GPU de 4 GB : BF16 déporte 6 couches sur 24 vers le CPU, AmaFloat garde les 24 sur le GPU, décodage 16.7x plus rapide">
</p>

| Mesure | BF16 pur (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf -n 0:24`) | Écart |
| :--- | :--- | :--- | :--- |
| **Tient à 100% sur un GPU de 4 GB (24/24 couches)** | **Non** (`3439 MiB`, il reste `0 MiB` pour le KV) | **Oui** (`ISQ AmaFloat x154`, les 24 sur le GPU) | **Tient dans 4 GB** |
| **Occupation de la VRAM (24 couches sur le GPU)** | `3439 MiB` | `2415 MiB` | **−1024 MiB** |
| **VRAM libre après le démarrage** | `0 MiB` (impossible à lancer tout sur GPU) | `1345 MiB` (avec `16 MiB` de KV / contexte `512`) | **+1345 MiB** |
| **Placement de couches qui fonctionne** | `18 GPU + 6 CPU` (déport automatique) | `24 GPU + 0 CPU` | **Aucun déport vers le CPU** |
| **Décodage (`bench`, 64 tok @ d4, 2 itérations)** | `3.1 ± 0.0 T/s` (`321.90 ms/tok`) | `51.7 ± 0.1 T/s` (`19.35 ms/tok`) | **×16.7 plus rapide** |
| **Prefill / TTFT (`bench`, 64 tok)** | `506.95 ms` (`126.2 T/s`) | `82.16 ms` (`779.0 T/s`) | **×6.2 plus rapide** |
| **Prefill / TTFT (`bench`, 256 tok)** | `1052.17 ms` (`243.4 T/s`) | `140.03 ms` (`1828.2 T/s`) | **×7.5 plus rapide** |

> [!NOTE]
> **Exactitude dans `mistral.rs`** : les tests CUDA de `mistralrs-quant` vérifient que `dequantize_w()`, le matmul cuBLAS avec `M > 1` et `embedding_forward` sont **identiques au bit près** à BF16. Le décodage glouton de faits coïncide mot pour mot ; les longues suites gloutonnes ne peuvent diverger que sur des logits presque à égalité, à cause de l'ordre différent des sommes FMA en BF16 entre `hgemv` et le `gemv`/cuBLAS d'`UnquantLinear`.

<a id="cpu-benchmarks"></a>

#### CPU (`mistral.rs --cpu --dtype bf16`, Qwen3.5-0.8B sur Intel Core i5-11400H, 6C/12T)

<p align="center">
  <img src="../../readme/cpu.webp" width="960" alt="Qwen3.5-0.8B sur CPU : 46% de RAM en moins, même vitesse de décodage">
</p>

Mesuré avec `mistralrs bench --cpu --dtype bf16 --prompt-len 64 --gen-len 32` (`ISQ AmaFloat x187`) ; mémoire échantillonnée via `/proc/<pid>/status` (`--prompt-len 16 --gen-len 16`). De bout en bout, `mistral.rs --cpu` réduit la RAM en régime établi de **~46%** à la même vitesse de décodage (alors que dans `amafloat bench` isolé, décoder à la volée échange de la vitesse, de `−79%` à `−84%` face à un GEMV BF16 vectorisé AVX2+FMA limité par la bande passante mémoire, contre des poids `~31%` plus petits ; voir [les résultats CPU de la communauté](community-benchmarks.md#cpu-results)).

| Mesure | BF16 pur (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Écart |
| :--- | :--- | :--- | :--- |
| **RSS en régime établi (chargé / bench)** | `3.3–3.4 GiB` | `1.78–1.87 GiB` | **−1.5 GiB (~−46 %)** |
| **RSS de pointe au chargement (`VmHWM`, transitoire)** | `~3.88 GiB` | `~3.92 GiB` | Transitoire pendant l'encodage ISQ |
| **TTFT / Prefill (`bench`, 64 tok)** | `54.3 ± 4.8 T/s` (`1188 ms`) | `40.7 ± 1.1 T/s` (`1575 ms`) | ~25 % plus lent (décompression temporaire) |
| **Décodage (`bench`, 32 tok @ d4)** | `1.5 ± 0.1 T/s` (`648 ms/tok`) | `1.5 ± 0.0 T/s` (`656 ms/tok`) | Même vitesse de décodage |

<a id="megakernel"></a>

### Mégakernel persistant autonome (`amafloat-run --hz`)

<p align="center">
  <img src="../../readme/megakernel.webp" width="960" alt="Benchmark antérieur du mégakernel autonome avec des poids codés en Huffman"><br>
  <em>Exécution antérieure. Le tableau ci-dessous utilise la <a href="model-benchmarks.md#rtx-3050">suite de benchmarks RTX 3050</a>.</em>
</p>

Décodage de Qwen3.5-0.8B, lot de 1, BF16, RTX 3050 Laptop 4 GB (~172 GB/s de pointe mesurés) :

| Moteur | tok/s | ms/token | Part du plafond mémoire BF16 |
| :--- | :--- | :--- | :--- |
| référence candle | `58.1` | `17.2` | 51 % |
| noyaux CUDA par opération + CUDA graph | `93.6` | `10.7` | 82 % |
| mégakernel persistant (par défaut dans `amafloat-run`) | `101.9` | `9.81` | 89 % |
| **mégakernel, poids codés en Huffman dans la VRAM (`--hz`)** | **`121.2`** | **`8.25`** | **Au-dessus du plafond BF16** |

- **Plafond (roofline)** : 1.505 GB de poids lus par token / 172 GB/s = 8.75 ms ; les états DeltaNet ajoutent ~36 MB de lectures et d'écritures `f32` par token (8.96 ms, dont le mégakernel atteint 91%). Moyenne de 3 tours entrelacés × 400 tokens, 2026-12-18.
- **Exactitude au bit près et VRAM (`--hz`)** : les logits et le texte glouton de 400 tokens sont identiques au bit près à BF16 ; VRAM `1640 → 1192 MiB` (matrices `1434 → 989 MiB` avec la disposition HZ2 par défaut), **+19.0% de vitesse de décodage** (`101.9 vs 121.3 tok/s` dans la [suite de benchmarks](model-benchmarks.md#rtx-3050)).
- **Perplexité sur WikiText-2** (`wiki.test.raw`, 2047 tokens) : `12.6243` mégakernel, `12.6243` `--hz`, `12.6377` par opération, `12.6363` candle (le `10.8164` de [model-benchmarks.md](model-benchmarks.md#rtx-3050) évalue les 1023 premiers tokens).

---

### Modèles pris en charge (CUDA, Vulkan et Metal)

Un seul moteur fait tourner toutes les grandes architectures à poids ouverts (BF16, `--hz` (compressé en VRAM), `--kvz` (cache KV compressé) et prefill par lots) avec des logits identiques au bit près à BF16 (Dory 2.0 : `--hz` et prefill par lots sur CUDA, pas encore de `--kvz`) :

| Famille | `model_type` | Caractéristiques clés de l'architecture | Mesures marquantes |
| :--- | :--- | :--- | :--- |
| **Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon** | `llama`, `mistral`, `qwen2`, `qwen3`, `k2_horizon` | RMSNorm (y compris RMSNorm groupée), GQA, RoPE (`default` / `linear` / `llama3`), biais q/k/v et norme q/k optionnels, fenêtre glissante, SwiGLU, `K % 256 ≠ 0` natif | **RTX 3050 :** Qwen3-0.6B `126.9 → 147.1 tok/s (+15.9%, −352 MiB)`, Qwen2.5-0.5B `153.0 → 174.3 (+13.9%, −288 MiB)`, SmolLM2-360M `195.5 → 201.9 (+3.3%, −192 MiB)`<br>**T4 16 GB :** Qwen2.5-7B (`10344 MiB`) et Qwen3-8B (`11528 MiB`) tiennent sans perte |
| **Qwen3.5** | `qwen3_5*` | Hybride Gated DeltaNet + attention à porte, tête MTP optionnelle (`--mtp`) | **RTX 3050:** `101.9 → 121.3 tok/s (+19.0%, −448 MiB)`<br>**RTX 5080:** Qwen3.5-9B `3.0 → 71.1 tok/s (×23.4)` |
| **SenseNova-Loop** | `sensenova_loop` | Couches Qwen3.5 dont une plage est exécutée deux fois par token (poids partagés, caches propres à chaque passe), deux flux résiduels mélangés par des hyperconnexions, RoPE YaRN, tête MTP optionnelle (`--mtp`) | **T4 16 GB :** [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) `8.3 tok/s` dans `12754 MiB` (BF16 ne tient pas) ; même token glouton que le code du modèle sur 64 étapes sur 64 |
| **Dory 2.0** | `dory2` | Hybride en boucle : 24 des 52 couches à bloc unique s'exécutent jusqu'à 4 fois par token (poids partagés, états propres à chaque passe), blocs Gated DeltaProduct, attention et MLP ReLU², modulation par passe. CUDA, un GPU ; pas encore de `--kvz` ni de décodage spéculatif | **T4 16 GB :** [Dory2.0-4B](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat) `8242 → 6066 MiB`, logits identiques au bit près (`13.9 → 10.7 tok/s`) |
| **LFM3** | `lfm3` | Convolution courte à porte (largeur ≤ 8), porte sigmoïde d'attention par tête, couches à rotation partielle et à fenêtre glissante, normes sandwich | **RTX 3050:** LFM3-1.7B `47.2 → 58.2 tok/s (+23.3%)`, VRAM `3496 → 2440 MiB` |
| **Gemma 4 (dense)** | `gemma4` | GeGLU, normes sandwich, RMSNorm q/k/v, attention glissante (`head_dim 256`) + globale (`head_dim 512`, RoPE proportionnel), KV partagé, entrées par couche dans la RAM épinglée de l'hôte, softcap des logits | **RTX 3050 4 GB :** **Gemma-4-E2B-it** `42.5 tok/s` dans `3144 MiB` (BF16 demande `4384 MiB` de poids et ne tient pas)<br>**RTX 5080 :** **Gemma-4-E4B-it** `83.7 → 97.8 tok/s (+16.8%)` |
| **Phi-3 / Phi-3.5 / Phi-4-mini** | `phi3` | `qkv_proj` / `gate_up_proj` fusionnées, rotation partielle, LongRoPE (facteurs courts/longs), `head_dim 96` | **T4 :** Phi-4-mini `8050 → 5938 MiB`, Phi-3.5-mini `9042 → 6930 MiB`, logits identiques au bit près |
| **Nanbeige 4.3** | `nanbeige` | Couches Llama en boucle (`num_loops` passes/token, poids partagés, cache KV par passe) | **T4 :** Nanbeige4.3-3B `8914 → 6706 MiB` (`−2.2 GB`), logits identiques au bit près |
| **Qwen4 MoE** | `qwen4_moe*` | 40 couches (DeltaNet + attention clairsemée QSA), 4 flux d'hyperconnexion, 256 experts routés (top 8), embeddings de n-grammes | **L40S (budget de 32 GB) :** **Qwen4-35B-A3B** `57.1 tok/s` avec `--expert-cache` (**×2.6** par rapport au placement statique) |
| **Muse Glimmer 1.5** | `muse_glimmer` | 52 couches denses (RoPE à fenêtre glissante + NoPE global, 3:1), porte sigmoïde d'attention par canal, normes q/k sans poids, normes sandwich `(1 + w)`, embeddings normalisés, hidden 6656, multiplicateur de logits + softcap | **L40S 48 GB :** **Muse-Glimmer-1.5-30B** `17.6 tok/s` dans `38551 MiB` (BF16 demande `54747 MiB` et ne tient pas)<br>**A100 80 GB :** BF16 `25.8` contre `--hz` `24.7 tok/s`, `−16064 MiB` |

Tous les chiffres RTX 3050, T4 et L40S côte à côte : [docs/model-benchmarks.md](model-benchmarks.md).

<details>
<summary><strong>Détails d'implémentation du mégakernel et limites actuelles</strong></summary>

- **Disposition de flux v2 (HZ2, par défaut) + prefetch `L2::128B`** : le mégakernel CUDA décode les lignes par paires (vers l'avant + vers l'arrière depuis la même région, chaque paire ayant sa propre hauteur) et utilise des indications de prefetch `L2::128B` sur `sm_75+` (`HZ_L2B=0` les désactive). Par rapport à la v1 (`AMAF_HZ2=0`), les poids rétrécissent de ~2% (Qwen3-0.6B `802.5 → 785.8 MiB`, Qwen3.5-0.8B `1006.4 → 988.6 MiB`, Gemma 4 E2B `2959.3 → 2924.7 MiB`) et se chargent ~9% plus vite, avec des logits identiques au bit près ; sur T4, avec Qwen3-4B `--hz`, `L2::128B` a réduit les lectures DRAM `7.87 → 7.49 GB/tok` (`26.3 → 26.8 tok/s`). Voir [research/hz2/README.md](../../../research/hz2/README.md).
- **`K % 256 ≠ 0` natif** (SmolLM2 hidden 960, Qwen2.5 hidden 896) : `HgemvLayout` numérote à la suite les blocs de 8 valeurs et fait tourner les voies pour ne stocker aucun remplissage de zéros (`mega_hz_anyk`). Le moteur estime les fenêtres de décodage et choisit K natif ou complété par des zéros (`AMAF_HZ_KPAD=0/1` impose le choix) : Qwen2.5-0.5B passe en natif (vérification antérieure, complété contre natif : `147.7 → 158.2 tok/s`, `870 → 806 MiB` ; suite actuelle : `174.3 tok/s`, `776 MiB`) ; SmolLM2 reste complété.
- **Attention du décodage sur les blocs inactifs** : quand il y a moins de têtes que de blocs du mégakernel, les clés de chaque tête sont réparties sur plusieurs blocs, en autant de parts avec et sans `--kvz` (l'arrondi des sommes en dépend). Qwen3-0.6B à ~3.6k de contexte : `13.5 → 11.0 ms/token`.
- **Pas encore pris en charge** : les variantes Gemma 4 MoE / `attention_k_eq_v`, un `head_dim` autre que 64 / 96 / 128 / 256 (plus 512 pour l'attention globale de Gemma 4), le RoPE `yarn` pour les modèles de type Llama, `hidden_size > 4096`, les poids 8 bits et `--no-mega` pour les modèles de type Llama.

</details>

---

<a id="speculative-decoding"></a>

## ⚡ Décodage spéculatif (`--spec`) et MTP (`--mtp`)

Le mégakernel CUDA comporte un **chemin de vérification de T tokens (`SPEC_T = 4`)** pour les modèles de type Llama, Qwen3.5, SenseNova-Loop, LFM3, Gemma 4, Phi-3/4, Nanbeige, Muse Glimmer et Qwen4 MoE (BF16, `--hz`, `--kvz` et split-K). Chaque GEMV lit ou décode ses poids une seule fois pour tous les tokens candidats tout en gardant l'ordre exact des sommes du décodage, si bien que **la sortie gloutonne reste identique à l'octet près** au décodage ordinaire. `amafloat-serve` spécule aussi sur les **requêtes avec échantillonnage** : chaque token est tiré des logits exacts et un brouillon ne compte que s'il est le token tiré, donc la même graine donne le même texte.

- **`--spec` (recherche dans le prompt)** : brouillons de n-grammes sans surcoût à partir du contexte courant, avec un recul EMA automatique quand peu de brouillons sont acceptés. Fonctionne sur tous les modèles pris en charge sauf Dory 2.0.
- **`--mtp` (prédiction multi-token, Qwen3.5 et SenseNova-Loop)** : charge la tête `mtp.*` intégrée au modèle (implique `--spec` ; BF16 et `--hz`, pas `--kvz`) pour ébaucher des suites de plusieurs tokens en texte libre, résumés et code.
- **`--dflash <dir>` (modèle de brouillon DFlash 2)** : fait tourner, sur CUDA ou `--backend vulkan`, un générateur de brouillons par diffusion de blocs [DFlash 2](https://github.com/z-lab/dflash) (p. ex. [Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2), en `.amaf` ou `.safetensors`) à côté d'une cible de type Llama, Muse Glimmer ou Qwen4 (p. ex. [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), [Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) ; ces deux-là sur un seul GPU ; le modèle de brouillon utilise l'embedding et le `lm_head` du modèle cible, et avec `--hz` la plupart de ses matrices restent compressées sur CUDA) ; il lit les états cachés de la cible depuis le mégakernel et ébauche un bloc de 7 tokens, dont la vérification à 4 tokens contrôle 3 (implique `--spec` ; BF16 et `--hz`, pas `--kvz`).
- **`--assistant <dir>` (assistant Gemma 4)** : le petit modèle de brouillon de Google ([E2B](https://huggingface.co/google/gemma-4-E2B-it-assistant), [E4B](https://huggingface.co/google/gemma-4-E4B-it-assistant)) à côté de Gemma 4 sur un GPU CUDA. Il lit le cache KV du modèle cible, prend environ 0.4 ms par brouillon, et sa confiance décide si un pas vérifie 0, 1 ou 3 brouillons (implique `--spec` ; BF16 et `--hz`, pas `--kvz` ni `--bit-split`).

Mesuré sur **RTX 3050 Laptop (4 GB)**, décodage glouton, **sortie identique à l'octet près** :

| Modèle et mode | Charge | Référence | Spéculatif | Gain |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | Modification de code | `127 tok/s` | **`226 tok/s`** | **×1.78** |
| **Qwen3-0.6B** (`BF16 --spec`) | Liste répétée | `127 tok/s` | **`345 tok/s`** | **×2.71** |
| **Qwen3-0.6B** (`--hz --spec`) | Modification de code / Liste répétée | `147 / 149 tok/s` | **`194 / 304 tok/s`** | **×1.33 / ×2.03** |
| **Qwen3.5-0.8B** (`BF16 --spec`) | Modification de code | `102 tok/s` | **`277 tok/s`** | **×2.72** |
| **Qwen3.5-0.8B** (`--hz --spec`) | Modification de code | `121 tok/s` | **`246 tok/s`** | **×2.04** |
| **Qwen3.5-0.8B** (`BF16 --mtp`, 400 tok) | Récit / Résumé / Code / Modification de code | `102 tok/s` | **`129 / 133 / 189 / 253 tok/s`** | **×1.27 – ×2.49** |
| **Qwen3.5-0.8B** (`--hz --mtp`, 400 tok) | Récit / Résumé / Code / Modification de code | `121 tok/s` | `116 / 121 /` **`171 / 229 tok/s`** | **jusqu'à ×1.90** |
| **Gemma-4-E2B-it** (`--hz --assistant`, 256 tok) | Histoire / Explication / Code | `42 / 42 / 43 tok/s` | **`44 / 55 / 59 tok/s`** | **×1.05 – ×1.37** |

**Requêtes avec échantillonnage** via `amafloat-serve` sur le même GPU (`top_p 0.95`, jusqu'à 300 tokens, un lancement chacune, **même texte que sans spéculation**) :

| Modèle et mode | Tâche | `T = 0` | `T = 0.7` | `T = 1.0` |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (`BF16 --mtp`) | Histoire | `101 → 139 tok/s` (×1.37) | `95 → 106` (×1.12) | `83 → 87` (×1.05) |
| | Code | `101 → 202` (×2.00) | `96 → 161` (**×1.68**) | `93 → 136` (**×1.47**) |
| | Modification de code | `100 → 241` (×2.41) | `96 → 212` (**×2.21**) | `94 → 177` (**×1.88**) |
| **Qwen3.5-0.8B** (`--hz --mtp`) | Histoire | `122 → 118` (×0.97) | `114 → 103` (×0.90) | `98 → 89` (×0.91) |
| | Code | `121 → 180` (×1.48) | `115 → 149` (×1.30) | `111 → 129` (×1.16) |
| | Modification de code | `119 → 214` (×1.79) | `115 → 194` (**×1.69**) | `112 → 163` (**×1.45**) |
| **Qwen3-0.6B** (`BF16 --spec`) | Histoire | `122 → 118` (×0.97) | `118 → 111` (×0.95) | `114 → 110` (×0.96) |
| | Code | `122 → 144` (×1.18) | `118 → 133` (×1.13) | `117 → 143` (×1.23) |
| | Modification de code | `121 → 279` (×2.30) | `117 → 244` (**×2.09**) | `117 → 259` (**×2.21**) |

**Nanbeige4.3-3B sur une T4** (`.amaf`, 400 tokens), recherche dans le prompt et DFlash 2 mesurés séparément face au décodage ordinaire :

| Cible | Charge | Ordinaire | `--spec` (recherche dans le prompt) | `--dflash` (DFlash 2) |
| :--- | :--- | ---: | ---: | ---: |
| **BF16** | Chat / Code / Maths | `18.7 / 18.7 / 18.6 tok/s` | `19.0 / 24.3 / 23.4 tok/s` (×1.01 – ×1.30) | **`24.7 / 33.4 / 35.3 tok/s`** (**×1.32 – ×1.90**) |
| **`--hz`** | Chat / Code / Maths | `16.2 / 16.1 / 16.1 tok/s` | `15.5 / 20.3 / 19.2 tok/s` (×0.96 – ×1.26) | **`20.1 / 28.5 / 28.8 tok/s`** (**×1.24 – ×1.79**) |

Détails, coûts par cycle et essai de la vérification à 8 tokens : [Nanbeige4.3-3B avec DFlash 2](model-benchmarks.md#nanbeige-dflash2).

```bash
amafloat-run --model models/qwen3.5-0.8B --hz --mtp --chat --prompt "Refactor this function..."
amafloat-serve --model models/qwen3.5-0.8B --hz --mtp   # requêtes d'API gloutonnes et échantillonnées
amafloat-run --model models/nanbeige4.3-3b --dflash models/nanbeige4.3-3b-dflash2 --chat --prompt "Write a parser..."
```

---

<a id="bit-split"></a>

## ✂️ Moins de la moitié de la VRAM pour les poids, même sortie (`--bit-split`)

`--bit-split` ne garde en VRAM que les bits de poids fort de chaque poids, **43–44 % de la taille BF16**, et déplace les autres bits dans la RAM de l'hôte. Le modèle tronqué en VRAM ébauche les tokens suivants, puis le modèle exact les contrôle tous en une passe. Chaque token vient des poids exacts, donc la sortie gloutonne est **identique au bit près** à celle d'une exécution normale.

```bash
amafloat run ./models/my-model --bit-split     # CUDA build
amafloat serve ./models/my-model --bit-split   # API server
amafloat run ./models/my-model --bit-split grid   # 34 % of the BF16 size, slower
```

| RTX 3050 Laptop 4 GB | Mode | Poids en VRAM | VRAM de pointe | Décodage | Identique au bit près |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Qwen3-0.6B** | BF16 | `1137 MiB` | `1750 MiB` | `122.1 tok/s` | ✅ |
| | `--hz` | `786 MiB` | `1430 MiB` | `142.4 tok/s` | ✅ |
| | **`--bit-split`** | **`502 MiB`** | **`1206 MiB`** | **`80.7 tok/s`** | ✅ |
| | `--hz --offload 11` (PCIe) | `558 MiB` | `1206 MiB` | `36.3 tok/s` | ✅ |
| | `--hz --offload 11` (CPU) | `558 MiB` | `1206 MiB` | `53.4 tok/s` | ❌ |
| **Gemma 4 E2B** | BF16 | `4384 MiB` | ne tient pas | — | — |
| | `--hz` | `2925 MiB` | `3350 MiB` | `42.4 tok/s` | ✅ |
| | **`--bit-split`** | **`1895 MiB`** | **`2328 MiB`** | **`24.5 tok/s`** | ✅ |
| | `--hz --offload 6` (PCIe) | `2416 MiB` | `2998 MiB` | `13.7 tok/s` | ✅ |
| | `--hz --offload 6` (CPU) | `2416 MiB` | `2998 MiB` | `21.6 tok/s` | ❌ |
| **Gemma 4 E4B** | BF16 | `8859 MiB` | ne tient pas | — | — |
| | **`--bit-split grid`** | **`3002 MiB`** | **`3439 MiB`** | **`10.4 tok/s`** | ✅ |

- **Lire les chiffres :** à VRAM de pointe égale, Qwen3-0.6B décode **×2.2 plus vite** qu'avec `--offload` par PCIe, car un seul trajet sur le bus contrôle jusqu'à 12 tokens. Sur ces prompts, 77–97 % des brouillons étaient justes ; un brouillon faux coûte du temps, jamais de l'exactitude.
- **Quand l'utiliser :** quand le modèle ne tient pas avec `--hz`. S'il tient, `--hz` est plus rapide.
- **Encore moins de VRAM :** `--bit-split grid` garde en VRAM une grille grossière des poids, **34 % de la taille BF16** (`grid-small` : 30–31 %), avec la même sortie exacte. Qwen3-0.6B culmine à `1126 MiB` et décode à 65 tok/s, Gemma 4 E2B à `1930 MiB` et 21 tok/s : 15–18 % plus lent que `--bit-split` dans les mêmes exécutions, avec 40 % de RAM de l'hôte en plus ([chiffres](cli.md#smaller-still---bit-split-grid)).
- **💎 Gemma 4 E4B sur un portable de 4 GB :** 8.7 GiB de poids BF16 tournent avec `--bit-split grid` à 10.4 tok/s, avec 3.0 GiB de RAM de l'hôte verrouillée en pages ([chiffres](cli.md#smaller-still---bit-split-grid)).
- **Ce que ça coûte :** on déplace des bits, on ne compresse pas mieux. La RAM de l'hôte garde un demi-octet par poids, verrouillé en pages : `284 MiB` pour Qwen3-0.6B, `1.1 GiB` pour Gemma 4 E2B. Les prompts prennent environ 1.4× le temps de BF16.
- **Dans le serveur d'API :** l'échantillonnage, la sortie structurée, les appels d'outils et les logprobs fonctionnent, avec les réponses du serveur BF16 pour la même graine. Le brouillon devine avec une copie de l'échantillonneur de la requête : Qwen3-0.6B donne 80 tok/s en glouton, 59–69 à température 0.6 et 45 à 1.0.
- **Portée :** un GPU CUDA, une requête à la fois, tous les modèles denses : ceux à attention seule, LFM3, Qwen3.5 et les modèles en boucle Nanbeige, SenseNova-Loop et Dory 2.0. Qwen4 MoE a `--expert-cache` à la place. Sur une T4, Dory 2.0 4B prend 2665 MiB de poids avec `grid` au lieu de 7666 ([chiffres](cli.md#bit-split-recurrent)). Les combinaisons non prises en charge s'arrêtent avec une erreur. Détails : [docs/cli.md](cli.md#half-the-vram-for-the-weights---bit-split).

<details>
<summary><strong>Comment fonctionne <code>--bit-split</code></strong></summary>

- **En VRAM :** le signe, l'exposant et les 3 bits de poids fort des 7 de la mantisse. Le signe et les bits hauts de l'exposant sont codés en Huffman comme avec `--hz`. Le brouillon remplace les bits manquants par le milieu de leur intervalle.
- **Dans la RAM de l'hôte :** les 4 bits bas de la mantisse. Pour un contrôle, ils vont au GPU par blocs, sont réunis aux bits de la VRAM pour redonner les poids BF16 d'origine, utilisés puis jetés.
- **Exact par construction :** le contrôle exécute les noyaux BF16 avec le même ordre de sommation qu'une exécution normale, donc les logits coïncident au bit près et pas seulement les tokens.
- **Vérifié :** chaque motif de bits BF16 survit au découpage ; tokens et tous les logits comparés sur cinq modèles réels et sur des modèles synthétiques avec beaucoup de brouillons rejetés. Gemma 4 E2B a été comparé à `--hz`, car ses poids BF16 ne tiennent pas. Gemma 4 E4B n'a pas été comparé à une exécution de référence ; il utilise le même code.

</details>

---

<a id="qwen4-moe"></a>

## 🧩 Grands MoE sur du matériel grand public : Qwen4-35B-A3B

**Qwen4-35B-A3B** (40 couches, 256 experts routés top-8, embeddings de n-grammes) prend **114 GB en BF16** (`76.3 GB` en `.amaf` sur disque). AmaFloat garde les couches partagées en VRAM, ne transmet depuis la RAM de l'hôte par PCIe que les 8 experts actifs par couche et, avec **`--hz`**, compresse les experts routés à **73%** (`61440 → 44920 MiB`), ce qui économise **17 GiB** de RAM de l'hôte et accélère le décodage de **+45%** (`15.3 → 22.3 tok/s`) avec un budget GPU de 32 GB (`--expert-vram 24000`).

Ajouter **`--expert-cache`** transforme le budget de VRAM des experts en cache dynamique d'experts chauds par DMA : **89.8%** des sélections d'experts sont servies depuis la VRAM, ce qui porte le décodage à **`57.1 tok/s` (×2.6)** avec une sortie identique. Sur CUDA chaque expert est gardé une seule fois, en VRAM ou dans la RAM de l'hôte : **`22217 MiB`** de RAM de l'hôte avec ce budget au lieu de `44920 MiB`, pour environ 2% de la vitesse. Avec tous les experts dans la RAM de l'hôte, le modèle tourne dans seulement **`4129 MiB` de VRAM** (`12.6 tok/s`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="Qwen4-35B-A3B sur une L40S : RAM de l'hôte utilisée par les experts routés et vitesse de décodage pour les placements d'experts en BF16 et --hz" width="900">
</picture>

Benchmarks complets de placement et de prefill : [docs/model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram).

### 💻 Le même modèle sur un portable 4 GB

Sur une **RTX 3050 4 GB avec 16 GB de RAM**, les experts sont lus en flux depuis le SSD NVMe, les plus utilisés sont mis en cache en RAM et en VRAM et ceux de la couche suivante sont lus à l'avance : **environ 7 tok/s**, sans quantification (compilation CUDA depuis les sources).

```bash
python3 scripts/run_qwen4.py   # choisit les réglages selon votre GPU et votre RAM
```

Fonctionnement, mesures et limites : [docs/i18n/fr/qwen4-laptop.md](qwen4-laptop.md).

### 🎬 Vidéo avec son sur le même portable

**MiniMax H3 pruned** et son encodeur de texte 32B, **91.7 GB en BF16**, produisent un clip de 5 secondes avec son (960×544) en **environ 11 minutes** dans ComfyUI : sans quantification, avec une turbo LoRA en 4 étapes et les poids lus depuis le SSD. Workflow et mesures (en anglais) : [docs/big-models-laptop.md](big-models-laptop.md#minimax-h3).

---

<a id="kvz"></a>

## 🗜️ Cache KV sans perte (`--kvz`)

`--kvz` compresse à la volée et **exactement au bit près** les lignes K et V du cache (`1.5 × head_dim + 8` octets par ligne au lieu de `2 × head_dim` → **0.77–0.81×** de la VRAM KV ; 0.84× sur Muse Glimmer), avec une réserve de débordement à la demande pour les rares valeurs aberrantes. Pris en charge sur **CUDA, Vulkan et Metal** pour les modèles de type Llama, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer et Qwen4 (pas Dory 2.0).

| Modèle | Contexte | Cache KV (BF16 → `--kvz`) | Rapport | Effet sur le décodage | Réserve de débordement |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-8B** (`--hz`, T4) | `8192` | `1152 → 909 MiB` | **0.79×** | `+0.9%` (`76.79 → 77.51 ms/tok`) | `0.67 MiB` |
| **Qwen2.5-7B** (`--hz`, T4) | `8192` | `448 → 356 MiB` | **0.80×** | `+0.4%` (`70.91 → 71.17 ms/tok`) | `0.03 MiB` |
| **Qwen3.5-9B** (`--hz`, T4) | `8192` | `256 → 198 MiB` | **0.77×** | `+1.6%` (`75.25 → 76.42 ms/tok`) | `0.01 MiB` |
| **SenseNova-Loop-9B** (`--hz`, T4) | `8192` | `448 → 347 MiB` | **0.77×** | — | `0 MiB` |
| **Llama-3.2-3B** (T4) | `8192` | `896 → 705 MiB` | **0.79×** | `+2.9%` (`30.93 → 31.81 ms/tok`) | `0 MiB` |
| **Qwen3-0.6B** (RTX 3050) | `4096` | `448 → 354 MiB` | **0.79×** | `10.66 → 12.15 ms/tok` (~3.9k de contexte) | `0.28 MiB` |
| **Gemma 4 E2B** (`--hz`, RTX 3050) | `4096` | `72 → 57 MiB` | **0.80×** | `+0.0%` (`27.18 → 27.19 ms/tok`, ~3.9k de contexte) | `0.05 MiB` |

<details>
<summary><strong>Comment fonctionne <code>--kvz</code> et détails par modèle</strong></summary>

- Chaque ligne stocke un octet de signe + mantisse et un code d'exposant de 4 bits relatif au plus grand exposant de la ligne, plus un en-tête de 8 octets avec jusqu'à 3 exposants d'échappement ; les lignes qui en ont davantage vont telles quelles dans une réserve de débordement qui grandit à la demande (un bloc de prefill qui manque de place est relancé après l'agrandissement).
- Le prefill par lots écrit un cache identique au bit près à BF16. L'attention du décodage lit et décode chaque ligne K/V une fois par paire de têtes de requête GQA et répartit les clés entre les blocs. Depuis la 0.3.0, la répartition est la même avec et sans `--kvz`, donc les logits sont identiques au bit près ; auparavant l'ordre des sommes pouvait différer (`|ΔPPL| ≤ 0.2%`).
- À `8192` de contexte sur RTX 3050, Qwen3.5-0.8B (`head_dim 256`, `0.77×`) passe de `96 → 74 MiB` et décode en `12.66 → 11.15 ms/tok` à ~6.7k tokens (KVZ répartit les clés sur les blocs inactifs). Sur Qwen4 (aussi avec `--kv-host`), QSA n'écrit et ne décode que les lignes KVZ sélectionnées.

</details>

---

<a id="cachez"></a>

## 💬 Cache de conversations compressé (`--cachez`)

`amafloat-serve` garde les conversations précédentes dans la RAM de l'hôte, donc revenir à l'une d'elles évite son prefill. `--cachez` les stocke **exactement au bit près dans environ ⅔ de la place** : `--cache-ram` contient 1.5× plus de conversations, et une conversation restaurée continue avec les mêmes tokens et logits. Il compresse les lignes KV et les états récurrents (Gated DeltaNet, convolutions courtes) sur tous les moteurs dotés d'un cache de conversations : CUDA, Vulkan et Metal.

| RTX 3050 Laptop, i5-11400H | Conversation en cache | RAM par conversation (ordinaire → `--cachez`) | Rapport | Décodage | Temps supplémentaire pour changer de conversation |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (DeltaNet + attention) | `1.0k tokens` | `32.2 → 22.4 MiB` | **0.70×** | `100.1 → 100.1 tok/s` | `+0.02 s` |
| | `2.7k tokens` | `52.5 → 35.0 MiB` | **0.67×** | `97.9 → 97.9 tok/s` | `+0.03 s` |
| **Qwen3-0.6B** (attention seule) | `1.0k tokens` | `115 → 75 MiB` | **0.65×** | `112.9 → 112.8 tok/s` | `+0.06 s` |
| | `2.7k tokens` | `305 → 197 MiB` | **0.64×** | `98.0 → 95.0 tok/s` | `+0.12 s` |

- **Ce qui se compresse :** les lignes KV à **0.65×**, les états Gated DeltaNet (18 MiB par conversation Qwen3.5-0.8B, aussi courte soit-elle) à **0.73–0.74×**.
- **Ce que ça coûte :** une conversation enregistrée est compressée en arrière-plan, sur des threads de basse priorité, et peut être restaurée avant la fin. En revenant à une conversation, il ne reste à attendre que la décompression. La première demi-seconde d'une réponse après un changement, pendant que la conversation précédente est compressée, peut décoder jusqu'à 3 % plus lentement (le tableau montre exactement cette partie : 48 tokens). Tant qu'elles ne sont pas compressées, au plus deux conversations enregistrées occupent leur taille complète en plus de `--cache-ram`.
- **Avec `--kvz` :** les deux vont ensemble, donc la conversation active prend moins de VRAM et celles enregistrées moins de RAM. Les lignes `--kvz` sont enregistrées comme des lignes ordinaires et réencodées à la restauration. Sur Qwen3.5-0.8B, revenir à une conversation de 1.0k–2.7k tokens prend 0.10–0.13 s avec les deux.
- **Vérifié :** le SHA-256 de chaque état après enregistrer → compresser → restaurer, et tous les logits d'une exécution gloutonne de 200 tokens sur Qwen3.5-0.8B avec dix évictions au milieu, en BF16 et `--hz`, avec et sans `--kvz`.

<details>
<summary><strong>Comment fonctionne <code>--cachez</code></strong></summary>

- **Lignes KV :** l'exposant relatif à la moyenne de son canal, le signe relatif au signe habituel du canal et le bit haut de la mantisse sont codés en rANS ; le contexte est la forme de la distribution du canal. Les six autres bits de la mantisse semblent aléatoires et sont stockés tels quels.
- **États DeltaNet :** un état est une somme décroissante de produits extérieurs et, dans certaines couches, il est proche d'un rang faible. Chaque matrice 128 × 128 est stockée soit comme des facteurs de rang faible quantifiés plus la distance entière exacte à chaque valeur, soit comme des exposants prédits à partir d'échelles de ligne et de colonne, selon ce qui est le plus petit.
- **Sécurité :** chaque morceau porte un CRC-32. Si l'un ne correspond pas, le serveur abandonne cette entrée et retraite le prompt.
- **Pas en VRAM :** les états actifs restent bruts. Un format de taille fixe économiserait environ 2 MiB sur un modèle de 1.5 GB, et le noyau met l'état à jour sur place, donc une valeur qui n'entrerait pas serait irrécupérable.

</details>

---

<a id="variants"></a>

## 🧬 Variantes de modèle (`--base`, `--variant`)

Une copie modifiée d'un modèle (ablitération et autres modifications de rang faible) ne coûte presque rien sur disque et une fraction du modèle en VRAM. Les deux sont **exacts au bit près** : le delta restitue le `.safetensors` dérivé octet pour octet.

```bash
# On disk: only the difference from the base model
amafloat compress --base base/model.safetensors derived/model.safetensors derived.amaf
amafloat decompress derived.amaf restored.safetensors --base base/model.safetensors

# In VRAM: serve both, the request's "model" picks one
amafloat-serve --model base --hz --variant heretic=derived.amaf
```

| LFM3-1.7B + LFM3-1.7B-heretic | Sans variantes | Avec variantes |
| :--- | ---: | ---: |
| Deuxième modèle sur disque | `3.458 GB` | **`17.2 MB`** |
| Poids des deux en VRAM (`--hz`) | `4500 MiB` (ne tient pas dans 4 GB) | **`2805 MiB`** |
| Décodage, RTX 3050 | `58.5 tok/s` | `58.2 tok/s` |

- **Disque :** les tenseurs égaux à ceux de la base sont des références ; une matrice modifiée est stockée comme une paire de facteurs de rang 1 plus la correction exacte par poids. Ici 242 des 286 tenseurs sont identiques et 44 sont des deltas ; l'encodage prend 13 s.
- **VRAM :** les tenseurs identiques sont chargés une fois ; seules les matrices modifiées ont leur propre copie compressée. Les noyaux sont inchangés, et la sortie de la variante est égale à celle du modèle dérivé lancé seul.

> [!NOTE]
> Un delta est rentable quand la modification est de rang faible. Un fine-tuning ordinaire change chaque poids indépendamment, donc `compress --base` stocke alors ces tenseurs comme d'habitude. `--variant` concerne LFM3 sur le mégakernel CUDA, sans `--kvz`, `--spec`, `--parallel` ni `--gpus`.

---

## 🧩 LoRA, DoRA et Heretic sur des modèles compressés (`amafloat mod`)

Appliquez des poids LoRA, rsLoRA, DoRA, IA³, Heretic, delta ou de remplacement à un modèle `.amaf` sans le décompresser : fusionnés dans un
nouveau modèle, ou en surcouche à côté.

```bash
amafloat mod merge ./model ./model-styled -m ./my-lora@0.8
amafloat mod overlay ./model ./styled -m ./my-lora@0.8 && amafloat run ./model --overlay ./styled
```

Les poids que la modification ne touche pas gardent leurs bits exacts, et une surcouche donne les mêmes bits qu'une fusion.
Guide et mesures : [docs/modifications.md](modifications.md).

---

<a id="diffusion"></a>

## 🎨 Modèles de diffusion : `diffusers` et ComfyUI

**`amafloat-torch`** garde codés en Huffman dans la VRAM les poids BF16 de n'importe quelle couche PyTorch `Linear`, `Conv` ou `Embedding` (~69% de BF16) et précharge et décode chaque groupe sur un flux CUDA secondaire juste avant l'exécution, avec des **latents identiques au bit près et des PNG identiques à l'octet près**. Utilisez **`set_budget()`** pour garder décodées en BF16 les couches les plus sollicitées dès que la VRAM libre le permet.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB : poids du débruiteur en VRAM et VRAM de pointe pendant la génération, BF16 contre AmaFloat, pour SANA 600M dans diffusers et Wan2.1 1.3B dans ComfyUI" width="900">
</picture>

| Charge (RTX 3050 4 GB) | VRAM du débruiteur | VRAM de pointe | Surcoût par étape | Sortie par rapport à BF16 |
| :--- | ---: | ---: | ---: | :--- |
| **SANA 600M** (`diffusers`, 1024²) | `1124 → 835 MiB` | `1815 → 1535 MiB` (**−280 MiB**) | `+2.2%` (`+0.7%` à 2048²) | **PNG identique à l'octet près** |
| **Wan2.1 1.3B** (`ComfyUI`, 480×320×17f) | `2704 → 1922 MiB` | `3370 → 2474 MiB` (**−896 MiB**) | `+2.4%` (`+1.0%` avec un budget de 768 MiB) | **Latents identiques au bit près** |

```python
import amafloat
amafloat.compress(pipe.transformer)   # one line: Huffman-coded weights in VRAM, bit-identical output
amafloat.set_budget(pipe.transformer) # optional: fill free VRAM with resident BF16 layers for full speed
```

API `diffusers` complète, `save`/`load`, nœuds ComfyUI et courbes de vitesse selon le budget : [docs/diffusion.md](diffusion.md) et [comfyui/README.md](comfyui.md).

<sub>🎨 Plusieurs LoRA à la fois, stockés compressés sans perte, sans VRAM pour les inactifs : <a href="diffusion.md#lora">Multi-LoRA</a> (à partir d'<code>amafloat-torch</code> 0.3.0).</sub>

### Installer les nœuds ComfyUI

Une commande dans le dossier de ComfyUI, rien à compiler ([Windows portable](comfyui.md#-install), [guide illustré](comfyui.md)) :

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

### Checkpoints de la communauté pour ComfyUI

[GavChap](https://github.com/GavChap) a converti pour AmaFloat [MOSS Image Base](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_base_bf16.amaf.safetensors) et [MOSS Image SFT](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_sft_bf16.amaf.safetensors) d'OpenMOSS-Team. Chaque checkpoint fait 7.00 GB au lieu de 10.16 GB (31.18% de moins).

Dans les tests de GavChap, SFT a produit des images identiques au pixel près à la référence BF16, avec et sans LoRA. Voir la [fiche du modèle](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat) pour l'installation et les détails de la vérification.

---

<a id="speech"></a>

## 🗣️ Synthèse vocale : Qwen3-TTS

**`amafloat-tts`** et **`/v1/audio/speech`** dans `amafloat-serve` parlent 10 langues avec [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts), plus vite que le temps réel sur un portable de 4 GB. Les poids restent codés en Huffman dans la VRAM. **Le modèle 1.7B ne tient pas dans 4 GB en BF16 ; compressé, il y tourne à 1.8× le temps réel.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="RTX 3050 4 GB: poids en VRAM et vitesse de Qwen3-TTS, BF16 et AmaFloat" width="900">
</picture>

| Modèle (RTX 3050 4 GB) | Poids en VRAM | Vitesse, × temps réel | Premier son | Sortie par rapport à BF16 |
| :--- | ---: | ---: | ---: | :--- |
| **[0.6B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-CustomVoice-AmaFloat)**, 9 voix prêtes | `1056 → 725 MiB` (**−31%**) | `2.5 → 2.8` | `279 → 261 ms` | **Audio identique à l'octet près** |
| **[1.7B VoiceDesign](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat)**, une voix selon votre description | BF16 ne tient pas → `1982 MiB` | `1.8` | `414 ms` | **Audio identique à l'octet près** (T4) |

Également prêts : [1.7B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-CustomVoice-AmaFloat), avec les 9 voix et des consignes de style, ainsi que [0.6B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-Base-AmaFloat) et [1.7B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-Base-AmaFloat), qui **copient une voix à partir d'un court enregistrement** (`--ref-audio`).

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --features cuda
hf download AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat --local-dir models/tts
./target/release/amafloat-tts --model models/tts --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

[🔊 Écouter sur les pages des modèles](https://huggingface.co/collections/AmaLS367/amafloat-voice-6b3627ab8edf9a7e5fc6233a) · Voix, options du serveur et comparaison avec l'original: [docs/speech.md](speech.md)

<sub><code>pip install -U amafloat</code> (0.4.0 ou plus récent) installe <code>amafloat-tts</code> pour Vulkan sous Windows et Linux. Plus rapide sur NVIDIA sous Linux : les programmes CUDA de <a href="https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz"><code>amafloat-colab.tar.gz</code></a>, qui nécessitent les bibliothèques CUDA 13.</sub>

---

<a id="vulkan-engine"></a>

## 🌐 Backends multiplateformes : Vulkan et Metal

### Moteur Vulkan (`amafloat-run --backend vulkan` / `pip install amafloat`)

Exécute la liste d'opérations du moteur rapide sur les GPU **AMD, Intel et NVIDIA** avec le même ordre de sommation GEMV pour BF16 et `--hz`, donc leurs logits sont identiques au bit près. Prend en charge les modèles de type Llama, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4 (dense), Muse Glimmer 1.5 et Qwen4 MoE (`--expert-vram`, `--expert-cache`, `--kv-host`), plus `--kvz`, le prefill par lots et les instantanés de conversation.

| Modèle (RTX 3050 Laptop, Vulkan) | Décodage BF16 | Décodage `--hz` | Prefill par lots (`~2.3k` tok) | contre réf. CPU (200 étapes) |
| :--- | ---: | ---: | ---: | :--- |
| **Qwen3-0.6B** | `112 tok/s` | **`116 tok/s`** | `806 / 770 tok/s` (**×6.1 / ×5.9**) | max \|Δlogit\| 0.56 |
| **Qwen3.5-0.8B** | `93 tok/s` | **`97 tok/s`** | `1220 / 1134 tok/s` (**×8.9 / ×8.2**) | max \|Δlogit\| 0.38 |
| **Gemma 4 E2B** (`--hz` seul) | — | **`35 tok/s`** | `353 tok/s` (**×8.8**) | max \|Δlogit\| 0.94 (contre CUDA) |
| **Qwen4 MoE** (test à 6 couches) | — | — | `3611 tok/s` (**×4.7**) | max \|Δlogit\| 0.60 |

```bash
cargo build --release -p amafloat-engine --no-default-features --features vulkan --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --backend vulkan --hz --chat --prompt "Hi"
target/release/vk-check --model models/qwen3-0.6b --chat --both   # compare against CPU reference
```

<details>
<summary><strong>Détails techniques du moteur Vulkan et prérequis matériels</strong></summary>

- **Modèle d'exécution** : chaque opération d'un token est un dispatch de calcul (`shaders/ops.comp`, qui lit une table d'opérations via des adresses de tampon du périphérique), enregistré une fois dans un tampon de commandes avec des barrières entre les dispatches. Sur la RTX 3050, le mégakernel CUDA reste plus rapide (`127/147` contre `112/116` sur Qwen3-0.6B, BF16/`--hz`), car les barrières entre dispatches laissent le GPU inactif entre les opérations.
- **Prefill par lots** : les prompts passent par blocs de 256 tokens au plus (`AMAF_VK_PF_SECS`, `AMAF_VK_PF_MB`, croissance paresseuse des tampons à partir de 16 tokens avec repli automatique, cache LRU de graphes à 16 entrées, `AMAF_VK_PREFILL=0` le désactive). Sur Intel UHD (TGL), le prefill passe de `10 → 28 tok/s` (534 tokens). Un prompt traité par lots arrondit autrement qu'un prompt token par token : quand BF16 n'a plus de VRAM pour les lots alors que `--hz` en a, leurs logits peuvent différer ; avec `AMAF_VK_PREFILL=0` des deux côtés ils sont identiques au bit près.
- **`--kvz` et instantanés** : KVZ identique au bit près (`Gemma 4 E2B` avec `--ctx 2048` : KV `36 → 27.6 MiB` ; `Qwen3-0.6B` à 300 tokens : 109 KB de débordement). Les instantanés fonctionnent sur tous les modèles, avec `--kvz` aussi.
- **Prérequis** : Vulkan 1.2 avec buffer device address, scalar block layout, stockage 16 bits, `shaderInt64` et une taille de sous-groupe de 32 (wave64 tourne comme deux groupes de 32 voies). Il faut `glslc` pour compiler (`GLSLC=path`). `lavapipe` n'est pas pris en charge. Sur AMD cela tourne, mais sans réglage fin pour l'instant : rapports sur un Strix Halo dans [#25](https://github.com/AmaLS367/AmaFloat/issues/25) et une Radeon RX 9070 dans [#48](https://github.com/AmaLS367/AmaFloat/issues/48). Intel UHD (TGL) fonctionne correctement (`0.2 tok/s` sur Gemma 4 E2B).
- **Validation** : `AMAF_REQUIRE_VULKAN=1` / `scripts/check.sh --vulkan` (repris dans `.github/workflows/vulkan-hw.yml`).

</details>

<a id="metal-engine"></a>

### Moteur Metal (`amafloat-run --backend metal`)

> [!NOTE]
> Développé sans Mac : le MSL 3.0 généré est testé dans un émulateur CPU et le code hôte Metal est compilé pour `aarch64-apple-darwin`. Les premiers lancements sur du vrai matériel (M3 Max, Qwen3-0.6B et Qwen3-8B) donnent des logits identiques en BF16 et `--hz` ; `--hz` économise 28–30 % de la mémoire des poids mais décode à 35–42 % de la vitesse BF16 ([résultats](../../community-benchmarks.md#12-apple-m3-max)). Benchmarks et réglages bienvenus !

Partage exactement le même moteur Rust (`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`) au-dessus de l'API `device.rs` d'`amafloat-gpu`, avec `ops.comp` compilé à la construction (`glslc` → `spirv-cross --force-temporary` → MSL 3.0). Sur Apple Silicon à mémoire unifiée, tous les tampons utilisent un stockage partagé (experts Qwen4 sans copie, `--kv-host` et espace de travail du prefill). Prend en charge tous les modèles et options de Vulkan (`--hz`, `--kvz`, prefill par lots, instantanés, `amafloat-serve`).

| Vérification du chemin Metal (émulateur MSL sur CPU) | contre référence (teacher forcing) | BF16 vs `--hz` | KVZ contre KV ordinaire |
| :--- | :--- | :---: | :---: |
| **Qwen3-0.6B** | max \|Δlogit\| 0.28 (réf. CPU), glouton identique | identique au bit près | identique au bit près |
| **Qwen3.5-0.8B** | max \|Δlogit\| 0.47, glouton identique | identique au bit près | identique au bit près |
| **Gemma 4 E2B** `--hz` | max \|Δlogit\| 0.63 contre le mégakernel CUDA | — | — |
| **Qwen4 MoE** (test à 6 couches) | max \|Δlogit\| 0.06 (Vulkan: 0.06) | identique au bit près | — |
| **Suite synthétique à 2 couches** (Qwen3, LFM3, Nanbeige, Phi-3, Qwen4) | Suite `cargo test` complète (`KVZ`, `--kv-host`, `--expert-cache`, repli du prefill, instantanés) | ✅ | ✅ |

```bash
# On macOS (needs `brew install shaderc spirv-cross`):
cargo build --release -p amafloat-engine --no-default-features --features metal --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --hz --chat --prompt "Hi"   # metal is default on macOS without CUDA
```

<details>
<summary><strong>Notes sur l'émulateur Metal et la compilation sous macOS</strong></summary>

- La mémoire threadgroup est de 32 KB sur les GPU Apple (une entrée de matrice préparée en bf16 tient jusqu'à `K` = 15360 ; les plus larges, comme la MLP de Muse Glimmer 30B, sont préparées dans la mémoire du périphérique). `AMAF_MTL_CORES` remplace le nombre de cœurs GPU estimé ; `AMAF_MTL_U64=1` choisit des compilations à flux 64 bits.
- Contrôle avec l'émulateur CPU sous Linux : `AMAF_TEST_BACKEND=metal cargo test --release -p amafloat-engine --no-default-features --features metal-emu --test vulkan_synthetic`.

</details>

<a id="vulkan-metal"></a>

### Noyaux GPU autonomes (`amafloat-gpu`)

Le jeu de noyaux de `mistral.rs` (`hgemv` + biais, `dequant_bf16`, `gather_rows`) et le `hgemv8` 8 bits (`LB = 8 / 10 / 12`), implémentés en calcul Vulkan (GLSL → SPIR-V) et en Metal (MSL), avec une parité exacte au bit près avec `reference.rs`.

`gpu-bench` (Vulkan, RTX 3050 Laptop, matrices de la couche 0 de Qwen3.5-0.8B : Huffman contre BF16 ordinaire) :

| Matrice | BF16 | Huffman (Vulkan) | Gain sous Vulkan | CUDA (`gemv-bench hg`) |
| :--- | ---: | ---: | ---: | ---: |
| `mlp.gate_up` 7168×1024 | `92.0 us` | `98.1 us` (`71.5 us` avec `--gps 32`) | x0.94–1.26 | x1.29 |
| `mlp.down` 1024×3584 | `46.3 us` | `37.2 us` | x1.24 | x1.26 |
| `delta.in_proj` 8192×1024 | `102.5 us` | `81.2 us` | x1.26 | x1.28 |
| `delta.out_proj` 1024×2048 | `27.6 us` | `23.8 us` | x1.16 | x1.17 |
| `lm_head` 248320×1024 | `3027 us` | `2165–2266 us` | **x1.34–1.40** | x1.31 |

<details>
<summary><strong>Commandes d'<code>amafloat-gpu</code> et notes matérielles</strong></summary>

```bash
cargo run --release -p amafloat-gpu --bin gpu-bench -- list                      # Vulkan devices
cargo run --release -p amafloat-gpu --bin gpu-bench -- --device 1 all           # check + benchmark
cargo run --release -p amafloat-gpu --bin gpu-bench -- --backend metal all      # on macOS
cd crates/amafloat-gpu && tools/metal-emu/run.sh ../../models/qwen3.5-0.8B      # MSL on the CPU
```

- Exactitude au bit près vérifiée sur RTX 3050 (réplique FTZ) et iGPU Intel UHD (TGL) (`DenormPreserve`). L'Intel UHD est ~10× plus lent que BF16 à cause des débordements de registres en SIMD32 (333 spills).
- 8 bits (`LB = 10`, par défaut pour FP8 / INT8) : x0.58–0.62 du 8 bits ordinaire sous Vulkan (x0.45 avec `LB = 12`) ; CUDA x0.67–0.79. `AMAF_VK_STATS=1` affiche les statistiques du pipeline.

</details>

---

<a id="how-it-works"></a>

## ⚙️ Fonctionnement

Chaque valeur BF16 se compose d'un **octet haut de 8 bits** (signe + les 7 bits hauts des 8 de l'exposant, très déséquilibré dans les réseaux entraînés) et d'un **octet bas de 8 bits** (dernier bit de l'exposant + 7 bits de mantisse, d'entropie presque uniforme).

```
BF16 weight [16 bits] ──┬──► High byte (sign + exp[7:1])   ──► Canonical Huffman (len ≤ 8, 256-entry LUT)
                        └──► Low byte  (exp[0] + mantissa) ──► Stored raw (natural row-major order)
```

Dans `mistral.rs` (`AmaFloatLayer`), les poids restent compressés en VRAM et chaque opération suit son propre chemin :

```
                   ┌── M == 1 (Decode) ─────► amafloat_hgemv (register Huffman decode + FMA + bias)
AmaFloatLayer ─────┼── M > 1  (Prefill) ────► amafloat_dequant_bf16 (temp BF16) ─► cuBLAS matmul ─► drop
                   └── Embedding lookup ────► amafloat_gather_rows (O(1) slice, warp-per-row decode)
```

<details>
<summary><strong>Plongée technique : disposition sur GPU, décodage en registres, prefill par lots et vérification spéculative</strong></summary>

- **Disposition (`crates/amafloat-core/src/hgemv.rs` et `hgemv2.rs`)** : Huffman canonique sur l'octet haut (`≤ 8` bits → LUT de 256 entrées en mémoire partagée), octet bas brut. Lignes groupées par `R = 4`, groupes en tranches, 4 flux de bits indépendants par voie en colonnes de mots pour des lectures fusionnées. HZ2 (par défaut dans le mégakernel CUDA) apparie des flux avant et arrière avec des hauteurs par paire et des indications de prefetch `L2::128B`.
- **Boucle de décodage et ordonnancement** : tampon en registre de 64 bits aligné à gauche, rechargé un mot à l'avance ; les FMA conservent l'ordre d'évaluation de `dot8`. Les warps du mégakernel prennent des tranches dans une file de travail atomique et préchauffent la première tranche en L2 avant la barrière de grille.
- **Accès aléatoire aux lignes (embeddings)** : décalages de bits tous les 4 groupes (~3.8 MB) dans le mégakernel, ou accès O(1) à la tranche + décodage avec un warp par ligne dans `mistral.rs` (`amafloat_gather_rows`), sans VRAM supplémentaire.
- **Profil registres / puissance** : `128` registres, `2` blocs/SM, `0` spill. Sur la RTX 3050 Laptop de 40 W, le décodeur est limité par l'ALU (`~1360 MHz` contre `~1560 MHz` pour BF16).
- **Prefill par lots** : tables d'opérations par token en blocs d'`AMAF_PREFILL_T` (512 ; une matrice décodée sert à 2 blocs avec `--hz`, une matrice copiée à 4 avec `--offload`) ; les GEMV deviennent `pf_stage` → `pf_dequant` → cuBLAS GEMM → `pf_finish` ; `sm_80+` utilise une attention sur tensor cores à la manière de FlashAttention-2 (`fattn.cu`).
- **Vérification spéculative (`SPEC_T = 4`)** : décode chaque poids une fois pour 4 tokens candidats dans l'ordre exact des sommes du décodage ; les anneaux DeltaNet/convolution enregistrent et restaurent les états acceptés, donc les sorties gloutonnes restent identiques à l'octet près.
- **Microbenchmarks** : `gemv-bench hg` isole Huffman contre BF16 (`x1.17–1.31` sur RTX 3050) ; `--profile` avec `-DHZ_TRACE` donne des chronologies par bloc.

</details>

---

<a id="architecture"></a>

## 🏗️ Architecture et organisation du dépôt

| Composant | Rôle |
| :--- | :--- |
| [`crates/amafloat-core`](../../../crates/amafloat-core) | Codec en Rust pur (sans dépendance ML/GPU) : Huffman, varbit (`1..=64` bits) et grille de quantification cachée (`rowint.rs`), conteneur `.amaf` (v3–v6, lit v1 et v2 ; CRC-32 par tenseur), lecteur safetensors, statistiques d'entropie, dispositions GPU (`hgemv.rs`, `hgemv2.rs`) et GEMV / déquantification / lecture de lignes sur CPU avec rayon (`cpu.rs`) |
| [`crates/amafloat-cli`](../../../crates/amafloat-cli) | CLI `amafloat` : `run`, `serve`, `benchmark`, `pull`, `models`, `list`, `doctor`, `analyze`, `compress`, `decompress`, `verify`, `check`, `info`, `bench`, `scan`, `mod` ([guide](cli.md)) |
| [`crates/amafloat-mods`](../../../crates/amafloat-mods) | Modifications de poids (LoRA, DoRA, IA³, Heretic, delta, remplacement) pour les modèles `.amaf` : fusion et surcouche, sur CPU et CUDA ([docs](modifications.md)) |
| [`crates/amafloat-scan`](../../../crates/amafloat-scan) | Chercheur de motifs derrière `amafloat scan` : trouve une structure compressible dans les modèles `.gguf`, `.safetensors` et `.amaf` et en chiffre la valeur en octets ([documentation](cli.md#pattern-scan)) |
| [`crates/amafloat-engine`](../../../crates/amafloat-engine) | Mégakernel CUDA persistant (`fast.rs`, `fast_q4.rs`, `mega.cu`, `--spec`/`--mtp`, `--kvz`, prefill par lots), moteurs Vulkan et Metal (`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`), références candle (`qwen35.rs`, `llama.rs`, `qwen4.rs`), `amafloat-run`, `amafloat-serve` pour OpenAI/Ollama/Anthropic, `gemv-bench`, `vk-check` |
| [`crates/amafloat-gpu`](../../../crates/amafloat-gpu) | Noyaux Vulkan (`amafloat.comp`, `vulkan.rs`) et Metal (`amafloat.metal`, `metal.rs`) (GEMV BF16 / 8 bits, dequant, gather) ; noyaux unifiés du moteur (`ops.comp` → SPIR-V / MSL) derrière `device.rs` ; réplique CPU (`reference.rs`), `gpu-bench`, émulateurs MSL sur CPU (`tools/metal-emu`, `emu.rs`) |
| [`crates/amafloat-cuda`](../../../crates/amafloat-cuda) | Décodeurs CUDA de blocs et de dictionnaires, mesures de VRAM et recherche de formules partagés par la CLI et l'adaptateur PyTorch ; se compile sans Python ni PyTorch |
| [`crates/amafloat-torch`](../../../crates/amafloat-torch) | Paquet PyTorch / `diffusers` **`amafloat-torch`** (`import amafloat`, distinct du paquet CLI `amafloat` sur PyPI) : poids BF16/FP16/F32 codés en Huffman et poids de grille préquantifiés compactés en VRAM, décodés par groupe (`kernels/flat.cu`) avec préchargement sur flux secondaire, partage des poids liés, `pin_large`, `save` / `load`, `set_budget` et nœuds ComfyUI dans [`comfyui/`](../../../comfyui) ([docs/diffusion.md](diffusion.md), [docs/hidden-quantization.md](hidden-quantization.md)) |
| Intégration à `mistralrs-quant` | `AmaFloatLayer` (`QuantMethod`), `IsqType::AmaFloat` (`--isq amaf`), noyaux CUDA (`amafloat_hgemv`, `amafloat_dequant_bf16`, `amafloat_gather_rows`), chemin CPU via `amafloat_core::cpu` et repli sur `UnquantLinear` |

---

<a id="roadmap"></a>

## 🗺️ Feuille de route

### ⚡ Vitesse

Là où le décodage BF16 bute déjà sur la bande passante mémoire, `--hz` devrait être nettement plus rapide que BF16. Hors CUDA, ce n'est pas encore le cas : la limite est le décodeur de Huffman. Dans tout cela, la sortie reste identique au bit près.

- [ ] Benchmark du décodeur : plusieurs variantes du noyau GEMV chronométrées par une seule courte commande, pour les testeurs avec des GPU AMD et Apple
- [ ] Décodage `--hz` sur Metal : 32–42 % de la vitesse BF16 sur un M3 Max ([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50), [#51](https://github.com/AmaLS367/AmaFloat/issues/51)). D'abord des flux 64 bits (`AMAF_MTL_U64=1`), puis un profil par noyau
- [ ] Décodage BF16 de Muse Glimmer 30B sur Metal : 2.0 tok/s sur 128 tokens sur un M3 Max, llama.cpp ~7.1 ([#51](https://github.com/AmaLS367/AmaFloat/issues/51)). D'abord mesurer ce que coûte la lecture des entrées GEMV larges depuis la mémoire du périphérique : un modèle plus petit avec et sans (`AMAF_VK_XCAP`)
- [ ] Metal, longs lancements de gros modèles : le même modèle fait 4.1 tok/s sur 16 tokens et 2.0 sur 128. Trouver pourquoi (pression mémoire, chaleur ou notre code)
- [ ] Décodage `--hz` Vulkan sur AMD : seulement +3.5 % / +4.1 % par rapport à BF16 pour Qwen3-4B / 8B sur une RX 9070 ([#48](https://github.com/AmaLS367/AmaFloat/issues/48)), 13.9 tok/s pour Qwen4-35B-A3B sur Strix Halo ([#25](https://github.com/AmaLS367/AmaFloat/issues/25)). Les spills SGPR dans `op_gemv_hz` ont disparu (divisions 64 bits) ; à remesurer sur une vraie carte
- [ ] Très petits modèles avec `--hz` : −20.9 % pour Qwen3.5-0.8B sur une RX 9070, −57.9 % pour Qwen3-0.6B sur un M3 Max
- [ ] Prefill sur Metal : instructions matricielles SIMD-group pour le GEMM (Qwen3-8B BF16 lit 241 tok/s sur un M3 Max, llama.cpp 827 sur un prompt plus long ; Muse Glimmer 30B 5–24 tok/s sur 177 tokens, variable d'un lancement à l'autre)
- [ ] Prefill sur Vulkan : GEMM en cooperative matrix et noyau d'attention pour le prefill
- [ ] Prefill avec `--hz` : chaque bloc décode d'abord chaque matrice en BF16 (de −8 % à −30 % pour Qwen3-4B sur une RX 9070)
- [ ] Temps de chargement avec `--hz` : stocker la disposition GPU dans `.amaf` au lieu de recompresser les poids à chaque démarrage (Qwen3-8B sur une RX 9070 : 12.4 s, BF16 5.1 s)

### Ensuite

- [ ] Prise en charge des moteurs basalt / strata
- [ ] Vulkan : `--offload` pour les modèles denses
- [ ] Windows : tester la TUI et l'installateur ComfyUI sur un vrai PC

### Plus tard

- [ ] Diffusion : benchmarks FLUX.1 / Wan 14B / SD3.5, avec la vitesse LoRA sur les modèles larges
- [ ] Tables de n-grammes compressées au-delà des lectures `.amaf` par blocs de Qwen4 : recherche O(1) rapide pour les charges générales

### `--bit-split` sur d'autres fronts

- [ ] MoE plus grand que la RAM : les bits exacts des experts peu utilisés sur le SSD
- [ ] Avec `--offload` : certaines couches de la grille aussi en RAM hôte, pour des modèles denses 7–8B sur 4 GB
- [ ] Avec `--kvz`, pour des contextes plus longs dans la même VRAM
- [ ] Gemma 4 depuis `.amaf` : lire des lignes isolées de l'embedding par couche
- [ ] `--gpus`
- [ ] Vulkan et Metal

### En attente de matériel

- [ ] Metal : GEMV multi-tokens pour `--parallel`

### Recherche

- [ ] Prédire les poids à partir d'autres lignes, au-delà de l'entropie par poids

### Expériences

Des idées à construire et mesurer, pas des engagements. Elles ne restent que si elles sont plus rapides avec la même sortie.

- 🧪 `--bit-split` : un brouillon avec des poids simples sur 5–6 bits sans codes de Huffman. Le brouillon prend plus de la moitié du temps et est limité par le décodage, pas par la bande passante mémoire
- 🧪 `--bit-split` : vérifier 8 tokens par passe sur les poids au lieu de 4, ce qui pourrait rentabiliser des brouillons plus longs

<details>
<summary><strong>Étapes livrées (19 terminées)</strong></summary>

- [x] Codec et conteneur : `.safetensors` ↔ `.amaf` (CRC-32 par tenseur, largeurs de bits arbitraires `1..=64`, GEMV 8 bits `FP8`/`INT8`, quantification cachée `rowint` / `f32_wide`), référence CPU (`amafloat-core`)
- [x] CLI `amafloat` sur PyPI (`pip install amafloat`) + ZIP autonomes GitHub Release avec `run`, `serve`, `benchmark`, `pull`, `doctor` et les outils du codec
- [x] Mégakernel CUDA persistant rapide en BF16 (~90% du plafond) et décodage Huffman en VRAM avec `--hz` (flux appariés HZ2 + prefetch `L2::128B`)
- [x] `K % 256 ≠ 0` natif dans `HgemvLayout` (sans remplissage de zéros)
- [x] Architectures : Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon, Qwen3.5 (DeltaNet + attention à porte), LFM3, Gemma 4 (dense), Phi-3 / Phi-3.5 / Phi-4-mini, Nanbeige 4.3 (couches en boucle), Dory 2.0 (couches en boucle, CUDA), Qwen4-35B-A3B MoE (`--expert-cache`, `--kv-host`), Muse Glimmer 1.5 30B
- [x] Décodage spéculatif (`--spec`, recherche dans le prompt sur tous les modèles du mégakernel sauf Dory 2.0), têtes MTP de Qwen3.5 et SenseNova-Loop (`--mtp`) et modèles de brouillon DFlash 2 (`--dflash`, ×1.24–×1.90 sur Nanbeige4.3-3B), sortie identique à l'octet près
- [x] Traitement groupé des requêtes simultanées dans `amafloat-serve` (`--parallel`, jusqu'à 4 requêtes par pas, logits identiques au bit près ; tous les modèles sur CUDA et Vulkan, Qwen4 MoE compris ; aussi avec `--kvz`, et sur CUDA avec `--bit-split`)
- [x] Répartition des couches sur plusieurs GPU (`--gpus 0,1`, répartitions inégales avec `--gpu-layers`) dans le mégakernel CUDA, `serve` et `benchmark`
- [x] Déport de couches vers CPU/RAM pour les modèles denses (`--offload`) : par PCIe, identique au bit près, ou sur le CPU ; mégakernel CUDA
- [x] Poids scindés par bits ([`--bit-split`](#bit-split)) : 43–44 % de la taille BF16 des poids en VRAM (34 % avec `grid`), les autres bits dans la RAM de l'hôte, sortie gloutonne identique au bit près, tous les modèles denses ; mégakernel CUDA
- [x] Prefill par lots (cuBLAS GEMM + noyau tensor cores à la manière de FlashAttention-2 sur `sm_80+`)
- [x] Cache KV compressé sans perte (`--kvz`) sur CUDA, Vulkan et Metal
- [x] Serveur OpenAI / Ollama / Anthropic (`amafloat-serve`) : streaming, appels d'outils, sortie structurée (`llguidance`), logprobs, `n`, cache de conversations (`--cachez` : compressé sans perte)
- [x] Intégration à `mistral.rs` (`--isq amaf` sur CUDA et CPU)
- [x] Backend Vulkan (`amafloat-run` / `amafloat-serve --backend vulkan` + noyaux d'`amafloat-gpu`) : prefill par lots (×4.7–×8.9), `--kvz`, instantanés, Qwen4 MoE
- [x] Backend Metal (`--backend metal`) : noyaux et moteur MSL 3.0 vérifiés en émulation CPU et compilation `aarch64-apple-darwin`
- [x] Backend OpenGL (`--backend opengl`, Linux) : modèles de type Llama en BF16 sur des GPU sans Vulkan, testé sur une GT 730 Fermi
- [x] Diffusion (`amafloat-torch` + nœuds ComfyUI) : SANA 600M (`−280 MiB`), Wan2.1 1.3B (`−896 MiB`), hybride de VRAM avec `set_budget`
- [x] CI sans GPU : rustfmt, clippy `-D warnings`, tests, vérification des SDK avec `--engine mock`, compilation du PTX CUDA en conteneur

</details>

---

<a id="contributing"></a>

## 🤝 Contribuer

Les rapports de bugs, les benchmarks sur votre matériel (surtout Apple Silicon et GPU AMD) et les nouvelles architectures sont bienvenus : voir [CONTRIBUTING.md](../../../CONTRIBUTING.md). `scripts/check.sh` exécute la même chose que la CI, sans GPU. Ce qui a changé et quand : [CHANGELOG.md](../../../CHANGELOG.md).

---

<a id="prior-art"></a>

## 📚 Travaux antérieurs et licence

| Projet | Rapport avec AmaFloat |
| :--- | :--- |
| **DFloat11** | Compression sans perte des poids par codage entropique pour les LLM |
| **[NWC](https://github.com/parda21/NWC)** | Compression neuronale des poids |
| **[nf12](https://github.com/dphnAI/nf12)** | Compression sans perte ou presque des poids en virgule flottante |
| **[ZipServ](https://github.com/HPMLL/ZipServ_ASPLOS26)** | Décompression rapide sur GPU pour servir des LLM |
| **[q12h](https://github.com/wcarsond/q12h)** | bf16 sans perte à pas fixe pour les poids et le cache KV de FlashAttention (Q12KV) ; a inspiré la compression sans perte du cache KV d'AmaFloat |
| **[mistral.rs](https://github.com/EricLBuehler/mistral.rs)** | Moteur d'inférence LLM haute performance en Rust qui héberge l'intégration `--isq amaf` |

Sous licence [Apache-2.0](../../../LICENSE).

---

[🌐 Toutes les langues](../README.md) · [Ligne de commande](cli.md) ➡️
