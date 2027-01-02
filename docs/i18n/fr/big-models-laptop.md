🌐 [English](../../../docs/big-models-laptop.md) · [Русский](../ru/big-models-laptop.md) · [简体中文](../zh-CN/big-models-laptop.md) · [日本語](../ja/big-models-laptop.md) · [한국어](../ko/big-models-laptop.md) · [Español](../es/big-models-laptop.md) · [Português (Brasil)](../pt-BR/big-models-laptop.md) · **Français** · [Deutsch](../de/big-models-laptop.md) · [Italiano](../it/big-models-laptop.md) · [Türkçe](../tr/big-models-laptop.md)

[Présentation](README.md) · [Ligne de commande](cli.md) · [Serveur](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Anciens GPU](older-gpus.md) · [Quantification cachée](hidden-quantization.md) · [Toute largeur de bits et 8 bits](varbit-and-8bit.md) · [Benchmarks des modèles](model-benchmarks.md) · [Benchmarks de la communauté](community-benchmarks.md)

> Ceci est une traduction. En cas d'écart avec l'[original anglais](../../big-models-laptop.md), l'original fait foi.

---

# 💻 De grands modèles sur un portable de 4 GB

Des modèles bien plus gros que la carte graphique, **sans quantification**, sur un portable ordinaire :
**RTX 3050 avec 4 GB de VRAM, 16 GB de RAM, un SSD NVMe**. AmaFloat garde les poids compressés sans perte
et lit sur le SSD ce qui ne tient pas pendant que le modèle tourne.

| Modèle | Poids BF16 d'origine | Sur disque avec AmaFloat | Résultat sur le portable |
| :--- | ---: | ---: | :--- |
| 🎬 [**MiniMax H3 pruned**](#minimax-h3) : vidéo avec son | 91.7 GB ¹ | 63.5 GB | **un clip de 5 secondes en environ 11 minutes** |
| 💬 [**Qwen4-35B-A3B**](#qwen4) : texte | 114 GB | 76.3 GB ² | **environ 7 tokens par seconde** |

<sub>¹ Modèle vidéo 40.2 GB et encodeur de texte 51.5 GB. ² Plus un fichier d'experts de 44.8 GB, écrit à la première exécution.</sub>

> [!TIP]
> Les deux demandent Linux et un SSD NVMe, et le portable s'en sort mieux posé sur une surface dure et branché.

<a id="minimax-h3"></a>

## 🎬 MiniMax H3 : vidéo avec son

[Résultats](#h3-results) · [Lancer](#h3-run) · [Comment ça tient](#h3-how) · [Limites](#h3-limitations)

[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) produit la vidéo et sa bande-son ensemble. Voici la version
**élaguée** de [Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) avec un **LoRA turbo** en 4 étapes, dans ComfyUI.
Le prompt, le modèle vidéo et le VAE tournent tous sur le portable, en un clic.

<img src="../../assets/h3-laptop-fox.webp" alt="Six images du clip : un renard roux dans une forêt enneigée, la nuit, regarde le feu d'artifice du Nouvel An" width="900">

<a id="h3-results"></a>

### 📊 Résultats

960×544, 124 images à 24 fps, avec son, du clic sur *Run* au MP4 terminé :

| Étape | Temps |
| :--- | ---: |
| Charger les modèles, lire le prompt (encodeur de texte 32B) | 21 s |
| Générer, 4 étapes d'environ 130 s | 8 min 38 s |
| Décoder vidéo et son, écrire le MP4 | 2 min 3 s |
| **Clip entier** | **11 min 2 s** |

Pic de VRAM : **3554 MiB**, tout ce qui est sur la carte compris. RAM : jusqu'à 8.4 GiB, hors cache de fichiers du système.

**Lire les chiffres**

- 🎯 **Rien n'est quantifié.** Chaque couche du modèle vidéo et de l'encodeur de texte retrouve ses valeurs BF16 exactes avant de s'exécuter.
- ⚡ **Le LoRA turbo le rend utilisable.** Sans lui, les 20 étapes seules prenaient 50 minutes. Avec 8 étapes le clip a pris 21 minutes,
  et nous n'avons vu aucune différence avec 4 sur le même prompt et la même graine.
- 🔁 **C'est reproductible.** Une seconde scène a pris 10 min 51 s.

<a id="h3-run"></a>

### 🚀 Lancer

Il faut environ 75 GB d'espace disque libre, un ComfyUI à jour et les [nœuds AmaFloat](comfyui.md#-install)
avec `amafloat-torch` **0.4.1 ou plus récent**.

**1. Téléchargez les fichiers** dans le dossier `models` de ComfyUI :

| Fichier | Dossier | Taille |
| :--- | :--- | ---: |
| [minimax_h3_fl2va_pruned_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Pruned-AmaFloat) | `diffusion_models` | 27.9 GB |
| [qwen3vl_32b_minimax_h3_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Text-Encoder-AmaFloat) | `text_encoders` | 35.6 GB |
| [minimax_h3_video_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 5.2 GB |
| [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 0.6 GB |
| [minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/loras) | `loras` | 2.0 GB |

Le LoRA porte *8step* dans son nom, mais ses auteurs le recommandent aussi pour 4 étapes.

**2. Ouvrez le workflow.** Glissez [`minimax-h3-4gb-laptop.json`](../../../comfyui/workflows/minimax-h3-4gb-laptop.json) sur le canevas
de ComfyUI. Les résultats ci-dessus ont été obtenus avec ce fichier.

**3. Écrivez votre prompt** dans le nœud *Prompt, size and length* et appuyez sur **Run**. Décrivez aussi le son.

> [!IMPORTANT]
> **Vérifiez d'abord la licence.** La licence de MiniMax H3 ne couvre pas l'usage dans l'Union européenne, au Royaume-Uni,
> en Corée du Sud ni aux États-Unis, ni pour les poids ni pour les vidéos faites avec.

<a id="h3-how"></a>

### ⚙️ Comment ça tient

- 💾 **Les poids restent sur le SSD.** À chaque étape, les couches sont lues en contournant le cache de fichiers du système,
  plusieurs d'avance, envoyées compressées au GPU et décodées là juste avant de s'exécuter.
- 🧠 **La RAM libre sert de cache.** Autant de couches que possible restent en RAM entre les étapes. Le cache est rendu avant le VAE.
- 📖 **L'encodeur de texte est lu une fois par prompt.** Sa table de tokens reste en RAM, où seules les lignes de votre prompt sont consultées.
- 🎨 **Le LoRA s'exécute à côté des couches** depuis la RAM, donc les poids du SSD ne sont jamais modifiés.

Tout est automatique : quand les poids ne tiennent pas dans la RAM libre, les nœuds passent au SSD.

<a id="h3-limitations"></a>

### ⚠️ Limites

- 🐧 **Linux uniquement.** Sur les autres systèmes, les poids doivent tenir en RAM.
- 🏃 **Les mouvements rapides en 4 étapes** peuvent montrer du grain, par exemple sur les pattes d'un renard qui marche.
- 🔈 **Le son peut être faible.** C'est la bande-son du modèle, non amplifiée.
- 🔍 **Exactitude :** les poids sont exacts au bit près. La vidéo finale n'a pas été comparée à une exécution BF16, qui ne tient pas ici.
- 🌡️ **Le GPU atteint 87 °C** et il est bridé par sa limite de 35 W. Pour ces exécutions, le CPU était limité à un demi-cœur
  pendant les étapes, ce qui l'a gardé environ 15 °C plus froid à la même fréquence GPU.

<a id="qwen4"></a>

## 💬 Qwen4-35B-A3B : texte

[Résultats](#results) · [Lancer](#run-it) · [Sous le capot](#under-the-hood) · [Ce qui a accéléré](#what-made-it-faster) · [Limites](#limitations)

Un modèle mixture-of-experts de 35B, **114 GB en BF16**, décode à **environ 7 tokens par seconde** sur un portable
avec une **RTX 3050 4 GB** et **16 GB de RAM**. Sans quantification : chaque poids garde sa valeur BF16. Ce qui ne tient
pas en VRAM et en RAM est lu sur le SSD pendant que le modèle tourne.

> [!NOTE]
> Ce mode lit en flux, depuis un SSD NVMe, les experts routés. Il faut une compilation CUDA depuis les sources et un GPU
> NVIDIA. Avec assez de RAM pour tous les experts, utilisez plutôt [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram) : c'est bien plus rapide.

<a id="results"></a>

### 📊 Résultats

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="Vitesse de décodage de Qwen4-35B-A3B sur un portable RTX 3050 4 GB après chaque optimisation, de 3.85 à 7.07 tokens par seconde" width="900">
</picture>

RTX 3050 Laptop 4 GB (PCIe 4.0 x8), Intel Core i5-11400H, 16 GB de RAM, Kingston NV3 1 TB NVMe, Linux.
Poids `.amaf` avec `--hz`, contexte 1024, 8000 MiB de RAM et 400 MiB de VRAM pour les experts.

| Étape | Décodage, tok/s |
| :--- | ---: |
| Experts lus du SSD vers la RAM, le GPU les lit via PCIe | 3.85 |
| + les experts de la couche suivante devinés et lus d'avance | 4.32 |
| + les experts chauds copiés en VRAM par DMA | 6.1–6.3 |
| + une seule copie devinée en file à la fois | 6.6 |
| + 6 experts devinés par couche au lieu de 8 | **7.07** |

**Lire les chiffres**

- 🎯 **Le même texte à chaque étape.** Le placement, la devinette et l'ordre des copies ne changent que le *moment* où les octets arrivent.
- 🏆 **7.07 est la meilleure exécution** (127 tokens après un prompt de 27). Avec les siestes au repos qui refroidissent le portable,
  comptez environ 6.7.
- ⏳ **Démarrage :** 34 s de chargement. Un prompt de 27 tokens prenait 6.1 s dans la première version.
- 📚 **Longs prompts :** 3730 tokens sont lus en 12.6 s (296 tok/s), 10,480 tokens en 28.6 s (366 tok/s, contexte
  11264, 6000 MiB de RAM et 104 MiB de VRAM pour les experts).
- 🧠 **Contexte de 32K :** avec `--ctx 32768`, le lanceur garde le cache KV en RAM (`--kv-host`) : 13,207 tokens sont
  lus en 43 s, 31,677 tokens en 112 s, et la génération tourne à environ 6.6 tok/s (une exécution chacun, `--kvz`,
  8500 MiB de RAM et 320 MiB de VRAM pour les experts).
- 📦 **Disque :** 72 GiB de checkpoint `.amaf` plus un fichier d'experts de 44.8 GB, écrit une fois en environ 100 s.

<a id="run-it"></a>

### 🚀 Lancer

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # shows the chosen settings and the command
python3 scripts/run_qwen4.py               # interactive chat
```

[`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py) regarde la VRAM et la RAM libres, choisit le mode SSD quand les experts ne
tiennent pas, dimensionne les deux caches et compile le binaire s'il manque. Sur ce portable il choisit un contexte de
4096 tokens avec `--kvz`, 8448 MiB de RAM et 320 MiB de VRAM pour les experts. Les vitesses ci-dessus ont été mesurées avec les
réglages manuels ci-dessous, pas avec ceux du lanceur :

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> Fermez d'abord les navigateurs et autres programmes GPU. Le moteur a besoin d'environ 3.3 GB de VRAM avant le cache
> d'experts, et chaque gigaoctet de RAM libéré contient environ 230 experts de plus.

<a id="under-the-hood"></a>

### ⚙️ Sous le capot

#### Pourquoi ça peut tenir

Le modèle a 40 couches : 30 utilisent Gated DeltaNet (un état récurrent de taille fixe), 10 l'attention parcimonieuse QSA.
Chaque couche a 256 experts, et un token n'en utilise que **8 par couche** : 320 experts, environ 1.4 GB, sur 10240. Ce qu'il
faut pour chaque token reste donc près du GPU, et les experts se déplacent à la demande.

| Données | Taille | Où elles vivent |
| :--- | ---: | :--- |
| Poids partagés, état récurrent, tampons, contexte CUDA | ~2.6 GB | VRAM |
| Tête de sortie (`lm_head`) | ~0.7 GB | VRAM |
| Cache KV des 10 couches d'attention | < 0.1 GB | VRAM |
| Les ~90 experts les plus chauds | 400 MiB | VRAM |
| Les ~1800 suivants (18 %) | 8000 MiB | RAM verrouillée |
| Les 10240 experts | 44.8 GB | SSD (fichier d'experts) |
| Embedding des tokens, tables de n-grammes (~40 GB) | lignes seules | lues dans le checkpoint |

#### Des experts plus petits : `--hz`

Chaque matrice d'expert est séparée en partie haute de chaque poids BF16 (signe, exposant, bits forts de la mantisse),
codée par Huffman, et bits faibles stockés tels quels. Le GPU la décode à l'intérieur du produit matrice-vecteur. C'est sans
perte et ramène les experts à **73 %** de leur taille BF16 : moins à lire sur le SSD, moins à envoyer par PCIe.

#### Le fichier d'experts

Au premier usage, les experts sont écrits une fois dans un fichier séparé, déjà dans la disposition que lit le GPU, chacun à un
décalage multiple de 4096 octets. En charger un est une seule lecture en `O_DIRECT`, directement dans un emplacement verrouillé
en mémoire, sans le cache de pages du système. Le fichier est lié à son checkpoint et à sa disposition, et chaque expert est
vérifié par CRC-32 à sa première lecture.

#### Un noyau qui s'arrête et demande

Le token entier tourne dans un noyau CUDA persistant. Il ne peut pas savoir quels experts une couche demande avant que son
routeur ait tourné, alors il dialogue avec le CPU par une boîte aux lettres en mémoire hôte mappée :

```mermaid
sequenceDiagram
    participant G as GPU kernel
    participant C as CPU
    participant S as SSD
    G->>G: run the layer's router, pick 8 experts
    G->>C: mailbox: these 8, and my guess for the next layer
    C->>S: read the ones missing from RAM
    C->>G: DMA into VRAM, then answer with 8 addresses
    C-->>S: meanwhile read the guessed ones
    G->>G: compute the experts, go to the next layer
```

Comme un emplacement peut être rempli à nouveau pendant que le noyau tourne, le noyau lit les poids des experts sans passer par
son cache L1, et un emplacement n'est jamais réutilisé dans l'étape qui le lit.

#### Deux caches, une règle

Les emplacements en RAM comme en VRAM gardent les experts **les plus utilisés, les usages récents pesant davantage** (une
décroissance de 0.98 par token). Une conversation choisit toujours les mêmes experts, donc les caches chauffent vite.

#### Deviner la couche suivante

Juste après qu'une couche a choisi ses experts, le noyau exécute le **routeur de la couche suivante** sur l'état caché tel qu'il
est, avant l'ajout des experts de cette couche (idée tirée du projet moepath, sous licence MIT). Le CPU commence à lire ces
experts pendant que le GPU calcule encore.

Une devinette ne touche que le temps. C'est le vrai routeur qui décide de ce qui est calculé ; une mauvaise devinette est une
lecture perdue. Les lectures nécessaires passent toujours avant les devinées, et une devinette pas encore commencée est annulée.
C'est aussi pourquoi on n'en devine que 6 sur 8 : les moins probables sont souvent fausses et prennent du temps SSD et PCIe aux bonnes.

#### Embeddings de n-grammes et embedding des tokens

Qwen4 ajoute à la couche 2 une recherche de 2- et 3-grammes hachés : 16 lignes par token dans des tables d'environ 40 GB. Les
tables ne sont jamais chargées. Le CPU lit ces 16 lignes dans le checkpoint mappé, en ne décodant que les blocs `.amaf` qui les
contiennent. L'embedding des tokens fonctionne de même, une ligne par token (`AMAF_Q4_EMBED_HOST=1`), ce qui libère près de
1 GB de VRAM.

#### Longs prompts

Un prompt de 64 tokens ou plus passe couche par couche : des milliers de tokens (une passe) traversent une couche avant que la
suivante commence, donc chaque expert est lu une fois par passe et non une fois par token. Pendant ce temps, la VRAM du cache
d'experts, et pour les prompts plus longs celle de `lm_head`, est prêtée aux tampons puis reprise.

#### Garder le portable au frais

En attendant, aucun côté ne tourne à pleine puissance : le noyau consulte la boîte aux lettres toutes les 10 µs et le thread CPU
toutes les 20 µs (`AMAF_Q4_SSD_NAP`). Dans une comparaison, le CPU est passé de 19 à 16–17.5 W et de 72 à 63–68 °C, et le GPU
de 36 à 33–35 W, pour 0–3 % de vitesse.

<a id="what-made-it-faster"></a>

### 🔬 Ce qui a accéléré

À 4.3 tok/s, la limite n'était pas le SSD mais la lecture des experts en RAM par le GPU via PCIe, environ 8 GB/s. Les copies DMA
atteignent 12.4 GB/s et peuvent prendre de l'avance sur la couche qui en a besoin, d'où l'aide importante du petit cache en VRAM.
À 7 tok/s un token prend environ 141 ms : **67 ms à attendre le SSD, 36 ms à attendre les copies**, le reste est du calcul.

| Essayé | Résultat |
| :--- | :--- |
| Deviner 4 / 6 / 8 / 12 / 16 experts par couche | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| Dormir au lieu de boucler à chaque barrière du noyau | même vitesse, 1.3 W de moins |
| D'autres règles d'éviction (LRU, autres décroissances) | à environ 10 % près des mêmes lectures SSD |
| Compresser davantage les experts | aucune structure au-delà de ce que `--hz` exploite déjà |

<a id="limitations"></a>

### ⚠️ Limites

- 🔒 **CUDA, un seul GPU.** Indisponible avec Vulkan, Metal, `--gpus` ou `--expert-cache`.
- 🚫 **Pas de décodage spéculatif :** `--spec` et `--dflash` ne fonctionnent pas avec les experts sur le SSD.
- 🔍 **Exactitude :** la lecture en flux a été comparée bit à bit aux exécutions en mémoire sur `qwen4-tiny` et un modèle
  synthétique. Les logits de l'exécution 35B elle-même n'ont pas été comparés à une référence.
- 📝 **Les prompts traités par lots** donnent des logits légèrement différents du traitement token par token, avec ou sans flux.
  Pour comparer deux exécutions, fixez le même `AMAF_PREFILL_T`, ou `AMAF_PREFILL=0`.
- 🌡️ **La vitesse du SSD compte.** Un disque qui ralentit en chauffant freinera le décodage.

### 🎛️ Réglages

| Variable | Défaut | Signification |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | désactivé | Fichier d'experts ; écrit au premier usage |
| `AMAF_Q4_SSD_RAM` | 6144 | MiB de RAM verrouillée pour les experts |
| `AMAF_Q4_SSD_VRAM` | 0 | MiB de VRAM pour les experts |
| `AMAF_Q4_CPU` | 0 | Threads CPU qui calculent des experts à côté du GPU, par exemple 6. Nécessite `--hz` et `AMAF_Q4_SSD_VRAM` ; x86-64 avec AVX2, bien plus rapide avec AVX-512 VBMI |
| `AMAF_Q4_EMBED_HOST` | 0 | Laisser l'embedding des tokens dans le checkpoint |
| `AMAF_Q4_HEAD_HOST` | 0 | Garder `lm_head` en RAM : libère ~0.7 GB de VRAM, plus lent |
| `AMAF_Q4_SSD_GUESS` | 1 | Lire d'avance les experts de la couche suivante |
| `AMAF_Q4_SSD_GUESS_K` | 6 | Combien en deviner |
| `AMAF_Q4_SSD_THREADS` | 8 | Threads de lecture ; chacun lit un morceau d'expert à la fois |
| `AMAF_Q4_SSD_PIECE` | 256 | KiB d'un expert par lecture |
| `AMAF_Q4_SSD_PEEK` | 1 | 1 : avec `AMAF_Q4_CPU`, prédit à nouveau les experts de la couche suivante pendant que le SSD lit encore, à partir de l’état sans les experts manquants (plus souvent juste). Pas avec `--kvz`. 0 : désactivé |
| `AMAF_Q4_SSD_REUSE_ROUTE` | 1 | Réutiliser les ID et poids des experts de la requête SSD. À 0, ils sont recalculés dans MoE up |
| `AMAF_Q4_SSD_NAP` | 20 | µs entre les consultations du CPU ; 0 boucle |
| `AMAF_Q4_PROFILE` | désactivé | Afficher le temps par opération |

Pour comparer les deux chemins de routage sur un GPU CUDA, lancez
`cargo test --release -p amafloat-engine --test ssd_experts_cuda -- --nocapture`.
Le test compare les logits bit à bit au modèle en mémoire. Comparez les exécutions avec `guess 1` et les mêmes tailles de cache
à `reuse 0` et `reuse 1`. Pour mesurer le décodage sur le modèle du portable, alternez les deux réglages dans la commande
ci-dessus avec `--ignore-eos --max-tokens 128`. Utilisez `AMAF_Q4_PROFILE=1` dans une exécution à part pour voir `moe.ssd` et
`moe.up` ensemble.

### 📐 Méthode

- ⏱️ **Vitesse de décodage** greedy après le prompt, sur une machine, `--hz`, contexte 1024. Les deux premières étapes ont été
  mesurées avec une compilation plus ancienne que les trois dernières.
- 🔁 **Le bruit entre exécutions** est de quelques pour cent ; un écart de cet ordre n'est pas un résultat.
- 🌡️ Le portable refroidissait avant les exécutions.

### 🔁 Reproduire

```bash
AMAF_Q4_SSD_GUESS=0 ...            # no guessing (first stage, with AMAF_Q4_SSD_VRAM=0)
AMAF_Q4_SSD_VRAM=0 ...             # experts read over PCIe
AMAF_Q4_SSD_GUESS_K=8 ...          # guess all 8
```

Placez ceci devant la commande de [Lancer](#run-it) et ajoutez `--max-tokens 128`. Le graphique est tracé à partir de
[`assets/benchmarks.json`](../../assets/benchmarks.json) par `python3 scripts/render_benchmarks.py`.
