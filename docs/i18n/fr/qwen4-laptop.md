🌐 [English](../../../docs/big-models-laptop.md#qwen4) · [Русский](../ru/qwen4-laptop.md) · [简体中文](../zh-CN/qwen4-laptop.md) · [日本語](../ja/qwen4-laptop.md) · [한국어](../ko/qwen4-laptop.md) · [Español](../es/qwen4-laptop.md) · [Português (Brasil)](../pt-BR/qwen4-laptop.md) · **Français** · [Deutsch](../de/qwen4-laptop.md) · [Italiano](../it/qwen4-laptop.md) · [Türkçe](../tr/qwen4-laptop.md)

[Présentation](README.md) · [Ligne de commande](cli.md) · [Serveur](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Anciens GPU](older-gpus.md) · [Quantification cachée](hidden-quantization.md) · [Toute largeur de bits et 8 bits](varbit-and-8bit.md) · [Benchmarks des modèles](model-benchmarks.md) · [Benchmarks de la communauté](community-benchmarks.md)

> Ceci est une traduction. En cas d'écart avec l'[original anglais](../../big-models-laptop.md#qwen4), l'original fait foi.

---

# 💻 Qwen4-35B-A3B sur un portable 4 GB

[Résultats](#results) · [Lancer](#run-it) · [Sous le capot](#under-the-hood) · [Ce qui a accéléré](#what-made-it-faster) · [Limites](#limitations)

Un modèle mixture-of-experts de 35B, **114 GB en BF16**, décode à **environ 7 tokens par seconde** sur un portable avec une **RTX 3050 4 GB** et **16 GB de RAM**. Sans quantification : chaque poids garde sa valeur BF16. Ce qui ne tient pas en VRAM et en RAM est lu sur le SSD pendant l'exécution.

> [!NOTE]
> Ce mode lit les experts routés en flux depuis un SSD NVMe. Il faut compiler avec CUDA depuis les sources et une GPU NVIDIA. Si la RAM suffit pour tous les experts, utilisez plutôt [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram) : c'est bien plus rapide.

<a id="results"></a>

## 📊 Résultats

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="Vitesse de décodage de Qwen4-35B-A3B sur un portable RTX 3050 4 GB après chaque optimisation : de 3.85 à 7.07 tokens par seconde" width="900">
</picture>

RTX 3050 Laptop 4 GB (PCIe 4.0 x8), Intel Core i5-11400H, 16 GB de RAM, Kingston NV3 1 TB NVMe, Linux. Poids `.amaf` avec `--hz`, contexte 1024, 8000 MiB de RAM et 400 MiB de VRAM pour les experts.

| Étape | Décodage, tok/s |
| :--- | ---: |
| Experts lus du SSD vers la RAM, la GPU les lit par PCIe | 3.85 |
| + experts de la couche suivante devinés et lus à l'avance | 4.32 |
| + experts chauds copiés en VRAM par DMA | 6.1–6.3 |
| + une seule copie devinée en file | 6.6 |
| + 6 experts devinés par couche au lieu de 8 | **7.07** |

**Lire les chiffres**

- 🎯 **Le même texte à chaque étape.** Placement, prédiction et ordre des copies ne changent que *le moment* où les octets arrivent.
- 🏆 **7.07 est la meilleure exécution** (127 tokens après un prompt de 27). Avec les pauses d'attente qui gardent le portable plus frais, comptez environ 6.7.
- ⏳ **Démarrage :** 34 s de chargement. Un prompt de 27 tokens prenait 6.1 s dans la première version.
- 📚 **Longs prompts :** 3878 tokens sont lus en 17.6 s (220 tok/s), 10477 tokens en 55 s (190 tok/s, contexte 10752, 6000 MiB de RAM et 104 MiB de VRAM pour les experts).
- 📦 **Disque :** 72 GiB de checkpoint `.amaf` plus un fichier d'experts de 44.8 GB, écrit une fois en environ 100 s.

<a id="run-it"></a>

## 🚀 Lancer

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # affiche les réglages choisis et la commande
python3 scripts/run_qwen4.py               # chat interactif
```

[`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py) regarde la VRAM et la RAM libres, choisit le mode SSD quand les experts ne tiennent pas, dimensionne les deux caches et compile le binaire s'il manque. Sur ce portable il choisit un contexte de 4096 tokens avec `--kvz`, 8448 MiB de RAM et 320 MiB de VRAM pour les experts. Les vitesses ci-dessus ont été mesurées avec les réglages manuels ci-dessous, pas avec ceux du lanceur :

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> Fermez d'abord les navigateurs et les autres programmes utilisant la GPU. Le moteur a besoin d'environ 3.3 GB de VRAM hors cache d'experts, et chaque gigaoctet de RAM libéré accueille environ 230 experts de plus.

<a id="under-the-hood"></a>

## ⚙️ Sous le capot

### Pourquoi cela tient

Le modèle a 40 couches : 30 utilisent Gated DeltaNet (un état récurrent de taille fixe), 10 utilisent l'attention creuse QSA. Chaque couche a 256 experts et un token n'en utilise que **8 par couche** : 320 experts, environ 1.4 GB, sur 10240. Ce qui sert à chaque token reste donc près de la GPU, et les experts arrivent à la demande.

| Données | Taille | Emplacement |
| :--- | ---: | :--- |
| Poids partagés, état récurrent, tampons, contexte CUDA | ~2.6 GB | VRAM |
| Tête de sortie (`lm_head`) | ~0.7 GB | VRAM |
| Cache KV des 10 couches d'attention | < 0.1 GB | VRAM |
| Les ~90 experts les plus utilisés | 400 MiB | VRAM |
| Les ~1800 suivants (18 %) | 8000 MiB | RAM verrouillée |
| Les 10240 experts | 44.8 GB | SSD (fichier d'experts) |
| Embedding des tokens, tables de n-grammes (~40 GB) | lignes seulement | lues dans le checkpoint |

### Des experts plus petits : `--hz`

Chaque matrice d'expert est séparée entre la partie haute de chaque poids BF16 (signe, exposant, bits hauts de la mantisse), codée en Huffman, et les bits bas stockés tels quels. La GPU la décode dans le produit matrice-vecteur. C'est sans perte et les experts tombent à **73 %** de leur taille BF16 : moins à lire sur le SSD, moins à envoyer par PCIe.

### Le fichier d'experts

Au premier usage, les experts sont écrits une fois dans un fichier à part, déjà dans la disposition que lit la GPU, chacun à un offset multiple de 4096 octets. En charger un est une seule lecture `O_DIRECT`, directement dans un emplacement verrouillé en mémoire, sans le cache de pages du système. Le fichier est lié à son checkpoint et à sa disposition, et chaque expert est vérifié par CRC-32 à sa première lecture.

### Un noyau qui s'arrête et demande

Tout le token s'exécute dans un seul noyau CUDA persistant. Il ne peut pas savoir de quels experts une couche a besoin avant que son routeur ait tourné ; il dialogue donc avec le CPU via une boîte aux lettres en mémoire hôte mappée :

```mermaid
sequenceDiagram
    participant G as Noyau GPU
    participant C as CPU
    participant S as SSD
    G->>G: exécute le routeur de la couche, choisit 8 experts
    G->>C: boîte : ces 8 et ma prédiction pour la couche suivante
    C->>S: lit ceux qui manquent en RAM
    C->>G: DMA vers la VRAM puis répond avec 8 adresses
    C-->>S: pendant ce temps lit les experts devinés
    G->>G: calcule les experts et passe à la couche suivante
```

Comme un emplacement peut être rempli pendant que le noyau tourne encore, le noyau lit les poids des experts sans passer par son cache L1, et un emplacement n'est jamais réutilisé pendant l'étape qui le lit.

### Deux caches, une règle

Les emplacements en RAM comme en VRAM gardent les experts **les plus utilisés, les usages récents pesant davantage** (décroissance de 0.98 par token). Une conversation choisit sans cesse les mêmes experts, les caches chauffent donc vite.

### Deviner la couche suivante

Juste après qu'une couche a choisi ses experts, le noyau exécute le **routeur de la couche suivante** sur l'état caché tel qu'il est, avant l'ajout des experts de cette couche (idée reprise du projet moepath, sous licence MIT). Le CPU commence à lire ces experts pendant que la GPU calcule encore.

Une prédiction n'affecte que le temps. Le vrai routeur décide de ce qui est calculé ; une mauvaise prédiction n'est qu'une lecture perdue. Les lectures nécessaires passent toujours avant les devinées, et une lecture devinée pas encore commencée est annulée. C'est aussi pourquoi seuls 6 sur 8 sont devinés : les moins probables se trompent souvent et prennent du temps de SSD et de PCIe aux bons.

### Embeddings de n-grammes et de tokens

Qwen4 ajoute à la couche 2 une recherche de 2-grammes et 3-grammes hachés : 16 lignes par token dans des tables d'environ 40 GB. Les tables ne sont jamais chargées. Le CPU lit ces 16 lignes dans le checkpoint mappé en ne décodant que les blocs `.amaf` qui les contiennent. L'embedding des tokens fonctionne de même, une ligne par token (`AMAF_Q4_EMBED_HOST=1`), ce qui libère près de 1 GB de VRAM.

### Longs prompts

Un prompt de 64 tokens ou plus est traité couche par couche : des milliers de tokens (une passe) traversent une couche avant que la suivante ne commence, donc chaque expert est lu une fois par passe et non une fois par token. Pendant ce temps la VRAM du cache d'experts, et pour les prompts plus longs celle de `lm_head`, est prêtée aux tampons puis reprise.

### Garder le portable au frais

Pendant l'attente, aucun côté ne tourne à pleine puissance : le noyau consulte la boîte toutes les 10 µs et le thread CPU toutes les 20 µs (`AMAF_Q4_SSD_NAP`). Lors d'une comparaison, le CPU est passé de 19 à 16–17.5 W et de 72 à 63–68 °C, et la GPU de 36 à 33–35 W, pour 0–3 % de la vitesse.

<a id="what-made-it-faster"></a>

## 🔬 Ce qui a accéléré

À 4.3 tok/s, la limite n'était pas le SSD mais la GPU lisant les experts en RAM par PCIe, environ 8 GB/s. Les copies DMA atteignent 12.4 GB/s et peuvent devancer la couche qui en a besoin, d'où l'aide importante du petit cache en VRAM. À 7 tok/s un token prend environ 141 ms : **67 ms à attendre le SSD, 36 ms à attendre des copies**, le reste est du calcul.

| Essayé | Résultat |
| :--- | :--- |
| Deviner 4 / 6 / 8 / 12 / 16 experts par couche | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| Dormir au lieu de boucler à chaque barrière du noyau | même vitesse, 1.3 W de moins |
| Autres règles d'éviction (LRU, autres décroissances) | à environ 10 % près sur les lectures SSD |
| Compresser davantage les experts | aucune structure au-delà de celle que `--hz` exploite déjà |

<a id="limitations"></a>

## ⚠️ Limites

- 🔒 **CUDA, une seule GPU.** Indisponible avec Vulkan, Metal, `--gpus` ou `--expert-cache`.
- 🚫 **Pas de décodage spéculatif :** `--spec` et `--dflash` ne fonctionnent pas avec les experts sur SSD.
- 🔍 **Exactitude :** la lecture en flux a été comparée bit à bit à des exécutions en mémoire sur `qwen4-tiny` et un modèle synthétique. Les logits de l'exécution 35B n'ont pas été comparés à une référence.
- 📝 **Les prompts par lots** donnent des logits légèrement différents du traitement token par token, avec ou sans flux. Pour comparer deux exécutions, fixez le même `AMAF_PREFILL_T` ou `AMAF_PREFILL=0`.
- 🌡️ **La vitesse du SSD compte.** Un disque qui se bride en chauffant ralentira le décodage.

## 🎛️ Réglages

| Variable | Défaut | Rôle |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | désactivé | Fichier d'experts ; écrit au premier usage |
| `AMAF_Q4_SSD_RAM` | 6144 | MiB de RAM verrouillée pour les experts |
| `AMAF_Q4_SSD_VRAM` | 0 | MiB de VRAM pour les experts |
| `AMAF_Q4_EMBED_HOST` | 0 | Laisser l'embedding des tokens dans le checkpoint |
| `AMAF_Q4_HEAD_HOST` | 0 | Garder `lm_head` en RAM : libère ~0.7 GB de VRAM, plus lent |
| `AMAF_Q4_SSD_GUESS` | 1 | Lire à l'avance les experts de la couche suivante |
| `AMAF_Q4_SSD_GUESS_K` | 6 | Combien en deviner |
| `AMAF_Q4_SSD_THREADS` | 4 | Threads de lecture |
| `AMAF_Q4_SSD_NAP` | 20 | µs entre consultations du CPU ; 0 boucle |
| `AMAF_Q4_PROFILE` | désactivé | Afficher le temps par opération |

## 📐 Méthodologie

- ⏱️ **Vitesse de décodage** en décodage glouton après le prompt, sur une seule machine, `--hz`, contexte 1024. Les deux premières étapes ont été mesurées avec une version compilée antérieure à celle des trois dernières.
- 🔁 **La variation d'une exécution à l'autre** est de quelques pour cent ; un écart de cet ordre n'est pas un résultat.
- 🌡️ Le portable refroidissait avant les exécutions.

## 🔁 Reproduire

```bash
AMAF_Q4_SSD_GUESS=0 ...            # sans prédiction (première étape, avec AMAF_Q4_SSD_VRAM=0)
AMAF_Q4_SSD_VRAM=0 ...             # experts lus par PCIe
AMAF_Q4_SSD_GUESS_K=8 ...          # deviner les 8
```

Placez-les devant la commande de [Lancer](#run-it) et ajoutez `--max-tokens 128`. Le graphique est produit depuis [`assets/benchmarks.json`](../../assets/benchmarks.json) par `python3 scripts/render_benchmarks.py`.
