🌐 [English](../../../docs/cli.md) · [Русский](../ru/cli.md) · [简体中文](../zh-CN/cli.md) · [日本語](../ja/cli.md) · [한국어](../ko/cli.md) · [Español](../es/cli.md) · [Português (Brasil)](../pt-BR/cli.md) · **Français** · [Deutsch](../de/cli.md) · [Italiano](../it/cli.md) · [Türkçe](../tr/cli.md)

[Présentation](README.md) · **Ligne de commande** · [Serveur](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Anciens GPU](older-gpus.md) · [Quantification cachée](hidden-quantization.md) · [Toute largeur de bits et 8 bits](varbit-and-8bit.md) · [Benchmarks des modèles](model-benchmarks.md) · [Benchmarks de la communauté](community-benchmarks.md)

> Cette page est une traduction. En cas de différence avec l'[original anglais](../../cli.md), c'est l'original qui fait foi.

---

# 💻 La ligne de commande AmaFloat : discuter, servir et compresser

**Un `pip install`, une commande, et un modèle en pleine précision répond dans votre terminal.** `amafloat` télécharge des modèles, discute, sert une API et compresse des poids. Rien n'est quantifié : les poids restent compressés sans perte sur le GPU et se décodent vers les bits BF16 d'origine.

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

**Partie 1 · Utiliser :** [Installer et discuter](#install-and-chat) · [Choisir un modèle](#choose-a-model) · [Téléchargements](#downloads-and-offline-use) · [Serveur d'API](#start-a-local-api-server) · [Toutes les commandes](#commands)

**Partie 2 · Faire tenir un modèle plus grand :** [Quelle option ?](#fit-a-bigger-model) · [`--offload`](#models-larger-than-vram) · [`--bit-split`](#half-the-vram-for-the-weights---bit-split) · [`--bit-split grid`](#smaller-still---bit-split-grid) · [Plusieurs GPU](#several-gpus)

**Partie 3 · Travailler avec des fichiers :** [Codec](#codec-commands) · [Recherche de motifs](#pattern-scan)

**Partie 4 · Compiler et réparer :** [Compiler depuis les sources](#source-builds) · [Dépannage](#troubleshooting)

> [!TIP]
> **En une ligne :** `amafloat run owner/model` discute avec n'importe quel modèle Hugging Face compatible, `amafloat serve owner/model` place le même modèle derrière les API d'OpenAI, d'Ollama et d'Anthropic.

---

# 🚀 Partie 1 · Utiliser

<a id="install-and-chat"></a>

## 📦 Installer et discuter

Les wheels prennent en charge **Windows x64** et **Linux x86-64 avec glibc 2.39 ou plus récent**, et tournent sur **Vulkan**. Il vous faut un pilote GPU avec Vulkan 1.2 et `curl` dans le PATH pour les téléchargements. Ni compilateur Rust, ni toolkit CUDA.

Tapez un message et appuyez sur Entrée. La réponse arrive au fil de l'eau avec ses titres, listes, tableaux et code mis en forme, suivie du nombre de tokens et de la vitesse. Le modèle reste chargé entre les tours, et l'historique dure le temps de la session.

| Touche ou commande | Action |
| :--- | :--- |
| `Alt+Enter`, `Ctrl+J`, ou `\` puis `Enter` | Nouvelle ligne |
| `Up` / `Down` | Messages précédents |
| `Esc` | Arrêter la réponse et garder ce qui est écrit |
| `Ctrl+C` | Arrêter la réponse ou vider la saisie, deux fois pour quitter |
| `/clear` | Commencer une nouvelle conversation |
| `/help`, `/exit` | Afficher toutes les touches, décharger le modèle et quitter |

Quand l'entrée ou la sortie est redirigée, `run` affiche du texte brut sans interface. Définissez `NO_COLOR=1` pour désactiver les couleurs.

<details>
<summary><b>Sans Python : le ZIP autonome</b></summary>

Téléchargez le ZIP de votre plateforme depuis [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) et extrayez les trois exécutables dans un même dossier. Depuis ce dossier, utilisez `./amafloat` sous Linux ou `.\amafloat.exe` dans Windows PowerShell à la place d'`amafloat` ci-dessous.

</details>

| Exécutable | Usage |
| :--- | :--- |
| `amafloat` | Chat, téléchargements, serveur et compression |
| `amafloat-run` | Un prompt ou un benchmark, avec tous les réglages d'inférence |
| `amafloat-serve` | Le serveur d'API, avec tous les réglages du serveur ([guide](serving.md)) |

> [!NOTE]
> L'extension PyTorch / diffusers / ComfyUI est un paquet séparé, `amafloat-torch` : voir le [guide de diffusion](diffusion.md).

<a id="choose-a-model"></a>

## 🤗 Choisir un modèle

Les raccourcis affichés par `amafloat models` sont facultatifs. Vous pouvez utiliser un dépôt compatible hors de la [collection AmaFloat](https://hf.co/collections/AmaLS367/amafloat) sans l'enregistrer au préalable.

| Entrée | Exemple |
| :--- | :--- |
| Dépôt Hugging Face | `amafloat run HuggingFaceTB/SmolLM2-135M-Instruct` |
| URL Hugging Face | `amafloat run https://huggingface.co/AmaLS367/LFM3-1.7B-AmaFloat` |
| Raccourci | `amafloat run lfm3:1.7b` |
| Dossier local | `amafloat run ./models/my-model` |
| Fichier de poids unique | `amafloat run ./models/my-model/model.amaf` |

Utilisez un dossier pour les checkpoints en plusieurs fragments. Un dossier local doit contenir `config.json`, `tokenizer.json` et les poids. Un fichier `.amaf` ou `.safetensors` unique a besoin de la même configuration et du même tokenizer à côté de lui. Gardez `tokenizer_config.json`, `chat_template.jinja` et `generation_config.json` quand le modèle les fournit.

Le moteur prend en charge les configurations des familles Llama, Mistral, Qwen2/2.5, Qwen3, Qwen3.5, SenseNova-Loop, Dory 2.0 (CUDA uniquement), Qwen4 MoE, LFM3, Gemma 4, Muse Glimmer 1.5, Nanbeige, Phi-3 et K2 Horizon. Voir le [choix de l'architecture](../../../crates/amafloat-engine/src/lib.rs) et les [types de modèle](../../../crates/amafloat-engine/src/llama.rs). Pour discuter, choisissez un modèle ajusté aux instructions.

> [!IMPORTANT]
> Le chat et le serveur demandent des poids BF16 complets ou AmaFloat. Les fichiers GGUF, les checkpoints préquantifiés et les dépôts ne contenant que des adaptateurs ne sont pas utilisables directement.

<a id="downloads-and-offline-use"></a>

## 📥 Téléchargements et usage hors ligne

```bash
amafloat pull HuggingFaceTB/SmolLM2-135M-Instruct
amafloat list
```

`pull` prépare un modèle sans lancer l'inférence et affiche son dossier sur la dernière ligne. Utilisez le même identifiant de modèle avec `run`, `serve` ou `benchmark` pour le réutiliser hors ligne.

1. AmaFloat fige la révision du Hub et contrôle la configuration du modèle avant de télécharger les poids. La configuration, le tokenizer et les poids doivent être à la racine du dépôt.
2. Si le dépôt contient des fichiers `.amaf`, AmaFloat les télécharge directement. Sinon il télécharge chaque fragment `.safetensors` BF16, écrit un fichier `.amaf` compressé sans perte et supprime le fragment source temporaire une fois la compression réussie.
3. AmaFloat contrôle la taille des téléchargements et vérifie le SHA-256 quand le Hub fournit une empreinte. Si un transfert est interrompu, relancez la commande pour reprendre les gros fichiers.

💾 **Espace disque :** prévoyez la place du modèle compressé plus celle du plus gros fragment d'origine pendant la conversion. Le premier téléchargement d'un checkpoint BF16 transfère toujours les poids d'origine. Un dépôt `.amaf` prêt à l'emploi économise aussi de la bande passante.

📁 **Cache :** `~/.amafloat/models` dans votre dossier personnel. Définissez `AMAFLOAT_MODELS` avant de lancer la CLI pour choisir un autre dossier.

🔑 **Dépôts privés ou à accès restreint :** obtenez l'accès sur Hugging Face et définissez `HF_TOKEN` dans votre environnement.

> [!NOTE]
> **Les entrées locales ne changent pas.** Lancer un checkpoint BF16 local garde des poids compressés dans la mémoire du GPU sans écrire de nouveau fichier `.amaf` à côté de l'original. Pour enregistrer une copie compressée, utilisez [les commandes du codec](#codec-commands).

<a id="start-a-local-api-server"></a>

## 🛰️ Démarrer un serveur d'API local

Quittez d'abord le chat du terminal pour libérer la mémoire du GPU. Démarrez le serveur et laissez le terminal ouvert.

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

Utilisez `http://127.0.0.1:8080/v1` comme URL de base OpenAI. Pour un modèle du Hub, le serveur utilise l'argument de modèle que vous avez donné, y compris un raccourci le cas échéant. Vérifiez l'identifiant exact sur `http://127.0.0.1:8080/v1/models`.

Depuis un second terminal, essayez cette requête dans Bash ou PowerShell 7.3+.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"HuggingFaceTB/SmolLM2-135M-Instruct","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64}'
```

Le même processus sert Ollama sur `/api/chat` et Anthropic sur `/v1/messages`. Appuyez sur Ctrl+C pour l'arrêter. Pour un autre port, utilisez directement le serveur fourni avec le dossier affiché par `amafloat pull`. Remplacez les deux chemins ci-dessous par ce dossier.

```bash
amafloat-serve --model ./models/my-model --weights ./models/my-model --hz --port 9000
```

Pour un dossier local qui ne contient que les safetensors d'origine, omettez `--weights`. Voir [le guide du serveur](serving.md) pour configurer les clients, l'authentification, le streaming et les options avancées. L'exécutable du serveur est déjà inclus dans le wheel et le ZIP.

<a id="commands"></a>

## 📋 Toutes les commandes

| Commande | Usage |
| :--- | :--- |
| `amafloat run owner/model` | Commencer une conversation dans le terminal |
| `amafloat serve owner/model` | Servir le modèle sur l'API locale |
| `amafloat benchmark owner/model` | Mesurer la vitesse de génération compressée sur GPU sur 128 tokens de sortie |
| `amafloat pull owner/model` | Télécharger et préparer un modèle sans lancer le chat |
| `amafloat list` | Lister les modèles complets du cache actuel |
| `amafloat models` | Lister les raccourcis et leurs dépôts sur le Hub |
| `amafloat doctor` | Contrôler les chemins des exécutables, curl et le GPU ; afficher l'emplacement du cache et, quand le pilote l'indique, la mémoire GPU disponible |
| `amafloat compress`, `decompress`, `verify`, `check`, `info`, `analyze`, `bench` | Travailler avec des fichiers de poids ([commandes du codec](#codec-commands)) |
| `amafloat mod info`, `merge`, `overlay`, `set`, `list` | Appliquer LoRA, DoRA, IA³, Heretic et d'autres modifications à des modèles `.amaf` ([guide](../../modifications.md)) |
| `amafloat scan` | Trouver des motifs compressibles dans un modèle ([recherche de motifs](#pattern-scan)) |

`run`, `serve` et `benchmark` utilisent `qwen3:0.6b` quand vous omettez le modèle, et partagent ces options :

| Option | Signification |
| :--- | :--- |
| `--ctx N` | Longueur du contexte ; par défaut estimée d'après la mémoire disponible |
| `--backend NAME` | `cuda`, `vulkan`, `metal` ou `opengl`, si compilé dans le moteur installé |
| `--offload [N]`, `--offload-mode MODE` | Dernières couches dans la RAM de l'hôte ([détails](#models-larger-than-vram)), compilations CUDA |
| `--bit-split [MODE]` | Une partie de chaque poids dans la RAM de l'hôte ([détails](#half-the-vram-for-the-weights---bit-split)), compilations CUDA |
| `--gpus 0,1`, `--gpu-layers 10,18` | Couches réparties entre GPU ([détails](#several-gpus)), compilations CUDA |
| `--overlay DIR` | LoRA et autres modifications, appliquées au chargement du modèle ([guide](../../modifications.md)) |

Lancez `amafloat help` ou `amafloat run --help` pour l'aide.

---

# 🎒 Partie 2 · Faire tenir un modèle plus grand

<a id="fit-a-bigger-model"></a>

## 🧭 Quelle option ?

`amafloat run`, `serve` et `benchmark` gardent déjà les poids compressés en VRAM (`--hz` dans les exécutables du moteur). Quand cela ne suffit pas :

| Votre situation | Utilisez | Sortie |
| :--- | :--- | :--- |
| Quelques couches ne tiennent pas | [`--offload`](#models-larger-than-vram) | Identique au bit près par PCIe |
| Il manque bien plus, modèle dense | [`--bit-split`](#half-the-vram-for-the-weights---bit-split), puis [`grid`](#smaller-still---bit-split-grid) | Même sortie gloutonne que BF16 |
| Vous avez un second GPU NVIDIA | [`--gpus`](#several-gpus) | Mêmes poids, couches réparties |
| Qwen4 MoE | `--expert-vram`, `--expert-cache` d'`amafloat-run` et d'`amafloat-serve` ([options](serving.md#options)) ; sur Vulkan aussi | Identique |

> [!IMPORTANT]
> `--offload`, `--bit-split` et `--gpus` demandent une **compilation CUDA** depuis les sources : voir [Compiler depuis les sources](#source-builds). Les wheels PyPI et les ZIP des versions utilisent Vulkan et ne les incluent pas.

<a id="models-larger-than-vram"></a>

## 🧳 Modèles plus grands que la VRAM : `--offload`

`--offload` garde les dernières couches d'un modèle dense dans la RAM de l'hôte.

```bash
target/release/amafloat run ./models/my-model --offload
target/release/amafloat run ./models/my-model --offload 12 --offload-mode cpu
```

Sans nombre, le moteur mesure la VRAM libre pendant le chargement et déporte les couches qui ne tiennent pas. Avec un nombre, il en déporte autant. Les caches KV, les normes, l'embedding et la tête de sortie restent en VRAM. Les options fonctionnent aussi avec `serve`, `benchmark`, `amafloat-run` et `amafloat-serve`.

| `--offload-mode` | Qui calcule avec les couches déportées | RAM de l'hôte | Sortie |
| :--- | :--- | :--- | :--- |
| `pcie` (par défaut) | Le GPU, en lisant les poids par PCIe | Compressés avec `--hz` | Identique au bit près au modèle en VRAM |
| `cpu` | Le CPU, sur des poids BF16 | Taille BF16 complète | Mêmes poids, sommes dans un autre ordre |
| `cpu-hz` | Le CPU, sur des poids codés en Huffman | Environ 70 % de BF16 | Mêmes poids, sommes dans un autre ordre |

Mesuré sur une RTX 3050 Laptop (PCIe 4.0 x8) avec un i5-11400H et de la DDR4-3200 en double canal :

| Modèle | In VRAM | `pcie` | `cpu` | `cpu-hz` |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B `--hz`, les 28 couches déportées | 142 tok/s | 17.2 tok/s | 29–32 tok/s | 9.0 tok/s |
| LFM3-1.7B BF16, `--ctx 4096`, couches choisies par `--offload` | non mesuré | 20.0 tok/s | 32.6 tok/s | non mesuré |

**Lire les chiffres**

- 🔌 **La vitesse dépend des octets lus par token.** `pcie` est limité par la liaison PCIe, `cpu` par la bande passante de la RAM.
- 🐢 **`cpu-hz` est une niche.** Il prend autant de RAM que `pcie --hz` et a été plus lent ici ; il ne vaut l'essai qu'avec une liaison PCIe lente et un CPU rapide.
- 🧹 Fermez les autres programmes gourmands en CPU pour `cpu` et `cpu-hz`.

**Bon à savoir**

- 📥 Les prompts par lots tournent toujours sur le GPU. Chaque matrice déportée est copiée en VRAM une fois par bloc.
- 🎯 La longueur des blocs de prompt suit le format des poids et la VRAM libre, et peut changer les derniers bits des logits. Donnez la même valeur à `AMAF_PREFILL_T` dans les deux exécutions pour une comparaison au bit près.
- ⚡ `--spec`, `--mtp`, `--dflash` et `--parallel` demandent `pcie`. Ils lisent les poids déportés une fois pour plusieurs tokens.
- 💾 Le chargement s'arrête avec une erreur si les couches déportées devaient laisser moins de 1 GiB de RAM de l'hôte libre (Linux).
- 🧱 Non disponible avec `--gpus`, `--variant`, les poids 8 bits, SenseNova-Loop ou Dory 2.0. Qwen4 MoE déporte plutôt ses experts (`--expert-vram`, `--expert-cache`).

<a id="half-the-vram-for-the-weights---bit-split"></a>

## ✂️ La moitié de la VRAM pour les poids : `--bit-split`

`--bit-split` coupe chaque poids BF16 en deux. Le signe, l'exposant et les 3 bits hauts de la mantisse restent en VRAM, avec un codage entropique comme avec `--hz`. Les 4 autres bits vont dans la RAM de l'hôte verrouillée en pages.

> [!IMPORTANT]
> C'est un mode pour économiser la VRAM, pas un meilleur taux de compression. Les bits quittent le GPU, ils ne disparaissent pas : VRAM et RAM de l'hôte réunies contiennent à peu près autant que ce que `--hz` garde en VRAM seule. Si le modèle tient avec `--hz`, utilisez `--hz` : c'est plus rapide.

```bash
target/release/amafloat run ./models/my-model --bit-split
target/release/amafloat run ./models/my-model --bit-split grid   # a third of the BF16 size
target/release/amafloat-run --model ./models/my-model --bit-split 3 --split-draft 11 --prompt "Hello"
```

**Fonctionnement**

1. Les poids en VRAM forment à eux seuls un modèle tronqué. Il ébauche les tokens suivants (11 par défaut).
2. Le GPU exécute ensuite le modèle exact sur tous à la fois. Il copie les bits bas depuis la RAM de l'hôte par blocs de 64 MiB de BF16 au plus (davantage si une matrice est plus grande), les réunit aux bits de la VRAM et jette chaque bloc après usage.
3. Les tokens sont gardés jusqu'au premier où le modèle exact n'est pas d'accord, et celui-là est remplacé par le choix du modèle exact.

Chaque token vient des poids exacts, donc la sortie gloutonne est celle d'une exécution BF16 normale. Un brouillon faux ne coûte que du temps.

| Option | Par défaut | Signification |
| :--- | :--- | :--- |
| `--bit-split [MODE]` | désactivé, `3` sans valeur | Ce qui reste en VRAM : les `3` ou `4` bits hauts de la mantisse (`4` prend plus de la moitié de la taille BF16 et a été plus lent ici), ou une [grille](#smaller-still---bit-split-grid) : `grid`, `grid-small` |
| `--split-draft N` | `11` | Tokens ébauchés par contrôle : 3, 7, 11, … 31 (`amafloat-run` uniquement) |

Mesuré sur une RTX 3050 Laptop 4 GB (PCIe 4.0 x8) avec un i5-11400H. Moyenne de 3 prompts, exécutions entrelacées. La VRAM de pointe est celle de tout le GPU : poids, cache KV, tampons et contexte CUDA.

**Qwen3-0.6B**, 160 tokens, poids de 1136.8 MiB en BF16 :

| Mode | Poids en VRAM | VRAM de pointe | Décodage | Poids et sommes exacts |
| :--- | ---: | ---: | ---: | :--- |
| BF16 | 1136.8 MiB | 1750 MiB | 122.1 tok/s | oui |
| `--hz` | 785.8 MiB | 1430 MiB | 142.4 tok/s | oui |
| **`--bit-split`** | **501.6 MiB (44.1 %)** | **1206 MiB** | **80.7 tok/s** | **oui** |
| `--bit-split 4` | 572.7 MiB (50.4 %) | 1270 MiB | 74.8 tok/s | oui |
| `--hz --offload 11` | 557.6 MiB | 1206 MiB | 36.3 tok/s | oui |
| `--hz --offload 11 --offload-mode cpu` | 557.6 MiB | 1206 MiB | 53.4 tok/s | non, sommes dans un autre ordre |

**Gemma 4 E2B**, 96 tokens, `--ctx 1024`, poids de 4384 MiB en BF16 (ils ne tiennent pas dans 4 GB) :

| Mode | Poids en VRAM | VRAM de pointe | Décodage | Poids et sommes exacts |
| :--- | ---: | ---: | ---: | :--- |
| `--hz` | 2924.7 MiB | 3350 MiB | 42.4 tok/s | oui |
| **`--bit-split`** | **1895.4 MiB (43.2 %)** | **2328 MiB** | **24.5 tok/s** | **oui** |
| `--hz --offload 3` | 2670.1 MiB | 3094 MiB | 21.0 tok/s | oui |
| `--hz --offload 3 --offload-mode cpu` | 2670.1 MiB | 3094 MiB | 29.4 tok/s | non, sommes dans un autre ordre |
| `--hz --offload 6` | 2415.9 MiB | 2998 MiB | 13.7 tok/s | oui |
| `--hz --offload 6 --offload-mode cpu` | 2415.9 MiB | 2998 MiB | 21.6 tok/s | non, sommes dans un autre ordre |

**Lire les chiffres**

- 🚀 **×2.2 face à `--offload`.** À VRAM de pointe égale, `--bit-split` décode Qwen3-0.6B à 2.2 fois la vitesse d'`--offload` par PCIe, car un seul trajet sur le bus sert jusqu'à 12 tokens.
- 🎯 **La vitesse suit la part de brouillons acceptés**, elle dépend donc du texte : 77–89 % et 74–89 tok/s sur les trois prompts de Qwen3, 80–97 % et 23–25 tok/s sur Gemma 4.
- ⚖️ ***Limite honnête :*** ne déplacer que deux ou trois couches avec `--offload-mode cpu` peut être plus rapide quand cela suffit pour tenir.
- 💾 **RAM de l'hôte :** un demi-octet par poids, verrouillé en pages pendant toute l'exécution : 284 MiB pour Qwen3-0.6B, 1.1 GiB pour Gemma 4 E2B. Le processus entier a pris environ 0.6–0.9 GiB et 1.5–1.6 GiB de RAM pendant le décodage, et jusqu'à 1.2 GiB et 3.1 GiB pendant le chargement. Il s'arrête avec une erreur s'il devait rester moins de 1 GiB libre (Linux).
- 🧮 **Tampons de contrôle :** 103 MiB de VRAM pour Qwen3-0.6B, 122 MiB pour Gemma 4 E2B, en plus des poids et inclus dans la pointe. Ils grandissent avec la plus grande matrice : 397 MiB avec les matrices de Qwen2.5-7B.
- 📄 **Gemma 4 :** l'embedding par couche (4.4 GiB dans E2B) reste dans le fichier `.safetensors` et est lu une ligne par token, donc les poids `.amaf` sont refusés et un disque lent ralentit le décodage.
- 🎲 **Serveur d'API :** `amafloat serve ./models/my-model --bit-split` fonctionne avec l'échantillonnage, les pénalités, la sortie structurée, les appels d'outils, les logprobs et le cache de conversations. Les réponses sont celles du serveur BF16 pour la même graine. Le brouillon choisit ses tokens avec une copie de l'échantillonneur et des nombres aléatoires de la requête, donc la plupart des paris restent bons : Qwen3-0.6B a donné 80 tok/s en glouton, 59–69 tok/s à température 0.6 et 45 tok/s à 1.0 (BF16 : 116–123).
- ⏱️ Les tokens arrivent par rafales de 12 au plus, et les prompts prennent environ 1.4 fois le temps de BF16.
- 🧱 **Portée :** un GPU avec le mégakernel CUDA, modèles denses, dans le serveur aussi avec `--parallel`. Tout le reste s'arrête avec une erreur : `--hz`, `--kvz`, `--offload`, `--gpus`, `--variant`, `--spec`, `--mtp`, `--dflash`, `--profile` et Qwen4 MoE (là, `--expert-cache` lit moins par PCIe).

<a id="smaller-still---bit-split-grid"></a>

### 🔬 Encore plus petit : `--bit-split grid`

`--bit-split grid` garde en VRAM **environ 34 % de la taille BF16** au lieu de 44 %, et `grid-small` 30–31 %. Les deux décodent plus lentement que `--bit-split 3` et prennent plus de RAM de l'hôte ; utilisez-les donc quand le réglage par défaut ne tient pas.

- **En VRAM :** chaque poids arrondi vers le bas sur une grille à un pas par ligne, une puissance de deux proche de 0.12 (`grid`) ou 0.18 (`grid-small`) du RMS de la ligne. Les bits hauts de la position sur la grille sont codés en Huffman, les 2 plus bas sont stockés tels quels.
- **Dans la RAM de l'hôte :** ce que la grille laisse de côté. Peu de bits pour les grands poids, jusqu'à 10 pour ceux proches de zéro, 5.7 (`grid`) ou 6.1 (`grid-small`) bits par poids en moyenne. Ensemble, ils redonnent n'importe quel motif BF16, y compris zéros, sous-normaux, Inf et NaN.
- **Le contrôle est le même :** le GPU restaure les poids BF16 exacts bloc par bloc, et ce sont eux qui décident de chaque token.

> [!IMPORTANT]
> Cela ne compresse pas mieux, cela déplace plus de bits vers la RAM de l'hôte. VRAM et RAM réunies contiennent environ 70 % de la taille BF16, un peu plus que ce que `--hz` garde en VRAM seule.

Mesuré sur le même portable, tous les modes entrelacés, moyenne de 3 prompts. La RAM de l'hôte est verrouillée en pages pendant toute l'exécution.

**Qwen3-0.6B**, 160 tokens :

| Mode | Poids en VRAM | VRAM de pointe | RAM de l'hôte | Décodage | Brouillons acceptés | Chargement |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1136.8 MiB | 1766 MiB | – | 121.0 tok/s | – | 1.2 s |
| `--bit-split 3` | 501.6 MiB (44.1 %) | 1222 MiB | 284 MiB | 76.2 tok/s | 79 % | 1.7 s |
| **`--bit-split grid`** | **386.5 MiB (34.0 %)** | **1126 MiB** | **403 MiB** | **64.8 tok/s** | 79 % | 3.0 s |
| `--bit-split grid-small` | 353.8 MiB (31.1 %) | 1094 MiB | 435 MiB | 58.1 tok/s | 68 % | 3.4 s |
| `--hz --offload 14` | 495.3 MiB | 1158 MiB | 291 MiB | 30.5 tok/s | – | 1.5 s |
| `--hz --offload 17` | 433.1 MiB | 1094 MiB | 353 MiB | 25.7 tok/s | – | 1.6 s |

**Gemma 4 E2B**, 96 tokens, `--ctx 1024` :

| Mode | Poids en VRAM | VRAM de pointe | RAM de l'hôte | Décodage | Brouillons acceptés | Chargement |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--hz` | 2982.4 MiB | 3374 MiB | – | 41.1 tok/s | – | 11.7 s |
| `--bit-split 3` | 1895.4 MiB (43.2 %) | 2346 MiB | 1087 MiB | 25.6 tok/s | 96 % | 8.3 s |
| **`--bit-split grid`** | **1471.0 MiB (33.6 %)** | **1930 MiB** | **1527 MiB** | **21.1 tok/s** | 92 % | 13.4 s |
| `--bit-split grid-small` | 1316.0 MiB (30.0 %) | 1770 MiB | 1690 MiB | 19.9 tok/s | 86 % | 13.8 s |
| `--hz --offload 10` | 2145.3 MiB | 2704 MiB | 837 MiB | 9.4 tok/s | – | 11.8 s |

**Gemma 4 E4B**, 96 tokens, `--ctx 1024`, poids de 8859 MiB en BF16, plus du double de la mémoire de la carte :

| Mode | Poids en VRAM | VRAM de pointe | RAM de l'hôte | Décodage | Brouillons acceptés | Chargement |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--bit-split 3` | ne tient pas | – | – | – | – | – |
| **`--bit-split grid`** | **3001.5 MiB (33.9 %)** | **3439 MiB** | **3100 MiB** | **10.4 tok/s** | 83 % | 23.9 s |
| `--bit-split grid-small` | 2671.3 MiB (30.2 %) | 3215 MiB | 3397 MiB | 9.4 tok/s | 72 % | 23.7 s |

**Lire les chiffres**

- 💾 Face à `--bit-split 3`, `grid` économise 96 MiB de VRAM de pointe sur Qwen3-0.6B et 416 MiB sur Gemma 4 E2B, pour 15–18 % de la vitesse.
- 💎 **8.7 GiB de poids BF16 sur une carte de 4 GB.** Gemma 4 E4B décode à 10.0–11.1 tok/s avec `grid`. `grid-small` économise 224 MiB de VRAM de pointe, mais davantage de ses brouillons sont faux : 8.4–11.3 tok/s. Les deux ont donné le même texte sur les trois prompts ; il n'y avait pas d'exécution BF16 pour comparer, puisqu'elle ne tient pas.
- 🚀 Face à `--offload` par PCIe, c'est plus de deux fois plus rapide avec moins de VRAM.
- 📏 Les tailles des poids de Gemma 4 incluent ses petites matrices par couche, que les lignes `--hz` et `--offload` du tableau plus ancien ci-dessus laissent de côté (58 MiB avec `--hz`).
- ⏱️ **Où passe le temps :** un contrôle de Qwen3-0.6B copie 40 % de données de plus par PCIe qu'avec `--bit-split 3` et met deux fois plus de temps à restaurer les poids : 29 au lieu de 14 ms, soit environ 40 GB de BF16 par seconde. Sur Gemma 4 E2B, c'est 99 au lieu de 58 ms.
- 📈 **RAM pendant le chargement :** le processus a culminé à 1.2 GiB pour Qwen3-0.6B, 3.2 GiB pour Gemma 4 E2B et 5.6 GiB pour Gemma 4 E4B (`grid`), sans compter le fichier du modèle mappé.
- 🧮 **Tampons de contrôle :** 117 MiB de VRAM pour Qwen3-0.6B, 136 MiB pour Gemma 4 E2B, 187 MiB pour Gemma 4 E4B, inclus dans la pointe.

<a id="kv-rings"></a>

### 🛟 Contextes plus longs : anneaux KV

Les couches à attention par fenêtre glissante ne lisent que les derniers tokens (512 dans Gemma 4 E4B). Sur CUDA, leur cache KV est un anneau : il contient la fenêtre et un bloc de prompt, quel que soit `--ctx`. Il est actif par défaut, avec tout format de poids, pour les modèles Gemma 4, Muse Glimmer, LFM3 et Mistral à fenêtre.

**Gemma 4 E4B**, `--bit-split`, RTX 3050 4 GB:

| `--ctx` | Cache KV, entier | Cache KV, anneaux | VRAM de pointe avec anneaux |
| ---: | ---: | ---: | ---: |
| 4096 | 224 MiB | **96.5 MiB** | 3439 MiB (`grid`) |
| 8192 | 448 MiB, ne tient pas | **170.5 MiB** | 3503 MiB (`grid`) |
| 20480 | 1120 MiB, ne tient pas | **362.5 MiB** | 3681 MiB (`grid`) |
| 36864 | 2016 MiB, ne tient pas | **618.5 MiB** | 3631 MiB (`grid-small`) |

**Lire les chiffres**

- 🎯 **Même sortie.** Tokens et logits sont identiques au bit près à ceux du cache entier à longueur de bloc de prompt égale (`AMAF_PREFILL_T`), vérifié sur E4B au-delà de la fin de l'anneau et sur des modèles synthétiques des quatre familles.
- 🚀 **Même vitesse :** Gemma 4 E2B `--hz` décode à 37.1 tok/s avec anneaux et à 37.0 sans.
- 🐢 **Les longs prompts sont lents quand la VRAM est presque pleine.** Le bloc de prompt rétrécit avec la VRAM libre, et `--bit-split` copie les poids une fois par bloc : E4B avec `grid` lit un prompt à 124 tok/s avec `--ctx 4096` et des blocs de 64 au plus, et à 33 tok/s avec des blocs de 16. Les lignes 20480 et 36864 ont été lancées avec un prompt court : elles montrent que le contexte tient, pas la vitesse pour le remplir.
- 🗜️ **`--kvz` désactive les anneaux.** Il garde tout le contexte compressé, ce qui prend plus de VRAM que les anneaux sur ces modèles dès que le contexte est bien plus long que la fenêtre.
- 🔧 `AMAF_KV_RING=0` rétablit les caches entiers. Les anneaux ne sont pas utilisés avec `--gpus`, Vulkan ou Metal.

<a id="bit-split-recurrent"></a>

### 🔁 Modèles récurrents et en boucle

`--bit-split` fait aussi tourner LFM3, Qwen3.5, Nanbeige, SenseNova-Loop et Dory 2.0. Un brouillon modifie les états récurrents de LFM3, Qwen3.5, SenseNova-Loop et Dory 2.0 ; AmaFloat garde donc une copie d'avant le brouillon et, une fois le contrôle tranché, ne rejoue que les tokens acceptés. Les modèles en boucle lisent la même matrice à chaque passe, et un contrôle copie ses bits bas par PCIe à chaque fois.

Moyenne de 3 prompts, 160 tokens, `--ctx 1024`. **RTX 3050 Laptop 4 GB :**

| Modèle | Mode | Poids en VRAM | VRAM de pointe | RAM de l'hôte | Décodage | Brouillons acceptés |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **LFM3-1.7B** | BF16 | 3296.7 MiB | 3527 MiB | – | 46.9 tok/s | – |
| | `--hz` | 2250.0 MiB | 2631 MiB | – | 57.6 tok/s | – |
| | **`--bit-split 3`** | **1425.8 MiB (43 %)** | **1769 MiB** | **824 MiB** | **31.9 tok/s** | 81 % |
| | `--bit-split grid` | 1163.7 MiB (35 %) | 1515 MiB | 1097 MiB | 28.3 tok/s | 86 % |
| **Qwen3.5-0.8B** | BF16 | 1434.1 MiB | 1735 MiB | – | 99.8 tok/s | – |
| | `--hz` | 988.6 MiB | 1351 MiB | – | 117.4 tok/s | – |
| | **`--bit-split 3`** | **630.0 MiB (44 %)** | **1063 MiB** | **359 MiB** | **68.2 tok/s** | 82 % |
| | `--bit-split grid` | 499.5 MiB (35 %) | 935 MiB | 492 MiB | 52.8 tok/s | 73 % |

**Tesla T4 16 GB** (Colab):

| Modèle | Mode | Poids en VRAM | VRAM de pointe | RAM de l'hôte | Décodage | Brouillons acceptés |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Dory 2.0 4B** | BF16 | 7665.8 MiB | 8053 MiB | – | 14.1 tok/s | – |
| | `--hz` | 5267.4 MiB | 5909 MiB | – | 10.7 tok/s | – |
| | **`--bit-split 3`** | **3350.9 MiB (44 %)** | **3993 MiB** | **1916 MiB** | **6.9 tok/s** | 80 % |
| | `--bit-split grid` | 2665.1 MiB (35 %) | 3321 MiB | 2631 MiB | 6.2 tok/s | 77 % |
| **Nanbeige4.3-3B** | BF16 | 7953.0 MiB | 8405 MiB | – | 18.6 tok/s | – |
| | `--hz` | 5435.6 MiB | 6133 MiB | – | 13.6 tok/s | – |
| | **`--bit-split 3`** | **3447.4 MiB (43 %)** | **4091 MiB** | **1988 MiB** | **7.1 tok/s** | 65 % |
| | `--bit-split grid` | 2619.5 MiB (33 %) | 3293 MiB | 2828 MiB | 6.9 tok/s | 60 % |
| **SenseNova-Loop 9B** | `--hz` | 11549.3 MiB | 12757 MiB | – | 9.1 tok/s | – |
| | **`--bit-split 3`** | **7280.3 MiB (43 %)** | **8575 MiB** | **4269 MiB** | **5.5 tok/s** | 88 % |
| | `--bit-split grid` | 5763.1 MiB (34 %) | 7107 MiB | 5942 MiB | 4.2 tok/s | 86 % |

**Lire les chiffres**

- 🎯 **Identique au bit près :** 96 tokens gloutons du premier prompt et tous leurs logits coïncident avec l'exécution BF16 sur chaque modèle et dans les deux modes. SenseNova-Loop a été comparé à `--hz`, car ses poids BF16 ne tiennent pas sur une T4.
- 💾 **On gagne de la VRAM, on paie en vitesse.** Le décodage tourne à 37–68 % de la vitesse BF16. L'essentiel du temps va aux brouillons, pas au PCIe : 57 % d'un tour pour LFM3-1.7B sur la RTX 3050, environ 65 % pour Dory 2.0 et Nanbeige sur la T4.
- 🧮 **Les tampons de contrôle**, avec les copies des états, prennent 106–151 MiB sur les modèles de la 3050, 198–225 MiB sur Dory 2.0 et Nanbeige et 424–466 MiB sur SenseNova-Loop. Ils sont inclus dans la pointe.

<a id="several-gpus"></a>

## 🔗 Répartir un modèle sur plusieurs GPU CUDA : `--gpus`

`--gpus` fait tourner un modèle sur plusieurs cartes NVIDIA, pour les modèles plus grands que chacune d'elles.

```bash
target/release/amafloat run Qwen/Qwen3-0.6B --gpus 0,1
target/release/amafloat benchmark Qwen/Qwen3-0.6B --gpus 0,1 --gpu-layers 10,18
```

Les mêmes options fonctionnent avec `serve`, `amafloat-run` et `amafloat-serve`. Indiquez au moins deux numéros CUDA distincts dans l'ordre d'exécution, relatifs à `CUDA_VISIBLE_DEVICES`. Par défaut, le moteur répartit également les couches consécutives. Pour des cartes inégales, donnez un nombre positif de couches par GPU, dont la somme est le nombre de couches du modèle. Le premier GPU contient l'embedding et les éventuels poids de sortie liés. Une tête de sortie non liée vit sur le dernier GPU, sauf si MTP en a besoin sur le premier. Chaque carte doit aussi avoir de la place pour son propre cache et son espace de travail.

Les étages s'exécutent dans l'ordre pour chaque token. Cela augmente la capacité et peut ajouter de la latence de transfert. Utilisez `AMAF_GPU_HOST_COPY=1` pour faire passer les transferts par la RAM de l'hôte. Pour une comparaison au bit près avec un seul GPU, définissez `AMAF_PREFILL=0` dans les deux exécutions et utilisez des GPU identiques. Voir le [notebook Kaggle](../../../notebooks/amafloat_kaggle.ipynb) pour une comparaison de traces.

Le pipeline CUDA accepte les poids BF16 et `--hz`, avec `--kvz` en option, pour les modèles de type Llama, Qwen3.5, SenseNova-Loop, LFM3, Muse Glimmer, Gemma 4 et Qwen4 MoE.

- 💎 **Gemma 4 :** les lignes KV partagées passent d'un GPU à l'autre au besoin. Avec `--kvz`, la répartition automatique garde les couches partagées et leurs sources KV sur le dernier GPU. Une répartition manuelle doit faire de même.
- 🔁 **Modèles en boucle** comme Nanbeige et SenseNova-Loop : comptez chaque couche physique une seule fois dans `--gpu-layers`. Chaque passe réutilise les poids et a son propre état KV. Dory 2.0 ne tourne que sur un GPU.
- 🧩 **Qwen4 MoE :** `--expert-vram` et `--reserve` s'appliquent par GPU. Chaque étage gère ses propres experts et son cache.

**Décodage spéculatif.** Utilisez `--spec` avec les exécutables du moteur pour un décodage spéculatif avec recherche dans le prompt. Par exemple :

```bash
target/release/amafloat-run --model /path/to/model --gpus 0,1 --hz --spec
```

Les modèles Qwen3.5 et SenseNova-Loop dotés de poids MTP peuvent utiliser `--mtp`. Les modèles pre-norm de type Llama compatibles, ainsi que Muse Glimmer et Qwen4 (un GPU), peuvent utiliser `--dflash /path/to/draft` (CUDA ou `--backend vulkan` ; pas Metal). Les deux méthodes d'ébauche utilisent le premier GPU et demandent que `--kvz` soit désactivé. Gemma 4 a son propre modèle de brouillon : `--assistant /path/to/gemma-4-E2B-it-assistant` (CUDA, un GPU ; BF16 ou `--hz`). Sur plusieurs GPU, les modèles en boucle et MTP traitent les prompts token par token.

L'exécution multi-GPU exclut les poids 8 bits, le profilage par opération et `--no-mega`.

<details>
<summary><b>Tests pour les contributeurs</b></summary>

Pour contrôler la vérification spéculative et le retour en arrière depuis un checkout CUDA, lancez les tests synthétiques de Gemma 4 et des modèles en boucle. Ils utilisent les périphériques CUDA 0 et 1 s'ils sont disponibles. Sur un seul GPU, ils exercent les deux étages sur le même périphérique ; vérifiez donc les numéros affichés.

```bash
AMAF_PREFILL=0 cargo test --release -p amafloat-engine --lib split_ -- \
  --ignored --nocapture --test-threads=1 --skip split_logits --skip split_qwen4
```

Pour Qwen4 MoE, définissez `AMAF_TEST_MODEL` sur le chemin absolu d'un petit checkpoint BF16 et lancez `cargo test --release -p amafloat-engine --lib split_qwen4 -- --ignored --nocapture` avec `AMAF_PREFILL=0`. Le modèle de référence doit tenir sur un GPU avec déport des experts.

</details>

---

# 🗜️ Partie 3 · Travailler avec des fichiers

<a id="codec-commands"></a>

## 📦 Commandes du codec

Ces commandes travaillent directement sur des fichiers locaux et n'ont pas besoin de GPU. `compress`, `decompress`, `check` et `info` acceptent aussi un dossier de fragments.

```bash
amafloat analyze model.safetensors
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat info model.amaf
amafloat check model.amaf
amafloat decompress model.amaf restored.safetensors
```

> [!TIP]
> Gardez l'original jusqu'à ce que `verify` ait réussi.

`verify` compare à l'original. `check` décode le fichier et contrôle les sommes de contrôle des tenseurs s'il y en a. Utilisez `amafloat bench model.safetensors` pour la comparaison GEMV sur CPU.

Pour un modèle qui est une petite modification d'un autre, `--base` ne stocke que la différence (fichiers uniques ; la base est nécessaire pour décoder) :

```bash
amafloat compress --base base.safetensors derived.safetensors derived.amaf
amafloat verify derived.safetensors derived.amaf --base base.safetensors
amafloat decompress derived.amaf restored.safetensors --base base.safetensors
```

<a id="pattern-scan"></a>

## 🔎 Recherche de motifs

`amafloat scan` cherche une structure exploitable par un codage sans perte dans les modèles `.gguf`, `.safetensors` et `.amaf`, et compte en octets l'économie nette de VRAM. Il ne modifie jamais le modèle.

```bash
amafloat scan model.gguf                  # or .amaf, .safetensors, or a directory of shards
amafloat scan a.gguf b/ --json scan.json  # several models, JSON report
amafloat scan model.gguf --codecs-only    # just the implemented lossless codecs
cargo run --release -p amafloat-cli --features cuda -- scan model.gguf --gpu   # also check on the GPU
```

`--codecs-only` encode les poids, les décode et compte l'économie, sans la recherche statistique. Un `scan` simple fait de même et cherche en plus des motifs qui pourraient servir à de futurs codecs.

La référence de VRAM suit le réglage effectif `tie_word_embeddings` du `config.json` voisin, avec les mêmes valeurs par défaut que le moteur. Sans ces métadonnées, chaque tenseur stocké compte séparément. Des octets identiques pour l'embedding et la tête de sortie sont une autre possibilité de déduplication sur disque ; l'égalité seule n'implique pas une VRAM partagée. Le rapport JSON consigne cette hypothèse dans `detectorConfig.allocationPolicy`.

| État | Ce que cela veut dire |
| :--- | :--- |
| `encoded` | Chaque tenseur a été codé et décodé au bit près sur le CPU |
| `measured` | Avec `--gpu` : également décodé et comparé sur le GPU, et le compteur de mémoire libre du pilote montre au moins 90 % de l'économie calculée sur un échantillon de 1 GiB au plus |
| `potential` | Structure avec une économie estimée et pas encore de codec : listée à part, jamais ajoutée au total de VRAM |
| `disk` | Ne réduit que la taille du fichier, par exemple en stockant une seule fois les octets identiques de l'embedding et de `lm_head` ; le partage à l'exécution est déterminé séparément |

> [!NOTE]
> C'est un outil de recherche : aucun moteur n'utilise encore ces codecs pour l'inférence, et une représentation plus petite peut être plus longue à décoder.

### 🧩 Codecs comptés dans le total de VRAM

| Codec | Ce qu'il fait |
| :--- | :--- |
| `shared_dict` | Un dictionnaire commun pour les tenseurs F32 de même rôle à travers les couches |
| `block_huffman` | Des tables de Huffman partagées entre tenseurs du même type |
| `block_rans` | Systèmes de numération asymétriques par intervalles (rANS) avec un contexte par groupe de poids |
| `lo_given_hi` | Les cinq bits hauts de chaque octet bas brut d'un tenseur BF16 `.amaf`, avec une table choisie par l'octet haut |

### 🔭 Motifs signalés comme potentiels

| Motif | Ce qu'il cherche |
| :--- | :--- |
| `row_formula` | Des lignes ou colonnes qui sont une courte somme pondérée d'autres, comme la même dimension dans les deux têtes de requête d'un groupe GQA. Mesuré sur des positions qui n'ont pas servi à ajuster la formule, moins ses coefficients. À cause de cela, l'analyse d'un modèle 0.6B prend environ trois minutes |
| `head_pair` | La même structure contrôlée directement : dans l'attention à requêtes groupées, les têtes `2i` et `2i+1` ont des lignes de `q_proj` et des colonnes de `o_proj` semblables, donc on ne stocke qu'une échelle par ligne et aucun index |
| `prev_layer` | Chaque tenseur à partir du même tenseur une couche plus bas (`a · previous + b`), en ne comptant que ce que cela économise au-delà d'une prédiction par la moyenne : les poids de LayerNorm se suivent |
| `neuron_link` | Des matrices MLP appariées neurone par neurone (ligne `i` de `gate_proj` et `up_proj`, colonne `i` de `down_proj`), chaque vecteur étant prédit à partir de ceux décodés avant lui |

Sur les tenseurs flottants (safetensors et GGUF), les tenseurs GGUF quantifiés et les sections stockées des tenseurs `.amaf`, l'analyse lance aussi les détecteurs d'AmaBits et compare les tenseurs entre eux (doublons, paires corrélées, bandes de lignes semblables). Les identifiants et les nombres d'octets correspondent à l'analyse approfondie d'AmaBits. `row_formula` ne vient pas d'AmaBits.

<details>
<summary><b>Sous le capot : détails des codecs et contenu des chiffres</b></summary>

- **`block_huffman`** compare des tables de Huffman à longueur limitée, de tailles différentes, à un stockage de largeur fixe pour chaque champ. Q2_K encode le minimum du super-bloc séparément de son échelle. Q4_K et Q5_K codent des paires adjacentes avec le point zéro déduit des échelles et minima de chaque groupe. Les sous-échelles de Q3_K et les poids de Q6_K sont reconstitués à partir de plans de bits séparés et codés par paires. Pour BF16 et F16 non compactés, quatre bits de l'octet haut choisissent une table pour l'octet bas.
- **`block_huffman` sur TQ1_0 :** pour les blocs canoniques à nombre fixe de zéros, il classe les positions des zéros sur les 256 trits ensemble. Avec 84 zéros, deux blocs utilisent 803 bits signes compris, plus les échelles. Chaque flux repart d'une échelle FP16 codée indépendamment et stocke les suivantes comme différences de leurs motifs de bits.
- **`block_rans` :** pour Q4_0, Q5_0, Q8_0, Q4_K et Q5_K, il note la position du premier code extrême dans chaque groupe de 32 poids, avec un cas explicite pour les groupes qui n'en ont pas. Les positions avant et après utilisent des distributions différentes. Q6_K utilise l'échelle de son sous-bloc. Pour BF16, F16, I8 et FP8, l'encodeur classe des groupes de 256 valeurs par magnitude moyenne et stocke la classe dans le flux.
- **Un résultat par type.** Là où les deux codecs de blocs tournent, l'analyse vérifie les deux et ne compte que le plus petit. Le GPU décode le codec retenu pour chaque type.
- **Tout est compté.** Les métriques JSON `huffmanBytes` et `ransBytes` incluent les tables, les décalages, l'alignement et le remplissage. La longueur de flux est de 16 blocs pour Q2_K et Q3_K, 32 de Q4_K à Q6_K, 128 pour les autres quantifications prises en charge et 2048 valeurs pour les scalaires. Les morceaux font 32 MiB au plus. Tous les types de blocs partagent une fenêtre de décodage de 8 MiB au plus, incluse dans `summary.vramNetBytes` et `summary.vramNetPct`. L'échantillon GPU mesure les tampons stockés séparément de la fenêtre.
- **Rien n'est compté deux fois.** Les tenseurs F32 qui ne contiennent que des valeurs BF16 ou FP16 sont exclus de `shared_dict` : AmaFloat les stocke déjà comme des poids 16 bits. Les tenseurs identiques sont stockés une seule fois par `compress`. Les autres dtypes sont ignorés.

</details>

---

# 🛠️ Partie 4 · Compiler et réparer

<a id="source-builds"></a>

## 🔨 Compiler depuis les sources

### 🌋 Vulkan

Installez Rust et `glslc`, puis lancez ces commandes depuis la racine du dépôt.

```bash
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan --bin amafloat --bin amafloat-run --bin amafloat-serve
target/release/amafloat doctor
```

### ⚡ Mégakernel CUDA

Installez le toolkit CUDA et un pilote qui prend en charge sa version. Voir les [instructions de compilation CUDA](serving.md#2-build), avec la configuration Windows et la compilation séparée pour [GTX 10xx / P100](older-gpus.md). Compilez la CLI et le moteur avec leurs features par défaut.

```bash
cargo build --release -p amafloat-cli -p amafloat-engine
target/release/amafloat run ./models/my-model
```

### 🦀 mistral.rs

L'[intégration à mistral.rs](README.md#mistralrs), séparée, utilise son propre exécutable. Dans l'espace de travail d'intégration `mistral.rs-amafloat`, compilez avec CUDA et sans Flash Attention.

```bash
cargo build --release -p mistralrs-cli --bin mistralrs --features cuda
./target/release/mistralrs run --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
./target/release/mistralrs run --cpu --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
```

<a id="troubleshooting"></a>

## 🩹 Dépannage

| Symptôme | Solution |
| :--- | :--- |
| **No matching distribution** | Vérifiez votre système et l'architecture du CPU. Sous Linux, `ldd --version` affiche la version de glibc. Pour les autres environnements, [compilez depuis les sources](#source-builds) |
| **GPU check failed** | Lancez `amafloat doctor` et vérifiez votre pilote Vulkan. Les wheels PyPI utilisent Vulkan même sur les GPU NVIDIA. `--backend` ne peut choisir qu'un backend compilé dans le moteur installé |
| **Mémoire insuffisante** | Essayez `amafloat run owner/model --ctx 1024`, ou un modèle plus petit. Avec une compilation CUDA, voir la [Partie 2](#fit-a-bigger-model) |
| **Contexte plein** | Utilisez `/clear`, ou augmentez `--ctx` si la mémoire le permet. La même option fonctionne avec `serve` et `benchmark` |
| **Exécutable manquant** | Gardez les trois exécutables ensemble. Avec une installation pip, activez l'environnement où vous avez installé le paquet |

Autre chose ? [Ouvrez une issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose) avec la sortie complète.

---

⬅️ [Présentation](README.md) · [🌐 Toutes les langues](../README.md) · [Serveur](serving.md) ➡️
