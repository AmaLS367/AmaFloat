🌐 [English](../../../docs/serving.md) · [Русский](../ru/serving.md) · [简体中文](../zh-CN/serving.md) · [日本語](../ja/serving.md) · [한국어](../ko/serving.md) · [Español](../es/serving.md) · [Português (Brasil)](../pt-BR/serving.md) · **Français** · [Deutsch](../de/serving.md) · [Italiano](../it/serving.md) · [Türkçe](../tr/serving.md)

[Présentation](README.md) · [Ligne de commande](cli.md) · **Serveur** · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Anciens GPU](older-gpus.md) · [Quantification cachée](hidden-quantization.md) · [Toute largeur de bits et 8 bits](varbit-and-8bit.md) · [Benchmarks des modèles](model-benchmarks.md) · [Benchmarks de la communauté](community-benchmarks.md)

> Cette page est une traduction. En cas de différence avec l'[original anglais](../../serving.md), c'est l'original qui fait foi.

---

# 🛰️ Servir des modèles AmaFloat par les API d'OpenAI, d'Ollama et d'Anthropic

`amafloat-serve` fait tourner un modèle sur le moteur AmaFloat (mégakernel CUDA, Vulkan ou Metal) et le sert en HTTP avec trois API à la fois : OpenAI (`/v1/chat/completions`), Ollama (`/api/chat`) et Anthropic (`/v1/messages`). Tout client qui parle l'une d'elles peut l'utiliser : Unsloth Studio, Open WebUI, les paquets Python `openai`, `ollama` et `anthropic`, `curl`, et d'autres.

> [!NOTE]
> Les poids restent compressés sans perte en VRAM (`--hz`). Les sorties sont les mêmes que celles de BF16 au bit près, dans environ 2/3 de la mémoire.

- 📋 [1. Prérequis](#1-requirements)
- 🔨 [2. Compiler](#2-build)
- 📥 [3. Obtenir un modèle](#3-get-a-model)
- 🚀 [4. Démarrer le serveur](#4-start-the-server)
- ✅ [5. Vérifier que ça marche](#5-check-that-it-works)
- 🦥 [6. Connecter Unsloth Studio](#6-connect-unsloth-studio)
- 🔌 [7. Autres clients](#7-other-clients)
- 🌐 [8. Accès depuis une autre machine](#8-access-from-another-machine)
- 📖 [9. Référence de l'API](#9-api-reference)
- ⚠️ [10. Limites](#10-limitations)
- 🛠️ [11. Dépannage](#11-troubleshooting)

<a id="1-requirements"></a>

## 📋 1. Prérequis

**Le chemin le plus court (sans toolkit CUDA ni Rust) :** installez le paquet PyPI (`pip install amafloat`) ou téléchargez un ZIP depuis [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) (Windows x64 et Linux x86-64 glibc 2.39+, pilote Vulkan 1.2 sur AMD / Intel / NVIDIA, plus `curl`) et lancez `amafloat serve owner/model` ; voir [le guide de la CLI](cli.md).

**Pour compiler depuis les sources** (nécessaire pour le mégakernel CUDA, `--mtp` ou Metal sous macOS) :

- **CUDA (NVIDIA) :** Turing ou plus récent (`sm_75+` : T4, RTX 20xx–50xx, A10, A100, L4, H100, ...), toolkit CUDA (12.x ou 13.x) avec un pilote correspondant (`nvidia-smi`), Linux ou Windows. GTX 10xx et P100 : voir [Anciens GPU NVIDIA](older-gpus.md).
- **Vulkan (AMD / Intel / NVIDIA) :** pilote Vulkan 1.2 et `glslc` (shaderc / Vulkan SDK).
- **Metal (Apple Silicon) :** macOS avec Metal 3, `glslc` et `spirv-cross` (`brew install shaderc spirv-cross` ; pas encore lancé sur du matériel Apple).
- **CPU / Mock seulement :** aucun toolkit GPU requis (`--no-default-features`).
- **Rust :** installez-le avec [rustup](https://rustup.rs).

<a id="2-build"></a>

## 🔨 2. Compiler

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
cargo build --release -p amafloat-cli -p amafloat-engine                                              # CUDA (default)
# Or without CUDA:
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan  # Vulkan
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/metal   # Metal (macOS)
```

Cela produit trois exécutables dans `target/release/` :

| Exécutable | Usage |
| :--- | :--- |
| `amafloat` | Discuter, télécharger des modèles, démarrer le serveur, compresser `.safetensors` en `.amaf` ([guide](cli.md)) |
| `amafloat-run` | Lancer un prompt en ligne de commande (vitesse, VRAM, perplexité) |
| `amafloat-serve` | Le serveur (API OpenAI, Ollama et Anthropic) |

Le toolkit CUDA est détecté automatiquement via `CUDA_ROOT`, `CUDA_PATH`, `CUDA_HOME`, `PATH` ou les chemins standard (`.cargo/config.toml` ne définit que `CUDA_COMPUTE_CAP` et `CUDARC_CUDA_VERSION`). Sous Windows avec CUDA 13+, compilez depuis une invite x64 Native Tools de Visual Studio (`vcvars64.bat`) avec `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` (requis par `candle-kernels`), et ajoutez `<CUDA>\bin\x64` au `PATH` si vous lancez le `.exe` compilé directement, hors de `cargo run`.

**GTX 10xx ou P100 ?** Elles demandent leur propre compilation avec CUDA 12 : voir [Anciens GPU NVIDIA](older-gpus.md).

La première compilation prend un moment, surtout pour les noyaux CUDA de candle. Sur une machine à 2 cœurs, comptez environ 25 minutes.

<a id="3-get-a-model"></a>

## 📥 3. Obtenir un modèle

**Option A : un modèle prêt à l'emploi.** La [collection AmaFloat](https://hf.co/collections/AmaLS367/amafloat) sur Hugging Face contient des modèles déjà compressés en `.amaf`, avec leur configuration et leur tokenizer :

```bash
pip install -U "huggingface_hub[hf_xet]"
hf download AmaLS367/Qwen3.5-0.8B-AmaFloat --local-dir models/Qwen3.5-0.8B-AmaFloat
```

- `AmaLS367/SmolLM2-360M-Instruct-AmaFloat`
- `AmaLS367/Qwen2.5-0.5B-Instruct-AmaFloat`
- `AmaLS367/Qwen3-0.6B-AmaFloat`
- `AmaLS367/Qwen3.5-0.8B-AmaFloat`
- `AmaLS367/LFM3-1.7B-AmaFloat`
- `AmaLS367/gemma-4-E2B-it-AmaFloat`
- `AmaLS367/Nanbeige4.3-3B-AmaFloat`
- `AmaLS367/Phi-4-mini-instruct-AmaFloat`
- `AmaLS367/Phi-3.5-mini-instruct-AmaFloat`
- `AmaLS367/Qwen2.5-7B-Instruct-AmaFloat`
- `AmaLS367/Qwen3-8B-AmaFloat`
- `AmaLS367/Qwen3.5-9B-AmaFloat`
- `AmaLS367/SenseNova-Loop-9B-AmaFloat` (demande AmaFloat 0.3.0)
- `AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat` (demande AmaFloat 0.3.0 compilé depuis les sources avec CUDA)
- `AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat` (environ 38 GB de VRAM)
- `AmaLS367/Qwen4-35B-A3B-AmaFloat` (MoE, 76 GB : les experts qui ne tiennent pas en VRAM tournent depuis la RAM de l'hôte)

Avec `--hz`, les poids prennent environ 2/3 de leur taille BF16, soit à peu près 1.35 GB de VRAM par milliard de paramètres. Laissez environ 1 GB de plus pour le cache KV et les tampons. Qwen4-35B-A3B est l'exception : avec tous les experts dans la RAM de l'hôte, il prend 4129 MiB de VRAM plus le contexte CUDA, et la RAM de l'hôte contient les experts qui ne tiennent pas (jusqu'à 44920 MiB, voir [model-benchmarks.md](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram)).

**Option B : compresser un modèle vous-même.** Téléchargez le modèle BF16 d'origine, puis compressez ses poids :

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir models/qwen3.5-0.8B
./target/release/amafloat compress models/qwen3.5-0.8B models/qwen3.5-0.8B-amaf
# Optional bit-exact check, one shard at a time:
./target/release/amafloat verify models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors \
    models/qwen3.5-0.8B-amaf/model.safetensors-00001-of-00001.amaf
```

Un dossier est compressé en un dossier de fragments `.amaf`, un par fichier `.safetensors`. Gardez le dossier d'origine : le serveur y lit `config.json`, `tokenizer.json` et le template de chat.

**Architectures prises en charge :** Qwen3.5, SenseNova-Loop, Qwen4 MoE, Dory 2.0 (CUDA uniquement), Muse Glimmer 1.5 et les modèles de type Llama (Llama, Mistral, Qwen2/2.5, Qwen3, K2 Horizon, Phi-3 / Phi-3.5 / Phi-4-mini, LFM3, Gemma 4, Nanbeige 4.3). Les poids doivent être en BF16.

<a id="4-start-the-server"></a>

## 🚀 4. Démarrer le serveur

```bash
# Option A (the downloaded directory has both the .amaf files and the config)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat \
    --weights models/Qwen3.5-0.8B-AmaFloat --hz

# Option B (config from the original directory, weights from the compressed one)
./target/release/amafloat-serve --model models/qwen3.5-0.8B \
    --weights models/qwen3.5-0.8B-amaf --hz
```

Quand il est prêt, il affiche :

```
megakernel: 32 blocks, 121 ops, context 8192
load: 4.73s
chat template: tokenizer_config.json
listening on http://127.0.0.1:8080/v1
```

Le serveur est maintenant sur `http://127.0.0.1:8080/v1`. Il affiche une ligne par requête avec la vitesse de prefill et de décodage.

<a id="options"></a>

### Options

| Option | Par défaut | Signification |
| :--- | :--- | :--- |
| `--model <dir>` | obligatoire | Dossier avec `config.json`, `tokenizer.json` et la configuration du tokenizer |
| `--weights <path>...` | les `*.safetensors` du modèle | Fichiers `.amaf`, ou un dossier de fragments `.amaf` |
| `--hz` | désactivé | Garder les poids compressés en VRAM (recommandé). Sans cette option, les poids sont en BF16 en VRAM |
| `--kvz` | désactivé | Cache KV compressé sans perte (`~0.77–0.81×` de la VRAM KV) sur les modèles de type Llama, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer et Qwen4 ; pas Dory 2.0 |
| `--spec` | désactivé | Décodage spéculatif avec des brouillons tirés du prompt, pour les requêtes gloutonnes et échantillonnées, la sortie structurée et les logprobs (mégakernel CUDA ; Vulkan pour les modèles de type Llama à attention seule et Qwen4 sans `--kvz` ; même sortie que sans, avec la même graine) |
| `--mtp` | désactivé | Qwen3.5 et SenseNova-Loop uniquement (mégakernel CUDA, implique `--spec`, pas avec `--kvz`) : ébauche avec la tête `mtp.*` |
| `--dflash <dir>` | désactivé | Modèle de brouillon DFlash 2 (`config.json` + `.amaf` ou `.safetensors`) pour des cibles de type Llama comme Nanbeige 4.3, et pour Muse Glimmer / Qwen4 sur un GPU (mégakernel CUDA ou Vulkan, implique `--spec`, pas avec `--kvz` / `--mtp`) |
| `--assistant <dir>` | désactivé | L'assistant Gemma 4 de Google (`google/gemma-4-E2B-it-assistant` / `-E4B-`) comme modèle de brouillon de la Gemma 4 correspondante (mégakernel CUDA sur un GPU, implique `--spec`, pas avec `--kvz` / `--bit-split` / `--parallel`) |
| `--backend <api>` | `cuda` (si compilé), sinon `metal` / `vulkan` | Backend GPU : `cuda`, `vulkan`, `metal` ou [`opengl`](older-gpus.md#opengl) (Linux, GPU très anciens) |
| `--device <n>` | premier GPU dédié | Index du périphérique Vulkan (dans l'ordre de `gpu-bench list`, ou `AMAF_VK_DEVICE`) |
| `--engine <name>` | `fast` | `fast`, `candle` (référence CPU avec `--cpu`) ou `mock` ([tests de clients sans GPU](#mock-engine)) |
| `--ctx <n>` | 4096 | Longueur du contexte (cache KV) pour les modèles de type Llama et Qwen4. Qwen3.5 a toujours 8192 |
| `--host <addr>` | `127.0.0.1` | Adresse d'écoute ; `0.0.0.0` pour toutes les interfaces |
| `--port <n>` | `8080` | Port |
| `--alias <name>` | nom du dossier | Identifiant du modèle renvoyé par `/v1/models` |
| `--api-key <key>` | aucune | Exiger `Authorization: Bearer <key>` (ou `x-api-key: <key>`). Répétez l'option, ou séparez les clés par des virgules, pour en accepter plusieurs ; `AMAFLOAT_API_KEY` marche aussi |
| `--cors-origin <url>` | toute origine | Origines de navigateur autorisées par CORS, p. ex. `http://localhost:3000` ; répétez pour plusieurs |
| `--parallel <n>` | 1 | Requêtes générées en même temps (1–4), voir [Comment les requêtes sont traitées](#conversation-cache). Chacune a son propre cache KV de `--ctx` tokens en VRAM |
| `--max-queue <n>` | 64 | Au-delà de ce nombre de requêtes en attente du modèle, réponse `503` avec `Retry-After` (0 : sans limite) |
| `--rate-limit <n>` | désactivé | Requêtes par minute et par IP cliente ; au-delà, `429` avec `Retry-After`. `/health` et `/metrics` sont exemptés |
| `--no-access-log` | désactivé | Ne plus afficher une ligne par requête HTTP (client, méthode, chemin, statut, durée) |
| `--config <file>` | aucune | Lire les options depuis un fichier TOML ou JSON ([ci-dessous](#config-file)) |
| `--chat-template-kwargs <json>` | `{}` | Variables par défaut du template de chat, p. ex. `'{"enable_thinking": true}'` |
| `--reasoning-format <fmt>` | `deepseek` | `deepseek` : le raisonnement va dans `reasoning_content` ; `none` : il reste dans `content` |
| `--cache-slots <n>` | 8 | Conversations précédentes gardées dans la RAM de l'hôte ([Cache de conversations](#conversation-cache)) ; 0 le désactive |
| `--cache-ram <MiB>` | 4096 | RAM de l'hôte pour ces conversations |
| `--cachez` | désactivé | Les compresser sans perte à environ ⅔ de la RAM ([Cache de conversations](#conversation-cache)) |
| `--gpus <ids>` | un GPU | CUDA : répartir les couches sur plusieurs GPU, p. ex. `0,1` ; `--gpu-layers 10,18` fixe les couches par GPU ([détails](cli.md#several-gpus)) |
| `--variant <name=path>` | aucune | LFM3, CUDA : servir des copies modifiées du modèle à côté de lui ([Variantes de modèle](#model-variants)) |
| `--offload [N]` | désactivé | Modèles denses, CUDA : les N dernières couches dans la RAM de l'hôte ; sans nombre, autant qu'il en manque en VRAM ([détails](cli.md#models-larger-than-vram)) |
| `--offload-mode <mode>` | `pcie` | `pcie` : le GPU les lit par PCIe ; `cpu` / `cpu-hz` : le CPU calcule sur des poids BF16 / compressés |
| `--bit-split [MODE]` | désactivé | Modèles denses (pas Qwen4 MoE), CUDA : environ 44 % des poids BF16 en VRAM (34 % avec `grid`), les autres bits dans la RAM de l'hôte, les mêmes réponses que BF16. Pas avec `--hz` ou `--spec` ([détails](cli.md#half-the-vram-for-the-weights---bit-split)) |
| `--expert-vram <MiB>` | VRAM libre | Qwen4 uniquement : VRAM pour les experts routés ; le reste demeure dans la RAM de l'hôte |
| `--expert-cache` | désactivé | Qwen4 uniquement : les experts les plus utilisés passent dans la VRAM des experts (×2.6 en décodage avec un budget de 24 GB). Sur CUDA chaque expert est gardé une seule fois, en VRAM ou dans la RAM de l'hôte ; sur Vulkan / Metal la RAM de l'hôte les garde tous |
| `--reserve <MiB>` | 1024 | Qwen4 uniquement : VRAM à laisser libre lors du placement des experts |
| `--kv-host` | désactivé | Qwen4 uniquement : cache KV dans la RAM de l'hôte (longs contextes) |

<a id="model-variants"></a>

### Variantes de modèle

`--variant NAME=PATH` (répétable) sert des copies modifiées du modèle à côté de lui. `PATH` est un delta `.amaf` (`amafloat compress --base`), des poids ordinaires (`.amaf` / `.safetensors`) ou un dossier qui en contient. Les tenseurs égaux à ceux de la base sont partagés en VRAM.

```bash
amafloat-serve --model models/lfm3-1.7b --hz --variant heretic=heretic.amaf
```

Une requête dont le `model` est `heretic` utilise ces poids ; tout autre nom utilise la base. `/v1/models` et `/api/tags` listent les deux. Le changement prend quelques dizaines de millisecondes, et chaque modèle garde ses propres entrées dans le cache de conversations. LFM3 sur le mégakernel CUDA uniquement ; pas avec `--parallel`, `--spec`, `--kvz`, `--mtp`, `--dflash` ou `--gpus`.

<a id="config-file"></a>

### Fichier de configuration

Chaque option peut aussi venir d'un fichier TOML (ou `.json`) : les clés sont les noms longs des options, les listes répètent l'option. Les options de la ligne de commande l'emportent sur le fichier.

```toml
# serve.toml
model = "models/qwen3.5-0.8B"
weights = ["qwen.amaf"]
hz = true
host = "0.0.0.0"
port = 8080
api_key = ["key-for-studio", "key-for-webui"]
rate_limit = 120
chat_template_kwargs = { enable_thinking = true }
```

```bash
./target/release/amafloat-serve --config serve.toml
./target/release/amafloat-serve --config serve.toml --port 8081   # same, another port
```

### Arrêt

`Ctrl-C` ou `SIGTERM` (`systemctl stop`, `docker stop`) cesse d'accepter des connexions et laisse finir les requêtes en cours, flux compris ; un second `Ctrl-C` quitte aussitôt.

### Exemples

```bash
# Qwen3 8B with a 16k context
./target/release/amafloat-serve --model models/Qwen3-8B-AmaFloat --weights models/Qwen3-8B-AmaFloat \
    --hz --ctx 16384

# Thinking on by default (Qwen3, Qwen3.5)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat --weights models/Qwen3.5-0.8B-AmaFloat \
    --hz --chat-template-kwargs '{"enable_thinking": true}'

# Qwen4 MoE larger than VRAM: the experts that do not fit stay in host RAM
./target/release/amafloat-serve --model models/Qwen4-35B-A3B-AmaFloat --weights models/Qwen4-35B-A3B-AmaFloat \
    --hz --ctx 32768
```

<a id="5-check-that-it-works"></a>

## ✅ 5. Vérifier que ça marche

```bash
curl http://127.0.0.1:8080/health
# {"status":"ok"}

curl http://127.0.0.1:8080/v1/models

curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "temperature": 0
}'
```

Ajoutez `"stream": true` pour recevoir la réponse token par token (Server-Sent Events).

<a id="6-connect-unsloth-studio"></a>

## 🦥 6. Connecter Unsloth Studio

Testé avec Unsloth Studio 2026.12.5 sous Linux.

**1. Installez et démarrez Studio.** Voir la [documentation d'Unsloth](https://unsloth.ai/docs/get-started/install/linux) pour les détails.

```bash
curl -fsSL https://unsloth.ai/install.sh | sh
unsloth studio -p 8888
```

Pour n'utiliser Studio que pour discuter avec AmaFloat, vous pouvez vous passer de PyTorch, qui pèse plusieurs GB : `curl -fsSL https://unsloth.ai/install.sh | UNSLOTH_NO_TORCH=1 sh`. L'entraînement dans Studio n'est alors pas disponible.

Ouvrez `http://127.0.0.1:8888` et créez un mot de passe au premier lancement.

**2. Démarrez `amafloat-serve`** comme dans la [section 4](#4-start-the-server), sur le port 8080 (ou tout autre port que celui de Studio).

**3. Ajoutez la connexion.**

1. Dans Studio, ouvrez **Settings** (icône d'engrenage, en bas à gauche) → **Connections**.
2. Sous **Add a connection**, choisissez **Custom**.
3. Remplissez :
   - **Connection name** : `AmaFloat` (n'importe quel nom).
   - **API type** : `OpenAI Chat Completions` (par défaut).
   - **Base URL** : `http://127.0.0.1:8080/v1`.
   - **API key** : laissez vide, sauf si vous avez démarré le serveur avec `--api-key`.
4. Cliquez sur **Load available models**. Studio lit `/v1/models` et coche le modèle.
5. Cliquez sur **Add connection**. La connexion s'affiche comme **Connected**.

**4. Discutez.** Fermez Settings, cliquez sur le sélecteur de modèle dans la zone de message (**Select model**), ouvrez l'onglet **AmaFloat** et choisissez le modèle. Les réglages d'échantillonnage de Studio (temperature, top-p, top-k, min-p, pénalités, nombre maximal de tokens) sont transmis au serveur.

Les boutons **Search** et **Tools** de Studio utilisent des appels d'outils, que le serveur prend en charge pour les modèles Qwen, Gemma 4 et Muse Glimmer (voir [Appels d'outils](#tool-calls)).

<a id="7-other-clients"></a>

## 🔌 7. Autres clients

Utilisez ces réglages pour tout client compatible OpenAI :

| Réglage | Valeur |
| :--- | :--- |
| Base URL | `http://127.0.0.1:8080/v1` |
| API key | la clé de `--api-key` ; sans `--api-key`, n'importe quel texte (il est ignoré) |
| Modèle | l'identifiant de `/v1/models` (le nom du dossier, ou `--alias`) |

**Clients testés.** Nous avons vérifié chaque client ci-dessous avec `amafloat-serve` le 2026-12-09, avec Qwen3.5-0.8B et les étapes données ici :

| Client | Version | Ce qui a été vérifié |
| :--- | :--- | :--- |
| Unsloth Studio | 2026.12.5 | Test de connexion, liste des modèles, chat avec historique, streaming |
| Open WebUI | 0.14.0 (Docker) | Contrôle de connexion avec une clé d'API, chat, streaming, titres de chat et questions de suivi |
| SillyTavern | 1.19.1 | Connexion, liste des modèles, chat, streaming |
| LibreChat | 0.8.9 (Docker) | Endpoint personnalisé, liste des modèles, chat, titres de chat |
| Continue | CLI 1.5.47 | Réponse en mode sans interface (`cn -p`) |
| `openai` (Python) | 3.66.0 | `models.list`, chat, streaming |
| LangChain (`langchain-openai`) | 1.8.8 | `invoke`, `stream` |

Les autres clients compatibles OpenAI devraient fonctionner avec les mêmes réglages, mais nous ne les avons pas testés.

### Python (paquet `openai`)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
model = client.models.list().data[0].id

stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Write a haiku about rivers."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### LangChain

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none", model="qwen3.5-0.8B")
print(llm.invoke("What is the capital of Italy?").content)
for chunk in llm.stream("Count from 1 to 5."):
    print(chunk.content, end="", flush=True)
```

<a id="open-webui"></a>

### Open WebUI

Open WebUI tourne en général dans Docker. Dans un conteneur, `127.0.0.1` est le conteneur lui-même ; il lui faut donc un moyen d'atteindre le serveur sur l'hôte.

**Linux (testé) :** lancez le conteneur sur le réseau de l'hôte. Alors `127.0.0.1` est l'hôte, et le serveur peut continuer à n'écouter que sur `127.0.0.1`. Le port d'Open WebUI passe à 3000, car 8080 est pris par `amafloat-serve` :

```bash
docker run -d --name open-webui --network host -e PORT=3000 \
    -v open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main
```

Ouvrez `http://127.0.0.1:3000`, puis :

1. Ouvrez **Settings** → **Connections** (dans la section d'administration).
2. Cliquez sur **+** (**Add Connection**) → **OpenAI-Compatible (Chat Completions)**.
3. Réglez **URL** sur `http://127.0.0.1:8080/v1`. Laissez **Auth** sur **Bearer** et saisissez la clé d'API (n'importe quel texte si le serveur tourne sans `--api-key`).
4. Cliquez sur **Verify Connection**. Open WebUI affiche "Server connection verified".
5. Cliquez sur **Save**. Le modèle apparaît dans le sélecteur de modèles d'un nouveau chat.

**macOS et Windows (Docker Desktop) :** gardez le `-p 3000:8080` habituel d'Open WebUI et utilisez `http://host.docker.internal:8080/v1` comme URL. Sous Linux, cela marche aussi avec `--add-host=host.docker.internal:host-gateway` et le serveur sur `--host 0.0.0.0`, sauf si un pare-feu bloque le pont Docker. `ufw` le fait par défaut. Dans ce cas, le contrôle de connexion expire ; utilisez donc `--network host` comme ci-dessus.

### SillyTavern

1. Cliquez sur l'icône de prise (**API Connections**).
2. **API** : **Chat Completion**.
3. **Chat Completion Source** : **Custom (OpenAI-compatible)**.
4. **Custom Endpoint (Base URL)** : `http://127.0.0.1:8080/v1`. Ajoutez la clé d'API sous **Custom API Key** si le serveur en utilise une.
5. Cliquez sur **Connect**. Le statut passe à **Valid**, et le modèle apparaît sous **Available Models**.

SillyTavern envoie des messages système au milieu de la conversation. Certains templates de chat, dont celui de Qwen3.5, n'acceptent les messages système qu'au début. Quand un template refuse les messages, le serveur les déplace à des positions que le template accepte et refait le rendu du prompt (voir la [section 9](#9-api-reference)).

### LibreChat

Ajoutez un endpoint personnalisé à `librechat.yaml` :

```yaml
endpoints:
  custom:
    - name: 'AmaFloat'
      apiKey: 'none'          # or the key from --api-key
      baseURL: 'http://127.0.0.1:8080/v1'
      models:
        default: ['qwen3.5-0.8B']
        fetch: true           # read the model list from /v1/models
      titleConvo: true
      titleModel: 'current_model'
```

Redémarrez LibreChat, puis choisissez **AmaFloat** → le modèle dans le menu des modèles.

L'installation Docker de LibreChat fait tourner l'API dans un conteneur, donc `127.0.0.1` pose le même problème qu'avec Open WebUI. Nous l'avons testé sous Linux avec le service `api` sur le réseau de l'hôte, avec ce `docker-compose.override.yml` :

```yaml
services:
  api:
    network_mode: host
    ports: !reset []
    extra_hosts: !reset []
    environment:
      - MONGO_URI=mongodb://127.0.0.1:27017/LibreChat
      - MEILI_HOST=http://127.0.0.1:7700
    volumes:
      - type: bind
        source: ./librechat.yaml
        target: /app/librechat.yaml
  mongodb:
    ports: ["127.0.0.1:27017:27017"]
  meilisearch:
    ports: ["127.0.0.1:7700:7700"]
```

Sur Docker Desktop, utilisez plutôt `baseURL: 'http://host.docker.internal:8080/v1'`.

### Continue

Mettez le modèle dans le `config.yaml` de Continue (`~/.continue/config.yaml`) :

```yaml
name: amafloat
version: 0.0.1
schema: v1
models:
  - name: AmaFloat
    provider: openai
    model: qwen3.5-0.8B
    apiBase: http://127.0.0.1:8080/v1
    apiKey: none
    roles: [chat, edit, apply]
```

Testé avec la CLI de Continue (`cn -p "..." --config config.yaml`). Les extensions VS Code et JetBrains lisent le même `config.yaml`, mais nous ne les avons pas testées. En mode agent, le modèle peut appeler des outils s'il fait partie de ceux listés dans [Appels d'outils](#tool-calls).

<a id="8-access-from-another-machine"></a>

## 🌐 8. Accès depuis une autre machine

Par défaut, le serveur n'accepte que les connexions de la même machine. Vous avez deux options :

- **Tunnel SSH** (recommandé) : sur la machine cliente, lancez `ssh -N -L 8080:127.0.0.1:8080 user@gpu-host` et utilisez-y `http://127.0.0.1:8080/v1`.
- **Écouter sur le réseau :** `--host 0.0.0.0 --api-key <secret>`, puis `http://<gpu-host>:8080/v1` avec cette clé. Le serveur parle en HTTP simple. Ne l'utilisez que sur un réseau de confiance, ou placez un proxy inverse TLS devant lui.

<a id="9-api-reference"></a>

## 📖 9. Référence de l'API

| Méthode | Chemin | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | `{"status":"ok"}` une fois le modèle chargé |
| `GET` | `/v1/models` | Le modèle et ses copies `--variant` ; `meta.n_ctx` est la longueur du contexte |
| `POST` | `/v1/chat/completions` | Chat ; `stream` pour SSE |
| `POST` | `/v1/completions` | Complétion de texte brut ; `stream` pour SSE |
| `POST` | `/v1/audio/speech` | Synthèse vocale, quand le modèle est un modèle de parole ([docs](speech.md)) |
| `POST` | `/apply-template` | Renvoie `{"prompt": ...}` : le prompt de chat que verrait le modèle |
| `POST` | `/tokenize` | `{"content": ..., "with_pieces": bool}` → `{"tokens": [...]}` |
| `POST` | `/detokenize` | `{"tokens": [...]}` → `{"content": ...}` |
| `GET` | `/metrics` | Compteurs Prometheus : requêtes, tokens, temps, file d'attente, cache |
| `POST` | `/v1/messages` | API Messages d'Anthropic ([ci-dessous](#anthropic-api)) |
| `POST` | `/v1/messages/count_tokens` | Anthropic : longueur du prompt |
| `GET` / `POST` | `/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `/api/chat`, `/api/generate` | API d'Ollama ([ci-dessous](#ollama-api)) |

**Champs de requête pris en charge (OpenAI) :** `messages`, `prompt`, `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `stop` (une chaîne ou une liste), `stream`, `stream_options.include_usage`, `chat_template_kwargs`, `tools`, `tool_choice`, `response_format`, `n` (jusqu'à 16), `logprobs`, `top_logprobs` (jusqu'à 20), `logit_bias`, `echo` (`/v1/completions`), et deux champs hors OpenAI : `json_schema` (un schéma, comme dans llama.cpp) et `grammar` (une [grammaire Lark](https://github.com/guidance-ai/llguidance/blob/main/docs/syntax.md) dans le dialecte de llguidance). Les autres champs sont ignorés.

- **`n` :** les choix sont générés l'un après l'autre, avec les graines `seed`, `seed + 1`, ... Le prompt n'est traité qu'une fois.
- **`logprobs` :** log-probabilités de la distribution propre du modèle (avant les réglages d'échantillonnage, `logit_bias` et les contraintes). `/v1/completions` accepte `logprobs: <k>` comme dans l'ancienne API.
- **`echo`** (`/v1/completions`) : le texte commence par le prompt. Avec `logprobs`, les tokens du prompt reçoivent aussi des log-probabilités (le premier `null`), et `max_tokens: 0` ne renvoie que celles-ci : un évaluateur de perplexité. Le prompt est alors fourni un token à la fois depuis un cache vide, comme `amafloat-run --ppl`, donc les deux donnent la même perplexité (Qwen3-0.6B `--hz`, WikiText-2 `wiki.test.raw`, 1023 tokens : `12.5496` dans les deux cas).
- **`logit_bias` :** `{"<token id>": bias}`, ajouté aux logits ; `-100` interdit un token. `/tokenize` donne les identifiants.

- **Les valeurs d'échantillonnage par défaut** viennent du `generation_config.json` du modèle. `temperature: 0` est un décodage glouton.
- **`max_tokens`** vaut par défaut le reste du contexte pour le chat, et 16 pour `/v1/completions` (comme dans l'API OpenAI).
- **Template de chat :** le template Jinja propre au modèle (`chat_template.jinja`, ou `chat_template` dans `tokenizer_config.json`), rendu comme le fait `transformers`. Les modèles sans template reçoivent ChatML ou Llama 3, selon leurs tokens spéciaux.
- **Les modèles à raisonnement** (Qwen3, Qwen3.5, Qwen4) suivent la valeur par défaut de leur template : le raisonnement est désactivé pour Qwen3.5 et activé pour Qwen3. Changez-le par requête avec `"chat_template_kwargs": {"enable_thinking": true}`. Le texte du raisonnement est renvoyé dans `reasoning_content`, séparé de `content`, sauf si le serveur tourne avec `--reasoning-format none`.
- **Le contenu d'un message** peut être une chaîne ou une liste de parties `{"type": "text"}`. Un rôle `developer` est traité comme `system`.
- **Templates stricts :** si le template de chat refuse les messages, le serveur les réorganise et refait le rendu du prompt. Les messages système du début sont réunis en un seul, les suivants deviennent des messages utilisateur, et les messages consécutifs d'un même rôle sont joints. S'il ne reste aucun message utilisateur, le message système devient le message utilisateur. Ce n'est que si cela échoue aussi que la requête reçoit l'erreur du template (400).
- **`finish_reason`** vaut `stop` (fin de séquence, chaîne d'arrêt ou fin d'une grammaire), `length` (`max_tokens` atteint ou contexte plein) ou `tool_calls`.
- **Les erreurs** utilisent le format d'OpenAI : `{"error": {"message": ..., "type": "invalid_request_error", "code": 400}}`.

<a id="tool-calls"></a>

### 🧰 Appels d'outils

Une requête avec `tools` les reçoit dans son prompt, écrits par le template de chat du modèle. Quand le modèle appelle un outil, la réponse contient `tool_calls` au format OpenAI et `finish_reason: "tool_calls"`. Renvoyez le résultat dans un message `tool`, comme avec l'API OpenAI.

| Format d'appel | Modèles |
| :--- | :--- |
| `<tool_call>{"name": ..., "arguments": ...}</tool_call>` | Qwen2.5, Qwen3 |
| `<tool_call><function=...><parameter=...>` | Qwen3.5, Qwen4 |
| `<\|tool_call>call:name{...}<tool_call\|>` | Gemma 4 |
| `<atem:function_calls><atem:invoke name="...">` | Muse Glimmer 1.5 |

- **Streaming :** le texte avant un appel est transmis normalement. L'appel lui-même arrive en un seul morceau quand le modèle l'a terminé, avec la chaîne `arguments` entière.
- **`tool_choice` :** `"auto"` (par défaut) laisse le modèle décider ; un appel mal formé est alors renvoyé comme `content` ordinaire. `"required"` ou `{"type": "function", "function": {"name": ...}}` force la réponse à être un appel, par une grammaire : au format JSON, les arguments suivent le schéma de l'outil ; dans les autres formats, la grammaire fixe le nom de la fonction et la structure de l'appel, pas les types des arguments. `"none"` laisse les outils hors du prompt.
- Les autres modèles (SmolLM2, LFM3 sans template de chat, ...) ne reçoivent les outils dans le prompt que si leur template les prend en charge, et leurs appels reviennent sous forme de texte.

> [!TIP]
> Testé avec Qwen3-0.6B, Qwen3.5-0.8B et Gemma 4 E2B : un appel, le résultat de l'outil, puis la réponse finale, avec et sans streaming.

<a id="structured-output"></a>

### 🧩 Sortie structurée

`response_format` fait de la réponse un JSON valide :

```json
{"response_format": {"type": "json_object"}}
{"response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {
  "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
  "required": ["name", "age"]}}}}
```

Le serveur masque chaque token que le schéma n'autorise pas ([llguidance](https://github.com/guidance-ai/llguidance)). Un modèle à raisonnement réfléchit d'abord ; la contrainte commence après `</think>`. Il en va de même avec `/v1/completions`, avec `format` d'Ollama et avec le champ `grammar`.

> [!TIP]
> Indiquez aussi les champs au modèle dans le prompt. Le masque ne fait que retirer des tokens : un modèle qui veut ajouter un champ interdit par le schéma continue à choisir parmi ce qui reste (par exemple, d'autres chiffres d'un nombre).

<a id="ollama-api"></a>

### 🦙 API d'Ollama

Les clients qui ne parlent qu'Ollama se connectent à `http://127.0.0.1:8080` (sans `/v1`). `/api/chat` et `/api/generate` transmettent du NDJSON par défaut, comme Ollama ; `"stream": false` renvoie un seul objet. Pris en charge : `messages` (avec `tool_calls`, `tool_name`, `thinking`), `tools`, `format` (`"json"` ou un schéma), `think`, `system`, `raw`, et dans `options` : `temperature`, `top_p`, `top_k`, `min_p`, `num_predict`, `stop`, `seed`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`. `/api/tags`, `/api/ps` et `/api/show` décrivent le modèle chargé. Le champ `model` d'une requête ne compte qu'avec [`--variant`](#model-variants) ; tout autre nom utilise le modèle chargé.

```bash
curl http://127.0.0.1:8080/api/chat -d '{"model": "x", "stream": false,
  "messages": [{"role": "user", "content": "Hi!"}]}'
```

<a id="anthropic-api"></a>

### 🅰️ API d'Anthropic

`POST /v1/messages` accepte les requêtes Messages d'Anthropic : `system`, `messages` avec des blocs de texte, `tool_use`, `tool_result` et `thinking`, `tools` (`input_schema`), `tool_choice` (`auto`, `any`, `tool`, `none`), `thinking` (`enabled` / `disabled` : l'`enable_thinking` du template), `max_tokens`, `stop_sequences`, `temperature`, `top_p`, `top_k`, `stream`. Le streaming envoie les événements habituels (`message_start`, `content_block_*`, `message_delta`, `message_stop`). La clé d'API va dans `x-api-key`. Les blocs de raisonnement portent une `signature` vide.

```python
import anthropic
client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="none")
msg = client.messages.create(model="x", max_tokens=512,
                             messages=[{"role": "user", "content": "Hi!"}])
```

<a id="conversation-cache"></a>

### Comment les requêtes sont traitées

- **Une à la fois, ou jusqu'à quatre (`--parallel <n>`).** Par défaut, une instance du modèle sert les requêtes dans l'ordre et les autres attendent dans une file. Avec `--parallel 4`, jusqu'à quatre sont générées ensemble : une étape lit (et avec `--hz` décode) les poids une fois et donne à chaque requête son token suivant. Les logits d'une étape sont identiques au bit près à ceux que la requête obtient seule, donc les réponses gloutonnes ne dépendent pas des voisines. (Les résultats du prompt lui-même peuvent différer dans les derniers bits, voir *Vitesse du prompt* ci-dessous.) Les prompts sont traités par blocs entre les étapes : un long prompt ralentit les autres requêtes mais ne les arrête pas. Une requête seule tourne à pleine vitesse, avec `--spec` aussi. Le prix est de la VRAM : `n` caches KV de `--ctx` tokens chacun (plus les états DeltaNet et de convolution de Qwen3.5, Qwen4, Dory 2.0 et LFM3). Mégakernel CUDA sur un GPU : tous les modèles ; ou `--backend vulkan` : tous les modèles que ce moteur exécute. Pas avec `--mtp`, `--dflash`, `--assistant` ou `--gpus`. Cela marche aussi sur Metal, mais sans gain pour l'instant : ses noyaux lisent les poids une fois par requête. Qwen4 et `--kvz` avec `--parallel` ne sont pas vérifiés sur Metal.
  - 🗜️ **`--kvz` :** les caches de toutes les requêtes partagent une réserve de débordement ; ce qu'une requête terminée y a laissé est abandonné quand son emplacement est réutilisé.
  - 🪓 **`--bit-split`** (CUDA) : les brouillons des requêtes sont vérifiés ensemble, donc les poids exacts traversent le PCIe une seule fois pour toutes. Les réponses gloutonnes sont celles de `--bit-split` seul. Les brouillons d'une requête partagent déjà une vérification, le gain est donc faible : six requêtes courtes sur Qwen3-0.6B avec `grid` ont pris 6.4 s au lieu de 6.7 (RTX 3050).
  - 🧩 **Qwen4 MoE :** les matrices denses sont lues une fois par pas, les experts routés une fois par requête. `--expert-cache` sert toutes les requêtes ; avec `--kv-host` les caches KV de toutes sont en RAM hôte. Le placement automatique des experts laisse de la place pour les caches supplémentaires.

  RTX 3050 Laptop, une étape pour une requête face à une étape pour deux et pour quatre (médiane en ms ; prompts de 600 tokens sur CUDA, 200 sur Vulkan), et l'accélération totale :

  | CUDA | 1 requête | 2 requêtes | 4 requêtes | Tok/s totaux, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 8.24 | 9.36 | 11.55 | ×1.8 / ×2.9 |
  | Qwen3-0.6B `--hz` | 7.05 | 8.80 | 13.64 | ×1.6 / ×2.1 |
  | Qwen3.5-0.8B BF16 | 10.05 | 11.00 | 13.76 | ×1.8 / ×2.9 |
  | Qwen3.5-0.8B `--hz` | 8.37 | 10.15 | 14.53 | ×1.6 / ×2.3 |
  | LFM3-1.7B BF16 | 21.31 | 22.00 | 24.88 | ×1.9 / ×3.4 |
  | LFM3-1.7B `--hz` | 17.19 | 20.45 | 27.43 | ×1.7 / ×2.5 |
  | SmolLM2-360M `--hz` | 5.15 | 6.52 | 9.64 | ×1.6 / ×2.1 |
  | Gemma 4 E2B `--hz` | 24.83 | 36.60 | 47.51 | ×1.4 / ×2.1 |

  | Vulkan | 1 requête | 2 requêtes | 4 requêtes | Tok/s totaux, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 9.75 | 12.87 | 15.00 | ×1.5 / ×2.6 |
  | Qwen3-0.6B `--hz` | 9.00 | 12.40 | 14.92 | ×1.5 / ×2.4 |
  | Qwen3.5-0.8B BF16 | 11.63 | 14.71 | 16.84 | ×1.6 / ×2.8 |
  | Qwen3.5-0.8B `--hz` | 10.55 | 14.26 | 17.33 | ×1.5 / ×2.4 |
  | LFM3-1.7B `--hz` | 20.80 | 25.50 | 37.31 | ×1.6 / ×2.2 |
  | Gemma 4 E2B `--hz` | 29.01 | 37.87 | 53.89 | ×1.5 / ×2.2 |

  **Lire les chiffres.** Une ou deux requêtes prennent une étape à deux tokens, trois ou quatre une étape à quatre tokens ; une troisième requête allonge donc l'étape et une quatrième est presque gratuite. `--hz` gagne moins que BF16 : son étape seule est déjà plus rapide, et multiplier les poids décodés par l'entrée de chaque requête est un travail qui croît avec les requêtes.
- **Réutilisation du préfixe.** Le serveur garde les tokens déjà traités. Un nouveau prompt ne traite que ce qu'il n'a pas en commun avec eux. Avec les modèles à attention seule (type Llama, Qwen2/3, Gemma 4), tout préfixe commun compte, donc une réponse régénérée ou un autre choix de `n` coûte un token de prefill.
- **Cache de conversations.** Quand le serveur passe à une autre conversation, il copie l'état du modèle (les lignes KV utilisées, plus les états DeltaNet et de convolution) dans la RAM de l'hôte, jusqu'à `--cache-slots` conversations et `--cache-ram` MiB, la moins récemment utilisée étant abandonnée d'abord. Revenir à une conversation recopie son état au lieu de la retraiter. Pour Qwen3.5, Qwen4, LFM3 et Dory 2.0, dont l'état ne peut pas revenir en arrière, et sur CUDA pour les modèles à attention par fenêtre glissante (Gemma 4, Muse Glimmer), qui peuvent reculer d'environ un bloc de prompt ([anneaux KV](cli.md#kv-rings)), le serveur enregistre aussi l'état à la fin de chaque conversation avant le tour de l'assistant : le tour suivant, une réponse régénérée et `n` partent tous de là, bien que le template de Qwen3.5 réécrive les tours précédents de l'assistant. Fonctionne avec `--kvz` et, pour Qwen4, avec `--expert-cache`, `--kv-host` et `--gpus`.
- **Cache de conversations compressé (`--cachez`).** Les états enregistrés prennent environ ⅔ de la RAM, donc le même `--cache-ram` contient 1.5 fois plus de conversations, et une conversation restaurée continue au bit près. Un thread d'arrière-plan les compresse, donc l'enregistrement ne coûte à une requête rien de plus que sans `--cachez` ; la décompression allonge un changement de 0.02–0.12 s pour des conversations de 1k–3k tokens sur un portable à 6 cœurs. Le décodage est jusqu'à 3 % plus lent pendant la compression. Jusqu'à deux états pas encore compressés s'ajoutent à `--cache-ram`. `/metrics` indique la RAM utilisée sous `amafloat_cache_bytes` et ce qu'elle serait sans `--cachez` sous `amafloat_cache_raw_bytes`. Chiffres : [README](README.md#cachez).
- **Vitesse du prompt.** Le prompt est traité par lots de 512 tokens au plus (1024 avec `--hz`) sous forme de GEMM, bien plus vite que le décodage. Les derniers bits des résultats d'un prompt dépendent de son découpage en lots : de la VRAM libre (qui fixe leur taille) et de la part du prompt déjà en cache. Une longue réponse gloutonne peut donc prendre un autre tour après un historique de requêtes différent, avec ou sans `--parallel`.
- **Annulation.** Si le client se déconnecte, la génération s'arrête.

<a id="mock-engine"></a>

### 🧪 Tester des clients sans GPU (`--engine mock`)

`--engine mock` ne charge aucun poids et n'a pas besoin de GPU : seulement `config.json` et `tokenizer.json` du dossier du modèle. Le « modèle » répond avec le texte du dernier `<<reply>>...<</reply>>` de la conversation (ou `Hello from the mock model.`), token par token ; un client, une boucle d'agent ou un aller-retour d'appel d'outil peuvent ainsi être testés avec des sorties connues. Tout le reste est le vrai serveur : template de chat, streaming, séparation du raisonnement, analyse des appels d'outils, grammaires, cache de conversations. `AMAF_MOCK_TOKEN_MS=50` ralentit chaque token.

```bash
./target/release/amafloat-serve --engine mock --model models/qwen3-0.6b --port 8080
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"<<reply>><think>2+2</think>It is 4.<</reply>>"}]}'
# "content": "It is 4.", "reasoning_content": "2+2"
```

[`scripts/test_serve.py`](../../../scripts/test_serve.py) lance ainsi le serveur face aux clients Python officiels `openai`, `anthropic` et `ollama` (chat, streaming, raisonnement, outils, choix d'outil forcé, schéma JSON, logprobs, biais de logits, `n`, arrêt, erreurs, cache, limite de débit, limite de file, arrêt propre, fichier de configuration, CORS), en environ 10 secondes :

```bash
cargo build --release -p amafloat-engine --bin amafloat-serve
uv run scripts/test_serve.py            # -k <name> for one test, --model <dir> for another tokenizer
```

> [!TIP]
> Pas de toolkit CUDA sur la machine ? Le serveur se compile sans lui, avec le seul moteur mock (et candle avec `--cpu`). La CI lance les tests ainsi à chaque push :
>
> ```bash
> cargo build --release -p amafloat-engine --no-default-features --bin amafloat-serve
> ```
>
> `AMAFLOAT_SERVE_BIN=<path>` fait pointer `test_serve.py` vers une autre compilation.

<a id="10-limitations"></a>

## ⚠️ 10. Limites

- Appels d'outils uniquement dans les formats listés dans [Appels d'outils](#tool-calls).
- La sortie structurée demande un tokenizer BPE au niveau de l'octet ou avec repli sur les octets (chaque modèle pris en charge en a un).
- Texte seulement : ni images ni audio.
- Quatre requêtes au plus sont générées à la fois (`--parallel`), et pas avec `--mtp`, `--dflash`, `--assistant`, `--gpus` ni avec les experts de Qwen4 lus depuis le SSD (`AMAF_Q4_SSD`) : les requêtes s'exécutent alors une par une. Les `n` choix d'une requête s'enchaînent.
- L'évaluation du prompt (`echo` avec `logprobs`) fait attendre les autres requêtes jusqu'à ce qu'elle soit finie.
- Le décodage spéculatif couvre les requêtes gloutonnes et échantillonnées (temperature, pénalités, grammaires, logit bias, logprobs), tant qu'une seule requête est générée à la fois. Chaque token est tiré des logits exacts et un brouillon ne compte que s'il est le token tiré : une graine donne donc la même réponse avec ou sans. Plus la temperature est haute, moins les brouillons sont justes. `--spec` / `--mtp` / `--dflash` sur le mégakernel CUDA ; `--spec` / `--dflash` aussi sur Vulkan (modèles de type Llama à attention seule, Muse Glimmer pour `--dflash`, et Qwen4 ; sans `--kvz` ; une vérification de 4 tokens coûte environ 1.4–1.5 pas sur une RTX 3050). Avec `--dflash`, une conversation restaurée du cache en RAM (moteurs incapables de revenir en arrière) est décodée sans brouillons jusqu'à la prochaine nouvelle conversation.
- Metal (`--backend metal`) est vérifié en émulation CPU et par des compilations `aarch64-apple-darwin`, pas encore réglé sur du matériel Apple Silicon. `--engine candle --cpu` tourne sur le CPU, mais c'est une implémentation de référence lente.

<a id="11-troubleshooting"></a>

## 🛠️ 11. Dépannage

| Symptôme | Cause et solution |
| :--- | :--- |
| Erreur `bind 127.0.0.1:8080` | Le port est pris (un autre llama-server, Jupyter, ...). Utilisez `--port 8081` |
| `out of memory` pendant le chargement | Les poids ne tiennent pas en VRAM. Utilisez `--hz`, un `--ctx` plus petit ou un modèle plus petit. Pour Qwen4, baissez `--expert-vram` |
| `prompt has N tokens; the context is M` | La conversation est plus longue que le contexte. Augmentez `--ctx` (type Llama et Qwen4), ou commencez un nouveau chat |
| Studio : "No /models endpoint at this URL" | L'URL de base doit finir par `/v1`, p. ex. `http://127.0.0.1:8080/v1` |
| Un client dans Docker ne peut pas se connecter, ou son contrôle de connexion expire | Dans un conteneur, `127.0.0.1` est le conteneur. Sous Linux, lancez-le avec `--network host` ; sur Docker Desktop, utilisez `host.docker.internal`. Voir [Open WebUI](#open-webui) |
| `401 invalid API key` | Le serveur a été démarré avec `--api-key`. Mettez la même clé dans le client |
| `429 rate limit ... exceeded` | Plus de requêtes par minute que `--rate-limit` n'en autorise depuis cette IP. Attendez `Retry-After` secondes, ou relevez la limite |
| `503 server busy` | `--max-queue` requêtes attendent déjà (par défaut, elles passent une à la fois). Réessayez plus tard, ou augmentez `--parallel` ou `--max-queue` |
| La réponse n'est que du raisonnement, avec un `content` vide | Le modèle a épuisé `max_tokens` en raisonnant. Augmentez `max_tokens`, ou désactivez le raisonnement avec `chat_template_kwargs` |
| `no chat template ... /v1/chat/completions disabled` | Le modèle n'a ni template de chat ni tokens spéciaux connus (un modèle de base). Utilisez `/v1/completions` |
| La première compilation échoue dans les noyaux de candle | Vérifiez que `nvcc --version` fonctionne, que `CUDA_PATH` / `CUDA_ROOT` est défini si besoin et, sous Windows/CUDA 13+, que `vcvars64.bat` et `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` sont actifs |

---

⬅️ [Ligne de commande](cli.md) · [🌐 Toutes les langues](../README.md) · [Diffusion](diffusion.md) ➡️
