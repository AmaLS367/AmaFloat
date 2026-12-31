🌐 [English](../../../docs/speech.md) · [Русский](../ru/speech.md) · [简体中文](../zh-CN/speech.md) · [日本語](../ja/speech.md) · [한국어](../ko/speech.md) · [Español](../es/speech.md) · [Português (Brasil)](../pt-BR/speech.md) · **Français** · [Deutsch](../de/speech.md) · [Italiano](../it/speech.md) · [Türkçe](../tr/speech.md)

[Présentation](README.md) · [Ligne de commande](cli.md) · [Serveur](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Anciens GPU](older-gpus.md) · [Quantification cachée](hidden-quantization.md) · [Toute largeur de bits et 8 bits](varbit-and-8bit.md) · [Benchmarks des modèles](model-benchmarks.md) · [Benchmarks de la communauté](community-benchmarks.md)

> Ceci est une traduction. En cas d'écart avec l'[original anglais](../../speech.md), l'original fait foi.

---

# 🗣️ Synthèse vocale

AmaFloat parle avec [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts) : 10 langues, sur le GPU d'un ordinateur portable, plus vite que le temps réel. Avec `--hz`, les poids restent compressés sans perte dans la VRAM et l'audio est le même fichier, octet pour octet.

- 🚀 [Démarrer](#start)
- 🛰️ [Serveur](#server)
- 📊 [Lire les chiffres](#numbers)
- 🎯 [Est-ce identique à l'original ?](#exact)
- ⚠️ [Limites](#limitations)

<a id="start"></a>

## 🚀 Démarrer

`pip install -U amafloat` (0.4.0 ou plus récent) installe `amafloat-tts` pour Vulkan sous Windows et Linux. Plus rapide sur NVIDIA sous Linux : les programmes CUDA de [`amafloat-colab.tar.gz`](https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz), qui nécessitent les bibliothèques CUDA 13.

Fonctionne avec CUDA (NVIDIA, le plus rapide) ou Vulkan (`--no-default-features --features vulkan` au lieu de `--features cuda`) :

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --bin amafloat-serve --features cuda
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir models/qwen3-tts

./target/release/amafloat-tts --model models/qwen3-tts --hz --voice ryan --language english \
  -t "Hello! This is a test." -o hello.wav
```

`--voices` affiche les voix et les langues du modèle. Sans `-t`, le texte est lu sur l'entrée standard. `--seed` donne une autre lecture du même texte ; `--temperature 0` donne toujours la même.

**Une voix à partir d'une description.** Le modèle 1.7B VoiceDesign n'a pas de voix prêtes : `--instruct` en décrit une (`instructions` dans le serveur).

```bash
./target/release/amafloat-tts --model models/qwen3-tts-design --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

**La copie d'une voix.** Les modèles Base (0.6B et 1.7B) parlent avec la voix d'un enregistrement : un fichier .wav, de préférence de 3 à 15 s.

```bash
hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir models/qwen3-tts-base
./target/release/amafloat-tts --model models/qwen3-tts-base --hz --language english \
  --ref-audio voice.wav --ref-text "What is said in the recording." -t "Hello! This is a test." -o hello.wav
```

`--ref-text` doit être exactement ce qui est dit dans l'enregistrement : avec un texte erroné, le modèle peut parler sans s'arrêter (l'original aussi). Sans `--ref-text`, seul le caractère de la voix est repris et la ressemblance est moindre. **Ne clonez que des voix que vous avez le droit d'utiliser.**

**Des fichiers plus petits (facultatif).** Le modèle occupe 1.73 GB au lieu de 2.49, et `amafloat decompress` restitue les fichiers d'origine :

```bash
mkdir -p models/qwen3-tts-amaf/speech_tokenizer
cp models/qwen3-tts/*.json models/qwen3-tts/merges.txt models/qwen3-tts-amaf/
cp models/qwen3-tts/speech_tokenizer/*.json models/qwen3-tts-amaf/speech_tokenizer/
amafloat compress models/qwen3-tts/model.safetensors models/qwen3-tts-amaf/model.amaf
amafloat compress models/qwen3-tts/speech_tokenizer/model.safetensors models/qwen3-tts-amaf/speech_tokenizer/model.amaf
```

<a id="server"></a>

## 🛰️ Serveur

`amafloat-serve` reconnaît un modèle vocal à son `config.json` et fournit l'API vocale d'OpenAI :

```bash
./target/release/amafloat-serve --model models/qwen3-tts --hz

curl http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Hello! This is a test.", "voice": "ryan", "language": "english"}' -o hello.wav
```

| Champ | Signification |
| :--- | :--- |
| `input` | Le texte |
| `voice` | Une voix du modèle (`GET /v1/audio/voices` les affiche) |
| `language` | Par défaut : auto. Ce champ n'existe pas chez OpenAI |
| `instructions` | La façon de parler, si le modèle le permet |
| `ref_audio` | Pour les modèles Base : l'enregistrement, un fichier .wav en base64 ou en URL `data:`. Le dernier est conservé, la requête suivante avec lui démarre donc plus vite |
| `ref_text` | Ce qui est dit dans l'enregistrement, mot pour mot |
| `response_format` | `wav` (par défaut) ou `pcm` (16 bits, mono, 24 kHz) |
| `stream` | Envoyer l'audio pendant sa génération ; activé par défaut pour `pcm` |
| `temperature`, `seed` | Échantillonnage ; sans `seed`, chaque requête sonne un peu différemment |

Les requêtes sont traitées une par une, les autres attendent dans la file. `--api-key`, `--rate-limit`, `--cors-origin` et `--max-queue` fonctionnent comme pour les [modèles de texte](serving.md).

<a id="numbers"></a>

## 📊 Lire les chiffres

Qwen3-TTS 0.6B CustomVoice sur une RTX 3050 Laptop de 4 GB, via le serveur :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="Qwen3-TTS, RTX 3050 4 GB: BF16 vs --hz" width="900">
</picture>

| | BF16 | `--hz` | |
|---|---:|---:|---:|
| Poids en VRAM, MiB | 1056 | **725** | −31% |
| Trames par seconde (temps réel : 12.5) | 39.5 | **45.4** | ×1.15 |
| Vitesse de la requête entière, × temps réel | 2.5 | **2.8** |  |
| Premier son en streaming, ms | 279 | **261** |  |

- **1.7B sur 4 GB :** Qwen3-TTS 1.7B VoiceDesign ne tient pas sur cette carte en BF16. Avec `--hz`, ses poids occupent 1982 MiB et il parle à 1.8× le temps réel. Pour 31 s de parole, le pic a atteint 3.6 GB : il reste donc peu de VRAM pour d'autres programmes.
- **1.7B sur un T4 (16 GB) :** avec `--hz`, les poids occupent 1996 MiB au lieu de 2910 et la vitesse est de 1.6–2.1× le temps réel, égale à celle de BF16 ou jusqu'à 16% plus basse.
- **Vulkan sur la même RTX 3050 :** avec `--hz`, le modèle 0.6B parle à 2.2× le temps réel et le 1.7B à 1.5× ; le premier son du 0.6B arrive après 0.33 s. Là aussi, `--hz` et BF16 donnent un audio identique. Testé sur NVIDIA ; un iGPU Intel UHD fonctionne, mais environ 14 fois plus lentement que le temps réel ; pas encore testé sur AMD.
- **Les poids** sont ceux des deux décodeurs. Le décodeur audio ajoute les siens (float32) et les embeddings de texte restent en RAM (659 MiB).
- **Les longs textes tiennent :** 51 s de parole ont atteint un pic de 2.6 GB de VRAM avec `--hz`.

<a id="exact"></a>

## 🎯 Est-ce identique à l'original ?

`--hz` et BF16 donnent un son identique pour tous les modèles de cette page (ceux de 1.7B ont été comparés sur un T4). Pour comparer avec le code PyTorch d'origine, nous avons fourni les mêmes codes aux deux (une phrase en anglais et une en russe, 60 trames chacune) et mesuré la distance à l'original en float32 :

| Distance à l'original en float32 | Original en BF16 | AmaFloat |
|---|---:|---:|
| Décodeur principal, divergence KL (en / ru) | 0.00055 / 0.00109 | **0.00049 / 0.00096** |
| Prédicteur de codes, divergence KL (en / ru) | 0.0133 / 0.0107 | **0.0023 / 0.0015** |
| Audio à partir des mêmes codes, SNR (en / ru) | 36 / 35 dB | **67 / 66 dB** |

AmaFloat est donc plus proche du float32 que l'original en BF16 ; pour l'audio, c'est parce que le décodeur audio reste ici en float32. En génération libre, les deux lisent tout de même la phrase différemment, comme deux prises de la même voix : l'arrondi change un code, et la suite change avec lui.

**Clonage de voix.** Du même enregistrement, AmaFloat tire les mêmes codes que l'original en float32 (100% / 99.95%). L'original en BF16 n'en retrouve que la moitié, car l'arrondi change les plus fins. Sur 10 lectures d'une phrase, la parole dure autant que celle de l'original : 79 à 88 trames contre 75 à 94.

<a id="limitations"></a>

## ⚠️ Limites

- CUDA ou Vulkan (pas encore Metal), un seul GPU ; incompatible avec `--kvz`, `--spec`, `--offload`, `--bit-split` et `--parallel`.
- Le clonage de voix accepte des fichiers .wav de 60 s au plus ; convertissez les autres avec `ffmpeg -i IN OUT.wav`.
- Pas de sortie mp3 ni opus, et pas de `speed`.
