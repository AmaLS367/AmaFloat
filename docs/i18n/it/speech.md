🌐 [English](../../../docs/speech.md) · [Русский](../ru/speech.md) · [简体中文](../zh-CN/speech.md) · [日本語](../ja/speech.md) · [한국어](../ko/speech.md) · [Español](../es/speech.md) · [Português (Brasil)](../pt-BR/speech.md) · [Français](../fr/speech.md) · [Deutsch](../de/speech.md) · **Italiano** · [Türkçe](../tr/speech.md)

[Panoramica](README.md) · [Riga di comando](cli.md) · [Server](serving.md) · [Diffusione](diffusion.md) · [ComfyUI](comfyui.md) · [GPU più vecchie](older-gpus.md) · [Quantizzazione nascosta](hidden-quantization.md) · [Qualsiasi larghezza di bit e 8 bit](varbit-and-8bit.md) · [Benchmark dei modelli](model-benchmarks.md) · [Benchmark della comunità](community-benchmarks.md)

> Questa è una traduzione. Se differisce dall'[originale inglese](../../speech.md), vale l'originale.

---

# 🗣️ Sintesi vocale

AmaFloat parla con [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts): 10 lingue, sulla GPU di un portatile, più veloce del tempo reale. Con `--hz` i pesi restano compressi senza perdite nella VRAM e l'audio è lo stesso file, byte per byte.

- 🚀 [Per iniziare](#start)
- 🛰️ [Server](#server)
- 📊 [Come leggere i numeri](#numbers)
- 🎯 [È uguale all'originale?](#exact)
- ⚠️ [Limitazioni](#limitations)

<a id="start"></a>

## 🚀 Per iniziare

`pip install -U amafloat` (0.4.0 o successiva) installa `amafloat-tts` per Vulkan su Windows e Linux. Più veloce su NVIDIA con Linux: i programmi CUDA in [`amafloat-colab.tar.gz`](https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz), che richiedono le librerie CUDA 13.

Funziona con CUDA (NVIDIA, il più veloce) o Vulkan (`--no-default-features --features vulkan` al posto di `--features cuda`):

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --bin amafloat-serve --features cuda
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir models/qwen3-tts

./target/release/amafloat-tts --model models/qwen3-tts --hz --voice ryan --language english \
  -t "Hello! This is a test." -o hello.wav
```

`--voices` elenca le voci e le lingue del modello. Senza `-t` il testo arriva dallo standard input. `--seed` dà un'altra lettura dello stesso testo; `--temperature 0` dà sempre la stessa.

**Una voce da una descrizione.** Il modello 1.7B VoiceDesign non ha voci pronte: `--instruct` ne descrive una (`instructions` nel server).

```bash
./target/release/amafloat-tts --model models/qwen3-tts-design --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

**La copia di una voce.** I modelli Base (0.6B e 1.7B) parlano con la voce di una registrazione: un file .wav, meglio se di 3-15 s.

```bash
hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir models/qwen3-tts-base
./target/release/amafloat-tts --model models/qwen3-tts-base --hz --language english \
  --ref-audio voice.wav --ref-text "What is said in the recording." -t "Hello! This is a test." -o hello.wav
```

`--ref-text` deve essere esattamente ciò che si dice nella registrazione: con un testo sbagliato il modello può continuare a parlare senza fine (anche l'originale). Senza `--ref-text` si prende solo il carattere della voce e la somiglianza è minore. **Clona solo voci che hai il permesso di usare.**

**File più piccoli (facoltativo).** Il modello occupa 1.73 GB invece di 2.49, e `amafloat decompress` restituisce i file originali:

```bash
mkdir -p models/qwen3-tts-amaf/speech_tokenizer
cp models/qwen3-tts/*.json models/qwen3-tts/merges.txt models/qwen3-tts-amaf/
cp models/qwen3-tts/speech_tokenizer/*.json models/qwen3-tts-amaf/speech_tokenizer/
amafloat compress models/qwen3-tts/model.safetensors models/qwen3-tts-amaf/model.amaf
amafloat compress models/qwen3-tts/speech_tokenizer/model.safetensors models/qwen3-tts-amaf/speech_tokenizer/model.amaf
```

<a id="server"></a>

## 🛰️ Server

`amafloat-serve` riconosce un modello vocale dal suo `config.json` e offre l'API vocale di OpenAI:

```bash
./target/release/amafloat-serve --model models/qwen3-tts --hz

curl http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Hello! This is a test.", "voice": "ryan", "language": "english"}' -o hello.wav
```

| Campo | Significato |
| :--- | :--- |
| `input` | Il testo |
| `voice` | Una voce del modello (`GET /v1/audio/voices` le elenca) |
| `language` | Predefinito: auto. Non è un campo di OpenAI |
| `instructions` | Come dirlo, se il modello lo supporta |
| `ref_audio` | Per i modelli Base: la registrazione, un file .wav in base64 o come URL `data:`. L'ultima viene conservata, quindi la richiesta successiva con la stessa parte prima |
| `ref_text` | Ciò che si dice nella registrazione, parola per parola |
| `response_format` | `wav` (predefinito) o `pcm` (16 bit, mono, 24 kHz) |
| `stream` | Invia l'audio mentre viene generato; attivo per impostazione predefinita con `pcm` |
| `temperature`, `seed` | Campionamento; senza `seed` ogni richiesta suona un po' diversa |

Le richieste vengono elaborate una alla volta; le altre aspettano in coda. `--api-key`, `--rate-limit`, `--cors-origin` e `--max-queue` funzionano come per i [modelli di testo](serving.md).

<a id="numbers"></a>

## 📊 Come leggere i numeri

Qwen3-TTS 0.6B CustomVoice su una RTX 3050 Laptop da 4 GB, tramite il server:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="Qwen3-TTS, RTX 3050 4 GB: BF16 vs --hz" width="900">
</picture>

| | BF16 | `--hz` | |
|---|---:|---:|---:|
| Pesi nella VRAM, MiB | 1056 | **725** | −31% |
| Frame al secondo (tempo reale: 12.5) | 39.5 | **45.4** | ×1.15 |
| Velocità dell'intera richiesta, × tempo reale | 2.5 | **2.8** |  |
| Primo audio in streaming, ms | 279 | **261** |  |

- **1.7B su 4 GB:** Qwen3-TTS 1.7B VoiceDesign in BF16 non entra in questa scheda. Con `--hz` i pesi occupano 1982 MiB e parla a 1.8× il tempo reale. Con 31 s di parlato il picco è stato di 3.6 GB, quindi resta poca VRAM per altri programmi.
- **1.7B su una T4 (16 GB):** con `--hz` i pesi occupano 1996 MiB invece di 2910 e la velocità è di 1.6–2.1× il tempo reale, pari a BF16 o fino al 16% più bassa.
- **Vulkan sulla stessa RTX 3050:** con `--hz` il modello 0.6B parla a 2.2× il tempo reale e l'1.7B a 1.5×; il primo suono dello 0.6B arriva dopo 0.33 s. Anche lì `--hz` e BF16 danno un audio identico. Provato su NVIDIA; una iGPU Intel UHD funziona, ma è circa 14 volte più lenta del tempo reale; su AMD non è ancora stato provato.
- **I pesi** sono quelli dei due decoder. Il decoder audio aggiunge i propri (float32) e gli embedding del testo restano nella RAM (659 MiB).
- **I testi lunghi ci stanno:** 51 s di parlato hanno raggiunto un picco di 2.6 GB di VRAM con `--hz`.

<a id="exact"></a>

## 🎯 È uguale all'originale?

`--hz` e BF16 danno un audio identico in tutti i modelli di questa pagina (quelli da 1.7B sono stati confrontati su una T4). Per il confronto con il codice PyTorch originale abbiamo dato a entrambi gli stessi codici (una frase in inglese e una in russo, 60 frame ciascuna) e misurato la distanza dall'originale in float32:

| Distanza dall'originale in float32 | Originale in BF16 | AmaFloat |
|---|---:|---:|
| Decoder principale, divergenza KL (en / ru) | 0.00055 / 0.00109 | **0.00049 / 0.00096** |
| Predittore dei codici, divergenza KL (en / ru) | 0.0133 / 0.0107 | **0.0023 / 0.0015** |
| Audio dagli stessi codici, SNR (en / ru) | 36 / 35 dB | **67 / 66 dB** |

AmaFloat è quindi più vicino a float32 dell'originale in BF16; per l'audio il motivo è che qui il decoder audio resta in float32. Nella generazione libera i due leggono comunque la frase in modo diverso, come due registrazioni della stessa voce: l'arrotondamento cambia un codice e il resto cambia di conseguenza.

**Clonazione della voce.** Dalla stessa registrazione AmaFloat ricava gli stessi codici dell'originale in float32 (100% / 99.95%). L'originale in BF16 ne ricava solo la metà, perché l'arrotondamento cambia quelli più fini. Su 10 letture di una frase, il parlato dura quanto quello dell'originale: da 79 a 88 frame contro 75-94.

<a id="limitations"></a>

## ⚠️ Limitazioni

- CUDA o Vulkan (Metal non ancora), una sola GPU; non con `--kvz`, `--spec`, `--offload`, `--bit-split` o `--parallel`.
- La clonazione della voce accetta file .wav fino a 60 s; converti gli altri con `ffmpeg -i IN OUT.wav`.
- Nessun output in mp3 o opus e nessun `speed`.
