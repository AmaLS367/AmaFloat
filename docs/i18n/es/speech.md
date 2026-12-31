🌐 [English](../../../docs/speech.md) · [Русский](../ru/speech.md) · [简体中文](../zh-CN/speech.md) · [日本語](../ja/speech.md) · [한국어](../ko/speech.md) · **Español** · [Português (Brasil)](../pt-BR/speech.md) · [Français](../fr/speech.md) · [Deutsch](../de/speech.md) · [Italiano](../it/speech.md) · [Türkçe](../tr/speech.md)

[Resumen](README.md) · [Línea de comandos](cli.md) · [Servidor](serving.md) · [Difusión](diffusion.md) · [ComfyUI](comfyui.md) · [GPU antiguas](older-gpus.md) · [Cuantización oculta](hidden-quantization.md) · [Cualquier ancho de bits y 8 bits](varbit-and-8bit.md) · [Pruebas de modelos](model-benchmarks.md) · [Pruebas de la comunidad](community-benchmarks.md)

> Esto es una traducción. Si difiere del [original en inglés](../../speech.md), vale el original.

---

# 🗣️ Texto a voz

AmaFloat habla con [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts): 10 idiomas, en la GPU de un portátil y más rápido que en tiempo real. Con `--hz` los pesos siguen comprimidos sin pérdidas en la VRAM y el audio es el mismo archivo, byte a byte.

- 🚀 [Empezar](#start)
- 🛰️ [Servidor](#server)
- 📊 [Cómo leer las cifras](#numbers)
- 🎯 [¿Es igual que el original?](#exact)
- ⚠️ [Limitaciones](#limitations)

<a id="start"></a>

## 🚀 Empezar

`pip install -U amafloat` (0.4.0 o posterior) instala `amafloat-tts` para Vulkan en Windows y Linux. Más rápido con NVIDIA en Linux: los programas CUDA de [`amafloat-colab.tar.gz`](https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz), que necesitan las bibliotecas de CUDA 13.

Funciona con CUDA (NVIDIA, lo más rápido) o Vulkan (`--no-default-features --features vulkan` en lugar de `--features cuda`):

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --bin amafloat-serve --features cuda
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir models/qwen3-tts

./target/release/amafloat-tts --model models/qwen3-tts --hz --voice ryan --language english \
  -t "Hello! This is a test." -o hello.wav
```

`--voices` muestra las voces y los idiomas del modelo. Sin `-t`, el texto se lee de la entrada estándar. `--seed` da otra lectura del mismo texto; `--temperature 0` da siempre la misma.

**Una voz a partir de una descripción.** El modelo 1.7B VoiceDesign no trae voces preparadas: `--instruct` la describe (`instructions` en el servidor).

```bash
./target/release/amafloat-tts --model models/qwen3-tts-design --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

**Una copia de una voz.** Los modelos Base (0.6B y 1.7B) hablan con la voz de una grabación: un archivo .wav, mejor de 3 a 15 s.

```bash
hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir models/qwen3-tts-base
./target/release/amafloat-tts --model models/qwen3-tts-base --hz --language english \
  --ref-audio voice.wav --ref-text "What is said in the recording." -t "Hello! This is a test." -o hello.wav
```

`--ref-text` debe ser exactamente lo que se dice en la grabación: con un texto equivocado el modelo puede seguir hablando sin fin (el original también). Sin `--ref-text` solo se toma el carácter de la voz y el parecido es menor. **Clona solo voces que tengas permiso para usar.**

**Archivos más pequeños (opcional).** El modelo ocupa 1.73 GB en lugar de 2.49, y `amafloat decompress` devuelve los archivos originales:

```bash
mkdir -p models/qwen3-tts-amaf/speech_tokenizer
cp models/qwen3-tts/*.json models/qwen3-tts/merges.txt models/qwen3-tts-amaf/
cp models/qwen3-tts/speech_tokenizer/*.json models/qwen3-tts-amaf/speech_tokenizer/
amafloat compress models/qwen3-tts/model.safetensors models/qwen3-tts-amaf/model.amaf
amafloat compress models/qwen3-tts/speech_tokenizer/model.safetensors models/qwen3-tts-amaf/speech_tokenizer/model.amaf
```

<a id="server"></a>

## 🛰️ Servidor

`amafloat-serve` reconoce un modelo de voz por su `config.json` y ofrece la API de voz de OpenAI:

```bash
./target/release/amafloat-serve --model models/qwen3-tts --hz

curl http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Hello! This is a test.", "voice": "ryan", "language": "english"}' -o hello.wav
```

| Campo | Significado |
| :--- | :--- |
| `input` | El texto |
| `voice` | Una voz del modelo (`GET /v1/audio/voices` las muestra) |
| `language` | Por defecto, auto. No es un campo de OpenAI |
| `instructions` | Cómo decirlo, si el modelo lo admite |
| `ref_audio` | Para los modelos Base: la grabación, un archivo .wav en base64 o como URL `data:`. Se guarda la última, así que la siguiente petición con ella empieza antes |
| `ref_text` | Lo que se dice en la grabación, palabra por palabra |
| `response_format` | `wav` (por defecto) o `pcm` (16 bits, mono, 24 kHz) |
| `stream` | Enviar el audio a medida que se genera; activado por defecto con `pcm` |
| `temperature`, `seed` | Muestreo; sin `seed`, cada petición suena un poco distinta |

Las peticiones se procesan de una en una; las demás esperan en la cola. `--api-key`, `--rate-limit`, `--cors-origin` y `--max-queue` funcionan igual que con los [modelos de texto](serving.md).

<a id="numbers"></a>

## 📊 Cómo leer las cifras

Qwen3-TTS 0.6B CustomVoice en una RTX 3050 Laptop de 4 GB, a través del servidor:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="Qwen3-TTS, RTX 3050 4 GB: BF16 vs --hz" width="900">
</picture>

| | BF16 | `--hz` | |
|---|---:|---:|---:|
| Pesos en VRAM, MiB | 1056 | **725** | −31% |
| Fotogramas por segundo (tiempo real: 12.5) | 39.5 | **45.4** | ×1.15 |
| Velocidad de la petición completa, × tiempo real | 2.5 | **2.8** |  |
| Primer audio en streaming, ms | 279 | **261** |  |

- **1.7B en 4 GB:** Qwen3-TTS 1.7B VoiceDesign no cabe en esta tarjeta en BF16. Con `--hz` sus pesos ocupan 1982 MiB y habla a 1.8× tiempo real. Con 31 s de voz el pico fue de 3.6 GB, así que queda poca VRAM para otros programas.
- **1.7B en una T4 (16 GB):** con `--hz` los pesos ocupan 1996 MiB en lugar de 2910 y la velocidad es de 1.6–2.1× tiempo real, igual que con BF16 o hasta un 16% menor.
- **Vulkan en la misma RTX 3050:** con `--hz` el modelo 0.6B habla a 2.2× tiempo real y el 1.7B a 1.5×; el primer sonido del 0.6B llega a los 0.33 s. También ahí `--hz` y BF16 dan un audio idéntico. Probado en NVIDIA; una iGPU Intel UHD funciona, pero unas 14 veces más lenta que el tiempo real; en AMD aún no se ha probado.
- **Los pesos** son los de los dos decodificadores. El decodificador de audio añade los suyos (float32) y los embeddings de texto se quedan en la RAM (659 MiB).
- **Los textos largos caben:** 51 s de voz alcanzaron un pico de 2.6 GB de VRAM con `--hz`.

<a id="exact"></a>

## 🎯 ¿Es igual que el original?

`--hz` y BF16 dan un audio idéntico en todos los modelos de esta página (los de 1.7B se compararon en una T4). Para comparar con el código original de PyTorch, dimos a ambos los mismos códigos (una frase en inglés y otra en ruso, 60 fotogramas cada una) y medimos la distancia al original en float32:

| Distancia al original en float32 | Original en BF16 | AmaFloat |
|---|---:|---:|
| Decodificador principal, divergencia KL (en / ru) | 0.00055 / 0.00109 | **0.00049 / 0.00096** |
| Predictor de códigos, divergencia KL (en / ru) | 0.0133 / 0.0107 | **0.0023 / 0.0015** |
| Audio a partir de los mismos códigos, SNR (en / ru) | 36 / 35 dB | **67 / 66 dB** |

Es decir, AmaFloat está más cerca de float32 que el original en BF16; en el audio se debe a que aquí el decodificador de audio se mantiene en float32. Al generar libremente, los dos leen la frase de forma distinta, como dos tomas de la misma voz: el redondeo cambia un código y el resto cambia con él.

**Clonación de voz.** De la misma grabación, AmaFloat obtiene los mismos códigos que el original en float32 (100% / 99.95%). El original en BF16 solo obtiene la mitad, porque el redondeo cambia los más finos. En 10 lecturas de una frase, la voz dura lo mismo que en el original: de 79 a 88 tramas frente a 75 a 94.

<a id="limitations"></a>

## ⚠️ Limitaciones

- CUDA o Vulkan (Metal aún no), una GPU; no funciona con `--kvz`, `--spec`, `--offload`, `--bit-split` ni `--parallel`.
- La clonación de voz acepta archivos .wav de hasta 60 s; convierte otros con `ffmpeg -i IN OUT.wav`.
- No hay salida en mp3 ni opus, ni `speed`.
