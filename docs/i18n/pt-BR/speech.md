🌐 [English](../../../docs/speech.md) · [Русский](../ru/speech.md) · [简体中文](../zh-CN/speech.md) · [日本語](../ja/speech.md) · [한국어](../ko/speech.md) · [Español](../es/speech.md) · **Português (Brasil)** · [Français](../fr/speech.md) · [Deutsch](../de/speech.md) · [Italiano](../it/speech.md) · [Türkçe](../tr/speech.md)

[Visão geral](README.md) · [Linha de comando](cli.md) · [Servidor](serving.md) · [Difusão](diffusion.md) · [ComfyUI](comfyui.md) · [GPUs antigas](older-gpus.md) · [Quantização oculta](hidden-quantization.md) · [Qualquer largura de bits e 8 bits](varbit-and-8bit.md) · [Benchmarks de modelos](model-benchmarks.md) · [Benchmarks da comunidade](community-benchmarks.md)

> Esta é uma tradução. Se divergir do [original em inglês](../../speech.md), vale o original.

---

# 🗣️ Texto para fala

O AmaFloat fala com o [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts): 10 idiomas, na GPU de um notebook, mais rápido que em tempo real. Com `--hz`, os pesos continuam comprimidos sem perdas na VRAM e o áudio é o mesmo arquivo, byte a byte.

- 🚀 [Começar](#start)
- 🛰️ [Servidor](#server)
- 📊 [Como ler os números](#numbers)
- 🎯 [É igual ao original?](#exact)
- ⚠️ [Limitações](#limitations)

<a id="start"></a>

## 🚀 Começar

`pip install -U amafloat` (0.4.0 ou mais recente) instala o `amafloat-tts` para Vulkan no Windows e no Linux. Mais rápido em NVIDIA no Linux: os programas CUDA de [`amafloat-colab.tar.gz`](https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz), que precisam das bibliotecas do CUDA 13.

Funciona com CUDA (NVIDIA, o mais rápido) ou Vulkan (`--no-default-features --features vulkan` em vez de `--features cuda`):

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --bin amafloat-serve --features cuda
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir models/qwen3-tts

./target/release/amafloat-tts --model models/qwen3-tts --hz --voice ryan --language english \
  -t "Hello! This is a test." -o hello.wav
```

`--voices` lista as vozes e os idiomas do modelo. Sem `-t`, o texto vem da entrada padrão. `--seed` dá outra leitura do mesmo texto; `--temperature 0` dá sempre a mesma.

**Uma voz a partir de uma descrição.** O modelo 1.7B VoiceDesign não tem vozes prontas: `--instruct` descreve uma (`instructions` no servidor).

```bash
./target/release/amafloat-tts --model models/qwen3-tts-design --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

**Uma cópia de uma voz.** Os modelos Base (0.6B e 1.7B) falam com a voz de uma gravação: um arquivo .wav, de preferência com 3 a 15 s.

```bash
hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir models/qwen3-tts-base
./target/release/amafloat-tts --model models/qwen3-tts-base --hz --language english \
  --ref-audio voice.wav --ref-text "What is said in the recording." -t "Hello! This is a test." -o hello.wav
```

`--ref-text` precisa ser exatamente o que é dito na gravação: com um texto errado, o modelo pode continuar falando sem parar (o original também). Sem `--ref-text`, só o caráter da voz é usado e a semelhança é menor. **Clone apenas vozes que você tem permissão para usar.**

**Arquivos menores (opcional).** O modelo ocupa 1.73 GB em vez de 2.49, e `amafloat decompress` devolve os arquivos originais:

```bash
mkdir -p models/qwen3-tts-amaf/speech_tokenizer
cp models/qwen3-tts/*.json models/qwen3-tts/merges.txt models/qwen3-tts-amaf/
cp models/qwen3-tts/speech_tokenizer/*.json models/qwen3-tts-amaf/speech_tokenizer/
amafloat compress models/qwen3-tts/model.safetensors models/qwen3-tts-amaf/model.amaf
amafloat compress models/qwen3-tts/speech_tokenizer/model.safetensors models/qwen3-tts-amaf/speech_tokenizer/model.amaf
```

<a id="server"></a>

## 🛰️ Servidor

O `amafloat-serve` reconhece um modelo de fala pelo `config.json` e oferece a API de fala da OpenAI:

```bash
./target/release/amafloat-serve --model models/qwen3-tts --hz

curl http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Hello! This is a test.", "voice": "ryan", "language": "english"}' -o hello.wav
```

| Campo | Significado |
| :--- | :--- |
| `input` | O texto |
| `voice` | Uma voz do modelo (`GET /v1/audio/voices` lista todas) |
| `language` | Padrão: auto. Não é um campo da OpenAI |
| `instructions` | Como falar, se o modelo aceitar |
| `ref_audio` | Para os modelos Base: a gravação, um arquivo .wav em base64 ou como URL `data:`. A última fica guardada, então a próxima requisição com ela começa mais cedo |
| `ref_text` | O que é dito na gravação, palavra por palavra |
| `response_format` | `wav` (padrão) ou `pcm` (16 bits, mono, 24 kHz) |
| `stream` | Enviar o áudio enquanto ele é gerado; ativado por padrão com `pcm` |
| `temperature`, `seed` | Amostragem; sem `seed`, cada requisição soa um pouco diferente |

As requisições são processadas uma por vez; as outras esperam na fila. `--api-key`, `--rate-limit`, `--cors-origin` e `--max-queue` funcionam como nos [modelos de texto](serving.md).

<a id="numbers"></a>

## 📊 Como ler os números

Qwen3-TTS 0.6B CustomVoice em uma RTX 3050 Laptop de 4 GB, pelo servidor:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="Qwen3-TTS, RTX 3050 4 GB: BF16 vs --hz" width="900">
</picture>

| | BF16 | `--hz` | |
|---|---:|---:|---:|
| Pesos na VRAM, MiB | 1056 | **725** | −31% |
| Quadros por segundo (tempo real: 12.5) | 39.5 | **45.4** | ×1.15 |
| Velocidade da requisição inteira, × tempo real | 2.5 | **2.8** |  |
| Primeiro áudio em streaming, ms | 279 | **261** |  |

- **1.7B em 4 GB:** o Qwen3-TTS 1.7B VoiceDesign não cabe nesta placa em BF16. Com `--hz`, os pesos ocupam 1982 MiB e ele fala a 1.8× tempo real. Com 31 s de fala o pico foi de 3.6 GB, então sobra pouca VRAM para outros programas.
- **1.7B em uma T4 (16 GB):** com `--hz`, os pesos ocupam 1996 MiB em vez de 2910 e a velocidade é de 1.6–2.1× tempo real, igual à do BF16 ou até 16% menor.
- **Vulkan na mesma RTX 3050:** com `--hz`, o modelo 0.6B fala a 2.2× tempo real e o 1.7B a 1.5×; o primeiro som do 0.6B sai após 0.33 s. Ali também `--hz` e BF16 dão áudio idêntico. Testado em NVIDIA; uma iGPU Intel UHD funciona, mas é cerca de 14 vezes mais lenta que o tempo real; ainda não testado em AMD.
- **Os pesos** são os dos dois decodificadores. O decodificador de áudio soma os seus (float32), e os embeddings de texto ficam na RAM (659 MiB).
- **Textos longos cabem:** 51 s de fala chegaram a um pico de 2.6 GB de VRAM com `--hz`.

<a id="exact"></a>

## 🎯 É igual ao original?

`--hz` e BF16 geram áudio idêntico em todos os modelos desta página (os de 1.7B foram comparados em uma T4). Para comparar com o código original em PyTorch, demos aos dois os mesmos códigos (uma frase em inglês e uma em russo, 60 quadros cada) e medimos a distância até o original em float32:

| Distância até o original em float32 | Original em BF16 | AmaFloat |
|---|---:|---:|
| Decodificador principal, divergência KL (en / ru) | 0.00055 / 0.00109 | **0.00049 / 0.00096** |
| Preditor de códigos, divergência KL (en / ru) | 0.0133 / 0.0107 | **0.0023 / 0.0015** |
| Áudio dos mesmos códigos, SNR (en / ru) | 36 / 35 dB | **67 / 66 dB** |

Ou seja, o AmaFloat fica mais perto do float32 que o original em BF16; no áudio, isso ocorre porque aqui o decodificador de áudio permanece em float32. Na geração livre, os dois ainda leem a frase de formas diferentes, como duas gravações da mesma voz: o arredondamento muda um código e o resto muda junto.

**Clonagem de voz.** Da mesma gravação, o AmaFloat obtém os mesmos códigos que o original em float32 (100% / 99.95%). O original em BF16 obtém só metade deles, porque o arredondamento muda os mais finos. Em 10 leituras de uma frase, a fala tem a mesma duração que a do original: 79 a 88 quadros contra 75 a 94.

<a id="limitations"></a>

## ⚠️ Limitações

- CUDA ou Vulkan (Metal ainda não), uma GPU; não funciona com `--kvz`, `--spec`, `--offload`, `--bit-split` ou `--parallel`.
- A clonagem de voz aceita arquivos .wav de até 60 s; converta outros com `ffmpeg -i IN OUT.wav`.
- Sem saída em mp3 ou opus e sem `speed`.
