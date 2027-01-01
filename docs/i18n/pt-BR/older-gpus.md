🌐 [English](../../../docs/older-gpus.md) · [Русский](../ru/older-gpus.md) · [简体中文](../zh-CN/older-gpus.md) · [日本語](../ja/older-gpus.md) · [한국어](../ko/older-gpus.md) · [Español](../es/older-gpus.md) · **Português (Brasil)** · [Français](../fr/older-gpus.md) · [Deutsch](../de/older-gpus.md) · [Italiano](../it/older-gpus.md) · [Türkçe](../tr/older-gpus.md)

[Visão geral](README.md) · [Linha de comando](cli.md) · [Servidor](serving.md) · [Difusão](diffusion.md) · [ComfyUI](comfyui.md) · **GPUs antigas** · [Quantização oculta](hidden-quantization.md) · [Qualquer largura de bits e 8 bits](varbit-and-8bit.md) · [Benchmarks de modelos](model-benchmarks.md) · [Benchmarks da comunidade](community-benchmarks.md)

> Esta página é uma tradução. Se houver diferença em relação ao [original em inglês](../../older-gpus.md), vale o original.

---

# 🕰️ GPU antiga, pesos em precisão total: GTX 10xx, P100 e companhia

**Sua GTX 1060 ainda não acabou.** Em uma placa de 3, 6 ou 8 GB, um terço a menos de VRAM é a diferença entre *out of memory* e um modelo que roda. O AmaFloat devolve esse terço **sem quantizar nada**: os pesos ficam comprimidos sem perdas na GPU, e as respostas são as mesmas do BF16, bit a bit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/older-gpus-vram-dark.svg">
  <img src="../../assets/older-gpus-vram-light.svg" alt="VRAM total do BF16 e do AmaFloat --hz em relação ao tamanho da placa: o LFM3-1.7B cabe em uma placa de 3 GB e o Phi-3.5-mini em uma de 8 GB só com --hz" width="900">
</picture>

**Comece:** [Encontre sua placa](#find-your-card) · [O que cabe](#what-fits) · [Início em dois minutos](#vulkan) · [CUDA em Pascal](#cuda) · [Fermi, com OpenGL](#opengl)

**Depois:** [Relate sua placa](#report) · [Solução de problemas](#troubleshooting) · [ComfyUI](#comfyui) · [Por dentro](#under-the-hood)

> [!IMPORTANT]
> ✅ **Roda em uma GTX 1080 de verdade.** Um relato da comunidade no Linux ([#52](https://github.com/AmaLS367/AmaFloat/issues/52)) obteve o mesmo texto com BF16, `--hz` e `--spec`, e o processamento rápido do prompt também funciona. Falta testar Windows, a P100 e o ComfyUI nessas placas. Tem uma? [Quatro comandos](#report) ajudam quem vier depois.

---

<a id="find-your-card"></a>

## 🔍 Encontre sua placa

| Sua GPU | Família | ⚡ Megakernel CUDA | 🌋 Vulkan |
| :--- | :--- | :--- | :--- |
| **GTX 16xx, RTX 20xx e mais novas**, T4 | Turing+ · `sm_75+` | ✅ [build normal](serving.md#2-build) | ✅ `pip install amafloat` |
| **Titan V, V100** | Volta · `sm_70` | 🧪 build normal com CUDA 12 | 🧪 experimente |
| **GTX 1050 – 1080 Ti**, Titan Xp, P4, P40, P100 | Pascal · `sm_60` / `sm_61` | ✅ [**build para Pascal**](#cuda) | 🧪 experimente |
| **GTX 750 Ti, 9xx** | Maxwell · `sm_5x` | — | 🧪 experimente |
| **GTX 6xx / 7xx**, GT 730 (GK208) | Kepler · `sm_3x` | — | 🎲 [se o driver permitir](#vulkan) |
| **GTX 4xx / 5xx**, GT 730 (GF108) | Fermi · `sm_2x` | — | — sem driver Vulkan, mas ✅ [**OpenGL**](#opengl) |

✅ medido · 🧪 deve funcionar, ninguém relatou uma execução ainda · 🎲 chance remota

Sim, a GT 730 aparece duas vezes: dois chips diferentes foram vendidos com um mesmo nome. Para ver qual família você tem:

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv     # 6.1 means sm_61, Pascal
```

<a id="what-fits"></a>

## 🎒 O que cabe

| Sua placa | Modelo | BF16 | AmaFloat `--hz` | |
| :--- | :--- | ---: | ---: | :--- |
| **2–3 GB** · GTX 1050, 1060 3 GB | Qwen3-0.6B | 1672 MiB | **1320 MiB** | espaço para um chat mais longo |
| | Qwen3.5-0.8B | 1640 MiB | **1192 MiB** | espaço para um chat mais longo |
| **3 GB** · GTX 1060 3 GB | **LFM3-1.7B** | 3496 MiB ❌ | **2440 MiB** ✅ | **só com o AmaFloat** |
| **4–6 GB** · GTX 1050 Ti, 1060 6 GB | **Gemma 4 E2B** | 4384 MiB só para os pesos | **3144 MiB** ✅ | em 4 GB **só com o AmaFloat** |
| **8 GB** · GTX 1070, 1080 | Phi-4-mini | 8050 MiB, até a borda | **5938 MiB** ✅ | sobram 2 GB |
| | **Phi-3.5-mini** | 9042 MiB ❌ | **6930 MiB** ✅ | **só com o AmaFloat** |
| **16 GB** · P100 | **Qwen2.5-7B** | memória insuficiente | **10344 MiB** ✅ | **só com o AmaFloat** |

**Como ler os números**

- 💾 **A economia viaja com você.** Os pesos têm exatamente o mesmo tamanho em qualquer GPU, então estes totais, medidos em uma RTX 3050 e uma T4, são um bom guia para a sua placa. Deixe algum espaço para a área de trabalho na mesma GPU.
- 🏎️ **Aqui uma placa antiga não é uma placa lenta.** Decodificar depende sobretudo da velocidade da memória, e uma GTX 1060 6 GB tem **192 GB/s** no papel, no nível da RTX 3050 Laptop (~172 GB/s medidos) em que fazemos os benchmarks.
- ⚖️ ***Limite honesto:*** descompactar os pesos também exige computação, e Pascal tem menos. Em algumas GPUs o `--hz` é mais lento que o BF16 quando os dois cabem. Uma GTX 1080 limitada a 130 W roda o LFM3-1.7B a **69.7 tok/s** com `--hz` contra 62.5 em BF16, e o Qwen3-0.6B a 139.9 contra 143.2, ou **273 com `--hz --spec`** ([#52](https://github.com/AmaLS367/AmaFloat/issues/52)).

<a id="vulkan"></a>

## 🌋 Início em dois minutos: Vulkan

Sem Rust, sem toolkit CUDA, nada para compilar. **Experimente este primeiro:**

```bash
pip install amafloat
amafloat doctor                  # does it see your card?
amafloat run Qwen/Qwen3-0.6B     # chat
```

<details>
<summary><b>Em algo mais antigo que Pascal? Confira antes o driver</b></summary>

O AmaFloat precisa de Vulkan 1.2 com estes recursos em `true` e subgrupos de 32:

```bash
vulkaninfo | grep -E 'deviceName|apiVersion|shaderInt64|bufferDeviceAddress |scalarBlockLayout|storageBuffer16BitAccess|subgroupSize '
```

No Linux, o `vulkaninfo` vem no pacote `vulkan-tools`.

</details>

<a id="cuda"></a>

## ⚡ Potência total: o megakernel CUDA em Pascal

Quer `--mtp` e o megakernel? A NVIDIA tirou Pascal do CUDA 13, mas o **CUDA 12 ainda compila para ele**, e nós também.

**Você precisa de:** [Rust](https://rustup.rs), um toolkit CUDA **12.4–12.9** e um driver NVIDIA compatível (a série 580 é a última para Pascal).

### 🐧 Linux

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
AMAF_PTX_ARCH=60 CUDA_COMPUTE_CAP=70 CUDARC_CUDA_VERSION=12060 \
  cargo build --release -p amafloat-cli -p amafloat-engine
```

Isso é para o CUDA 12.6. Com 12.4 escreva `12040`; com 12.8, `12080`. O toolkit está em um lugar incomum? Adicione `CUDA_ROOT=/path/to/cuda`.

<a id="windows"></a>

### 🪟 Windows

**Instale primeiro:**

- 🧰 [Visual Studio 2022 Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) com **Desktop development with C++**
- 🦀 [Rust](https://rustup.rs), [Git](https://git-scm.com) e Python
- 🟩 [CUDA Toolkit 12.6](https://developer.nvidia.com/cuda-toolkit-archive), **não 13**. Escolha *Custom* e desmarque o driver se o seu for mais novo

Depois abra o **x64 Native Tools Command Prompt for VS 2022** pelo menu Iniciar (não o PowerShell):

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

`nvcc --version` deve dizer 12.6. O primeiro build demora, então já vá passando um café. ☕

> [!NOTE]
> 🧪 **Território duplamente pioneiro.** Nem este build nem o megakernel em Windows + Pascal foram testados ainda. O megakernel precisa de um *cooperative launch*, e não sabemos se o driver do Windows permite isso nessas placas. Se ele recusar, [conte para nós](#report). O [motor Vulkan](#vulkan) não precisa disso.

> [!TIP]
> **Reserve este build para Pascal.** Ele roda também em placas mais novas, só que mais devagar: cerca de 5 % em uma RTX 3050 (Qwen3-0.6B `--hz`) e 16–18 % com `--spec`. Elas merecem o [build normal](serving.md#2-build).

<details>
<summary><b>Sem Rust naquele PC antigo? Compile em outro com Docker</b></summary>

```bash
scripts/build_colab.sh --pascal      # → target/colab-pascal/amafloat-<commit>-pascal.tar.gz
```

Copie o arquivo e descompacte-o. O PC antigo só precisa do driver e das bibliotecas do CUDA 12, sem compilador.

</details>

<a id="opengl"></a>

## 🧟 Sem Vulkan nem CUDA? OpenGL

Antes escrevíamos aqui que era «hora de descansar» para as Fermi. Então uma **GT 730 de 2 GB** (GF108, um chip de 2010) rodou o
SmolLM2-135M em precisão BF16 completa a **18 tok/s**, com o driver aberto que vem no Linux.

O motor OpenGL precisa de **Linux e OpenGL 4.3**. Sem toolkit, sem driver proprietário, sem compilador de shaders:

```bash
cargo build --release -p amafloat-engine --no-default-features --features opengl --bin amafloat-run --bin amafloat-serve

hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir models/smollm2-135m
target/release/amafloat-run --backend opengl --model models/smollm2-135m --chat --prompt "Why is the sky blue?"
```

| GT 730 (GF108, 2 GB DDR3, nouveau), SmolLM2-135M-Instruct | Prompt | Geração |
| :--- | ---: | ---: |
| Chat curto (16 tokens de entrada) | 46 tok/s | **17.8 tok/s** |
| Prompt longo (713 tokens de entrada) | 45 tok/s | **13.4 tok/s** |

**Como ler os números**

- 🐌 **A placa nem estava na velocidade máxima.** O nouveau a deixa em 405 MHz dos seus 700, e não mudamos isso.
- 🧩 **O que roda:** modelos tipo Llama com pesos BF16 (Llama, SmolLM2, Mistral, Qwen2, Qwen3), de `.safetensors` ou
  `.amaf`, no `amafloat-run` e no `amafloat-serve`.
- ⚖️ ***Limite honesto:*** os pesos ficam **sem compressão** na VRAM. Aqui não há `--hz`, `--kvz` nem decodificação especulativa:
  `.amaf` só economiza disco. Em qualquer coisa que tenha Vulkan, use [Vulkan](#vulkan).
- 🎯 **Conferido contra a CPU:** em 32 passos no modelo real os logits diferem no máximo 0.38, e o token mais provável só muda
  onde dois estavam quase empatados. Os mesmos testes passam em uma RTX 3050 e em uma Intel UHD.

Várias GPUs? Escolha uma com `--device N`. `AMAF_GL_PROFILE=1` mostra para onde vai o tempo.

<a id="report"></a>

## 🏁 Relate sua placa: quatro comandos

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
<summary><b>🪟 O mesmo no Windows</b></summary>

Na janela do Prompt de Comando em que você compilou:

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

- 🎯 **1, 2 e 3 imprimem o mesmo texto?** Isso é a compressão sem perdas em ação, e sua GTX passa de 🧪 para ✅.
- 🔁 **4 difere em uma palavra ou duas?** Tudo bem: ele soma os mesmos números em outra ordem.
- 🚨 **Texto sem sentido, ou duas execuções idênticas que discordam?** Você achou um bug real de Pascal. É esse que mais queremos.

**[📬 Abra uma issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose)** com a saída inteira, quer tenha voado, quer tenha caído. As duas coisas fazem esta página avançar.

<a id="troubleshooting"></a>

## 🛠️ Solução de problemas

<details>
<summary><b>Se algo der errado</b></summary>

| Mensagem | Solução |
| :--- | :--- |
| `... is sm_61, this build needs sm_75+` | Esse é o build normal. Recompile com `AMAF_PTX_ARCH=60` e CUDA 12. |
| `nvcc cannot target sm_60, use a CUDA 12 toolkit` | O `nvcc` vem do CUDA 13. Aponte `CUDA_ROOT` para um toolkit CUDA 12. |
| `the NVIDIA driver is older than the CUDA toolkit` | Atualize o driver (até a série 580) ou use um CUDA 12 mais antigo. |
| `batched prefill off (...)` | As respostas continuam corretas; prompts longos só ficam mais lentos. Conte para nós: queremos saber se Pascal faz isso. |
| O `--dflash` para com um erro do cuBLAS | Mesma causa. O `--spec` não precisa disso. |
| `need ... shared bytes per block, device limit ...` | O MLP deste modelo é largo demais para a placa em BF16. Tente `--hz`: ele empacota essa entrada na metade do espaço. |
| `NOT_SUPPORTED` na primeira execução no Windows | O driver talvez não permita lançamentos cooperativos nesta placa. Use [Vulkan](#vulkan) e, por favor, relate. |
| O `--engine candle` falha | Esperado, ele precisa de `sm_70`. De todo modo, o motor padrão é o rápido. |

</details>

<a id="comfyui"></a>

## 🎨 ComfyUI em uma GTX 10xx

Imagens também: os wheels do `amafloat-torch` **a partir da 0.2.1** são compilados para `sm_60`, então um único wheel cobre tudo de Pascal em diante. O próprio PyTorch ainda precisa ser compatível com a sua placa, então escolha o build dele para CUDA 12.6. Ninguém relatou ainda o ComfyUI em Pascal.

👉 [Instalar os nós](comfyui.md#-install)

<a id="under-the-hood"></a>

## 🔬 Por dentro: do que Pascal precisou

- 🚦 **Um semáforo novo.** O megakernel é um único programa longo de GPU cujos blocos esperam uns pelos outros após cada passo. GPUs mais novas têm instruções especiais para isso; em Pascal, barreiras de memória e um contador atômico fazem o trabalho.
- 🧠 **Caches que não conversam entre si.** Em Pascal, o cache L1 de um núcleo não percebe o que outro núcleo acabou de gravar, então um bloco podia ler em silêncio um valor antigo e responder bobagens. O build para Pascal lê esses dados da L2 compartilhada. Os pesos nunca mudam, então mantêm o caminho rápido.
- 🧮 **Confie, mas verifique.** O processamento rápido de prompts se apoia em um produto de matrizes BF16 do cuBLAS. Em Pascal, o motor testa antes um minúsculo e confere a resposta; se ela estiver errada ou faltar, os prompts vão token a token.
- 🤖 **Continua funcionando.** A CI compila e monta todos os kernels para `sm_60`, então uma mudança para GPUs novas não pode quebrar em silêncio o build das antigas.

---

⬅️ [ComfyUI](comfyui.md) · [🌐 Todos os idiomas](../README.md) · [Quantização oculta](hidden-quantization.md) ➡️
