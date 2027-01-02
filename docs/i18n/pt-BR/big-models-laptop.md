🌐 [English](../../../docs/big-models-laptop.md) · [Русский](../ru/big-models-laptop.md) · [简体中文](../zh-CN/big-models-laptop.md) · [日本語](../ja/big-models-laptop.md) · [한국어](../ko/big-models-laptop.md) · [Español](../es/big-models-laptop.md) · **Português (Brasil)** · [Français](../fr/big-models-laptop.md) · [Deutsch](../de/big-models-laptop.md) · [Italiano](../it/big-models-laptop.md) · [Türkçe](../tr/big-models-laptop.md)

[Visão geral](README.md) · [Linha de comando](cli.md) · [Servidor](serving.md) · [Difusão](diffusion.md) · [ComfyUI](comfyui.md) · [GPUs antigas](older-gpus.md) · [Quantização oculta](hidden-quantization.md) · [Qualquer largura de bits e 8 bits](varbit-and-8bit.md) · [Benchmarks de modelos](model-benchmarks.md) · [Benchmarks da comunidade](community-benchmarks.md)

> Esta é uma tradução. Se divergir do [original em inglês](../../big-models-laptop.md), vale o original.

---

# 💻 Modelos grandes num notebook de 4 GB

Modelos muitas vezes maiores que a placa de vídeo, **sem quantização**, num notebook comum:
**RTX 3050 com 4 GB de VRAM, 16 GB de RAM, um SSD NVMe**. O AmaFloat mantém os pesos comprimidos sem perdas
e lê do SSD o que não cabe enquanto o modelo roda.

| Modelo | Pesos BF16 originais | No disco com AmaFloat | Resultado no notebook |
| :--- | ---: | ---: | :--- |
| 🎬 [**MiniMax H3 pruned**](#minimax-h3): vídeo com som | 91.7 GB ¹ | 63.5 GB | **um clipe de 5 segundos em cerca de 11 minutos** |
| 💬 [**Qwen4-35B-A3B**](#qwen4): texto | 114 GB | 76.3 GB ² | **cerca de 7 tokens por segundo** |

<sub>¹ Modelo de vídeo 40.2 GB e codificador de texto 51.5 GB. ² Mais um arquivo de especialistas de 44.8 GB, gravado na primeira execução.</sub>

> [!TIP]
> Os dois precisam de Linux e de um SSD NVMe, e o notebook sofre menos apoiado em algo duro e ligado na tomada.

<a id="minimax-h3"></a>

## 🎬 MiniMax H3: vídeo com som

[Resultados](#h3-results) · [Rodar](#h3-run) · [Como cabe](#h3-how) · [Limitações](#h3-limitations)

O [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) gera o vídeo e a trilha sonora juntos. Esta é a versão
**podada** da [Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) com um **LoRA turbo** de 4 passos, no ComfyUI.
O prompt, o modelo de vídeo e o VAE rodam no notebook, com um clique.

<img src="../../assets/h3-laptop-fox.webp" alt="Seis quadros do clipe: uma raposa vermelha numa floresta nevada à noite assiste aos fogos de Ano Novo" width="900">

<a id="h3-results"></a>

### 📊 Resultados

960×544, 124 quadros a 24 fps, com som, do clique em *Run* até o MP4 pronto:

| Etapa | Tempo |
| :--- | ---: |
| Carregar os modelos, ler o prompt (codificador de texto de 32B) | 21 s |
| Gerar, 4 passos de cerca de 130 s | 8 min 38 s |
| Decodificar vídeo e som, gravar o MP4 | 2 min 3 s |
| **Clipe inteiro** | **11 min 2 s** |

Pico de VRAM: **3554 MiB**, incluindo tudo o que está na placa. RAM: até 8.4 GiB, sem contar o cache de arquivos do sistema.

**Como ler os números**

- 🎯 **Nada é quantizado.** Cada camada do modelo de vídeo e do codificador de texto volta aos valores BF16 exatos antes de rodar.
- ⚡ **O LoRA turbo torna isso utilizável.** Sem ele, só os 20 passos levavam 50 minutos. Com 8 passos o clipe levou 21 minutos,
  e não vimos diferença para 4 no mesmo prompt e seed.
- 🔁 **Se repete.** Uma segunda cena levou 10 min 51 s.

<a id="h3-run"></a>

### 🚀 Rodar

Você precisa de cerca de 75 GB livres em disco, um ComfyUI atualizado e os [nós do AmaFloat](comfyui.md#-install)
com `amafloat-torch` **0.4.1 ou mais novo**.

**1. Baixe os arquivos** para a pasta `models` do ComfyUI:

| Arquivo | Pasta | Tamanho |
| :--- | :--- | ---: |
| [minimax_h3_fl2va_pruned_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Pruned-AmaFloat) | `diffusion_models` | 27.9 GB |
| [qwen3vl_32b_minimax_h3_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Text-Encoder-AmaFloat) | `text_encoders` | 35.6 GB |
| [minimax_h3_video_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 5.2 GB |
| [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 0.6 GB |
| [minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/loras) | `loras` | 2.0 GB |

O LoRA tem *8step* no nome, mas os autores o recomendam também para 4 passos.

**2. Abra o workflow.** Arraste [`minimax-h3-4gb-laptop.json`](../../../comfyui/workflows/minimax-h3-4gb-laptop.json) para a tela do
ComfyUI. Os resultados acima foram feitos com esse arquivo.

**3. Escreva seu prompt** no nó *Prompt, size and length* e aperte **Run**. Descreva o som também.

> [!IMPORTANT]
> **Confira a licença antes.** A licença do MiniMax H3 não cobre o uso na União Europeia, no Reino Unido,
> na Coreia do Sul nem nos Estados Unidos, para os pesos e para os vídeos feitos com eles.

<a id="h3-how"></a>

### ⚙️ Como cabe

- 💾 **Os pesos ficam no SSD.** Em cada passo as camadas são lidas por fora do cache de arquivos do sistema, várias à frente,
  enviadas comprimidas à GPU e decodificadas lá logo antes de rodar.
- 🧠 **A RAM livre vira cache.** Quantas camadas couberem ficam na RAM entre os passos. O cache é devolvido antes de o VAE começar.
- 📖 **O codificador de texto é lido uma vez por prompt.** A tabela de tokens fica na RAM, onde só as linhas do seu prompt são consultadas.
- 🎨 **O LoRA roda ao lado das camadas** a partir da RAM, então os pesos no SSD nunca mudam.

Tudo isso é automático: quando os pesos não cabem na RAM livre, os nós passam para o SSD.

<a id="h3-limitations"></a>

### ⚠️ Limitações

- 🐧 **Só Linux.** Em outros sistemas os pesos precisam caber na RAM.
- 🏃 **Movimento rápido com 4 passos** pode mostrar granulação, por exemplo nas patas de uma raposa andando.
- 🔈 **O som pode ficar baixo.** É a trilha do próprio modelo, sem amplificação.
- 🔍 **Exatidão:** os pesos são exatos bit a bit. O vídeo final não foi comparado com uma execução BF16, que não cabe aqui.
- 🌡️ **A GPU chega a 87 °C** e é contida pelo limite de 35 W. Nessas execuções a CPU foi limitada a meio núcleo durante os
  passos, o que a manteve cerca de 15 °C mais fria no mesmo clock de GPU.

<a id="qwen4"></a>

## 💬 Qwen4-35B-A3B: texto

[Resultados](#results) · [Rodar](#run-it) · [Por dentro](#under-the-hood) · [O que acelerou](#what-made-it-faster) · [Limitações](#limitations)

Um modelo mixture-of-experts de 35B, **114 GB em BF16**, decodifica a **cerca de 7 tokens por segundo** num notebook
com uma **RTX 3050 4 GB** e **16 GB de RAM**. Sem quantização: cada peso mantém o valor BF16. O que não cabe na VRAM
e na RAM é lido do SSD enquanto o modelo roda.

> [!NOTE]
> Este modo lê em streaming os especialistas roteados de um SSD NVMe. Precisa de um build CUDA a partir do código e de uma GPU
> NVIDIA. Com RAM suficiente para todos os especialistas, use [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram): é muito mais rápido.

<a id="results"></a>

### 📊 Resultados

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="Velocidade de decodificação do Qwen4-35B-A3B num notebook RTX 3050 4 GB após cada otimização, de 3.85 a 7.07 tokens por segundo" width="900">
</picture>

RTX 3050 Laptop 4 GB (PCIe 4.0 x8), Intel Core i5-11400H, 16 GB de RAM, Kingston NV3 1 TB NVMe, Linux.
Pesos `.amaf` com `--hz`, contexto 1024, 8000 MiB de RAM e 400 MiB de VRAM para especialistas.

| Etapa | Decodificação, tok/s |
| :--- | ---: |
| Especialistas lidos do SSD para a RAM, a GPU os lê por PCIe | 3.85 |
| + os especialistas da próxima camada são adivinhados e lidos antes | 4.32 |
| + especialistas quentes copiados para a VRAM por DMA | 6.1–6.3 |
| + uma cópia adivinhada na fila por vez | 6.6 |
| + 6 especialistas adivinhados por camada em vez de 8 | **7.07** |

**Como ler os números**

- 🎯 **O mesmo texto em todas as etapas.** Posicionamento, adivinhação e ordem de cópia só mudam *quando* os bytes chegam.
- 🏆 **7.07 é a melhor execução** (127 tokens depois de um prompt de 27). Com os cochilos em ociosidade que esfriam o notebook,
  espere cerca de 6.7.
- ⏳ **Partida:** 34 s para carregar. Um prompt de 27 tokens levava 6.1 s na primeira versão.
- 📚 **Prompts longos:** 3730 tokens são lidos em 12.6 s (296 tok/s), 10,480 tokens em 28.6 s (366 tok/s, contexto
  11264, 6000 MiB de RAM e 104 MiB de VRAM para especialistas).
- 🧠 **Contexto de 32K:** com `--ctx 32768` o lançador mantém o cache KV na RAM (`--kv-host`): 13,207 tokens são lidos
  em 43 s, 31,677 tokens em 112 s, e a geração roda a cerca de 6.6 tok/s (uma execução cada, `--kvz`, 8500 MiB de RAM
  e 320 MiB de VRAM para especialistas).
- 📦 **Disco:** 72 GiB de checkpoint `.amaf` mais um arquivo de especialistas de 44.8 GB, gravado uma vez em cerca de 100 s.

<a id="run-it"></a>

### 🚀 Rodar

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # shows the chosen settings and the command
python3 scripts/run_qwen4.py               # interactive chat
```

O [`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py) olha a VRAM e a RAM livres, escolhe o modo SSD quando os especialistas não
cabem, dimensiona os dois caches e compila o binário se ele faltar. Neste notebook ele escolhe um contexto de 4096 tokens com
`--kvz`, 8448 MiB de RAM e 320 MiB de VRAM para especialistas. As velocidades acima foram medidas com as configurações manuais
abaixo, não com as do lançador:

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> Feche antes os navegadores e outros programas de GPU. O motor precisa de cerca de 3.3 GB de VRAM antes do cache de
> especialistas, e cada gigabyte de RAM liberado guarda cerca de 230 especialistas a mais.

<a id="under-the-hood"></a>

### ⚙️ Por dentro

#### Por que chega a caber

O modelo tem 40 camadas: 30 usam Gated DeltaNet (um estado recorrente de tamanho fixo), 10 usam atenção esparsa QSA.
Cada camada tem 256 especialistas, e um token usa só **8 por camada**: 320 especialistas, cerca de 1.4 GB, de 10240.
Assim, o que todo token precisa fica perto da GPU, e os especialistas se movem sob demanda.

| Dados | Tamanho | Onde ficam |
| :--- | ---: | :--- |
| Pesos compartilhados, estado recorrente, buffers, contexto CUDA | ~2.6 GB | VRAM |
| Cabeça de saída (`lm_head`) | ~0.7 GB | VRAM |
| Cache KV das 10 camadas de atenção | < 0.1 GB | VRAM |
| Os ~90 especialistas mais quentes | 400 MiB | VRAM |
| Os ~1800 seguintes (18 %) | 8000 MiB | RAM travada |
| Todos os 10240 especialistas | 44.8 GB | SSD (arquivo de especialistas) |
| Embedding de tokens, tabelas de n-gramas (~40 GB) | só linhas | lidas do checkpoint |

#### Especialistas menores: `--hz`

Cada matriz de especialista é dividida na parte alta de cada peso BF16 (sinal, expoente, bits altos da mantissa),
codificada com Huffman, e os bits baixos guardados como estão. A GPU decodifica isso dentro da multiplicação
matriz-vetor. É sem perdas e leva os especialistas a **73 %** do tamanho BF16: menos para ler do SSD, menos para enviar por PCIe.

#### O arquivo de especialistas

No primeiro uso os especialistas são gravados uma vez num arquivo separado, já no layout que a GPU lê, cada um num
deslocamento de 4096 bytes. Carregar um é uma única leitura com `O_DIRECT`, direto num slot travado na memória, sem o cache de
páginas do sistema. O arquivo é ligado ao checkpoint e ao layout, e cada especialista é verificado com CRC-32 na primeira leitura.

#### Um kernel que para e pergunta

O token inteiro roda num kernel CUDA persistente. Ele não tem como saber quais especialistas uma camada precisa até o roteador
dela rodar, então conversa com a CPU por uma caixa de correio em memória mapeada do host:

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

Como um slot pode ser reabastecido enquanto o kernel ainda roda, o kernel lê os pesos dos especialistas sem passar pelo cache
L1, e um slot nunca é reutilizado dentro do passo que o lê.

#### Dois caches, uma regra

Tanto os slots de RAM quanto os de VRAM mantêm os especialistas **mais usados, com peso maior para usos recentes** (um
decaimento de 0.98 por token). Uma conversa continua escolhendo os mesmos especialistas, então os caches aquecem rápido.

#### Adivinhar a próxima camada

Logo depois que uma camada escolhe seus especialistas, o kernel roda o **roteador da próxima camada** sobre o estado oculto
como está, antes de somar os especialistas desta camada (ideia tirada do projeto moepath, de licença MIT). A CPU começa a ler
esses especialistas enquanto a GPU ainda calcula.

Um palpite só afeta o tempo. O roteador de verdade decide o que é calculado; um palpite errado é uma leitura desperdiçada. As
leituras necessárias sempre vão antes das adivinhadas, e um palpite ainda não iniciado é cancelado. Por isso também só se
adivinham 6 de 8: os menos prováveis costumam errar e tiram tempo de SSD e PCIe dos certos.

#### Embeddings de n-gramas e embedding de tokens

O Qwen4 acrescenta à camada 2 uma consulta de 2-gramas e 3-gramas com hash: 16 linhas por token de tabelas de cerca de 40 GB.
As tabelas nunca são carregadas. A CPU lê essas 16 linhas do checkpoint mapeado, decodificando só os blocos `.amaf` que as
contêm. O embedding de tokens funciona do mesmo jeito, uma linha por token (`AMAF_Q4_EMBED_HOST=1`), o que libera quase 1 GB de VRAM.

#### Prompts longos

Um prompt de 64 tokens ou mais roda camada por camada: milhares de tokens (uma passada) atravessam uma camada antes de a
próxima começar, então cada especialista é lido uma vez por passada e não uma vez por token. Nesse período a VRAM do cache de
especialistas, e em prompts mais longos a do `lm_head`, é emprestada aos buffers e devolvida depois.

#### Manter o notebook frio

Enquanto espera, nenhum lado gira a toda: o kernel consulta a caixa de correio a cada 10 µs e a thread da CPU a cada 20 µs
(`AMAF_Q4_SSD_NAP`). Numa comparação isso levou a CPU de 19 para 16–17.5 W e de 72 para 63–68 °C, e a GPU de 36 para
33–35 W, por 0–3 % da velocidade.

<a id="what-made-it-faster"></a>

### 🔬 O que acelerou

A 4.3 tok/s o limite não era o SSD, mas a GPU lendo especialistas da RAM por PCIe, cerca de 8 GB/s. Cópias por DMA chegam a
12.4 GB/s e podem correr à frente da camada que precisa delas, por isso o pequeno cache de VRAM ajuda tanto. A 7 tok/s um
token leva cerca de 141 ms: **67 ms esperando o SSD, 36 ms esperando cópias**, o resto é cálculo.

| Tentado | Resultado |
| :--- | :--- |
| Adivinhar 4 / 6 / 8 / 12 / 16 especialistas por camada | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| Dormir em vez de girar em cada barreira do kernel | mesma velocidade, 1.3 W a menos |
| Outras regras de remoção do cache (LRU, outros decaimentos) | dentro de cerca de 10 % das mesmas leituras de SSD |
| Comprimir mais os especialistas | nenhuma estrutura além da que o `--hz` já aproveita |

<a id="limitations"></a>

### ⚠️ Limitações

- 🔒 **CUDA, uma GPU.** Não disponível com Vulkan, Metal, `--gpus` ou `--expert-cache`.
- 🚫 **Sem decodificação especulativa:** `--spec` e `--dflash` não funcionam com especialistas no SSD.
- 🔍 **Exatidão:** o streaming foi comparado bit a bit com execuções em memória no `qwen4-tiny` e num modelo sintético. Os
  logits da própria execução de 35B não foram comparados com uma referência.
- 📝 **Prompts em lote** dão logits um pouco diferentes do processamento token a token, com ou sem streaming. Para comparar duas
  execuções, defina o mesmo `AMAF_PREFILL_T`, ou `AMAF_PREFILL=0`.
- 🌡️ **A velocidade do SSD importa.** Um disco que reduz o ritmo quando esquenta vai atrasar a decodificação.

### 🎛️ Configurações

| Variável | Padrão | Significado |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | desligado | Arquivo de especialistas; gravado no primeiro uso |
| `AMAF_Q4_SSD_RAM` | 6144 | MiB de RAM travada para especialistas |
| `AMAF_Q4_SSD_VRAM` | 0 | MiB de VRAM para especialistas |
| `AMAF_Q4_CPU` | 0 | Threads de CPU que calculam especialistas junto com a GPU, por exemplo 6. Requer `--hz` e `AMAF_Q4_SSD_VRAM`; x86-64 com AVX2, bem mais rápido com AVX-512 VBMI |
| `AMAF_Q4_EMBED_HOST` | 0 | Deixar o embedding de tokens no checkpoint |
| `AMAF_Q4_HEAD_HOST` | 0 | Manter `lm_head` na RAM: libera ~0.7 GB de VRAM, mais lento |
| `AMAF_Q4_SSD_GUESS` | 1 | Ler antes os especialistas da próxima camada |
| `AMAF_Q4_SSD_GUESS_K` | 6 | Quantos adivinhar |
| `AMAF_Q4_SSD_THREADS` | 8 | Threads de leitura; cada uma lê um pedaço de especialista por vez |
| `AMAF_Q4_SSD_PIECE` | 256 | KiB de um especialista por leitura |
| `AMAF_Q4_SSD_PEEK` | 1 | 1: com `AMAF_Q4_CPU`, prevê de novo os especialistas da próxima camada enquanto o SSD ainda lê, a partir do estado sem os que faltam (acerta mais). Não com `--kvz`. 0: desligado |
| `AMAF_Q4_SSD_REUSE_ROUTE` | 1 | Reaproveitar os IDs e pesos de especialistas do pedido ao SSD. Com 0 são recalculados no MoE up |
| `AMAF_Q4_SSD_NAP` | 20 | µs entre consultas da CPU; 0 gira |
| `AMAF_Q4_PROFILE` | desligado | Imprimir o tempo por operação |

Para comparar os dois caminhos de roteamento numa GPU CUDA, rode
`cargo test --release -p amafloat-engine --test ssd_experts_cuda -- --nocapture`.
O teste confere os logits bit a bit contra o modelo em memória. Compare as execuções com `guess 1` e os mesmos tamanhos de
cache em `reuse 0` e `reuse 1`. Para medir a decodificação no modelo do notebook, alterne as duas configurações no comando
acima com `--ignore-eos --max-tokens 128`. Use `AMAF_Q4_PROFILE=1` numa execução separada para ver `moe.ssd` e `moe.up` juntos.

### 📐 Metodologia

- ⏱️ **Velocidade de decodificação** greedy depois do prompt, numa máquina, `--hz`, contexto 1024. As duas primeiras etapas
  foram medidas com um build anterior ao das três últimas.
- 🔁 **O ruído entre execuções** é de alguns por cento; diferenças desse tamanho não são resultado.
- 🌡️ O notebook esfriava antes das execuções.

### 🔁 Reproduzir

```bash
AMAF_Q4_SSD_GUESS=0 ...            # no guessing (first stage, with AMAF_Q4_SSD_VRAM=0)
AMAF_Q4_SSD_VRAM=0 ...             # experts read over PCIe
AMAF_Q4_SSD_GUESS_K=8 ...          # guess all 8
```

Coloque isso antes do comando de [Rodar](#run-it) e acrescente `--max-tokens 128`. O gráfico é desenhado a partir de
[`assets/benchmarks.json`](../../assets/benchmarks.json) por `python3 scripts/render_benchmarks.py`.
