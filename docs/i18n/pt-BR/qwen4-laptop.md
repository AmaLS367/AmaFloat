🌐 [English](../../../docs/big-models-laptop.md#qwen4) · [Русский](../ru/qwen4-laptop.md) · [简体中文](../zh-CN/qwen4-laptop.md) · [日本語](../ja/qwen4-laptop.md) · [한국어](../ko/qwen4-laptop.md) · [Español](../es/qwen4-laptop.md) · **Português (Brasil)** · [Français](../fr/qwen4-laptop.md) · [Deutsch](../de/qwen4-laptop.md) · [Italiano](../it/qwen4-laptop.md) · [Türkçe](../tr/qwen4-laptop.md)

[Visão geral](README.md) · [Linha de comando](cli.md) · [Servidor](serving.md) · [Difusão](diffusion.md) · [ComfyUI](comfyui.md) · [GPUs antigas](older-gpus.md) · [Quantização oculta](hidden-quantization.md) · [Qualquer largura de bits e 8 bits](varbit-and-8bit.md) · [Benchmarks de modelos](model-benchmarks.md) · [Benchmarks da comunidade](community-benchmarks.md)

> Esta é uma tradução. Se divergir do [original em inglês](../../big-models-laptop.md#qwen4), vale o original.

---

# 💻 Qwen4-35B-A3B em um notebook de 4 GB

[Resultados](#results) · [Como rodar](#run-it) · [Por dentro](#under-the-hood) · [O que deixou mais rápido](#what-made-it-faster) · [Limitações](#limitations)

Um modelo mixture-of-experts de 35B, **114 GB em BF16**, decodifica a **cerca de 7 tokens por segundo** em um notebook com **RTX 3050 de 4 GB** e **16 GB de RAM**. Sem quantização: cada peso mantém seu valor BF16. O que não cabe na VRAM e na RAM é lido do SSD enquanto o modelo roda.

> [!NOTE]
> Este modo transmite os especialistas roteados de um SSD NVMe. Precisa de compilação CUDA a partir do código-fonte e de uma GPU NVIDIA. Com RAM suficiente para todos os especialistas, use [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram): é muito mais rápido.

<a id="results"></a>

## 📊 Resultados

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="Velocidade de decodificação do Qwen4-35B-A3B em um notebook com RTX 3050 de 4 GB após cada otimização: de 3.85 a 7.07 tokens por segundo" width="900">
</picture>

RTX 3050 Laptop 4 GB (PCIe 4.0 x8), Intel Core i5-11400H, 16 GB de RAM, Kingston NV3 1 TB NVMe, Linux. Pesos `.amaf` com `--hz`, contexto 1024, 8000 MiB de RAM e 400 MiB de VRAM para especialistas.

| Etapa | Decodificação, tok/s |
| :--- | ---: |
| Especialistas lidos do SSD para a RAM, a GPU os lê por PCIe | 3.85 |
| + especialistas da próxima camada adivinhados e lidos antes | 4.32 |
| + especialistas quentes copiados para a VRAM por DMA | 6.1–6.3 |
| + uma cópia adivinhada na fila por vez | 6.6 |
| + 6 especialistas adivinhados por camada em vez de 8 | **7.07** |

**Como ler os números**

- 🎯 **O mesmo texto em todas as etapas.** Posicionamento, palpites e ordem das cópias só mudam *quando* os bytes chegam.
- 🏆 **7.07 é a melhor execução** (127 tokens após um prompt de 27). Com as pausas na espera que deixam o notebook mais frio, espere cerca de 6.7.
- ⏳ **Inicialização:** 34 s para carregar. Um prompt de 27 tokens levava 6.1 s na primeira versão.
- 📚 **Prompts longos:** 3878 tokens são lidos em 17.6 s (220 tok/s) e 10477 tokens em 55 s (190 tok/s, contexto 10752, 6000 MiB de RAM e 104 MiB de VRAM para especialistas).
- 📦 **Disco:** 72 GiB de checkpoint `.amaf` mais um arquivo de especialistas de 44.8 GB, gravado uma vez em cerca de 100 s.

<a id="run-it"></a>

## 🚀 Como rodar

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # mostra as configurações escolhidas e o comando
python3 scripts/run_qwen4.py               # chat interativo
```

[`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py) olha a VRAM e a RAM livres, escolhe o modo SSD quando os especialistas não cabem, dimensiona os dois caches e compila o binário se faltar. Neste notebook ele escolhe contexto de 4096 tokens com `--kvz`, 8448 MiB de RAM e 320 MiB de VRAM para especialistas. As velocidades acima foram medidas com as configurações manuais abaixo, não com as do lançador:

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> Feche antes navegadores e outros programas que usem a GPU. O motor precisa de cerca de 3.3 GB de VRAM fora o cache de especialistas, e cada gigabyte de RAM liberado comporta cerca de 230 especialistas a mais.

<a id="under-the-hood"></a>

## ⚙️ Por dentro

### Por que chega a caber

O modelo tem 40 camadas: 30 usam Gated DeltaNet (um estado recorrente de tamanho fixo) e 10 usam atenção esparsa QSA. Cada camada tem 256 especialistas e um token usa apenas **8 por camada**: 320 especialistas, cerca de 1.4 GB, de 10240. Assim, o que todo token precisa fica perto da GPU e os especialistas vêm sob demanda.

| Dados | Tamanho | Onde ficam |
| :--- | ---: | :--- |
| Pesos compartilhados, estado recorrente, buffers, contexto CUDA | ~2.6 GB | VRAM |
| Cabeça de saída (`lm_head`) | ~0.7 GB | VRAM |
| Cache KV das 10 camadas de atenção | < 0.1 GB | VRAM |
| Os ~90 especialistas mais usados | 400 MiB | VRAM |
| Os ~1800 seguintes (18 %) | 8000 MiB | RAM travada |
| Todos os 10240 especialistas | 44.8 GB | SSD (arquivo de especialistas) |
| Embedding de tokens, tabelas de n-gramas (~40 GB) | só linhas | lidas do checkpoint |

### Especialistas menores: `--hz`

Cada matriz de especialista é dividida na parte alta de cada peso BF16 (sinal, expoente, bits altos da mantissa), codificada com Huffman, e nos bits baixos guardados como estão. A GPU decodifica isso dentro da multiplicação matriz-vetor. É sem perdas e leva os especialistas a **73 %** do tamanho BF16: menos para ler do SSD e menos para enviar por PCIe.

### O arquivo de especialistas

No primeiro uso os especialistas são gravados uma vez em um arquivo separado, já no layout que a GPU lê, cada um em um deslocamento de 4096 bytes. Carregar um é uma única leitura com `O_DIRECT`, direto para um slot travado na memória, sem o cache de páginas do sistema. O arquivo é vinculado ao seu checkpoint e layout, e cada especialista é verificado com CRC-32 na primeira leitura.

### Um kernel que para e pergunta

O token inteiro roda em um único kernel CUDA persistente. Ele não pode saber de quais especialistas uma camada precisa antes de o roteador dela rodar, então conversa com a CPU por uma caixa de correio em memória do host mapeada:

```mermaid
sequenceDiagram
    participant G as Kernel da GPU
    participant C as CPU
    participant S as SSD
    G->>G: roda o roteador da camada, escolhe 8 especialistas
    G->>C: caixa: estes 8 e meu palpite para a próxima camada
    C->>S: lê os que faltam na RAM
    C->>G: DMA para a VRAM e responde com 8 endereços
    C-->>S: enquanto isso lê os adivinhados
    G->>G: calcula os especialistas e vai à próxima camada
```

Como um slot pode ser reabastecido enquanto o kernel ainda roda, o kernel lê os pesos dos especialistas sem passar pelo cache L1, e um slot nunca é reutilizado dentro do passo que o lê.

### Dois caches, uma regra

Os slots de RAM e de VRAM mantêm os especialistas **mais usados, com usos recentes pesando mais** (decaimento de 0.98 por token). Uma conversa escolhe sempre os mesmos especialistas, então os caches aquecem rápido.

### Adivinhando a próxima camada

Logo depois que uma camada escolhe seus especialistas, o kernel roda o **roteador da camada seguinte** no estado oculto como está, antes de somar os especialistas desta camada (ideia tirada do projeto moepath, de licença MIT). A CPU começa a ler esses especialistas enquanto a GPU ainda calcula.

Um palpite só afeta o tempo. O roteador real decide o que é calculado; um palpite errado é uma leitura desperdiçada. Leituras necessárias sempre vêm antes das adivinhadas, e um palpite ainda não iniciado é cancelado. Por isso só 6 de 8 são adivinhados: os menos prováveis erram muito e tiram tempo de SSD e PCIe dos certos.

### Embeddings de n-gramas e de tokens

O Qwen4 adiciona na camada 2 uma consulta a 2-gramas e 3-gramas com hash: 16 linhas por token de tabelas com cerca de 40 GB. As tabelas nunca são carregadas. A CPU lê essas 16 linhas do checkpoint mapeado, decodificando só os blocos `.amaf` que as contêm. O embedding de tokens funciona igual, uma linha por token (`AMAF_Q4_EMBED_HOST=1`), liberando quase 1 GB de VRAM.

### Prompts longos

Um prompt de 64 tokens ou mais roda camada por camada: milhares de tokens (uma passada) atravessam uma camada antes de a próxima começar, então cada especialista é lido uma vez por passada e não uma vez por token. Nesse período a VRAM do cache de especialistas, e em prompts mais longos também a do `lm_head`, é emprestada aos buffers e devolvida depois.

### Mantendo o notebook frio

Enquanto espera, nenhum lado gira em potência total: o kernel consulta a caixa a cada 10 µs e a thread da CPU a cada 20 µs (`AMAF_Q4_SSD_NAP`). Em uma comparação isso levou a CPU de 19 para 16–17.5 W e de 72 para 63–68 °C, e a GPU de 36 para 33–35 W, ao custo de 0–3 % da velocidade.

<a id="what-made-it-faster"></a>

## 🔬 O que deixou mais rápido

A 4.3 tok/s o limite não era o SSD, e sim a GPU lendo especialistas da RAM por PCIe, cerca de 8 GB/s. Cópias por DMA chegam a 12.4 GB/s e podem rodar à frente da camada que precisa delas, por isso o pequeno cache em VRAM ajuda tanto. A 7 tok/s um token leva cerca de 141 ms: **67 ms esperando o SSD, 36 ms esperando cópias**, o resto é cálculo.

| Testado | Resultado |
| :--- | :--- |
| Adivinhar 4 / 6 / 8 / 12 / 16 especialistas por camada | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| Dormir em vez de girar em cada barreira do kernel | mesma velocidade, 1.3 W a menos |
| Outras regras de descarte (LRU, outros decaimentos) | dentro de cerca de 10 % das mesmas leituras de SSD |
| Comprimir mais os especialistas | nenhuma estrutura além da que o `--hz` já aproveita |

<a id="limitations"></a>

## ⚠️ Limitações

- 🔒 **CUDA, uma GPU.** Não disponível com Vulkan, Metal, `--gpus` ou `--expert-cache`.
- 🚫 **Sem decodificação especulativa:** `--spec` e `--dflash` não funcionam com especialistas no SSD.
- 🔍 **Exatidão:** a transmissão foi comparada bit a bit com execuções em memória no `qwen4-tiny` e em um modelo sintético. Os logits da execução do 35B não foram comparados com uma referência.
- 📝 **Prompts em lote** dão logits um pouco diferentes do processamento token a token, com ou sem transmissão. Para comparar duas execuções, use o mesmo `AMAF_PREFILL_T` ou `AMAF_PREFILL=0`.
- 🌡️ **A velocidade do SSD importa.** Um drive que reduz a velocidade ao esquentar vai atrasar a decodificação.

## 🎛️ Configurações

| Variável | Padrão | Significado |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | desligado | Arquivo de especialistas; gravado no primeiro uso |
| `AMAF_Q4_SSD_RAM` | 6144 | MiB de RAM travada para especialistas |
| `AMAF_Q4_SSD_VRAM` | 0 | MiB de VRAM para especialistas |
| `AMAF_Q4_EMBED_HOST` | 0 | Deixar o embedding de tokens no checkpoint |
| `AMAF_Q4_HEAD_HOST` | 0 | Manter `lm_head` na RAM: libera ~0.7 GB de VRAM, mais lento |
| `AMAF_Q4_SSD_GUESS` | 1 | Ler antes os especialistas da próxima camada |
| `AMAF_Q4_SSD_GUESS_K` | 6 | Quantos adivinhar |
| `AMAF_Q4_SSD_THREADS` | 4 | Threads de leitura |
| `AMAF_Q4_SSD_NAP` | 20 | µs entre consultas da CPU; 0 gira |
| `AMAF_Q4_PROFILE` | desligado | Imprimir o tempo por operação |

## 📐 Metodologia

- ⏱️ **Velocidade de decodificação** com decodificação gulosa após o prompt, em uma única máquina, `--hz`, contexto 1024. As duas primeiras etapas foram medidas com uma compilação anterior à das três últimas.
- 🔁 **A variação entre execuções** é de alguns por cento; diferenças desse tamanho não são resultado.
- 🌡️ O notebook foi deixado esfriar antes das execuções.

## 🔁 Reproduzir

```bash
AMAF_Q4_SSD_GUESS=0 ...            # sem palpites (primeira etapa, com AMAF_Q4_SSD_VRAM=0)
AMAF_Q4_SSD_VRAM=0 ...             # especialistas lidos por PCIe
AMAF_Q4_SSD_GUESS_K=8 ...          # adivinhar os 8
```

Coloque-as antes do comando de [Como rodar](#run-it) e acrescente `--max-tokens 128`. O gráfico é desenhado a partir de [`assets/benchmarks.json`](../../assets/benchmarks.json) por `python3 scripts/render_benchmarks.py`.
