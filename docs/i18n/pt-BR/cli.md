🌐 [English](../../../docs/cli.md) · [Русский](../ru/cli.md) · [简体中文](../zh-CN/cli.md) · [日本語](../ja/cli.md) · [한국어](../ko/cli.md) · [Español](../es/cli.md) · **Português (Brasil)** · [Français](../fr/cli.md) · [Deutsch](../de/cli.md) · [Italiano](../it/cli.md) · [Türkçe](../tr/cli.md)

[Visão geral](README.md) · **Linha de comando** · [Servidor](serving.md) · [Difusão](diffusion.md) · [ComfyUI](comfyui.md) · [GPUs antigas](older-gpus.md) · [Quantização oculta](hidden-quantization.md) · [Qualquer largura de bits e 8 bits](varbit-and-8bit.md) · [Benchmarks de modelos](model-benchmarks.md) · [Benchmarks da comunidade](community-benchmarks.md)

> Esta página é uma tradução. Se houver diferença em relação ao [original em inglês](../../cli.md), vale o original.

---

# 💻 A linha de comando do AmaFloat: conversar, servir e comprimir

**Um `pip install`, um comando, e um modelo em precisão total responde no seu terminal.** O `amafloat` baixa modelos, conversa, serve uma API e comprime pesos. Nada é quantizado: os pesos ficam comprimidos sem perdas na GPU e são decodificados para os bits BF16 originais.

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

**Parte 1 · Use:** [Instalar e conversar](#install-and-chat) · [Escolher um modelo](#choose-a-model) · [Downloads](#downloads-and-offline-use) · [Servidor de API](#start-a-local-api-server) · [Todos os comandos](#commands)

**Parte 2 · Faça caber um modelo maior:** [Qual opção?](#fit-a-bigger-model) · [`--offload`](#models-larger-than-vram) · [`--bit-split`](#half-the-vram-for-the-weights---bit-split) · [`--bit-split grid`](#smaller-still---bit-split-grid) · [Várias GPUs](#several-gpus)

**Parte 3 · Trabalhe com arquivos:** [Codec](#codec-commands) · [Busca de padrões](#pattern-scan)

**Parte 4 · Compile e corrija:** [Compilar a partir do código](#source-builds) · [Solução de problemas](#troubleshooting)

> [!TIP]
> **Em uma linha:** `amafloat run owner/model` conversa com qualquer modelo compatível do Hugging Face, `amafloat serve owner/model` coloca o mesmo modelo por trás das APIs da OpenAI, do Ollama e da Anthropic.

---

# 🚀 Parte 1 · Use

<a id="install-and-chat"></a>

## 📦 Instalar e conversar

Os wheels são compatíveis com **Windows x64** e **Linux x86-64 com glibc 2.39 ou mais recente** e rodam em **Vulkan**. Você precisa de um driver de GPU com Vulkan 1.2 e do `curl` no PATH para os downloads. Sem compilador Rust, sem toolkit CUDA.

Digite uma mensagem e pressione Enter. A resposta chega em streaming com títulos, listas, tabelas e código formatados, seguida da contagem de tokens e da velocidade. O modelo permanece carregado entre os turnos, e o histórico da conversa dura toda a sessão.

| Tecla ou comando | Ação |
| :--- | :--- |
| `Alt+Enter`, `Ctrl+J`, ou `\` e depois `Enter` | Nova linha |
| `Up` / `Down` | Mensagens anteriores |
| `Esc` | Parar a resposta e manter o que foi escrito |
| `Ctrl+C` | Parar a resposta ou limpar a entrada; duas vezes para sair |
| `/clear` | Começar uma nova conversa |
| `/help`, `/exit` | Mostrar todas as teclas, descarregar o modelo e sair |

Com entrada ou saída redirecionada, o `run` imprime texto simples sem a interface. Defina `NO_COLOR=1` para desligar as cores.

<details>
<summary><b>Sem Python: o ZIP avulso</b></summary>

Baixe o ZIP da sua plataforma em [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) e extraia os três executáveis na mesma pasta. A partir dela, use `./amafloat` no Linux ou `.\amafloat.exe` no Windows PowerShell no lugar de `amafloat` nos exemplos abaixo.

</details>

| Executável | Finalidade |
| :--- | :--- |
| `amafloat` | Chat, downloads, servidor e compressão |
| `amafloat-run` | Um prompt ou um benchmark, com todas as configurações de inferência |
| `amafloat-serve` | O servidor de API, com todas as configurações do servidor ([guia](serving.md)) |

> [!NOTE]
> A extensão para PyTorch / diffusers / ComfyUI é um pacote separado, `amafloat-torch`: veja o [guia de difusão](diffusion.md).

<a id="choose-a-model"></a>

## 🤗 Escolher um modelo

Os atalhos impressos por `amafloat models` são opcionais. Você pode usar um repositório compatível fora da [coleção AmaFloat](https://hf.co/collections/AmaLS367/amafloat) sem registrá-lo antes.

| Entrada | Exemplo |
| :--- | :--- |
| Repositório do Hugging Face | `amafloat run HuggingFaceTB/SmolLM2-135M-Instruct` |
| URL do Hugging Face | `amafloat run https://huggingface.co/AmaLS367/LFM3-1.7B-AmaFloat` |
| Atalho | `amafloat run lfm3:1.7b` |
| Diretório local | `amafloat run ./models/my-model` |
| Arquivo único de pesos | `amafloat run ./models/my-model/model.amaf` |

Use um diretório para checkpoints divididos em fragmentos. Um diretório local precisa de `config.json`, `tokenizer.json` e dos pesos. Um único arquivo `.amaf` ou `.safetensors` precisa da mesma configuração e do mesmo tokenizador ao lado. Mantenha `tokenizer_config.json`, `chat_template.jinja` e `generation_config.json` quando o modelo os fornecer.

O motor aceita configurações das famílias Llama, Mistral, Qwen2/2.5, Qwen3, Qwen3.5, SenseNova-Loop, Dory 2.0 (só CUDA), Qwen4 MoE, LFM3, Gemma 4, Muse Glimmer 1.5, Nanbeige, Phi-3 e K2 Horizon. Veja a [seleção de arquitetura](../../../crates/amafloat-engine/src/lib.rs) e os [tipos de modelo](../../../crates/amafloat-engine/src/llama.rs). Para conversar, escolha um modelo ajustado por instruções.

> [!IMPORTANT]
> O chat e o servidor precisam de pesos BF16 completos ou AmaFloat. Arquivos GGUF, checkpoints pré-quantizados e repositórios só com adaptadores não podem ser usados diretamente.

<a id="downloads-and-offline-use"></a>

## 📥 Downloads e uso offline

```bash
amafloat pull HuggingFaceTB/SmolLM2-135M-Instruct
amafloat list
```

O `pull` prepara um modelo sem iniciar a inferência e imprime o diretório dele na última linha. Use o mesmo ID de modelo com `run`, `serve` ou `benchmark` para reutilizá-lo offline.

1. O AmaFloat fixa a revisão do Hub e confere a configuração do modelo antes de baixar os pesos. A configuração, o tokenizador e os pesos precisam estar na raiz do repositório.
2. Se o repositório tiver arquivos `.amaf`, o AmaFloat os baixa diretamente. Caso contrário, baixa cada fragmento `.safetensors` BF16, grava um arquivo `.amaf` comprimido sem perdas e remove o fragmento de origem temporário depois que a compressão dá certo.
3. O AmaFloat confere os tamanhos dos downloads e verifica o SHA-256 quando o Hub fornece um hash. Se a transferência cair, repita o comando para retomar os arquivos grandes.

💾 **Espaço em disco:** reserve espaço para o modelo comprimido mais o maior fragmento original durante a conversão. O primeiro download de um checkpoint BF16 ainda transfere os pesos originais. Um repositório `.amaf` pronto também economiza banda de download.

📁 **Cache:** `~/.amafloat/models` no seu diretório pessoal. Defina `AMAFLOAT_MODELS` antes de rodar a CLI para escolher outro diretório.

🔑 **Repositórios privados ou restritos:** obtenha acesso no Hugging Face e defina `HF_TOKEN` no seu ambiente.

> [!NOTE]
> **As entradas locais não mudam.** Rodar um checkpoint BF16 local mantém os pesos comprimidos na memória da GPU sem gravar um novo arquivo `.amaf` ao lado do original. Para salvar uma cópia comprimida, use [os comandos do codec](#codec-commands).

<a id="start-a-local-api-server"></a>

## 🛰️ Iniciar um servidor de API local

Primeiro saia do chat do terminal para liberar a memória da GPU. Inicie o servidor e deixe o terminal aberto.

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

Use `http://127.0.0.1:8080/v1` como URL base da OpenAI. Para um modelo do Hub, o servidor usa o argumento de modelo que você passou, inclusive um atalho, se for o caso. Confira o ID exato em `http://127.0.0.1:8080/v1/models`.

Em um segundo terminal, experimente esta requisição no Bash ou no PowerShell 7.3+.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"HuggingFaceTB/SmolLM2-135M-Instruct","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64}'
```

O mesmo processo atende o Ollama em `/api/chat` e a Anthropic em `/v1/messages`. Pressione Ctrl+C para parar. Para usar outra porta, rode diretamente o servidor incluído com o diretório impresso por `amafloat pull`. Troque os dois caminhos abaixo por esse diretório.

```bash
amafloat-serve --model ./models/my-model --weights ./models/my-model --hz --port 9000
```

Para um diretório local que contém só os safetensors originais, omita `--weights`. Veja [o guia do servidor](serving.md) para configurar clientes, autenticação, streaming e opções avançadas. O executável do servidor já vem no wheel e no ZIP.

<a id="commands"></a>

## 📋 Todos os comandos

| Comando | Finalidade |
| :--- | :--- |
| `amafloat run owner/model` | Iniciar uma conversa no terminal |
| `amafloat serve owner/model` | Servir o modelo na API local |
| `amafloat benchmark owner/model` | Medir a velocidade de geração comprimida na GPU com 128 tokens de saída |
| `amafloat pull owner/model` | Baixar e preparar um modelo sem iniciar o chat |
| `amafloat list` | Listar os modelos completos no cache atual |
| `amafloat models` | Listar os atalhos e seus repositórios no Hub |
| `amafloat doctor` | Conferir os caminhos dos executáveis, o curl e a GPU; mostrar o local do cache e, quando o driver informa, a memória de GPU disponível |
| `amafloat compress`, `decompress`, `verify`, `check`, `info`, `analyze`, `bench` | Trabalhar com arquivos de pesos ([comandos do codec](#codec-commands)) |
| `amafloat mod info`, `merge`, `overlay`, `set`, `list` | Aplicar LoRA, DoRA, IA³, Heretic e outras modificações a modelos `.amaf` ([guia](../../modifications.md)) |
| `amafloat scan` | Encontrar padrões compressíveis em um modelo ([busca de padrões](#pattern-scan)) |

`run`, `serve` e `benchmark` usam `qwen3:0.6b` quando você omite o modelo e compartilham estas opções:

| Opção | Significado |
| :--- | :--- |
| `--ctx N` | Tamanho do contexto; por padrão, estimado a partir da memória disponível |
| `--backend NAME` | `cuda`, `vulkan`, `metal` ou `opengl`, se compilado no motor instalado |
| `--offload [N]`, `--offload-mode MODE` | Últimas camadas na RAM do host ([detalhes](#models-larger-than-vram)), builds CUDA |
| `--bit-split [MODE]` | Parte de cada peso na RAM do host ([detalhes](#half-the-vram-for-the-weights---bit-split)), builds CUDA |
| `--gpus 0,1`, `--gpu-layers 10,18` | Camadas divididas entre GPUs ([detalhes](#several-gpus)), builds CUDA |
| `--overlay DIR` | LoRA e outras modificações, aplicadas ao carregar o modelo ([guia](../../modifications.md)) |

Rode `amafloat help` ou `amafloat run --help` para ver o uso.

---

# 🎒 Parte 2 · Faça caber um modelo maior

<a id="fit-a-bigger-model"></a>

## 🧭 Qual opção?

`amafloat run`, `serve` e `benchmark` já mantêm os pesos comprimidos na VRAM (`--hz` nos executáveis do motor). Quando isso não basta:

| Sua situação | Use | Saída |
| :--- | :--- | :--- |
| Algumas camadas não cabem | [`--offload`](#models-larger-than-vram) | Idêntica bit a bit via PCIe |
| Falta muito mais, modelo denso | [`--bit-split`](#half-the-vram-for-the-weights---bit-split), depois [`grid`](#smaller-still---bit-split-grid) | Mesma saída gulosa do BF16 |
| Você tem uma segunda GPU NVIDIA | [`--gpus`](#several-gpus) | Mesmos pesos, camadas divididas |
| Qwen4 MoE | `--expert-vram`, `--expert-cache` do `amafloat-run` e do `amafloat-serve` ([opções](serving.md#options)); também no Vulkan | Idêntica |

> [!IMPORTANT]
> `--offload`, `--bit-split` e `--gpus` precisam de um **build CUDA** a partir do código: veja [Compilar a partir do código](#source-builds). Os wheels do PyPI e os ZIPs das versões usam Vulkan e não incluem essas opções.

<a id="models-larger-than-vram"></a>

## 🧳 Modelos maiores que a VRAM: `--offload`

O `--offload` mantém as últimas camadas de um modelo denso na RAM do host.

```bash
target/release/amafloat run ./models/my-model --offload
target/release/amafloat run ./models/my-model --offload 12 --offload-mode cpu
```

Sem um número, o motor mede a VRAM livre durante o carregamento e descarrega as camadas que não cabem. Com um número, descarrega essa quantidade. Caches KV, normas, o embedding e a cabeça de saída ficam na VRAM. As opções também funcionam com `serve`, `benchmark`, `amafloat-run` e `amafloat-serve`.

| `--offload-mode` | Quem calcula com as camadas descarregadas | RAM do host | Saída |
| :--- | :--- | :--- | :--- |
| `pcie` (padrão) | A GPU, lendo os pesos via PCIe | Comprimidos com `--hz` | Idêntica bit a bit ao modelo na VRAM |
| `cpu` | A CPU, com pesos BF16 | Tamanho BF16 completo | Mesmos pesos, somas em outra ordem |
| `cpu-hz` | A CPU, com pesos codificados com Huffman | Cerca de 70 % do BF16 | Mesmos pesos, somas em outra ordem |

Medido em uma RTX 3050 Laptop (PCIe 4.0 x8) com um i5-11400H e DDR4-3200 em canal duplo:

| Modelo | In VRAM | `pcie` | `cpu` | `cpu-hz` |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B `--hz`, todas as 28 camadas descarregadas | 142 tok/s | 17.2 tok/s | 29–32 tok/s | 9.0 tok/s |
| LFM3-1.7B BF16, `--ctx 4096`, camadas escolhidas por `--offload` | não medido | 20.0 tok/s | 32.6 tok/s | não medido |

**Como ler os números**

- 🔌 **A velocidade depende dos bytes lidos por token.** O `pcie` é limitado pelo link PCIe, o `cpu` pela banda da RAM.
- 🐢 **O `cpu-hz` é um nicho.** Ocupa tanta RAM quanto `pcie --hz` e foi mais lento aqui, então só vale tentar com um link PCIe lento e uma CPU rápida.
- 🧹 Feche outros programas que usam muita CPU para `cpu` e `cpu-hz`.

**Bom saber**

- 📥 Prompts em lote sempre rodam na GPU. Cada matriz descarregada é copiada para a VRAM uma vez por bloco.
- 🎯 O tamanho do bloco de prompt acompanha o formato dos pesos e a VRAM livre, e pode mudar os últimos bits dos logits. Defina `AMAF_PREFILL_T` com o mesmo valor nas duas execuções para uma comparação bit a bit.
- ⚡ `--spec`, `--mtp`, `--dflash` e `--parallel` precisam de `pcie`. Eles leem os pesos descarregados uma vez para vários tokens.
- 💾 O carregamento para com um erro se as camadas descarregadas deixassem menos de 1 GiB de RAM do host livre (Linux).
- 🧱 Não disponível com `--gpus`, `--variant`, pesos de 8 bits, SenseNova-Loop ou Dory 2.0. O Qwen4 MoE descarrega seus especialistas no lugar (`--expert-vram`, `--expert-cache`).

<a id="half-the-vram-for-the-weights---bit-split"></a>

## ✂️ Metade da VRAM para os pesos: `--bit-split`

O `--bit-split` corta cada peso BF16 em dois. O sinal, o expoente e os 3 bits superiores da mantissa ficam na VRAM, com codificação de entropia como no `--hz`. Os outros 4 bits vão para a RAM do host travada em páginas.

> [!IMPORTANT]
> Este é um modo para poupar VRAM, não uma taxa de compressão melhor. Os bits saem da GPU, não desaparecem: VRAM e RAM do host juntas guardam mais ou menos o que o `--hz` mantém só na VRAM. Se o modelo cabe com `--hz`, use `--hz`: é mais rápido.

```bash
target/release/amafloat run ./models/my-model --bit-split
target/release/amafloat run ./models/my-model --bit-split grid   # a third of the BF16 size
target/release/amafloat-run --model ./models/my-model --bit-split 3 --split-draft 11 --prompt "Hello"
```

**Como funciona**

1. Só os pesos na VRAM já formam um modelo truncado. Ele rascunha os próximos tokens (11 por padrão).
2. Depois a GPU roda o modelo exato sobre todos de uma vez. Ela copia os bits baixos da RAM do host em blocos de até 64 MiB de BF16 (mais, se uma matriz for maior), junta-os aos bits da VRAM e descarta cada bloco após o uso.
3. Os tokens são mantidos até o primeiro em que o modelo exato discorda, e esse é substituído pela escolha do modelo exato.

Cada token vem dos pesos exatos, então a saída gulosa é a de uma execução BF16 normal. Um rascunho errado custa só tempo.

| Opção | Padrão | Significado |
| :--- | :--- | :--- |
| `--bit-split [MODE]` | desligado, `3` sem um valor | O que fica na VRAM: os `3` ou `4` bits superiores da mantissa (`4` ocupa mais da metade do tamanho BF16 e foi mais lento aqui), ou uma [grade](#smaller-still---bit-split-grid): `grid`, `grid-small` |
| `--split-draft N` | `11` | Tokens rascunhados por verificação: 3, 7, 11, … 31 (só no `amafloat-run`) |

Medido em uma RTX 3050 Laptop 4 GB (PCIe 4.0 x8) com um i5-11400H. Média de 3 prompts, execuções intercaladas. A VRAM de pico é a da GPU inteira: pesos, cache KV, buffers e o contexto CUDA.

**Qwen3-0.6B**, 160 tokens, pesos de 1136.8 MiB em BF16:

| Modo | Pesos na VRAM | VRAM de pico | Decodificação | Pesos e somas exatos |
| :--- | ---: | ---: | ---: | :--- |
| BF16 | 1136.8 MiB | 1750 MiB | 122.1 tok/s | sim |
| `--hz` | 785.8 MiB | 1430 MiB | 142.4 tok/s | sim |
| **`--bit-split`** | **501.6 MiB (44.1 %)** | **1206 MiB** | **80.7 tok/s** | **sim** |
| `--bit-split 4` | 572.7 MiB (50.4 %) | 1270 MiB | 74.8 tok/s | sim |
| `--hz --offload 11` | 557.6 MiB | 1206 MiB | 36.3 tok/s | sim |
| `--hz --offload 11 --offload-mode cpu` | 557.6 MiB | 1206 MiB | 53.4 tok/s | não, somas em outra ordem |

**Gemma 4 E2B**, 96 tokens, `--ctx 1024`, pesos de 4384 MiB em BF16 (não cabem em 4 GB):

| Modo | Pesos na VRAM | VRAM de pico | Decodificação | Pesos e somas exatos |
| :--- | ---: | ---: | ---: | :--- |
| `--hz` | 2924.7 MiB | 3350 MiB | 42.4 tok/s | sim |
| **`--bit-split`** | **1895.4 MiB (43.2 %)** | **2328 MiB** | **24.5 tok/s** | **sim** |
| `--hz --offload 3` | 2670.1 MiB | 3094 MiB | 21.0 tok/s | sim |
| `--hz --offload 3 --offload-mode cpu` | 2670.1 MiB | 3094 MiB | 29.4 tok/s | não, somas em outra ordem |
| `--hz --offload 6` | 2415.9 MiB | 2998 MiB | 13.7 tok/s | sim |
| `--hz --offload 6 --offload-mode cpu` | 2415.9 MiB | 2998 MiB | 21.6 tok/s | não, somas em outra ordem |

**Como ler os números**

- 🚀 **×2.2 contra `--offload`.** Com a mesma VRAM de pico, o `--bit-split` decodifica o Qwen3-0.6B a 2.2 vezes a velocidade do `--offload` via PCIe, porque uma viagem pelo barramento atende até 12 tokens.
- 🎯 **A velocidade acompanha a parcela de rascunhos aceitos**, então depende do texto: 77–89 % e 74–89 tok/s nos três prompts do Qwen3, 80–97 % e 23–25 tok/s no Gemma 4.
- ⚖️ ***Limite honesto:*** mover só duas ou três camadas com `--offload-mode cpu` pode ser mais rápido quando isso basta para caber.
- 💾 **RAM do host:** meio byte por peso, travado em páginas durante toda a execução: 284 MiB para o Qwen3-0.6B, 1.1 GiB para o Gemma 4 E2B. O processo inteiro ocupou cerca de 0.6–0.9 GiB e 1.5–1.6 GiB de RAM ao decodificar, e até 1.2 GiB e 3.1 GiB ao carregar. Ele para com um erro se fosse sobrar menos de 1 GiB livre (Linux).
- 🧮 **Buffers de verificação:** 103 MiB de VRAM para o Qwen3-0.6B, 122 MiB para o Gemma 4 E2B, além dos pesos e incluídos no pico. Eles crescem com a maior matriz: 397 MiB com as matrizes do Qwen2.5-7B.
- 📄 **Gemma 4:** o embedding por camada (4.4 GiB no E2B) fica no arquivo `.safetensors` e é lido uma linha por token, então pesos `.amaf` são recusados e um disco lento atrasa a decodificação.
- 🎲 **Servidor de API:** `amafloat serve ./models/my-model --bit-split` funciona com amostragem, penalidades, saída estruturada, chamadas de ferramentas, logprobs e o cache de conversas. As respostas são as do servidor BF16 para a mesma semente. O rascunho escolhe seus tokens com uma cópia do amostrador e dos números aleatórios da requisição, então a maioria dos palpites ainda acerta: o Qwen3-0.6B deu 80 tok/s no modo guloso, 59–69 tok/s com temperatura 0.6 e 45 tok/s com 1.0 (BF16: 116–123).
- ⏱️ Os tokens chegam em rajadas de até 12, e os prompts levam cerca de 1.4 vezes o tempo do BF16.
- 🧱 **Escopo:** uma GPU com o megakernel CUDA, modelos densos, no servidor também com `--parallel`. Todo o resto para com um erro: `--hz`, `--kvz`, `--offload`, `--gpus`, `--variant`, `--spec`, `--mtp`, `--dflash`, `--profile` e Qwen4 MoE (nele, `--expert-cache` lê menos via PCIe).

<a id="smaller-still---bit-split-grid"></a>

### 🔬 Menor ainda: `--bit-split grid`

O `--bit-split grid` mantém na VRAM **cerca de 34 % do tamanho BF16** em vez de 44 %, e o `grid-small`, 30–31 %. Os dois decodificam mais devagar que `--bit-split 3` e ocupam mais RAM do host, então use-os quando o padrão não couber.

- **Na VRAM:** cada peso arredondado para baixo em uma grade com um passo por linha, uma potência de dois próxima de 0.12 (`grid`) ou 0.18 (`grid-small`) do RMS da linha. Os bits altos da posição na grade são codificados com Huffman; os 2 mais baixos são guardados como estão.
- **Na RAM do host:** o que a grade deixa de fora. Poucos bits para pesos grandes, até 10 para os quase nulos, 5.7 (`grid`) ou 6.1 (`grid-small`) bits por peso em média. Juntos, devolvem qualquer padrão BF16, inclusive zeros, subnormais, Inf e NaN.
- **A verificação é a mesma:** a GPU restaura os pesos BF16 exatos bloco a bloco, e são eles que decidem cada token.

> [!IMPORTANT]
> Isso não comprime melhor, apenas move mais bits para a RAM do host. VRAM e RAM juntas guardam cerca de 70 % do tamanho BF16, um pouco mais do que o `--hz` mantém só na VRAM.

Medido no mesmo notebook, todos os modos intercalados, média de 3 prompts. A RAM do host fica travada em páginas durante toda a execução.

**Qwen3-0.6B**, 160 tokens:

| Modo | Pesos na VRAM | VRAM de pico | RAM do host | Decodificação | Rascunhos aceitos | Carregamento |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1136.8 MiB | 1766 MiB | – | 121.0 tok/s | – | 1.2 s |
| `--bit-split 3` | 501.6 MiB (44.1 %) | 1222 MiB | 284 MiB | 76.2 tok/s | 79 % | 1.7 s |
| **`--bit-split grid`** | **386.5 MiB (34.0 %)** | **1126 MiB** | **403 MiB** | **64.8 tok/s** | 79 % | 3.0 s |
| `--bit-split grid-small` | 353.8 MiB (31.1 %) | 1094 MiB | 435 MiB | 58.1 tok/s | 68 % | 3.4 s |
| `--hz --offload 14` | 495.3 MiB | 1158 MiB | 291 MiB | 30.5 tok/s | – | 1.5 s |
| `--hz --offload 17` | 433.1 MiB | 1094 MiB | 353 MiB | 25.7 tok/s | – | 1.6 s |

**Gemma 4 E2B**, 96 tokens, `--ctx 1024`:

| Modo | Pesos na VRAM | VRAM de pico | RAM do host | Decodificação | Rascunhos aceitos | Carregamento |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--hz` | 2982.4 MiB | 3374 MiB | – | 41.1 tok/s | – | 11.7 s |
| `--bit-split 3` | 1895.4 MiB (43.2 %) | 2346 MiB | 1087 MiB | 25.6 tok/s | 96 % | 8.3 s |
| **`--bit-split grid`** | **1471.0 MiB (33.6 %)** | **1930 MiB** | **1527 MiB** | **21.1 tok/s** | 92 % | 13.4 s |
| `--bit-split grid-small` | 1316.0 MiB (30.0 %) | 1770 MiB | 1690 MiB | 19.9 tok/s | 86 % | 13.8 s |
| `--hz --offload 10` | 2145.3 MiB | 2704 MiB | 837 MiB | 9.4 tok/s | – | 11.8 s |

**Gemma 4 E4B**, 96 tokens, `--ctx 1024`, pesos de 8859 MiB em BF16, mais que o dobro da memória da placa:

| Modo | Pesos na VRAM | VRAM de pico | RAM do host | Decodificação | Rascunhos aceitos | Carregamento |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--bit-split 3` | não cabe | – | – | – | – | – |
| **`--bit-split grid`** | **3001.5 MiB (33.9 %)** | **3439 MiB** | **3100 MiB** | **10.4 tok/s** | 83 % | 23.9 s |
| `--bit-split grid-small` | 2671.3 MiB (30.2 %) | 3215 MiB | 3397 MiB | 9.4 tok/s | 72 % | 23.7 s |

**Como ler os números**

- 💾 Contra `--bit-split 3`, o `grid` economiza 96 MiB de VRAM de pico no Qwen3-0.6B e 416 MiB no Gemma 4 E2B, por 15–18 % da velocidade.
- 💎 **8.7 GiB de pesos BF16 em uma placa de 4 GB.** O Gemma 4 E4B decodifica a 10.0–11.1 tok/s com `grid`. O `grid-small` economiza 224 MiB de VRAM de pico, mas erra mais rascunhos: 8.4–11.3 tok/s. Os dois deram o mesmo texto nos três prompts; não houve execução BF16 para comparar, já que não cabe.
- 🚀 Contra `--offload` via PCIe, é mais que duas vezes mais rápido com menos VRAM.
- 📏 Os tamanhos dos pesos do Gemma 4 incluem suas pequenas matrizes por camada, que as linhas `--hz` e `--offload` da tabela anterior acima deixam de fora (58 MiB com `--hz`).
- ⏱️ **Para onde vai o tempo:** uma verificação do Qwen3-0.6B copia 40 % mais dados via PCIe do que com `--bit-split 3` e leva o dobro do tempo para restaurar os pesos: 29 em vez de 14 ms, cerca de 40 GB de BF16 por segundo. No Gemma 4 E2B são 99 em vez de 58 ms.
- 📈 **RAM durante o carregamento:** o processo teve pico de 1.2 GiB para o Qwen3-0.6B, 3.2 GiB para o Gemma 4 E2B e 5.6 GiB para o Gemma 4 E4B (`grid`), sem contar o arquivo do modelo mapeado.
- 🧮 **Buffers de verificação:** 117 MiB de VRAM para o Qwen3-0.6B, 136 MiB para o Gemma 4 E2B, 187 MiB para o Gemma 4 E4B, incluídos no pico.

<a id="kv-rings"></a>

### 🛟 Contextos mais longos: anéis KV

Camadas com atenção de janela deslizante só leem os últimos tokens (512 no Gemma 4 E4B). No CUDA, o cache KV delas é um anel: guarda a janela e um bloco de prompt, seja qual for o `--ctx`. Fica ligado por padrão, com qualquer formato de pesos, para modelos Gemma 4, Muse Glimmer, LFM3 e Mistral com janela.

**Gemma 4 E4B**, `--bit-split`, RTX 3050 4 GB:

| `--ctx` | Cache KV, inteiro | Cache KV, anéis | VRAM de pico com anéis |
| ---: | ---: | ---: | ---: |
| 4096 | 224 MiB | **96.5 MiB** | 3439 MiB (`grid`) |
| 8192 | 448 MiB, não cabe | **170.5 MiB** | 3503 MiB (`grid`) |
| 20480 | 1120 MiB, não cabe | **362.5 MiB** | 3681 MiB (`grid`) |
| 36864 | 2016 MiB, não cabe | **618.5 MiB** | 3631 MiB (`grid-small`) |

**Como ler os números**

- 🎯 **Mesma saída.** Tokens e logits são idênticos bit a bit aos do cache inteiro com o mesmo tamanho de bloco de prompt (`AMAF_PREFILL_T`), conferido no E4B além do fim do anel e em modelos sintéticos das quatro famílias.
- 🚀 **Mesma velocidade:** o Gemma 4 E2B `--hz` decodifica a 37.1 tok/s com anéis e a 37.0 sem.
- 🐢 **Prompts longos são lentos quando a VRAM está quase cheia.** O bloco de prompt encolhe com a VRAM livre, e o `--bit-split` copia os pesos uma vez por bloco: o E4B com `grid` lê um prompt a 124 tok/s com `--ctx 4096` e blocos de no máximo 64, e a 33 tok/s com blocos de 16. As linhas de 20480 e 36864 foram executadas com um prompt curto: mostram que o contexto cabe, não a velocidade de preenchê-lo.
- 🗜️ **O `--kvz` desliga os anéis.** Ele mantém o contexto inteiro comprimido, o que ocupa mais VRAM que os anéis nesses modelos quando o contexto é muito maior que a janela.
- 🔧 `AMAF_KV_RING=0` traz de volta os caches inteiros. Os anéis não são usados com `--gpus`, Vulkan ou Metal.

<a id="bit-split-recurrent"></a>

### 🔁 Modelos recorrentes e em loop

O `--bit-split` também roda LFM3, Qwen3.5, Nanbeige, SenseNova-Loop e Dory 2.0. Um rascunho altera os estados recorrentes do LFM3, Qwen3.5, SenseNova-Loop e Dory 2.0, então o AmaFloat guarda uma cópia de antes do rascunho e, decidida a verificação, repete só os tokens aceitos. Modelos em loop leem a mesma matriz em cada passagem, e uma verificação copia os bits baixos dela via PCIe a cada vez.

Média de 3 prompts, 160 tokens, `--ctx 1024`. **RTX 3050 Laptop 4 GB:**

| Modelo | Modo | Pesos na VRAM | VRAM de pico | RAM do host | Decodificação | Rascunhos aceitos |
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

| Modelo | Modo | Pesos na VRAM | VRAM de pico | RAM do host | Decodificação | Rascunhos aceitos |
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

**Como ler os números**

- 🎯 **Idêntico bit a bit:** 96 tokens gulosos do primeiro prompt e todos os seus logits coincidem com a execução BF16 em todos os modelos e nos dois modos. O SenseNova-Loop foi comparado com `--hz`, já que seus pesos BF16 não cabem em uma T4.
- 💾 **Você ganha VRAM e paga com velocidade.** A decodificação roda a 37–68 % da velocidade do BF16. A maior parte do tempo vai para os rascunhos, não para o PCIe: 57 % de uma rodada para o LFM3-1.7B na RTX 3050, cerca de 65 % para o Dory 2.0 e o Nanbeige na T4.
- 🧮 **Os buffers de verificação**, com as cópias dos estados, ocupam 106–151 MiB nos modelos da 3050, 198–225 MiB no Dory 2.0 e no Nanbeige e 424–466 MiB no SenseNova-Loop. Estão incluídos no pico.

<a id="several-gpus"></a>

## 🔗 Dividir um modelo entre GPUs CUDA: `--gpus`

O `--gpus` roda um modelo em várias placas NVIDIA, para modelos maiores que qualquer uma delas.

```bash
target/release/amafloat run Qwen/Qwen3-0.6B --gpus 0,1
target/release/amafloat benchmark Qwen/Qwen3-0.6B --gpus 0,1 --gpu-layers 10,18
```

As mesmas opções funcionam com `serve`, `amafloat-run` e `amafloat-serve`. Liste pelo menos dois números CUDA distintos na ordem de execução, relativos a `CUDA_VISIBLE_DEVICES`. Por padrão, o motor divide igualmente as camadas consecutivas. Para placas desiguais, informe uma contagem positiva de camadas por GPU, somando o total de camadas do modelo. A primeira GPU guarda o embedding e os pesos de saída compartilhados. Uma cabeça de saída não compartilhada fica na última GPU, a menos que o MTP precise dela na primeira. Cada placa também precisa de espaço para seu próprio cache e área temporária.

Os estágios rodam em ordem para cada token. Isso aumenta a capacidade e pode acrescentar latência de transferência. Use `AMAF_GPU_HOST_COPY=1` para passar as transferências pela RAM do host. Para uma comparação bit a bit com uma única GPU, defina `AMAF_PREFILL=0` nas duas execuções e use GPUs iguais. Veja o [notebook do Kaggle](../../../notebooks/amafloat_kaggle.ipynb) para uma comparação de traces.

O pipeline CUDA aceita pesos BF16 e `--hz` com `--kvz` opcional para modelos tipo Llama, Qwen3.5, SenseNova-Loop, LFM3, Muse Glimmer, Gemma 4 e Qwen4 MoE.

- 💎 **Gemma 4:** as linhas KV compartilhadas atravessam de uma GPU a outra quando necessário. Com `--kvz`, a divisão automática mantém as camadas compartilhadas e suas fontes KV na última GPU. Uma divisão manual precisa fazer o mesmo.
- 🔁 **Modelos em loop**, como Nanbeige e SenseNova-Loop: conte cada camada física uma única vez em `--gpu-layers`. Cada passagem reutiliza os pesos e tem seu próprio estado KV. O Dory 2.0 roda em uma única GPU.
- 🧩 **Qwen4 MoE:** `--expert-vram` e `--reserve` valem por GPU. Cada estágio gerencia seus próprios especialistas e cache.

**Decodificação especulativa.** Use `--spec` com os executáveis do motor para decodificação especulativa com busca no prompt. Por exemplo:

```bash
target/release/amafloat-run --model /path/to/model --gpus 0,1 --hz --spec
```

Modelos Qwen3.5 e SenseNova-Loop com pesos MTP podem usar `--mtp`. Modelos pre-norm tipo Llama compatíveis, além de Muse Glimmer e Qwen4 (uma GPU), podem usar `--dflash /path/to/draft` (CUDA ou `--backend vulkan`; não Metal). Os dois métodos de rascunho usam a primeira GPU e exigem `--kvz` desligado. O Gemma 4 tem um modelo de rascunho próprio: `--assistant /path/to/gemma-4-E2B-it-assistant` (CUDA, uma GPU; BF16 ou `--hz`). Em várias GPUs, modelos em loop e MTP processam os prompts token a token.

A execução em várias GPUs não inclui pesos de 8 bits, perfil por operação nem `--no-mega`.

<details>
<summary><b>Testes para colaboradores</b></summary>

Para conferir a verificação especulativa e a reversão a partir de um checkout com CUDA, rode os testes sintéticos do Gemma 4 e dos modelos em loop. Eles usam os dispositivos CUDA 0 e 1 quando disponíveis. Com uma única GPU, exercitam os dois estágios no mesmo dispositivo, então confira os números impressos.

```bash
AMAF_PREFILL=0 cargo test --release -p amafloat-engine --lib split_ -- \
  --ignored --nocapture --test-threads=1 --skip split_logits --skip split_qwen4
```

Para o Qwen4 MoE, defina `AMAF_TEST_MODEL` com o caminho absoluto de um checkpoint BF16 pequeno e rode `cargo test --release -p amafloat-engine --lib split_qwen4 -- --ignored --nocapture` com `AMAF_PREFILL=0`. O modelo de referência precisa caber em uma GPU com offload de especialistas.

</details>

---

# 🗜️ Parte 3 · Trabalhe com arquivos

<a id="codec-commands"></a>

## 📦 Comandos do codec

Estes comandos trabalham diretamente com arquivos locais e não precisam de GPU. `compress`, `decompress`, `check` e `info` também aceitam um diretório de fragmentos.

```bash
amafloat analyze model.safetensors
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat info model.amaf
amafloat check model.amaf
amafloat decompress model.amaf restored.safetensors
```

> [!TIP]
> Guarde o original até o `verify` passar.

O `verify` compara com o original. O `check` decodifica o arquivo e confere os checksums dos tensores, se houver. Use `amafloat bench model.safetensors` para a comparação de GEMV na CPU.

Para um modelo que é uma pequena edição de outro, `--base` guarda só a diferença (arquivos únicos; a base é necessária para decodificar):

```bash
amafloat compress --base base.safetensors derived.safetensors derived.amaf
amafloat verify derived.safetensors derived.amaf --base base.safetensors
amafloat decompress derived.amaf restored.safetensors --base base.safetensors
```

<a id="pattern-scan"></a>

## 🔎 Busca de padrões

O `amafloat scan` procura estrutura que a codificação sem perdas possa aproveitar em modelos `.gguf`, `.safetensors` e `.amaf`, e conta em bytes a economia líquida de VRAM. Ele nunca altera o modelo.

```bash
amafloat scan model.gguf                  # or .amaf, .safetensors, or a directory of shards
amafloat scan a.gguf b/ --json scan.json  # several models, JSON report
amafloat scan model.gguf --codecs-only    # just the implemented lossless codecs
cargo run --release -p amafloat-cli --features cuda -- scan model.gguf --gpu   # also check on the GPU
```

`--codecs-only` codifica os pesos, decodifica e conta a economia, sem a busca estatística. Um `scan` comum faz o mesmo e ainda procura padrões que possam servir a codecs futuros.

A referência de VRAM segue o valor efetivo de `tie_word_embeddings` do `config.json` ao lado, com os mesmos padrões do motor. Sem esses metadados, cada tensor armazenado conta separadamente. Bytes iguais de embedding e cabeça de saída são outra oportunidade de deduplicação em disco; a igualdade por si só não implica VRAM compartilhada. O relatório JSON registra essa suposição em `detectorConfig.allocationPolicy`.

| Status | O que significa |
| :--- | :--- |
| `encoded` | Cada tensor foi codificado e decodificado bit a bit na CPU |
| `measured` | Com `--gpu`: também decodificado e comparado na GPU, e o contador de memória livre do driver mostra pelo menos 90 % da economia calculada em uma amostra de até 1 GiB |
| `potential` | Estrutura com economia estimada e ainda sem codec: listada à parte, nunca somada ao total de VRAM |
| `disk` | Economiza só tamanho de arquivo, por exemplo guardando uma vez os bytes iguais de embedding e `lm_head`; o compartilhamento em execução é determinado à parte |

> [!NOTE]
> Esta é uma ferramenta de pesquisa: nenhum runtime usa esses codecs para inferência ainda, e uma representação menor pode demorar mais para decodificar.

### 🧩 Codecs que contam no total de VRAM

| Codec | O que faz |
| :--- | :--- |
| `shared_dict` | Um dicionário comum para tensores F32 com o mesmo papel em camadas diferentes |
| `block_huffman` | Tabelas Huffman compartilhadas entre tensores do mesmo tipo |
| `block_rans` | Sistemas numéricos assimétricos por faixas (rANS) com um contexto por grupo de pesos |
| `lo_given_hi` | Os cinco bits superiores de cada byte baixo sem compressão de um tensor BF16 `.amaf`, com uma tabela escolhida pelo byte alto |

### 🔭 Padrões relatados como potenciais

| Padrão | O que procura |
| :--- | :--- |
| `row_formula` | Linhas ou colunas que são uma soma ponderada curta de outras, como a mesma dimensão nas duas cabeças de consulta de um grupo GQA. Medido em posições não usadas no ajuste da fórmula, descontados os coeficientes. Por causa disso, varrer um modelo de 0.6B leva cerca de três minutos |
| `head_pair` | A mesma estrutura conferida diretamente: na atenção de consultas agrupadas, as cabeças `2i` e `2i+1` têm linhas de `q_proj` e colunas de `o_proj` parecidas, então só se guarda uma escala por linha e nenhum índice |
| `prev_layer` | Cada tensor a partir do mesmo tensor uma camada abaixo (`a · previous + b`), contando só o que isso economiza além de prever pela média: os pesos de LayerNorm acompanham uns aos outros |
| `neuron_link` | Matrizes MLP casadas neurônio a neurônio (linha `i` de `gate_proj` e `up_proj`, coluna `i` de `down_proj`), com cada vetor previsto a partir dos decodificados antes dele |

Em tensores de ponto flutuante (safetensors e GGUF), tensores GGUF quantizados e as seções armazenadas dos tensores `.amaf`, a varredura também roda os detectores do AmaBits e compara os tensores entre si (duplicatas, pares correlacionados, faixas de linhas parecidas). IDs e contagens de bytes coincidem com a varredura profunda do AmaBits. O `row_formula` não vem do AmaBits.

<details>
<summary><b>Por dentro: detalhes dos codecs e o que os números incluem</b></summary>

- O **`block_huffman`** compara tabelas Huffman de comprimento limitado, de tamanhos diferentes, com armazenamento de largura fixa para cada campo. O Q2_K codifica o mínimo do superbloco separado da escala. O Q4_K e o Q5_K codificam pares adjacentes usando o ponto zero derivado das escalas e mínimos de cada grupo. As subescalas do Q3_K e os pesos do Q6_K são remontados a partir de planos de bits divididos e codificados em pares. Em BF16 e F16 não empacotados, quatro bits do byte alto escolhem uma tabela para o byte baixo.
- **`block_huffman` em TQ1_0:** em blocos canônicos com número fixo de zeros, ele ordena as posições dos zeros sobre todos os 256 trits de uma vez. Com 84 zeros, dois blocos usam 803 bits incluindo os sinais, mais as escalas. Cada fluxo recomeça com uma escala FP16 codificada de forma independente e guarda as seguintes como diferenças de seus padrões de bits.
- **`block_rans`:** para Q4_0, Q5_0, Q8_0, Q4_K e Q5_K ele registra a posição do primeiro código extremo em cada grupo de 32 pesos, com um caso explícito para grupos sem nenhum. As posições antes e depois dele usam distribuições diferentes. O Q6_K usa a escala de seu sub-bloco. Para BF16, F16, I8 e FP8, o codificador classifica grupos de 256 valores pela magnitude média e guarda a classe no fluxo.
- **Um resultado por tipo.** Onde os dois codecs de bloco rodam, a varredura verifica ambos e conta só o menor. A GPU decodifica o codec escolhido para cada tipo.
- **Tudo é contado.** As métricas JSON `huffmanBytes` e `ransBytes` incluem tabelas, deslocamentos, alinhamento e preenchimento. O comprimento do fluxo é de 16 blocos para Q2_K e Q3_K, 32 de Q4_K a Q6_K, 128 para as outras quantizações compatíveis e 2048 valores para escalares. Os blocos de dados têm no máximo 32 MiB. Todos os tipos de bloco compartilham uma janela de decodificação de até 8 MiB, incluída em `summary.vramNetBytes` e `summary.vramNetPct`. A amostra na GPU mede os buffers armazenados separadamente da janela.
- **Nada contado duas vezes.** Tensores F32 que só contêm valores BF16 ou FP16 ficam fora do `shared_dict`: o AmaFloat já os guarda como pesos de 16 bits. Tensores idênticos são guardados uma única vez pelo `compress`. Outros dtypes são ignorados.

</details>

---

# 🛠️ Parte 4 · Compile e corrija

<a id="source-builds"></a>

## 🔨 Compilar a partir do código

### 🌋 Vulkan

Instale o Rust e o `glslc` e rode estes comandos na raiz do repositório.

```bash
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan --bin amafloat --bin amafloat-run --bin amafloat-serve
target/release/amafloat doctor
```

### ⚡ Megakernel CUDA

Instale o toolkit CUDA e um driver compatível com a versão dele. Veja as [instruções de build com CUDA](serving.md#2-build), incluindo a configuração do Windows e o build separado para [GTX 10xx / P100](older-gpus.md). Compile a CLI e o motor com as features padrão.

```bash
cargo build --release -p amafloat-cli -p amafloat-engine
target/release/amafloat run ./models/my-model
```

### 🦀 mistral.rs

A [integração com o mistral.rs](README.md#mistralrs), que é separada, usa seu próprio executável. No workspace de integração `mistral.rs-amafloat`, compile com CUDA e sem Flash Attention.

```bash
cargo build --release -p mistralrs-cli --bin mistralrs --features cuda
./target/release/mistralrs run --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
./target/release/mistralrs run --cpu --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
```

<a id="troubleshooting"></a>

## 🩹 Solução de problemas

| Sintoma | Solução |
| :--- | :--- |
| **No matching distribution** | Confira o sistema operacional e a arquitetura da CPU. No Linux, `ldd --version` mostra a versão da glibc. Para outros ambientes, [compile a partir do código](#source-builds) |
| **GPU check failed** | Rode `amafloat doctor` e confira o driver Vulkan. Os wheels do PyPI usam Vulkan até em GPUs NVIDIA. O `--backend` só pode escolher um backend compilado no motor instalado |
| **Memória insuficiente** | Tente `amafloat run owner/model --ctx 1024` ou um modelo menor. Com um build CUDA, veja a [Parte 2](#fit-a-bigger-model) |
| **Contexto cheio** | Use `/clear`, ou aumente o `--ctx` se a memória permitir. A mesma opção funciona com `serve` e `benchmark` |
| **Executável ausente** | Mantenha os três executáveis juntos. Em uma instalação via pip, ative o ambiente em que instalou o pacote |

Outro problema? [Abra uma issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose) com a saída completa.

---

⬅️ [Visão geral](README.md) · [🌐 Todos os idiomas](../README.md) · [Servidor](serving.md) ➡️
