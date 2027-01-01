🌐 [English](../../../docs/serving.md) · [Русский](../ru/serving.md) · [简体中文](../zh-CN/serving.md) · [日本語](../ja/serving.md) · [한국어](../ko/serving.md) · [Español](../es/serving.md) · **Português (Brasil)** · [Français](../fr/serving.md) · [Deutsch](../de/serving.md) · [Italiano](../it/serving.md) · [Türkçe](../tr/serving.md)

[Visão geral](README.md) · [Linha de comando](cli.md) · **Servidor** · [Difusão](diffusion.md) · [ComfyUI](comfyui.md) · [GPUs antigas](older-gpus.md) · [Quantização oculta](hidden-quantization.md) · [Qualquer largura de bits e 8 bits](varbit-and-8bit.md) · [Benchmarks de modelos](model-benchmarks.md) · [Benchmarks da comunidade](community-benchmarks.md)

> Esta página é uma tradução. Se houver diferença em relação ao [original em inglês](../../serving.md), vale o original.

---

# 🛰️ Servir modelos AmaFloat pelas APIs da OpenAI, do Ollama e da Anthropic

O `amafloat-serve` roda um modelo no motor AmaFloat (megakernel CUDA, Vulkan ou Metal) e o serve por HTTP com três APIs ao mesmo tempo: OpenAI (`/v1/chat/completions`), Ollama (`/api/chat`) e Anthropic (`/v1/messages`). Qualquer cliente que fale uma delas pode usá-lo: Unsloth Studio, Open WebUI, os pacotes Python `openai`, `ollama` e `anthropic`, `curl` e outros.

> [!NOTE]
> Os pesos ficam comprimidos sem perdas na VRAM (`--hz`). As saídas são iguais às do BF16 bit a bit, com cerca de 2/3 da memória.

- 📋 [1. Requisitos](#1-requirements)
- 🔨 [2. Compilar](#2-build)
- 📥 [3. Obter um modelo](#3-get-a-model)
- 🚀 [4. Iniciar o servidor](#4-start-the-server)
- ✅ [5. Conferir se funciona](#5-check-that-it-works)
- 🦥 [6. Conectar o Unsloth Studio](#6-connect-unsloth-studio)
- 🔌 [7. Outros clientes](#7-other-clients)
- 🌐 [8. Acesso de outra máquina](#8-access-from-another-machine)
- 📖 [9. Referência da API](#9-api-reference)
- ⚠️ [10. Limitações](#10-limitations)
- 🛠️ [11. Solução de problemas](#11-troubleshooting)

<a id="1-requirements"></a>

## 📋 1. Requisitos

**Caminho mais rápido (sem toolkit CUDA nem Rust):** instale o pacote do PyPI (`pip install amafloat`) ou baixe um ZIP em [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) (Windows x64 e Linux x86-64 glibc 2.39+, driver Vulkan 1.2 em AMD / Intel / NVIDIA, mais `curl`) e rode `amafloat serve owner/model`; veja [o guia da CLI](cli.md).

**Para compilar a partir do código** (necessário para o megakernel CUDA, `--mtp` ou Metal no macOS):

- **CUDA (NVIDIA):** Turing ou mais recente (`sm_75+`: T4, RTX 20xx–50xx, A10, A100, L4, H100, ...), toolkit CUDA (12.x ou 13.x) com driver correspondente (`nvidia-smi`), Linux ou Windows. GTX 10xx e P100: veja [GPUs NVIDIA antigas](older-gpus.md).
- **Vulkan (AMD / Intel / NVIDIA):** driver Vulkan 1.2 e `glslc` (shaderc / Vulkan SDK).
- **Metal (Apple Silicon):** macOS com Metal 3, `glslc` e `spirv-cross` (`brew install shaderc spirv-cross`; ainda não executado em hardware da Apple).
- **Só CPU / Mock:** nenhum toolkit de GPU necessário (`--no-default-features`).
- **Rust:** instale com o [rustup](https://rustup.rs).

<a id="2-build"></a>

## 🔨 2. Compilar

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
cargo build --release -p amafloat-cli -p amafloat-engine                                              # CUDA (default)
# Or without CUDA:
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan  # Vulkan
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/metal   # Metal (macOS)
```

Isto gera três executáveis em `target/release/`:

| Executável | Finalidade |
| :--- | :--- |
| `amafloat` | Conversar, baixar modelos, iniciar o servidor, comprimir `.safetensors` em `.amaf` ([guia](cli.md)) |
| `amafloat-run` | Rodar um prompt pela linha de comando (velocidade, VRAM, perplexidade) |
| `amafloat-serve` | O servidor (APIs da OpenAI, do Ollama e da Anthropic) |

O toolkit CUDA é detectado automaticamente por `CUDA_ROOT`, `CUDA_PATH`, `CUDA_HOME`, `PATH` ou caminhos padrão (o `.cargo/config.toml` só define `CUDA_COMPUTE_CAP` e `CUDARC_CUDA_VERSION`). No Windows com CUDA 13+, compile a partir de um prompt x64 Native Tools do Visual Studio (`vcvars64.bat`) com `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` (exigido por `candle-kernels`) e adicione `<CUDA>\bin\x64` ao `PATH` se for rodar o `.exe` compilado diretamente, fora do `cargo run`.

**GTX 10xx ou P100?** Elas precisam de um build próprio com CUDA 12: veja [GPUs NVIDIA antigas](older-gpus.md).

O primeiro build demora, principalmente para compilar os kernels CUDA do candle. Em uma máquina de 2 núcleos, leva cerca de 25 minutos.

<a id="3-get-a-model"></a>

## 📥 3. Obter um modelo

**Opção A: um modelo pronto.** A [coleção AmaFloat](https://hf.co/collections/AmaLS367/amafloat) no Hugging Face tem modelos já comprimidos em `.amaf`, com configuração e tokenizador:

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
- `AmaLS367/SenseNova-Loop-9B-AmaFloat` (precisa do AmaFloat 0.3.0)
- `AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat` (precisa do AmaFloat 0.3.0 compilado a partir do código com CUDA)
- `AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat` (cerca de 38 GB de VRAM)
- `AmaLS367/Qwen4-35B-A3B-AmaFloat` (MoE, 76 GB: especialistas que não cabem na VRAM rodam a partir da RAM do host)

Com `--hz` os pesos ocupam cerca de 2/3 do tamanho BF16, mais ou menos 1.35 GB de VRAM por bilhão de parâmetros. Deixe cerca de 1 GB a mais para o cache KV e os buffers. O Qwen4-35B-A3B é a exceção: com todos os especialistas na RAM do host, ocupa 4129 MiB de VRAM mais o contexto CUDA, e a RAM do host guarda os especialistas que não cabem (até 44920 MiB, veja [model-benchmarks.md](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram)).

**Opção B: comprimir um modelo você mesmo.** Baixe o modelo BF16 original e depois comprima os pesos:

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir models/qwen3.5-0.8B
./target/release/amafloat compress models/qwen3.5-0.8B models/qwen3.5-0.8B-amaf
# Optional bit-exact check, one shard at a time:
./target/release/amafloat verify models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors \
    models/qwen3.5-0.8B-amaf/model.safetensors-00001-of-00001.amaf
```

Um diretório é comprimido em um diretório de fragmentos `.amaf`, um por arquivo `.safetensors`. Guarde o diretório original: o servidor lê dele o `config.json`, o `tokenizer.json` e o template de chat.

**Arquiteturas compatíveis:** Qwen3.5, SenseNova-Loop, Qwen4 MoE, Dory 2.0 (só CUDA), Muse Glimmer 1.5 e modelos tipo Llama (Llama, Mistral, Qwen2/2.5, Qwen3, K2 Horizon, Phi-3 / Phi-3.5 / Phi-4-mini, LFM3, Gemma 4, Nanbeige 4.3). Os pesos precisam ser BF16.

<a id="4-start-the-server"></a>

## 🚀 4. Iniciar o servidor

```bash
# Option A (the downloaded directory has both the .amaf files and the config)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat \
    --weights models/Qwen3.5-0.8B-AmaFloat --hz

# Option B (config from the original directory, weights from the compressed one)
./target/release/amafloat-serve --model models/qwen3.5-0.8B \
    --weights models/qwen3.5-0.8B-amaf --hz
```

Quando está pronto, ele imprime:

```
megakernel: 32 blocks, 121 ops, context 8192
load: 4.73s
chat template: tokenizer_config.json
listening on http://127.0.0.1:8080/v1
```

O servidor agora está em `http://127.0.0.1:8080/v1`. Ele imprime uma linha por requisição com a velocidade de prefill e de decodificação.

<a id="options"></a>

### Opções

| Opção | Padrão | Significado |
| :--- | :--- | :--- |
| `--model <dir>` | obrigatório | Diretório com `config.json`, `tokenizer.json` e a configuração do tokenizador |
| `--weights <path>...` | os `*.safetensors` do modelo | Arquivos `.amaf`, ou um diretório de fragmentos `.amaf` |
| `--hz` | desligado | Manter os pesos comprimidos na VRAM (recomendado). Sem ela, os pesos ficam em BF16 na VRAM |
| `--kvz` | desligado | Cache KV comprimido sem perdas (`~0.77–0.81×` da VRAM de KV) em modelos tipo Llama, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer e Qwen4; não no Dory 2.0 |
| `--spec` | desligado | Decodificação especulativa com rascunhos por busca no prompt, para requisições gulosas e com amostragem, saída estruturada e logprobs (megakernel CUDA; Vulkan para modelos tipo Llama só de atenção e Qwen4 sem `--kvz`; a mesma saída que sem ela, com a mesma semente) |
| `--mtp` | desligado | Só Qwen3.5 e SenseNova-Loop (megakernel CUDA, implica `--spec`, não com `--kvz`): rascunho com a cabeça `mtp.*` |
| `--dflash <dir>` | desligado | Modelo de rascunho DFlash 2 (`config.json` + `.amaf` ou `.safetensors`) para alvos tipo Llama, como o Nanbeige 4.3, e Muse Glimmer / Qwen4 em uma GPU (megakernel CUDA ou Vulkan, implica `--spec`, não com `--kvz` / `--mtp`) |
| `--assistant <dir>` | desligado | O assistente Gemma 4 do Google (`google/gemma-4-E2B-it-assistant` / `-E4B-`) como modelo de rascunho do Gemma 4 correspondente (megakernel CUDA em uma GPU, implica `--spec`, não com `--kvz` / `--bit-split` / `--parallel`) |
| `--backend <api>` | `cuda` (se compilado), senão `metal` / `vulkan` | Backend de GPU: `cuda`, `vulkan`, `metal` ou [`opengl`](older-gpus.md#opengl) (Linux, GPUs muito antigas) |
| `--device <n>` | primeira GPU dedicada | Índice do dispositivo Vulkan (na ordem do `gpu-bench list`, ou `AMAF_VK_DEVICE`) |
| `--engine <name>` | `fast` | `fast`, `candle` (referência na CPU com `--cpu`) ou `mock` ([testes de clientes sem GPU](#mock-engine)) |
| `--ctx <n>` | 4096 | Tamanho do contexto (cache KV) para modelos tipo Llama e Qwen4. O Qwen3.5 sempre tem 8192 |
| `--host <addr>` | `127.0.0.1` | Endereço de escuta; `0.0.0.0` para todas as interfaces |
| `--port <n>` | `8080` | Porta |
| `--alias <name>` | nome do diretório | ID do modelo informado por `/v1/models` |
| `--api-key <key>` | nenhum | Exigir `Authorization: Bearer <key>` (ou `x-api-key: <key>`). Repita a opção, ou separe as chaves por vírgulas, para aceitar várias; `AMAFLOAT_API_KEY` também funciona |
| `--cors-origin <url>` | qualquer origem | Origens de navegador permitidas por CORS, p. ex. `http://localhost:3000`; repita para várias |
| `--parallel <n>` | 1 | Requisições geradas ao mesmo tempo (1–4), veja [Como as requisições são processadas](#conversation-cache). Cada uma tem seu próprio cache KV de `--ctx` tokens na VRAM |
| `--max-queue <n>` | 64 | Requisições à espera do modelo além deste número recebem `503` com `Retry-After` (0: sem limite) |
| `--rate-limit <n>` | desligado | Requisições por minuto por IP de cliente; as excedentes recebem `429` com `Retry-After`. `/health` e `/metrics` são isentos |
| `--no-access-log` | desligado | Deixar de imprimir uma linha por requisição HTTP (cliente, método, caminho, status, tempo) |
| `--config <file>` | nenhum | Ler opções de um arquivo TOML ou JSON ([abaixo](#config-file)) |
| `--chat-template-kwargs <json>` | `{}` | Variáveis padrão do template de chat, p. ex. `'{"enable_thinking": true}'` |
| `--reasoning-format <fmt>` | `deepseek` | `deepseek`: o raciocínio vai para `reasoning_content`; `none`: fica em `content` |
| `--cache-slots <n>` | 8 | Conversas anteriores guardadas na RAM do host ([Cache de conversas](#conversation-cache)); 0 desativa |
| `--cache-ram <MiB>` | 4096 | RAM do host para essas conversas |
| `--cachez` | desligado | Comprimi-las sem perdas para cerca de ⅔ da RAM ([Cache de conversas](#conversation-cache)) |
| `--gpus <ids>` | uma GPU | CUDA: dividir as camadas entre várias GPUs, p. ex. `0,1`; `--gpu-layers 10,18` define as camadas por GPU ([detalhes](cli.md#several-gpus)) |
| `--variant <name=path>` | nenhum | LFM3, CUDA: servir cópias editadas do modelo ao lado dele ([Variantes de modelo](#model-variants)) |
| `--offload [N]` | desligado | Modelos densos, CUDA: as últimas N camadas na RAM do host; sem número, tantas quantas não couberem na VRAM ([detalhes](cli.md#models-larger-than-vram)) |
| `--offload-mode <mode>` | `pcie` | `pcie`: a GPU as lê via PCIe; `cpu` / `cpu-hz`: a CPU calcula com pesos BF16 / comprimidos |
| `--bit-split [MODE]` | desligado | Modelos densos (não Qwen4 MoE), CUDA: cerca de 44 % dos pesos BF16 na VRAM (34 % com `grid`), os outros bits na RAM do host, as mesmas respostas do BF16. Não com `--hz` ou `--spec` ([detalhes](cli.md#half-the-vram-for-the-weights---bit-split)) |
| `--expert-vram <MiB>` | VRAM livre | Só Qwen4: VRAM para os especialistas roteados; o resto fica na RAM do host |
| `--expert-cache` | desligado | Só Qwen4: os especialistas mais usados passam para a VRAM de especialistas (×2.6 na decodificação com orçamento de 24 GB). No CUDA cada especialista é guardado uma única vez, na VRAM ou na RAM do host; no Vulkan / Metal a RAM do host guarda todos |
| `--reserve <MiB>` | 1024 | Só Qwen4: VRAM a deixar livre ao alocar os especialistas |
| `--kv-host` | desligado | Só Qwen4: cache KV na RAM do host (contextos longos) |

<a id="model-variants"></a>

### Variantes de modelo

`--variant NAME=PATH` (pode repetir) serve cópias editadas do modelo ao lado dele. `PATH` é um delta `.amaf` (`amafloat compress --base`), pesos comuns (`.amaf` / `.safetensors`) ou um diretório com eles. Tensores iguais aos da base são compartilhados na VRAM.

```bash
amafloat-serve --model models/lfm3-1.7b --hz --variant heretic=heretic.amaf
```

Uma requisição cujo `model` é `heretic` roda com esses pesos; qualquer outro nome roda a base. `/v1/models` e `/api/tags` listam os dois. A troca leva dezenas de milissegundos, e cada modelo mantém suas próprias entradas no cache de conversas. Só LFM3 no megakernel CUDA; não com `--parallel`, `--spec`, `--kvz`, `--mtp`, `--dflash` ou `--gpus`.

<a id="config-file"></a>

### Arquivo de configuração

Todas as opções também podem vir de um arquivo TOML (ou `.json`): as chaves são os nomes longos das opções, e listas repetem a opção. As opções da linha de comando prevalecem sobre o arquivo.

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

### Parar o servidor

`Ctrl-C` ou `SIGTERM` (`systemctl stop`, `docker stop`) deixa de aceitar conexões e permite que as requisições em andamento terminem, inclusive os streams; um segundo `Ctrl-C` encerra na hora.

### Exemplos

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

## ✅ 5. Conferir se funciona

```bash
curl http://127.0.0.1:8080/health
# {"status":"ok"}

curl http://127.0.0.1:8080/v1/models

curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "temperature": 0
}'
```

Adicione `"stream": true` para receber a resposta token a token (Server-Sent Events).

<a id="6-connect-unsloth-studio"></a>

## 🦥 6. Conectar o Unsloth Studio

Testado com o Unsloth Studio 2026.12.5 no Linux.

**1. Instale e inicie o Studio.** Veja a [documentação do Unsloth](https://unsloth.ai/docs/get-started/install/linux) para detalhes.

```bash
curl -fsSL https://unsloth.ai/install.sh | sh
unsloth studio -p 8888
```

Para usar o Studio só para conversar com o AmaFloat, você pode dispensar o PyTorch, que tem vários GB: `curl -fsSL https://unsloth.ai/install.sh | UNSLOTH_NO_TORCH=1 sh`. Nesse caso, o treinamento no Studio não fica disponível.

Abra `http://127.0.0.1:8888` e crie uma senha na primeira execução.

**2. Inicie o `amafloat-serve`** como na [seção 4](#4-start-the-server), na porta 8080 (ou qualquer outra que não seja a do Studio).

**3. Adicione a conexão.**

1. No Studio, abra **Settings** (ícone de engrenagem, embaixo à esquerda) → **Connections**.
2. Em **Add a connection**, escolha **Custom**.
3. Preencha:
   - **Connection name**: `AmaFloat` (qualquer nome).
   - **API type**: `OpenAI Chat Completions` (o padrão).
   - **Base URL**: `http://127.0.0.1:8080/v1`.
   - **API key**: deixe em branco, a menos que tenha iniciado o servidor com `--api-key`.
4. Clique em **Load available models**. O Studio lê `/v1/models` e marca o modelo.
5. Clique em **Add connection**. A conexão aparece como **Connected**.

**4. Converse.** Feche Settings, clique no seletor de modelo na caixa de mensagem (**Select model**), abra a aba **AmaFloat** e escolha o modelo. As configurações de amostragem do Studio (temperature, top-p, top-k, min-p, penalidades, máximo de tokens) são repassadas ao servidor.

Os botões **Search** e **Tools** do Studio usam chamadas de ferramentas, que o servidor aceita para os modelos Qwen, Gemma 4 e Muse Glimmer (veja [Chamadas de ferramentas](#tool-calls)).

<a id="7-other-clients"></a>

## 🔌 7. Outros clientes

Use estas configurações em qualquer cliente compatível com a OpenAI:

| Configuração | Valor |
| :--- | :--- |
| Base URL | `http://127.0.0.1:8080/v1` |
| API key | a chave de `--api-key`; sem `--api-key`, qualquer texto (é ignorado) |
| Modelo | o ID de `/v1/models` (o nome do diretório, ou `--alias`) |

**Clientes testados.** Conferimos todos os clientes abaixo com o `amafloat-serve` em 2026-12-09, com o Qwen3.5-0.8B e os passos descritos aqui:

| Cliente | Versão | O que foi conferido |
| :--- | :--- | :--- |
| Unsloth Studio | 2026.12.5 | Teste de conexão, lista de modelos, chat com histórico, streaming |
| Open WebUI | 0.14.0 (Docker) | Verificação de conexão com chave de API, chat, streaming, títulos de chat e perguntas de acompanhamento |
| SillyTavern | 1.19.1 | Conexão, lista de modelos, chat, streaming |
| LibreChat | 0.8.9 (Docker) | Endpoint personalizado, lista de modelos, chat, títulos de chat |
| Continue | CLI 1.5.47 | Resposta no modo sem interface (`cn -p`) |
| `openai` (Python) | 3.66.0 | `models.list`, chat, streaming |
| LangChain (`langchain-openai`) | 1.8.8 | `invoke`, `stream` |

Outros clientes compatíveis com a OpenAI devem funcionar com as mesmas configurações, mas não os testamos.

### Python (pacote `openai`)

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

O Open WebUI geralmente roda no Docker. Dentro de um contêiner, `127.0.0.1` é o próprio contêiner, então ele precisa de um jeito de chegar ao servidor no host.

**Linux (testado):** rode o contêiner na rede do host. Aí `127.0.0.1` é o host, e o servidor pode continuar escutando só em `127.0.0.1`. A porta do próprio Open WebUI passa para 3000, porque a 8080 está ocupada pelo `amafloat-serve`:

```bash
docker run -d --name open-webui --network host -e PORT=3000 \
    -v open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main
```

Abra `http://127.0.0.1:3000` e então:

1. Abra **Settings** → **Connections** (na seção de administração).
2. Clique em **+** (**Add Connection**) → **OpenAI-Compatible (Chat Completions)**.
3. Defina **URL** como `http://127.0.0.1:8080/v1`. Deixe **Auth** em **Bearer** e informe a chave de API (qualquer texto, se o servidor roda sem `--api-key`).
4. Clique em **Verify Connection**. O Open WebUI mostra "Server connection verified".
5. Clique em **Save**. O modelo aparece no seletor de modelos de um novo chat.

**macOS e Windows (Docker Desktop):** mantenha o `-p 3000:8080` habitual do Open WebUI e use `http://host.docker.internal:8080/v1` como URL. No Linux isso também funciona com `--add-host=host.docker.internal:host-gateway` e o servidor em `--host 0.0.0.0`, a menos que um firewall bloqueie a ponte do Docker. O `ufw` faz isso por padrão. Nesse caso a verificação de conexão expira, então use `--network host` como acima.

### SillyTavern

1. Clique no ícone de tomada (**API Connections**).
2. **API**: **Chat Completion**.
3. **Chat Completion Source**: **Custom (OpenAI-compatible)**.
4. **Custom Endpoint (Base URL)**: `http://127.0.0.1:8080/v1`. Informe a chave de API em **Custom API Key** se o servidor usar uma.
5. Clique em **Connect**. O status muda para **Valid**, e o modelo aparece em **Available Models**.

O SillyTavern envia mensagens de sistema no meio da conversa. Alguns templates de chat, entre eles o do Qwen3.5, só aceitam mensagens de sistema no início. Quando um template rejeita as mensagens, o servidor as move para posições que o template aceita e renderiza o prompt de novo (veja a [seção 9](#9-api-reference)).

### LibreChat

Adicione um endpoint personalizado ao `librechat.yaml`:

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

Reinicie o LibreChat e escolha **AmaFloat** → o modelo no menu de modelos.

A configuração Docker do LibreChat roda a API em um contêiner, então `127.0.0.1` tem o mesmo problema do Open WebUI. Testamos no Linux com o serviço `api` na rede do host, usando este `docker-compose.override.yml`:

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

No Docker Desktop, use `baseURL: 'http://host.docker.internal:8080/v1'` no lugar.

### Continue

Coloque o modelo no `config.yaml` do Continue (`~/.continue/config.yaml`):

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

Testado com a CLI do Continue (`cn -p "..." --config config.yaml`). As extensões para VS Code e JetBrains leem o mesmo `config.yaml`, mas não as testamos. No modo agente, o modelo pode chamar ferramentas se for um dos listados em [Chamadas de ferramentas](#tool-calls).

<a id="8-access-from-another-machine"></a>

## 🌐 8. Acesso de outra máquina

Por padrão, o servidor só aceita conexões da mesma máquina. Você tem duas opções:

- **Túnel SSH** (recomendado): na máquina cliente, rode `ssh -N -L 8080:127.0.0.1:8080 user@gpu-host` e use `http://127.0.0.1:8080/v1` nela.
- **Escutar na rede:** `--host 0.0.0.0 --api-key <secret>`, depois `http://<gpu-host>:8080/v1` com essa chave. O servidor fala HTTP puro. Use só em uma rede confiável, ou coloque um proxy reverso com TLS na frente.

<a id="9-api-reference"></a>

## 📖 9. Referência da API

| Método | Caminho | Descrição |
| :--- | :--- | :--- |
| `GET` | `/health` | `{"status":"ok"}` quando o modelo está carregado |
| `GET` | `/v1/models` | O modelo e suas cópias `--variant`; `meta.n_ctx` é o tamanho do contexto |
| `POST` | `/v1/chat/completions` | Chat; `stream` para SSE |
| `POST` | `/v1/completions` | Completação de texto puro; `stream` para SSE |
| `POST` | `/v1/audio/speech` | Texto para fala, quando o modelo é de voz ([docs](speech.md)) |
| `POST` | `/apply-template` | Retorna `{"prompt": ...}`: o prompt de chat que o modelo veria |
| `POST` | `/tokenize` | `{"content": ..., "with_pieces": bool}` → `{"tokens": [...]}` |
| `POST` | `/detokenize` | `{"tokens": [...]}` → `{"content": ...}` |
| `GET` | `/metrics` | Contadores Prometheus: requisições, tokens, tempo, fila, cache |
| `POST` | `/v1/messages` | API Messages da Anthropic ([abaixo](#anthropic-api)) |
| `POST` | `/v1/messages/count_tokens` | Anthropic: tamanho do prompt |
| `GET` / `POST` | `/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `/api/chat`, `/api/generate` | API do Ollama ([abaixo](#ollama-api)) |

**Campos de requisição aceitos (OpenAI):** `messages`, `prompt`, `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `stop` (uma string ou uma lista), `stream`, `stream_options.include_usage`, `chat_template_kwargs`, `tools`, `tool_choice`, `response_format`, `n` (até 16), `logprobs`, `top_logprobs` (até 20), `logit_bias`, `echo` (`/v1/completions`), e dois campos que não são da OpenAI: `json_schema` (um esquema, como no llama.cpp) e `grammar` (uma [gramática Lark](https://github.com/guidance-ai/llguidance/blob/main/docs/syntax.md) no dialeto do llguidance). Outros campos são ignorados.

- **`n`:** as opções são geradas uma após a outra, com as sementes `seed`, `seed + 1`, ... O prompt é processado uma única vez.
- **`logprobs`:** logaritmos das probabilidades da distribuição do próprio modelo (antes das configurações de amostragem, do `logit_bias` e das restrições). `/v1/completions` aceita `logprobs: <k>` como na API antiga.
- **`echo`** (`/v1/completions`): o texto começa com o prompt. Com `logprobs`, os tokens do prompt também recebem logaritmos de probabilidade (o primeiro, `null`), e `max_tokens: 0` retorna só isso: um medidor de perplexidade. O prompt é então alimentado um token por vez a partir de um cache vazio, como em `amafloat-run --ppl`, e os dois dão a mesma perplexidade (Qwen3-0.6B `--hz`, WikiText-2 `wiki.test.raw`, 1023 tokens: `12.5496` nos dois casos).
- **`logit_bias`:** `{"<token id>": bias}`, somado aos logits; `-100` proíbe um token. `/tokenize` fornece os IDs.

- **Os padrões de amostragem** vêm do `generation_config.json` do modelo. `temperature: 0` é decodificação gulosa.
- **`max_tokens`** tem como padrão o restante do contexto no chat, e 16 em `/v1/completions` (como na API da OpenAI).
- **Template de chat:** o template Jinja do próprio modelo (`chat_template.jinja`, ou `chat_template` em `tokenizer_config.json`), renderizado como o `transformers` faz. Modelos sem template recebem ChatML ou Llama 3, conforme seus tokens especiais.
- **Modelos com raciocínio** (Qwen3, Qwen3.5, Qwen4) seguem o padrão do template: o raciocínio fica desligado no Qwen3.5 e ligado no Qwen3. Ligue ou desligue por requisição com `"chat_template_kwargs": {"enable_thinking": true}`. O texto do raciocínio volta em `reasoning_content`, separado de `content`, a menos que o servidor rode com `--reasoning-format none`.
- **O conteúdo da mensagem** pode ser uma string ou uma lista de partes `{"type": "text"}`. O papel `developer` é tratado como `system`.
- **Templates rígidos:** se o template de chat rejeita as mensagens, o servidor as reorganiza e renderiza o prompt de novo. As mensagens de sistema iniciais viram uma só, as posteriores viram mensagens de usuário, e mensagens seguidas do mesmo papel são unidas. Se não sobrar nenhuma mensagem de usuário, a de sistema vira a de usuário. Só se isso também falhar a requisição recebe o erro do template (400).
- **`finish_reason`** é `stop` (fim da sequência, uma string de parada ou o fim de uma gramática), `length` (`max_tokens` atingido ou contexto cheio) ou `tool_calls`.
- **Os erros** usam o formato da OpenAI: `{"error": {"message": ..., "type": "invalid_request_error", "code": 400}}`.

<a id="tool-calls"></a>

### 🧰 Chamadas de ferramentas

Uma requisição com `tools` as recebe no prompt, escritas pelo template de chat do modelo. Quando o modelo chama uma ferramenta, a resposta traz `tool_calls` no formato da OpenAI e `finish_reason: "tool_calls"`. Devolva o resultado como uma mensagem `tool`, como na API da OpenAI.

| Formato da chamada | Modelos |
| :--- | :--- |
| `<tool_call>{"name": ..., "arguments": ...}</tool_call>` | Qwen2.5, Qwen3 |
| `<tool_call><function=...><parameter=...>` | Qwen3.5, Qwen4 |
| `<\|tool_call>call:name{...}<tool_call\|>` | Gemma 4 |
| `<atem:function_calls><atem:invoke name="...">` | Muse Glimmer 1.5 |

- **Streaming:** o texto antes de uma chamada é transmitido normalmente. A chamada em si chega em um único bloco quando o modelo a termina, com a string `arguments` completa.
- **`tool_choice`:** `"auto"` (o padrão) deixa o modelo decidir; uma chamada malformada volta então como `content` comum. `"required"` ou `{"type": "function", "function": {"name": ...}}` obriga a resposta a ser uma chamada, por meio de uma gramática: no formato JSON os argumentos seguem o esquema da ferramenta; nos outros formatos a gramática fixa o nome da função e a estrutura da chamada, não os tipos dos argumentos. `"none"` deixa as ferramentas fora do prompt.
- Outros modelos (SmolLM2, LFM3 sem template de chat, ...) só recebem as ferramentas no prompt se o template as aceitar, e suas chamadas voltam como texto.

> [!TIP]
> Testado com Qwen3-0.6B, Qwen3.5-0.8B e Gemma 4 E2B: uma chamada, o resultado da ferramenta e a resposta final, com e sem streaming.

<a id="structured-output"></a>

### 🧩 Saída estruturada

`response_format` faz a resposta ser JSON válido:

```json
{"response_format": {"type": "json_object"}}
{"response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {
  "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
  "required": ["name", "age"]}}}}
```

O servidor mascara todo token que o esquema não permite ([llguidance](https://github.com/guidance-ai/llguidance)). Um modelo com raciocínio pensa primeiro; a restrição começa depois de `</think>`. O mesmo vale para `/v1/completions`, para o `format` do Ollama e para o campo `grammar`.

> [!TIP]
> Diga também os campos ao modelo no prompt. A máscara só remove tokens: um modelo que quer adicionar um campo proibido pelo esquema continua escolhendo entre o que sobra (por exemplo, mais dígitos de um número).

<a id="ollama-api"></a>

### 🦙 API do Ollama

Clientes que só falam Ollama se conectam a `http://127.0.0.1:8080` (sem `/v1`). `/api/chat` e `/api/generate` transmitem NDJSON por padrão, como o Ollama; `"stream": false` retorna um único objeto. Compatíveis: `messages` (com `tool_calls`, `tool_name`, `thinking`), `tools`, `format` (`"json"` ou um esquema), `think`, `system`, `raw` e, em `options`: `temperature`, `top_p`, `top_k`, `min_p`, `num_predict`, `stop`, `seed`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`. `/api/tags`, `/api/ps` e `/api/show` descrevem o modelo carregado. O campo `model` de uma requisição só importa com [`--variant`](#model-variants); qualquer outro nome roda o modelo carregado.

```bash
curl http://127.0.0.1:8080/api/chat -d '{"model": "x", "stream": false,
  "messages": [{"role": "user", "content": "Hi!"}]}'
```

<a id="anthropic-api"></a>

### 🅰️ API da Anthropic

`POST /v1/messages` aceita requisições Messages da Anthropic: `system`, `messages` com blocos de texto, `tool_use`, `tool_result` e `thinking`, `tools` (`input_schema`), `tool_choice` (`auto`, `any`, `tool`, `none`), `thinking` (`enabled` / `disabled`: o `enable_thinking` do template), `max_tokens`, `stop_sequences`, `temperature`, `top_p`, `top_k`, `stream`. O streaming envia os eventos habituais (`message_start`, `content_block_*`, `message_delta`, `message_stop`). A chave de API vai em `x-api-key`. Os blocos de raciocínio trazem uma `signature` vazia.

```python
import anthropic
client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="none")
msg = client.messages.create(model="x", max_tokens=512,
                             messages=[{"role": "user", "content": "Hi!"}])
```

<a id="conversation-cache"></a>

### Como as requisições são processadas

- **Uma por vez, ou até quatro (`--parallel <n>`).** Por padrão, uma instância do modelo atende as requisições em ordem e as demais esperam em uma fila. Com `--parallel 4`, até quatro são geradas juntas: um passo lê (e com `--hz` decodifica) os pesos uma vez e dá a cada requisição seu próximo token. Os logits de um passo são idênticos bit a bit aos que a requisição obtém sozinha, então respostas gulosas não dependem das vizinhas. (Os resultados do próprio prompt podem diferir nos últimos bits, veja *Velocidade do prompt* abaixo.) Os prompts são processados em blocos entre os passos: um prompt longo atrasa as outras requisições, mas não as para. Uma requisição sozinha roda em velocidade máxima, inclusive com `--spec`. O preço é VRAM: `n` caches KV de `--ctx` tokens cada (mais os estados DeltaNet e de convolução do Qwen3.5, Qwen4, Dory 2.0 e LFM3). Megakernel CUDA em uma GPU: todos os modelos; ou `--backend vulkan`: todos os modelos que esse motor roda. Não com `--mtp`, `--dflash`, `--assistant` ou `--gpus`. Também funciona no Metal, mas ainda sem ganho: seus kernels leem os pesos uma vez por requisição. Qwen4 e `--kvz` com `--parallel` não foram verificados no Metal.
  - 🗜️ **`--kvz`:** os caches de todas as requisições compartilham uma reserva de transbordo; o que uma requisição terminada deixou lá é descartado quando seu slot é reutilizado.
  - 🪓 **`--bit-split`** (CUDA): os rascunhos das requisições são verificados juntos, então os pesos exatos atravessam o PCIe uma vez para todas. As respostas gulosas são as do `--bit-split` sozinho. Os rascunhos de uma requisição já compartilham uma verificação, então o ganho é pequeno: seis requisições curtas no Qwen3-0.6B com `grid` levaram 6.4 s em vez de 6.7 (RTX 3050).
  - 🧩 **Qwen4 MoE:** as matrizes densas são lidas uma vez por passo, os especialistas roteados uma vez por requisição. `--expert-cache` atende todas as requisições; com `--kv-host` os caches KV de todas ficam na RAM do host. O posicionamento automático dos especialistas deixa espaço para os caches extras.

  RTX 3050 Laptop, um passo para uma requisição contra um passo para duas e para quatro (mediana em ms; prompts de 600 tokens no CUDA, 200 no Vulkan), e o ganho total:

  | CUDA | 1 requisição | 2 requisições | 4 requisições | Tok/s totais, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 8.24 | 9.36 | 11.55 | ×1.8 / ×2.9 |
  | Qwen3-0.6B `--hz` | 7.05 | 8.80 | 13.64 | ×1.6 / ×2.1 |
  | Qwen3.5-0.8B BF16 | 10.05 | 11.00 | 13.76 | ×1.8 / ×2.9 |
  | Qwen3.5-0.8B `--hz` | 8.37 | 10.15 | 14.53 | ×1.6 / ×2.3 |
  | LFM3-1.7B BF16 | 21.31 | 22.00 | 24.88 | ×1.9 / ×3.4 |
  | LFM3-1.7B `--hz` | 17.19 | 20.45 | 27.43 | ×1.7 / ×2.5 |
  | SmolLM2-360M `--hz` | 5.15 | 6.52 | 9.64 | ×1.6 / ×2.1 |
  | Gemma 4 E2B `--hz` | 24.83 | 36.60 | 47.51 | ×1.4 / ×2.1 |

  | Vulkan | 1 requisição | 2 requisições | 4 requisições | Tok/s totais, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 9.75 | 12.87 | 15.00 | ×1.5 / ×2.6 |
  | Qwen3-0.6B `--hz` | 9.00 | 12.40 | 14.92 | ×1.5 / ×2.4 |
  | Qwen3.5-0.8B BF16 | 11.63 | 14.71 | 16.84 | ×1.6 / ×2.8 |
  | Qwen3.5-0.8B `--hz` | 10.55 | 14.26 | 17.33 | ×1.5 / ×2.4 |
  | LFM3-1.7B `--hz` | 20.80 | 25.50 | 37.31 | ×1.6 / ×2.2 |
  | Gemma 4 E2B `--hz` | 29.01 | 37.87 | 53.89 | ×1.5 / ×2.2 |

  **Como ler os números.** Uma ou duas requisições usam um passo de dois tokens; três ou quatro, um de quatro tokens, então uma terceira requisição alonga o passo e uma quarta sai quase de graça. O `--hz` ganha menos que o BF16: seu passo individual já é mais rápido, e multiplicar os pesos decodificados pela entrada de cada requisição é trabalho que cresce com as requisições.
- **Reuso de prefixo.** O servidor guarda os tokens que já processou. Um novo prompt só processa o que não tem em comum com eles. Em modelos só de atenção (tipo Llama, Qwen2/3, Gemma 4), qualquer prefixo em comum conta, então regenerar uma resposta ou obter outra opção de `n` custa um token de prefill.
- **Cache de conversas.** Quando o servidor muda para outra conversa, ele copia o estado do modelo (as linhas KV em uso, mais os estados DeltaNet e de convolução) para a RAM do host, até `--cache-slots` conversas e `--cache-ram` MiB, descartando primeiro a usada há mais tempo. Ao voltar a uma conversa, o estado é copiado de volta em vez de processado de novo. Para Qwen3.5, Qwen4, LFM3 e Dory 2.0, cujo estado não pode voltar atrás, e no CUDA para modelos com atenção de janela deslizante (Gemma 4, Muse Glimmer), que podem voltar cerca de um bloco de prompt ([anéis KV](cli.md#kv-rings)), o servidor também salva o estado ao fim de cada conversa, antes do turno do assistente: o próximo turno, uma resposta regenerada e `n` partem todos dali, embora o template do Qwen3.5 reescreva os turnos anteriores do assistente. Funciona com `--kvz` e, no Qwen4, com `--expert-cache`, `--kv-host` e `--gpus`.
- **Cache de conversas comprimido (`--cachez`).** Os estados salvos ocupam cerca de ⅔ da RAM, então o mesmo `--cache-ram` comporta 1.5 vez mais conversas, e uma restaurada continua exata bit a bit. Uma thread em segundo plano as comprime, então salvar não custa a uma requisição nada além do que custaria sem `--cachez`; a descompressão deixa a troca 0.02–0.12 s mais longa em conversas de 1k–3k tokens em um notebook de 6 núcleos. A decodificação fica até 3 % mais lenta enquanto ele comprime. Até dois estados ainda não comprimidos se somam ao `--cache-ram`. `/metrics` mostra a RAM em uso como `amafloat_cache_bytes` e a que seria usada sem `--cachez` como `amafloat_cache_raw_bytes`. Números: [README](README.md#cachez).
- **Velocidade do prompt.** O prompt é processado em lotes de até 512 tokens (1024 com `--hz`) como GEMMs, muitas vezes mais rápido que a decodificação. Os últimos bits dos resultados de um prompt dependem de como ele é cortado em lotes: da VRAM livre (que define o tamanho deles) e de quanto do prompt já estava no cache. Por isso uma resposta gulosa longa pode tomar outro rumo depois de um histórico de requisições diferente, com ou sem `--parallel`.
- **Cancelamento.** Se o cliente se desconecta, a geração para.

<a id="mock-engine"></a>

### 🧪 Testar clientes sem GPU (`--engine mock`)

O `--engine mock` não carrega pesos nem precisa de GPU: só do `config.json` e do `tokenizer.json` do diretório do modelo. O "modelo" responde com o texto do último `<<reply>>...<</reply>>` da conversa (ou `Hello from the mock model.`), token a token, então um cliente, um laço de agente ou uma ida e volta de chamada de ferramenta podem ser testados com saídas conhecidas. Todo o resto é o servidor real: template de chat, streaming, separação do raciocínio, análise de chamadas de ferramentas, gramáticas, cache de conversas. `AMAF_MOCK_TOKEN_MS=50` atrasa cada token.

```bash
./target/release/amafloat-serve --engine mock --model models/qwen3-0.6b --port 8080
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"<<reply>><think>2+2</think>It is 4.<</reply>>"}]}'
# "content": "It is 4.", "reasoning_content": "2+2"
```

O [`scripts/test_serve.py`](../../../scripts/test_serve.py) roda o servidor assim contra os clientes Python oficiais `openai`, `anthropic` e `ollama` (chat, streaming, raciocínio, ferramentas, escolha forçada de ferramenta, esquema JSON, logprobs, viés de logits, `n`, parada, erros, cache, limite de taxa, limite de fila, encerramento gracioso, arquivo de configuração, CORS), em cerca de 10 segundos:

```bash
cargo build --release -p amafloat-engine --bin amafloat-serve
uv run scripts/test_serve.py            # -k <name> for one test, --model <dir> for another tokenizer
```

> [!TIP]
> Não há toolkit CUDA na máquina? O servidor compila sem ele, só com o motor mock (e o candle com `--cpu`). A CI roda os testes assim a cada push:
>
> ```bash
> cargo build --release -p amafloat-engine --no-default-features --bin amafloat-serve
> ```
>
> `AMAFLOAT_SERVE_BIN=<path>` aponta o `test_serve.py` para outro build.

<a id="10-limitations"></a>

## ⚠️ 10. Limitações

- Chamadas de ferramentas só nos formatos listados em [Chamadas de ferramentas](#tool-calls).
- A saída estruturada precisa de um tokenizador BPE em nível de byte ou com fallback de bytes (todo modelo compatível tem um).
- Só texto: sem imagens nem áudio.
- No máximo quatro requisições são geradas ao mesmo tempo (`--parallel`), e não com `--mtp`, `--dflash`, `--assistant`, `--gpus` ou com os especialistas do Qwen4 lidos do SSD (`AMAF_Q4_SSD`): aí as requisições rodam uma a uma. As `n` opções de uma requisição rodam uma após a outra.
- A pontuação do prompt (`echo` com `logprobs`) faz as outras requisições esperarem até ela terminar.
- A decodificação especulativa cobre requisições gulosas e com amostragem (temperature, penalidades, gramáticas, logit bias, logprobs), desde que uma requisição seja gerada por vez. Cada token é sorteado dos logits exatos e um rascunho só conta se for o token sorteado, então uma semente dá a mesma resposta com e sem ela. Quanto maior a temperature, menos rascunhos acertam. `--spec` / `--mtp` / `--dflash` no megakernel CUDA; `--spec` / `--dflash` também no Vulkan (modelos tipo Llama só de atenção, Muse Glimmer para `--dflash` e Qwen4; sem `--kvz`; uma verificação de 4 tokens custa cerca de 1.4–1.5 passos em uma RTX 3050). Com `--dflash`, uma conversa restaurada do cache em RAM (motores que não conseguem voltar) é decodificada sem rascunhos até a próxima conversa nova.
- O Metal (`--backend metal`) foi verificado em emulação na CPU e builds para `aarch64-apple-darwin`, ainda sem ajuste em hardware Apple Silicon. O `--engine candle --cpu` roda na CPU, mas é uma implementação de referência lenta.

<a id="11-troubleshooting"></a>

## 🛠️ 11. Solução de problemas

| Sintoma | Causa e solução |
| :--- | :--- |
| Erro `bind 127.0.0.1:8080` | A porta está em uso (outro llama-server, Jupyter, ...). Use `--port 8081` |
| `out of memory` durante o carregamento | Os pesos não cabem na VRAM. Use `--hz`, um `--ctx` menor ou um modelo menor. No Qwen4, reduza `--expert-vram` |
| `prompt has N tokens; the context is M` | A conversa é maior que o contexto. Aumente o `--ctx` (tipo Llama e Qwen4) ou comece um novo chat |
| Studio: "No /models endpoint at this URL" | A URL base precisa terminar em `/v1`, p. ex. `http://127.0.0.1:8080/v1` |
| Um cliente no Docker não conecta, ou sua verificação de conexão expira | Dentro de um contêiner, `127.0.0.1` é o contêiner. No Linux, rode-o com `--network host`; no Docker Desktop, use `host.docker.internal`. Veja [Open WebUI](#open-webui) |
| `401 invalid API key` | O servidor foi iniciado com `--api-key`. Coloque a mesma chave no cliente |
| `429 rate limit ... exceeded` | Mais requisições por minuto do que o `--rate-limit` permite a partir deste IP. Espere `Retry-After` segundos ou aumente o limite |
| `503 server busy` | Já há `--max-queue` requisições esperando (por padrão elas rodam uma por vez). Tente mais tarde, ou aumente `--parallel` ou `--max-queue` |
| A resposta é só raciocínio, com `content` vazio | O modelo esgotou `max_tokens` enquanto raciocinava. Aumente `max_tokens`, ou desligue o raciocínio com `chat_template_kwargs` |
| `no chat template ... /v1/chat/completions disabled` | O modelo não tem template de chat nem tokens especiais conhecidos (um modelo base). Use `/v1/completions` |
| O primeiro build falha nos kernels do candle | Confira se `nvcc --version` funciona, se `CUDA_PATH` / `CUDA_ROOT` está definido quando necessário e, no Windows/CUDA 13+, se `vcvars64.bat` e `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` estão ativos |

---

⬅️ [Linha de comando](cli.md) · [🌐 Todos os idiomas](../README.md) · [Difusão](diffusion.md) ➡️
