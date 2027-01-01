🌐 [English](../../../comfyui/README.md) · [Русский](../ru/comfyui.md) · [简体中文](../zh-CN/comfyui.md) · [日本語](../ja/comfyui.md) · [한국어](../ko/comfyui.md) · [Español](../es/comfyui.md) · **Português (Brasil)** · [Français](../fr/comfyui.md) · [Deutsch](../de/comfyui.md) · [Italiano](../it/comfyui.md) · [Türkçe](../tr/comfyui.md)

[Visão geral](README.md) · [Linha de comando](cli.md) · [Servidor](serving.md) · [Difusão](diffusion.md) · **ComfyUI** · [GPUs antigas](older-gpus.md) · [Quantização oculta](hidden-quantization.md) · [Qualquer largura de bits e 8 bits](varbit-and-8bit.md) · [Benchmarks de modelos](model-benchmarks.md) · [Benchmarks da comunidade](community-benchmarks.md)

> Esta página é uma tradução. Se houver diferença em relação ao [original em inglês](../../../comfyui/README.md), vale o original.

---

# 🧩 Nós do AmaFloat para o ComfyUI

**As mesmas imagens com menos VRAM.** O AmaFloat mantém comprimidas na GPU as camadas grandes de um modelo de difusão e decodifica cada uma logo antes da execução. A compressão é sem perdas: nada é quantizado, e o resultado coincide com o modelo original **pixel a pixel**.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/compress.webp" alt="Um fluxo de trabalho do ComfyUI com o nó AmaFloat Compress Model entre Load Checkpoint e KSampler, e a imagem gerada de uma raposa" width="900">

**Comece:** [Instalar](#-install) · [Primeiro fluxo de trabalho](#-first-workflow) · [Salvar e recarregar](#-save-once-load-compressed)

**Ajuste:** [Quanto você economiza](#-what-you-save) · [Configurações](#-settings) · [LoRA](#-lora) · [Limitações](#-limitations) · [Solução de problemas](#-troubleshooting)

> [!TIP]
> **Em uma linha:** coloque o **AmaFloat Compress Model** entre o carregador de modelo e o sampler. Modelos em **BF16** são os que mais ganham, cerca de um terço dos pesos.

<a id="-install"></a>

## 📦 Instalar

Um comando, executado **na sua pasta do ComfyUI**. Sem Rust, sem toolkit CUDA, nada para compilar.

**Linux** (e Windows com instalação manual, dentro do ambiente ativado: `python -` em vez de `python3 -`)

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

**Windows portátil**, na pasta com `run_nvidia_gpu.bat`:

```bat
curl.exe -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | .\python_embeded\python.exe -
```

Reinicie o ComfyUI: os nós estão na categoria **AmaFloat**. Rode o mesmo comando de novo para atualizar.

O instalador encontra o ComfyUI e o Python dele (`.venv`, `venv`, `python_embeded` ou o ambiente ativo), adiciona o wheel pré-compilado `amafloat-torch`, copia os nós para `custom_nodes/ComfyUI-AmaFloat` e confere na sua GPU que as saídas são idênticas bit a bit. Ele não mexe no PyTorch do ComfyUI.

> [!IMPORTANT]
> Precisa de uma GPU NVIDIA com driver 550 ou mais recente, no Windows ou no Linux x86-64 (glibc 2.28+). GTX 10xx: com um build do PyTorch que ainda seja compatível com Pascal (CUDA 12.6); ainda não testado em uma.
> GPUs AMD: experimental, com PyTorch para ROCm e `amafloat-torch` 0.4.0 ou mais novo. O decodificador é compilado para a sua placa no primeiro uso. Testado numa RX 7900 XTX (idêntico bit a bit) e, [por um usuário](https://github.com/AmaLS367/AmaFloat/blob/master/docs/community-benchmarks.md#comfyui-results), numa RX 9070 XT (imagem idêntica); relate outras placas na [#45](https://github.com/AmaLS367/AmaFloat/issues/45).
>

<details>
<summary><b>Se algo der errado</b></summary>

| Mensagem | Solução |
| :--- | :--- |
| *ComfyUI not found* | Adicione `--comfyui /path/to/ComfyUI` depois do `-` final. |
| *no Python with PyTorch found* | Ative antes o ambiente do ComfyUI, ou adicione `--python /path/to/python`. |
| *the package install failed* no Windows | Feche o ComfyUI e rode o comando de novo. |
| *the GPU check failed* | Atualize o driver NVIDIA. |
| `IMPORT FAILED` no log do ComfyUI | A linha acima dela no log tem o comando exato a rodar. |

</details>

<details>
<summary><b>Compilar a partir do código</b></summary>

Precisa de Rust e `nvcc` (CUDA 12 ou 13):

```bash
cd AmaFloat/crates/amafloat-torch
uvx "maturin>=1.7,<2" build --release --out dist
python3 ../../comfyui/install.py --comfyui /path/to/ComfyUI --wheel dist/amafloat_torch-*.whl
```

</details>

Para instalações ou benchmarks reproduzíveis, use um checkout completo na tag ou no commit escolhido e um wheel selecionado explicitamente e verificado do mesmo código (ou uma versão publicada correspondente). Registre separadamente o commit do checkout e a versão e o SHA-256 do wheel. Rode o instalador do checkout com caminhos explícitos, por exemplo:

```bash
python3 /path/to/AmaFloat/comfyui/install.py --comfyui /path/to/ComfyUI --python /path/to/python --wheel /path/to/amafloat_torch-0.4.1-cp39-abi3-manylinux_2_28_x86_64.whl
```

O instalador então copia os arquivos dos nós que estão ao lado dele, em vez de buscá-los no GitHub. Fixar só a URL do instalador passado por pipe não fixa os nós: com `--wheel` o fallback de rede os baixa do master; caso contrário, os feitos para o wheel lançado. Sem `--wheel`, os requisitos indicam uma versão mínima do pacote, não um wheel exato. Confira a versão do pacote instalado e os arquivos dos nós antes de comparar resultados.

<a id="-first-workflow"></a>

## 🚀 Primeiro fluxo de trabalho

**1. Encontre o nó.** Dê um duplo clique em um ponto vazio da tela e digite `AmaFloat`.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/search.webp" alt="A busca de nós do ComfyUI com os três nós do AmaFloat" width="800">

**2. Conecte.** Pegue a saída `MODEL` de *Load Checkpoint* ou *Load Diffusion Model* (com `weight_dtype` em `default`), passe-a pelo **AmaFloat Compress Model** e siga para o sampler. CLIP e VAE continuam conectados como estavam, como na imagem no topo.

**3. Clique em Run.** A primeira execução codifica os pesos na CPU, alguns segundos por GB. O console do ComfyUI mostra depois quanto foi economizado:

```text
AmaFloat: 280 layers, 1639 -> 1435 MiB
```

**É mesmo a mesma imagem?** Mesma semente e mesmas configurações, Stable Diffusion 1.5, com e sem o AmaFloat:

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/identical.webp" alt="A imagem original, a imagem do AmaFloat e a diferença entre elas, que é preta: zero em todos os pixels" width="900">

<a id="-save-once-load-compressed"></a>

## 💾 Salve uma vez, carregue comprimido

Pule a codificação da próxima vez e mantenha um arquivo menor em disco. Rode isto uma vez:

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/save.webp" alt="Load Checkpoint, AmaFloat Compress Model e AmaFloat Save Compressed Model em sequência" width="900">

Ele grava `models/diffusion_models/<filename>.amaf.safetensors`. A partir daí, use o **AmaFloat Load Compressed Model** no lugar do carregador original. Os pesos em tamanho total nunca são descompactados por inteiro, nem na RAM nem na VRAM.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/load.webp" alt="Um fluxo de trabalho com o AmaFloat Load Compressed Model alimentando o KSampler, enquanto CLIP e VAE vêm do Load Checkpoint" width="900">

> [!NOTE]
> O arquivo contém só o modelo de difusão. CLIP e VAE continuam vindo de seus próprios carregadores, ou do checkpoint original como acima. Se um arquivo novo não aparecer na lista, pressione `R` para atualizar os nós.

<details>
<summary><b>Comprimir sem ComfyUI nem GPU</b></summary>

A [linha de comando `amafloat`](https://github.com/AmaLS367/AmaFloat/blob/master/docs/cli.md) cria arquivos `.amaf` que o mesmo carregador lê:

```bash
pip install amafloat
amafloat compress model.safetensors models/diffusion_models/model.amaf
```

O carregador recodifica um arquivo desses para a GPU, então ele demora mais para carregar do que um `.amaf.safetensors`. O checkpoint precisa usar o layout de chaves do ComfyUI, não o do diffusers.

</details>

**Codificadores de texto** também têm um carregador: o **AmaFloat Load Compressed CLIP** (precisa do `amafloat-torch` 0.4.1) lê um arquivo `.amaf.safetensors` de `models/text_encoders`. Até agora foi testado com o codificador do MiniMax H3.

> [!TIP]
> **Vídeo com som num notebook de 4 GB:** MiniMax H3 com seu codificador de texto de 32B, como um [workflow pronto](https://github.com/AmaLS367/AmaFloat/blob/master/docs/big-models-laptop.md#minimax-h3).

> [!TIP]
> **Experimente um arquivo pronto:** [Wan2.1 T2V 1.3B](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat), 1.95 GB em vez de 2.84 GB. Coloque-o em `models/diffusion_models/`.

<a id="-what-you-save"></a>

## 📊 Quanto você economiza

Depende do formato do checkpoint, não do tipo de modelo:

| Pesos no arquivo | Economia típica | |
| :--- | ---: | :--- |
| **BF16** | **cerca de 31 %** | ✅ O melhor caso: Wan2.1, MOSS Image e a maioria dos modelos recentes lançados em BF16 |
| **FP16** | cerca de 12 % | 🟡 Um ganho pequeno: Stable Diffusion 1.5 e outros checkpoints mais antigos |
| **F32** que contém valores BF16 ou FP16 | a partir de cerca de 45 % | ✅ Detectado automaticamente |
| **int8** no formato `int8_tensorwise` do ComfyUI | cerca de 11 % | 🟡 Comprimido além da quantização (`amafloat-torch` 0.3.0) |
| FP8, GGUF, NF4 | nenhum | ❌ Já quantizado, não compatível |

Medido em uma RTX 3050 Laptop GPU com 4 GB:

| | Wan2.1 1.3B, **BF16** | Stable Diffusion 1.5, **FP16** |
| :--- | ---: | ---: |
| Pesos do modelo na VRAM | 2704 → **1922 MiB** | 1639 → **1435 MiB** ¹ |
| VRAM de pico | 3370 → **2474 MiB** | 2934 → **2710 MiB** |
| Tempo | +2.4 % por passo | 6.0 → 6.9 s por imagem |
| Saída | ✅ latentes idênticos | ✅ pixels idênticos, 6 de 6 sementes |

<sub>¹ Sem os buffers de decodificação, que o número do Wan2.1 inclui. Wan2.1: 480×320, 17 quadros. SD 1.5: 512×512, 20 passos, execuções seguintes com o modelo carregado.</sub>

**Como ler os números**

- 💾 **É no BF16 que compensa:** quase 900 MiB a menos em uma placa de 4 GB, espaço para um clipe mais longo ou uma resolução maior.
- 🟡 **O FP16 tem menos para espremer.** Seus valores usam mais dos próprios bits, então um codificador sem perdas encontra menos para remover. Com o SD 1.5 você libera cerca de 220 MiB e espera cerca de um segundo a mais por imagem. Se o modelo já cabe, você não precisa do AmaFloat para ele.
- ⏱️ **Passos pequenos e rápidos mostram mais a decodificação** do que os grandes: o trabalho por passo é o mesmo, e há menos computação atrás da qual escondê-lo.

Mais benchmarks e como funciona: [guia de difusão](https://github.com/AmaLS367/AmaFloat/blob/master/docs/diffusion.md).

<a id="-settings"></a>

## 🎛️ Configurações

| Configuração | Padrão | O que faz |
| :--- | :--- | :--- |
| `budget_mb` | `0` | VRAM extra, em MiB, para camadas que permanecem decodificadas. Elas não custam tempo de decodificação. |
| `reserve_mb` | `1024` | Com `budget_mb = -1`: quanta VRAM deixar livre para o VAE e outros trabalhos. |
| `host_streaming` | `auto` | Manter os pesos comprimidos na RAM e transmiti-los para a GPU. `auto` olha só o tamanho dos pesos: para vídeos grandes use `on` se o console avisar que o modelo provavelmente não vai caber. |
| `min_numel` | `65536` | Pesos com menos valores ficam como estão. Não é preciso mudar. |

**Qual `budget_mb`?**

| Você quer | Defina |
| :--- | :--- |
| 💾 O mínimo de VRAM | `0` |
| ⚖️ Um pouco mais de velocidade | por exemplo `768`: o Wan2.1 passa de +2.4 % para +1.0 % por passo |
| 🏎️ Usar tudo o que estiver livre | `-1`: medido após o primeiro passo, menos `reserve_mb` |

Aumente o orçamento só quando o modelo já couber: a VRAM de pico cresce com ele. As imagens continuam idênticas com qualquer valor.

**Modelo maior que a sua VRAM?** Deixe `host_streaming` em `auto`. Quando o modelo comprimido não cabe, suas camadas são transmitidas da RAM em cada passo. É mais lento, porque tudo atravessa o barramento PCIe, mas roda. `on` força esse modo e `off` mantém os pesos na VRAM. No Linux, quando também não cabem na RAM livre, são lidos do SSD a cada passo (`amafloat-torch` 0.4.1). Esse modo fixa os pesos comprimidos na RAM, a menos que o ComfyUI rode com `--disable-pinned-memory` (menos RAM, transmissão mais lenta).

O ComfyUI continua gerenciando a memória: os pesos comprimidos saem da GPU quando ele precisa de espaço para o codificador de texto ou o VAE. Modelos que não estão em uso abrem espaço para eles. Pesos com uma LoRA mesclada esperam na RAM pela próxima execução, se houver o suficiente livre.

<a id="-lora"></a>

## 🎨 LoRA

Carregue os LoRAs **depois** do nó do AmaFloat. Encadeie vários para combiná-los:

```text
AmaFloat Compress Model  →  AmaFloat LoRA  →  AmaFloat LoRA  →  KSampler
```

O **AmaFloat LoRA** (precisa do `amafloat-torch` 0.3.0) mantém comprimido também o LoRA:

| Configuração | Padrão | O que faz |
| :--- | :--- | :--- |
| `strength` | `1.0` | Como em *Load LoRA*. |
| `keep` | `ram` | Onde o LoRA espera enquanto não está em uso. `vram`: voltar a ele não exige novo envio. |
| `precision` | `exact` | `bf16` arredonda LoRAs FP16 e F32 para ocupar menos memória. |

- Um LoRA sem uso não ocupa VRAM. Os usados recentemente ficam comprimidos na RAM, até 2 GiB por modelo.
- Um LoRA comum roda ao lado da sua camada em vez de ser fundido a ela em cada passo. Com um LoRA de posto 128 no Wan2.1 1.3B, um teste pequeno rodou em 1.05 s em vez de 1.29 s. O LoRA fica então na VRAM: 313 MB, ou 251 MB com `bf16`.
- A imagem pode diferir levemente da de *Load LoRA*, que arredonda os pesos fundidos. DoRA, LoHa e LoKr dão exatamente a mesma imagem.
- Ele não altera o codificador de texto. Se o LoRA tiver uma parte para ele, use *Load LoRA* para isso.

O **Load LoRA (Model Only)** do próprio ComfyUI também funciona, e os dois podem ser misturados:

- Ela é mesclada em cada camada ao decodificar. Nos primeiros passos os pesos mesclados são comprimidos em segundo plano e depois substituem os originais na VRAM: esses passos são mais lentos, os seguintes só decodificam. Os pesos originais esperam na RAM, então você pode trocar de LoRA à vontade. Sem RAM livre suficiente, as camadas são mescladas a cada passo.
- Salve o modelo comprimido **antes** de adicionar um LoRA: o *AmaFloat Save Compressed Model* guarda só os pesos base e recusa um modelo com um LoRA aplicado.
- O experimental *Load LoRA (Bypass, Model Only)* funciona para adaptadores que visam matrizes de pesos inteiras. Use o carregador padrão para os que visam fatias de pesos QKV fundidos.

> [!TIP]
> **Qual é mais rápido?** Para um ou dois vídeos, o nó **AmaFloat LoRA**; para uma sessão longa com a mesma LoRA, *Load LoRA*. MiniMax H3 int8 com uma LoRA de 8 passos numa RX 7900 XTX (864x480, 124 quadros), medido na [#45](https://github.com/AmaLS367/AmaFloat/issues/45): 12.1 s por passo em toda execução com AmaFloat LoRA; com *Load LoRA* 13.1 s na primeira e 11.5 s na segunda (11.3 s sem AmaFloat).

<a id="-limitations"></a>

## ⚠️ Limitações

- GPUs NVIDIA no Windows e Linux. GPUs AMD via ROCm são experimentais.
- Checkpoints em BF16, FP16, F32 que contenha esses valores, ou int8 no formato `int8_tensorwise` do ComfyUI. Outros arquivos quantizados não são compatíveis.
- Com `--disable-dynamic-vram`, o ComfyUI converte checkpoints BF16 para FP16 no carregamento em algumas GPUs, e a maior parte da economia se perde. Nesse caso, inicie-o com `--bf16-unet`.
- Nenhum LoRA ou patch que mude o formato de um peso, ou que altere separadamente pesos compartilhados.
- Sem `torch.compile` nas camadas comprimidas.

<a id="-troubleshooting"></a>

## 🩹 Solução de problemas

| O que você vê | O que fazer |
| :--- | :--- |
| Nenhum nó do AmaFloat na busca | Reinicie o ComfyUI. Se eles continuarem ausentes, procure `AmaFloat` no console: a mensagem traz o comando a rodar. |
| *the model has no compressible weights* | O checkpoint é quantizado (FP8, GGUF, …), ou `weight_dtype` não está em `default`. |
| *the model is not compressed* ao salvar | Coloque o **AmaFloat Compress Model** antes do nó de salvamento. |
| Pouca ou nenhuma VRAM economizada | Confira se o checkpoint é BF16 e se `budget_mb` é `0`. |
| Falta memória mesmo assim | Defina `host_streaming` como `on` e depois reduza a resolução ou o número de quadros. |

Outro problema? [Abra uma issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose) com a saída do console do ComfyUI.

---

⬅️ [Difusão](diffusion.md) · [🌐 Todos os idiomas](../README.md) · [GPUs antigas](older-gpus.md) ➡️
