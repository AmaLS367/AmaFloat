🌐 [English](../../../docs/modifications.md) · [Русский](../ru/modifications.md) · [简体中文](../zh-CN/modifications.md) · [日本語](../ja/modifications.md) · [한국어](../ko/modifications.md) · [Español](../es/modifications.md) · **Português (Brasil)** · [Français](../fr/modifications.md) · [Deutsch](../de/modifications.md) · [Italiano](../it/modifications.md) · [Türkçe](../tr/modifications.md)

[Visão geral](README.md) · [Linha de comando](cli.md) · [Servidor](serving.md) · [Difusão](diffusion.md) · [ComfyUI](comfyui.md) · [GPUs antigas](older-gpus.md) · [Quantização oculta](hidden-quantization.md) · [Qualquer largura de bits e 8 bits](varbit-and-8bit.md) · [Benchmarks de modelos](model-benchmarks.md) · [Benchmarks da comunidade](community-benchmarks.md)

> Esta é uma tradução. Se divergir do [original em inglês](../../modifications.md), vale o original.

---

# 🧩 LoRA e outras modificações de modelos comprimidos

[Início rápido](#quick-start) · [O que é suportado](#what-is-supported) · [Fusão ou sobreposição?](#merge-or-overlay) · [Combinar](#combining) · [Resultados](#results) · [Python e Rust](#python-and-rust) · [O que é recusado](#what-is-refused) · [Por dentro](#under-the-hood)

Aplique um LoRA, um DoRA ou uma edição Heretic **diretamente a um modelo `.amaf`**. O AmaFloat decodifica um tensor por vez,
altera-o em float32 na GPU, arredonda de volta ao dtype dele e codifica de novo. O modelo nunca é desempacotado, os arquivos
originais só são lidos, e todo peso que a modificação não toca mantém seus bits exatos.

> [!TIP]
> **Em uma linha:** `amafloat mod merge model/ new-model/ -m my-lora` grava um modelo novo;
> `amafloat mod overlay model/ my-overlay/ -m my-lora` guarda a mudança ao lado, no tamanho do LoRA.

<a id="quick-start"></a>

## 🚀 Início rápido

```bash
# What would change, does it fit, how much disk does a merge need? Writes nothing.
amafloat mod info ./qwen3-amaf -m ./my-lora

# A new .amaf model
amafloat mod merge ./qwen3-amaf ./qwen3-styled -m ./my-lora@0.8

# Or an overlay: the model stays as it is
amafloat mod overlay ./qwen3-amaf ./styled -m ./my-lora@0.8
amafloat run ./qwen3-amaf --overlay ./styled      # serve and benchmark take it too

# Change an overlay later
amafloat mod list ./styled
amafloat mod set ./styled my-lora --scale 0.5     # or --off, --on
```

Uma modificação é escrita como `[TIPO:]CAMINHO[@ESCALA]`. O caminho é um arquivo ou um diretório como os que o PEFT salva. A
escala é 1 por padrão: a modificação como foi publicada.

<a id="what-is-supported"></a>

## 📋 O que é suportado

| Modificação | Reconhecida sozinha | Arquivos | Conferido com |
| :--- | :---: | :--- | :--- |
| **LoRA** | sim | Nomes de chaves de PEFT, diffusers, kohya / ComfyUI | PEFT 0.22: mesmos bits |
| **rsLoRA** | sim (`use_rslora`) | PEFT | PEFT 0.22: mesmos bits |
| **DoRA** | sim | PEFT (`lora_magnitude_vector`), `dora_scale` | PEFT 0.22: BF16 os mesmos bits, FP16 no máximo 1 unidade na última casa |
| **IA³** | sim | PEFT | PEFT 0.22: mesmos bits |
| **Heretic** | sim | `edit_basis.safetensors` | O `apply_edit_basis.py` do autor no Qwen4-35B-A3B ([resultados](#results)) |
| **Delta** | não: `delta:CAMINHO` | Tensores a somar, com os nomes do modelo (também `.diff`, `.diff_b`) | Aritmética direta |
| **Replacement** | não: `replace:CAMINHO` | Valores novos, com os nomes do modelo, qualquer dtype se for o do modelo | Byte a byte |

Todas leem `.safetensors`, e também arquivos `.amaf`.

- 🧱 **Camadas:** lineares, de embedding e de convolução, `Conv1D` do GPT-2 (`fan_in_fan_out`), vieses treinados,
  `modules_to_save`, `rank_pattern` e `alpha_pattern`.
- 🧠 **MoE:** um adaptador para a pilha inteira de especialistas (PEFT `target_parameters`) e um para um único especialista
  (`experts.17.down_proj`), mesmo quando o modelo guarda todos num só tensor ou funde as projeções gate e up.
- 🖼️ **Qualquer modelo:** quem decide são os nomes e formatos dos tensores, não a arquitetura. Modelos de texto casam com suas
  versões multimodais (`model.layers…` e `model.language_model.layers…`), e os prefixos de difusão são conhecidos.
- 🔢 **Dtypes:** pesos BF16, FP16 e F32. Pesos quantizados só podem ser substituídos.

<a id="merge-or-overlay"></a>

## ⚖️ Fusão ou sobreposição?

| | Fusão (merge) | Sobreposição (overlay) |
| :--- | :--- | :--- |
| Resultado | Um modelo `.amaf` novo | Um diretório pequeno com os arquivos da modificação |
| Disco | Cada shard com um tensor alterado, inteiro; os outros são links físicos | O tamanho das modificações |
| Inferência | Como qualquer modelo | A mesma velocidade e os mesmos bits do modelo fundido |
| Carregamento | Como qualquer modelo | As edições são calculadas a cada carga |
| Funciona em | Tudo que lê `.amaf` | `run`, `serve`, `benchmark` e `amafloat.AmafFile` |

> [!NOTE]
> **Links físicos:** shards sem mudanças são o mesmo arquivo no disco com dois nomes. Apague qualquer um dos modelos à vontade;
> não edite os arquivos no lugar. `--copy` faz cópias separadas.

> [!NOTE]
> **Especialistas no SSD** ([Qwen4 num notebook](big-models-laptop.md#qwen4)): a primeira execução com uma sobreposição grava os
> especialistas alterados em `<arquivo de especialistas>.overlay`, uma vez por sobreposição e escala. A próxima sobreposição
> substitui esse arquivo.

Uma sobreposição lembra para qual modelo foi feita e recusa outro, mesmo com o mesmo formato. Funda uma sobreposição com
`amafloat mod merge model/ out/ --overlay ./styled`.

<a id="combining"></a>

## 🔗 Combinar

Repita `-m`. As modificações se aplicam **na ordem dada**, cada uma sobre o que as anteriores deixaram, e o resultado é
arredondado uma única vez no final.

```bash
amafloat mod merge ./model ./out -m heretic/edit_basis.safetensors -m ./style-lora@0.6 -m delta:fix.safetensors@-1
```

**O que a escala significa:** um LoRA, um delta e as intensidades de uma edição Heretic são multiplicados por ela. Os fatores do
IA³ vão de 1 ao seu valor. Para DoRA e replacement é a fração do caminho do peso antigo até o novo. Em 0 nada muda.

<a id="results"></a>

## 📊 Resultados

**Qwen4-35B-A3B Heretic**, num notebook com RTX 3050 4 GB, 16 GB de RAM e SSD NVMe: mudam 52 de 1466 tensores, 14.4 GB de pesos
BF16 em 17 de 33 shards.

| | Fusão | Sobreposição |
| :--- | ---: | ---: |
| Tempo para criar | 68.9 s (19.9 s disso relendo o resultado) | menos de 0.1 s |
| Dados novos no disco | 37 GB: 17 shards gravados inteiros, 9.7 GB deles alterados; 16 são links físicos | 0.7 MB, e 9.8 GB de especialistas alterados quando são lidos do SSD |
| Pico de RAM (anônima) | 1.1 GB | – |
| VRAM para a edição | 384 MiB | 384 MiB |
| Carga com especialistas no SSD | – | 46 s, na primeira vez 89 s; o modelo base 34 s |
| Decodificação com especialistas no SSD | – | 6.97 e 6.99 tok/s; o modelo base 6.88 e 6.94 |

**Contra o script do autor** em três shards (1.23 bilhão de pesos alterados): 99.967 % dos valores BF16 são iguais. O resto é
arredondamento:

| Comparado com aritmética exata (float64), amostra dos especialistas de uma camada | Valores arredondados para o outro lado |
| :--- | ---: |
| **AmaFloat, CPU e CUDA** | **0.0013 %** |
| `apply_edit_basis.py` em CUDA | 0.0051 % |
| `apply_edit_basis.py` na CPU | 0.0338 % |

**Como ler os números**

- 🎯 **O script também não repete os próprios bits:** os resultados em CPU e CUDA diferem em 0.035 % dos valores.
- 🔒 **Nada mais se mexe.** Os outros 1414 tensores mantêm os bytes codificados, e os arquivos de origem foram comparados antes e depois.
- ⚡ **A edição em si roda a 1.4 GB/s** na RTX 3050. Metade de uma fusão é codificar e gravar os pesos novos.
- 🚀 **Sem custo na inferência:** uma sobreposição muda os pesos na carga, então os kernels rodam como antes. Em modelos
  sintéticos de seis famílias, os logits de uma sobreposição são iguais bit a bit aos do modelo fundido.

<a id="python-and-rust"></a>

## 🐍 Python e Rust

```python
import amafloat   # amafloat-torch

amafloat.merge("model-amaf", "styled", [("style-lora", 0.8), "delta:fix.safetensors"])

amafloat.create_overlay("model-amaf", "overlay", ["style-lora@0.8"])
f = amafloat.AmafFile("model-amaf/model.amaf", overlay="overlay")
f.tensor("model.norm.weight")          # decoded, with the overlay applied
```

Para um shard de um modelo grande, passe `model=<diretório>`: as modificações são verificadas contra todos os tensores dele.
Para trocar LoRAs num pipeline de difusão em execução, use [`amafloat.load_lora`](diffusion.md).

```rust
use amafloat_mods::{Device, Executor, Limits, MergeOptions, ModSpec, Model, Plan, Registry, merge};

let model = Model::open("model-amaf".as_ref())?;
let plan = Plan::new(&model.space, &[ModSpec::new("style-lora").scale(0.8)], &Registry::default())?;
let exec = Executor::new(Device::Auto, Limits::default())?;
merge(&model, &plan, "styled".as_ref(), &exec, &MergeOptions::default(), |line| println!("{line}"))?;
```

**Um formato próprio** implementa `Format`: lê seu arquivo e descreve a mudança em poucas operações (somar um produto de posto
baixo, projetar, manter ou definir normas, escalar linhas, somar, substituir, misturar), ou traz uma operação própria. Passe-o
com `Registry::default().with(MyFormat)`. O codec e o código de GPU não mudam.

<a id="what-is-refused"></a>

## 🚫 O que é recusado

Nada é ignorado em silêncio. O AmaFloat para, nomeia os tensores e não deixa saída parcial quando:

- uma chave do arquivo não tem lugar no modelo, ou pode significar vários tensores;
- um formato, um rank ou um campo de configuração não serve;
- um peso se tornaria infinito ou NaN;
- o disco não tem espaço para o resultado.

Não suportado: LoHa, LoKr, OFT, VeRA, trainable tokens, LoCon com tensor intermediário, adaptadores inicializados com PiSSA,
OLoRA, CorDA, LoftQ ou LoRA-GA (eles também mudam os pesos base), replicação de camadas e arquivos pickle
(`adapter_model.bin`). Uma sobreposição não pode mudar a tabela de embeddings por camada do Gemma 4, lida do arquivo linha a
linha: faça a fusão.

> [!IMPORTANT]
> Um adaptador não registra os pesos em que foi treinado. Nomes, formatos e configuração são verificados e o nome do modelo base
> é mostrado, mas um LoRA de outro fine-tune da mesma arquitetura também encaixa.

<a id="under-the-hood"></a>

## 🔍 Por dentro

- **A fusão** copia os bytes codificados dos tensores inalterados como estão, num arquivo que só recebe o nome quando completo, e
  então relê o resultado: os tensores alterados têm de decodificar para o que foi calculado, os outros têm de ser os mesmos
  bytes. `--no-verify` pula isso.
- **Memória:** um tensor é editado em blocos que cabem na VRAM livre (`--vram` define um limite). Sem build CUDA, sem GPU ou sem
  VRAM suficiente, a CPU faz o mesmo trabalho (`--device cpu`).
- **CPU e CUDA dão os mesmos bits.** A ordem e a precisão de cada soma são fixas, então uma fusão numa máquina equivale a uma
  sobreposição em outra.
- **CUDA** precisa compilar do código-fonte: `cargo build --release -p amafloat-cli --features cuda`. Os wheels `amafloat` editam na CPU, o `amafloat-torch` em qualquer um.
- `python scripts/verify_mods.py` repete a comparação com o PEFT.
