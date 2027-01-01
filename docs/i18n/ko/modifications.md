🌐 [English](../../../docs/modifications.md) · [Русский](../ru/modifications.md) · [简体中文](../zh-CN/modifications.md) · [日本語](../ja/modifications.md) · **한국어** · [Español](../es/modifications.md) · [Português (Brasil)](../pt-BR/modifications.md) · [Français](../fr/modifications.md) · [Deutsch](../de/modifications.md) · [Italiano](../it/modifications.md) · [Türkçe](../tr/modifications.md)

[개요](README.md) · [명령줄](cli.md) · [서버](serving.md) · [디퓨전](diffusion.md) · [ComfyUI](comfyui.md) · [구형 GPU](older-gpus.md) · [숨은 양자화](hidden-quantization.md) · [임의 비트 폭과 8비트](varbit-and-8bit.md) · [모델 벤치마크](model-benchmarks.md) · [커뮤니티 벤치마크](community-benchmarks.md)

> 이 문서는 번역본입니다. [영어 원문](../../modifications.md)과 다르면 원문이 맞습니다.

---

# 🧩 압축 모델의 LoRA 및 기타 수정

[빠른 시작](#quick-start) · [지원 범위](#what-is-supported) · [병합 또는 오버레이](#merge-or-overlay) · [조합](#combining) · [결과](#results) · [Python과 Rust](#python-and-rust) · [거부되는 것](#what-is-refused) · [내부 동작](#under-the-hood)

LoRA, DoRA, Heretic 편집을 **`.amaf` 모델에 바로** 적용합니다. AmaFloat는 텐서를 하나씩 디코딩해 GPU에서 float32로
수정하고, 원래 dtype으로 반올림한 뒤 다시 인코딩합니다. 모델을 풀지 않고, 원본 파일은 읽기만 하며, 수정이 건드리지 않는
모든 가중치는 비트가 그대로 유지됩니다.

> [!TIP]
> **한 줄 요약:** `amafloat mod merge model/ new-model/ -m my-lora`는 새 모델을 씁니다.
> `amafloat mod overlay model/ my-overlay/ -m my-lora`는 변경을 모델 옆에 LoRA 크기로 보관합니다.

<a id="quick-start"></a>

## 🚀 빠른 시작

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

수정은 `[종류:]경로[@배율]`로 씁니다. 경로는 파일이거나 PEFT가 저장하는 것 같은 디렉터리입니다. 배율의 기본값은 1,
즉 공개된 그대로의 수정입니다.

<a id="what-is-supported"></a>

## 📋 지원 범위

| 수정 | 자동 인식 | 파일 | 검증 기준 |
| :--- | :---: | :--- | :--- |
| **LoRA** | 예 | PEFT, diffusers, kohya / ComfyUI 키 이름 | PEFT 0.22: 같은 비트 |
| **rsLoRA** | 예(`use_rslora`) | PEFT | PEFT 0.22: 같은 비트 |
| **DoRA** | 예 | PEFT(`lora_magnitude_vector`), `dora_scale` | PEFT 0.22: BF16은 같은 비트, FP16은 마지막 자리 최대 1 차이 |
| **IA³** | 예 | PEFT | PEFT 0.22: 같은 비트 |
| **Heretic** | 예 | `edit_basis.safetensors` | 배포자의 `apply_edit_basis.py`, Qwen4-35B-A3B에서([결과](#results)) |
| **Delta** | 아니요: `delta:경로` | 더할 텐서, 모델의 이름으로(`.diff`, `.diff_b`도 가능) | 직접 산술 |
| **Replacement** | 아니요: `replace:경로` | 새 값, 모델의 이름으로. 모델의 dtype이면 무엇이든 | 바이트 단위 |

모두 `.safetensors`를 읽고, `.amaf` 파일도 읽습니다.

- 🧱 **레이어:** 선형, 임베딩, 합성곱 레이어, GPT-2 `Conv1D`(`fan_in_fan_out`), 학습된 bias, `modules_to_save`,
  `rank_pattern`, `alpha_pattern`.
- 🧠 **MoE:** 전문가 스택 전체용 어댑터(PEFT `target_parameters`)와 단일 전문가용 어댑터(`experts.17.down_proj`).
  모델이 모든 전문가를 한 텐서에 저장하거나 gate와 up 투영을 융합한 경우에도 됩니다.
- 🖼️ **모든 모델:** 아키텍처가 아니라 텐서 이름과 shape가 결정합니다. 텍스트 모델은 멀티모달 버전과 대응되며
  (`model.layers…`와 `model.language_model.layers…`), 디퓨전 접두사도 인식합니다.
- 🔢 **Dtype:** BF16, FP16, F32 가중치. 양자화된 가중치는 교체만 가능합니다.

<a id="merge-or-overlay"></a>

## ⚖️ 병합 또는 오버레이

| | 병합(merge) | 오버레이(overlay) |
| :--- | :--- | :--- |
| 결과 | 새 `.amaf` 모델 | 수정 파일이 담긴 작은 디렉터리 |
| 디스크 | 바뀐 텐서가 있는 샤드는 통째로, 나머지는 하드 링크 | 수정 파일 크기 |
| 추론 | 일반 모델과 같음 | 병합 모델과 같은 속도, 같은 비트 |
| 로딩 | 일반 모델과 같음 | 로드할 때마다 편집을 계산 |
| 사용처 | `.amaf`를 읽는 모든 곳 | `run`, `serve`, `benchmark`, `amafloat.AmafFile` |

> [!NOTE]
> **하드 링크:** 변경 없는 샤드는 디스크의 같은 파일에 이름이 두 개 붙은 것입니다. 어느 모델이든 자유롭게 삭제해도 되지만
> 파일을 제자리에서 편집하지 마세요. `--copy`는 별도 사본을 만듭니다.

> [!NOTE]
> **SSD의 전문가**([노트북의 Qwen4](big-models-laptop.md#qwen4)): 오버레이를 처음 실행하면 바뀐 전문가를
> `<전문가 파일>.overlay`에 씁니다(오버레이와 배율마다 한 번). 다음 오버레이가 이 파일을 대체합니다.

오버레이는 어느 모델용인지 기억하며, shape가 같아도 다른 모델은 거부합니다. 오버레이 병합은
`amafloat mod merge model/ out/ --overlay ./styled`입니다.

<a id="combining"></a>

## 🔗 조합

`-m`을 반복합니다. 수정은 **주어진 순서대로** 앞의 결과에 적용되며, 반올림은 마지막에 한 번만 합니다.

```bash
amafloat mod merge ./model ./out -m heretic/edit_basis.safetensors -m ./style-lora@0.6 -m delta:fix.safetensors@-1
```

**배율의 의미:** LoRA, delta, Heretic 편집의 강도에 곱해집니다. IA³ 계수는 1에서 자기 값으로 갑니다. DoRA와
replacement에서는 이전 가중치에서 새 가중치로 가는 비율입니다. 0이면 아무것도 바뀌지 않습니다.

<a id="results"></a>

## 📊 결과

**Qwen4-35B-A3B Heretic**, RTX 3050 4 GB, RAM 16 GB, NVMe SSD 노트북: 텐서 1466개 중 52개가 바뀌며, 33개 샤드 중
17개의 BF16 가중치 14.4 GB가 대상입니다.

| | 병합 | 오버레이 |
| :--- | ---: | ---: |
| 생성 시간 | 68.9 s(그중 19.9 s는 결과 다시 읽기) | 0.1 s 미만 |
| 디스크의 새 데이터 | 37 GB: 샤드 17개를 통째로 기록, 그중 9.7 GB 변경. 16개는 하드 링크 | 0.7 MB, SSD에서 스트리밍하면 바뀐 전문가 9.8 GB 추가 |
| 최대 RAM(익명) | 1.1 GB | – |
| 편집용 VRAM | 384 MiB | 384 MiB |
| 전문가가 SSD에 있을 때 로딩 | – | 46 s, 처음에는 89 s. 기본 모델은 34 s |
| 전문가가 SSD에 있을 때 디코딩 | – | 6.97, 6.99 tok/s. 기본 모델은 6.88, 6.94 |

**배포자 스크립트와 비교**(샤드 3개, 바뀐 가중치 12.3억 개): BF16 값의 99.967 %가 같습니다. 나머지는 반올림입니다.

| 정확한(float64) 산술과 비교, 한 레이어 전문가 샘플 | 반대쪽으로 반올림된 값 |
| :--- | ---: |
| **AmaFloat, CPU와 CUDA** | **0.0013 %** |
| CUDA의 `apply_edit_basis.py` | 0.0051 % |
| CPU의 `apply_edit_basis.py` | 0.0338 % |

**수치 읽는 법**

- 🎯 **스크립트는 자기 비트도 재현하지 못합니다:** CPU와 CUDA 결과가 값의 0.035 %에서 다릅니다.
- 🔒 **다른 것은 움직이지 않습니다.** 나머지 1414개 텐서는 인코딩된 바이트를 유지하며, 원본 파일은 전후로 비교했습니다.
- ⚡ **편집 자체는 RTX 3050에서 1.4 GB/s입니다.** 병합 시간의 절반은 새 가중치 인코딩과 쓰기입니다.
- 🚀 **추론 비용 없음:** 오버레이는 로드할 때 가중치를 바꾸므로 커널은 그대로 실행됩니다. 여섯 계열의 합성 모델에서
  오버레이의 logits는 병합 모델과 비트 단위로 같습니다.

<a id="python-and-rust"></a>

## 🐍 Python과 Rust

```python
import amafloat   # amafloat-torch

amafloat.merge("model-amaf", "styled", [("style-lora", 0.8), "delta:fix.safetensors"])

amafloat.create_overlay("model-amaf", "overlay", ["style-lora@0.8"])
f = amafloat.AmafFile("model-amaf/model.amaf", overlay="overlay")
f.tensor("model.norm.weight")          # decoded, with the overlay applied
```

큰 모델의 샤드 하나에는 `model=<디렉터리>`를 전달하세요. 수정은 전체 텐서를 기준으로 검사됩니다.
실행 중인 디퓨전 파이프라인의 LoRA를 바꾸려면 [`amafloat.load_lora`](diffusion.md)를 사용하세요.

```rust
use amafloat_mods::{Device, Executor, Limits, MergeOptions, ModSpec, Model, Plan, Registry, merge};

let model = Model::open("model-amaf".as_ref())?;
let plan = Plan::new(&model.space, &[ModSpec::new("style-lora").scale(0.8)], &Registry::default())?;
let exec = Executor::new(Device::Auto, Limits::default())?;
merge(&model, &plan, "styled".as_ref(), &exec, &MergeOptions::default(), |line| println!("{line}"))?;
```

**직접 만든 포맷**은 `Format`을 구현합니다. 자기 파일을 읽고 몇 가지 연산(저랭크 곱 더하기, 투영, 노름 유지 또는 설정,
줄 스케일, 더하기, 교체, 블렌드)으로 변경을 기술하거나 자체 연산을 가져옵니다.
`Registry::default().with(MyFormat)`으로 전달합니다. 코덱과 GPU 코드는 바뀌지 않습니다.

<a id="what-is-refused"></a>

## 🚫 거부되는 것

조용히 건너뛰는 것은 없습니다. 다음 경우 AmaFloat는 멈추고 텐서 이름을 알려 주며, 부분 결과를 남기지 않습니다.

- 파일의 키가 모델에 자리가 없거나 여러 텐서를 뜻할 수 있을 때
- shape, rank, 설정 필드가 맞지 않을 때
- 가중치가 무한대나 NaN이 될 때
- 결과를 둘 디스크 공간이 없을 때

지원하지 않음: LoHa, LoKr, OFT, VeRA, trainable tokens, 중간 텐서가 있는 LoCon, PiSSA, OLoRA, CorDA, LoftQ, LoRA-GA로
초기화한 어댑터(기본 가중치도 바꾸기 때문), 레이어 복제, pickle 파일(`adapter_model.bin`). 오버레이는 Gemma 4의
레이어별 임베딩 테이블을 바꿀 수 없습니다(파일에서 행 단위로 읽기 때문). 대신 병합하세요.

> [!IMPORTANT]
> 어댑터는 어떤 가중치로 학습되었는지 기록하지 않습니다. 이름, shape, 설정은 검사하고 기본 모델 이름은 보여 주지만,
> 같은 아키텍처의 다른 파인튜닝용 LoRA도 맞아 들어갑니다.

<a id="under-the-hood"></a>

## 🔍 내부 동작

- **병합**은 바뀌지 않은 텐서의 인코딩 바이트를 그대로 복사하고, 완성되어야 이름이 붙는 파일에 쓴 다음 결과를 다시 읽습니다.
  바뀐 텐서는 계산된 값으로 디코딩되어야 하고, 나머지는 같은 바이트여야 합니다. `--no-verify`로 생략합니다.
- **메모리:** 텐서는 빈 VRAM에 맞는 블록 단위로 편집합니다(`--vram`으로 상한 설정). CUDA 빌드나 GPU가 없거나 VRAM이
  부족하면 CPU가 같은 작업을 합니다(`--device cpu`).
- **CPU와 CUDA는 같은 비트를 냅니다.** 모든 합의 순서와 정밀도가 고정되어 있어, 한 컴퓨터의 병합은 다른 컴퓨터의
  오버레이와 같습니다.
- **CUDA**는 소스 빌드가 필요합니다: `cargo build --release -p amafloat-cli --features cuda`. `amafloat` wheel은 CPU에서 편집하고, `amafloat-torch`는 둘 다 됩니다.
- `python scripts/verify_mods.py`는 PEFT와의 비교를 반복합니다.
