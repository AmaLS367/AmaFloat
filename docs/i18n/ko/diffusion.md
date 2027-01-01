🌐 [English](../../../docs/diffusion.md) · [Русский](../ru/diffusion.md) · [简体中文](../zh-CN/diffusion.md) · [日本語](../ja/diffusion.md) · **한국어** · [Español](../es/diffusion.md) · [Português (Brasil)](../pt-BR/diffusion.md) · [Français](../fr/diffusion.md) · [Deutsch](../de/diffusion.md) · [Italiano](../it/diffusion.md) · [Türkçe](../tr/diffusion.md)

[개요](README.md) · [명령줄](cli.md) · [서버](serving.md) · **디퓨전** · [ComfyUI](comfyui.md) · [구형 GPU](older-gpus.md) · [숨은 양자화](hidden-quantization.md) · [임의 비트 폭과 8비트](varbit-and-8bit.md) · [모델 벤치마크](model-benchmarks.md) · [커뮤니티 벤치마크](community-benchmarks.md)

> 이 페이지는 번역본입니다. [영어 원문](../../diffusion.md)과 내용이 다르면 원문이 우선합니다.

---

# 🎨 디퓨전 모델: diffusers와 ComfyUI

AmaFloat는 이미지나 비디오 디퓨전 모델의 가중치를 **허프만 부호화 상태로, BF16 크기의 약 2/3로 VRAM에** 두고 레이어 그룹을 실행 직전에 디코딩합니다. 디코딩이 정확하므로 생성된 잠재 표현과 이미지는 **BF16과 비트 단위로 동일**합니다. 모든 PyTorch 모델에서 작동하며 DiT, UNet, 비디오 모델에 아키텍처별 코드가 필요 없습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB: diffusers의 SANA 600M과 ComfyUI의 Wan2.1 1.3B에서 디노이저 가중치의 VRAM과 생성 중 최대 VRAM, BF16 대 AmaFloat" width="900">
</picture>

**1부 · 사용하기:** [diffusers](#diffusers) · [ComfyUI](#comfyui) · [VRAM 예산](#vram-budget) · [LoRA](#lora)

**2부 · 결과:** [SANA 600M](#sana-600m) · [ComfyUI의 Wan2.1 1.3B](#wan21-13b-in-comfyui) · [속도 대 VRAM 예산](#speed-vs-vram-budget)

**3부 · 내부 구조:** [작동 원리](#how-it-works) · [ComfyUI 통합](#comfyui-integration) · [시간이 쓰이는 곳](#where-the-time-goes) · [한계](#limitations) · [재현](#reproduce)

> [!TIP]
> **한 줄 요약:** diffusers에서는 `amafloat.compress(pipe.transformer)`, ComfyUI에서는 *Load Diffusion Model* 뒤에 **AmaFloat Compress Model** 노드 하나. 이미지는 그대로이고 4 GB 카드에서 **VRAM −280 ~ −896 MiB**이며, 메모리가 남으면 VRAM 예산으로 BF16 속도를 되찾습니다.

---

# 🚀 1부 · 사용하기

<a id="diffusers"></a>

## 🧨 diffusers

Windows와 Linux x86-64(glibc 2.28+)용으로 미리 빌드된 wheel, NVIDIA 드라이버 550 이상, 컴파일할 것 없음. PyTorch는 CUDA 빌드여야 하며 AMD GPU는 ROCm 빌드가 필요합니다(실험적, RX 7900 XTX에서 테스트, [한 사용자가](community-benchmarks.md#comfyui-results) RX 9070 XT에서도 확인, [#45](https://github.com/AmaLS367/AmaFloat/issues/45) 참고):

```bash
pip install amafloat-torch torch diffusers transformers accelerate
```

<details>
<summary><b>소스에서 빌드</b></summary>

패키지는 [`crates/amafloat-torch`](../../../crates/amafloat-torch)에 있으며 maturin으로 빌드합니다(Rust와 `nvcc`, CUDA 12 또는 13 필요):

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin torch diffusers transformers accelerate
cd crates/amafloat-torch && maturin develop --release
```

</details>

```python
import torch, amafloat
from diffusers import SanaPipeline

pipe = SanaPipeline.from_pretrained("Efficient-Large-Model/Sana_600M_1024px_diffusers",
                                    variant="fp16", torch_dtype=torch.bfloat16)
amafloat.compress(pipe.transformer)   # encodes on the CPU, compressed weights go to the GPU
pipe.to("cuda")                       # the rest of the model (norms, biases, VAE, ...)
image = pipe("a cat").images[0]       # bit-identical to the BF16 pipeline
```

한 번 저장하면 이후에는 BF16 가중치를 만들지 않고 로드합니다:

```python
amafloat.save(pipe.transformer, "transformer.amaf.safetensors")   # compressed + every other tensor
# later: build the model on the meta device, then
amafloat.load(model, "transformer.amaf.safetensors")
```

| 호출 | 하는 일 |
| :--- | :--- |
| `compress(module, min_numel=65536, exclude=(), offloaded=False, dtypes=(bf16, f16, f32), grid=True, pin_large=True, budget=None)` | 값이 `min_numel`개 이상인 모든 하위 모듈의 `weight`를 압축합니다(`Linear`, `Conv1d/2d/3d`, `Embedding` 등): BF16, FP16, 그리고 BF16/FP16 값을 담은 F32 가중치(예외 ≤1%, F32로 바로 디코딩). 공유 가중치는 항목 하나를 함께 쓰고, `grid`는 사전 양자화된 가중치를 패킹하며(`int`/`FP8`/`FP4` 코드 + 스케일, [hidden-quantization.md](hidden-quantization.md) 참고), `pin_large`는 스트리밍이 절약보다 VRAM을 더 쓰는 가장 큰 가중치를 디코딩된 채 둡니다. |
| `set_budget(module, nbytes=None, reserve=1 << 30)` | VRAM 예산 안에서 레이어를 디코딩된 채 둡니다. [아래](#vram-budget) 참고. |
| `save(module, path)` / `load(module, path)` | 압축된 가중치와 나머지 전부를 담은 `.safetensors` 파일 하나. |
| `cm.offload()` / `cm.onload()` | 압축된 가중치를 호스트 RAM으로 옮기고 되돌립니다. `offload()`는 그 VRAM을 모두 비웁니다. `offloaded=True`로 파일에서 로드한 가중치는 OS가 회수할 수 있는 파일 매핑으로 돌아갑니다. |
| `cm.set_dtype(torch.float16)` | FP16으로 계산하는 파이프라인을 위해 `weight.to(torch.float16)`과 똑같이 반올림해 FP16으로 바로 디코딩합니다. 레이어별 dtype을 정하려면 모듈을 받는 함수도 줄 수 있습니다. |

`cm`은 `compress` / `load`가 돌려주는 `CompressedModel`입니다(`module._amafloat`로도 접근 가능). 추론 전용이므로 `torch.no_grad()` 아래에서 실행하세요.

<a id="comfyui"></a>

## 🧩 ComfyUI

노드는 [`comfyui/`](../../../comfyui)에 있고 카테고리는 **AmaFloat**입니다. **[그림 가이드](comfyui.md)**가 설치, 워크플로, 설정, LoRA를 다룹니다.

<img src="../../assets/comfyui/compress.webp" alt="Load Checkpoint와 KSampler 사이에 AmaFloat Compress Model 노드가 있는 ComfyUI 워크플로" width="900">

| 노드 | |
| :--- | :--- |
| 🗜️ **AmaFloat Compress Model** | `MODEL` → `MODEL`. *Load Diffusion Model*(BF16 체크포인트, `weight_dtype` 기본값) 바로 뒤에 두세요. CPU에서 몇 초 만에 부호화합니다. |
| 💾 **AmaFloat Save Compressed Model** | `models/diffusion_models/<name>.amaf.safetensors`를 씁니다. |
| 📂 **AmaFloat Load Compressed Model** | 그 파일을 로드합니다. BF16 가중치는 RAM에도 VRAM에도 생기지 않습니다. |
| 🎨 **AmaFloat LoRA** | 마찬가지로 압축된 채로 있는 LoRA를 적용합니다. 여러 개를 이어 조합할 수 있습니다. [LoRA](#lora) 참고. |

ComfyUI 폴더에서 명령 하나로 설치합니다(NVIDIA 드라이버 550+, 컴파일할 것 없음):

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

Windows 포터블, 업데이트, 문제 해결: [comfyui/README.md](comfyui.md#-install).

압축된 가중치는 ComfyUI의 모델 관리를 따릅니다. ComfyUI가 모델을 로드하면 GPU로 가고, 텍스트 인코더나 VAE 자리를 만드는 등 언로드할 때 호스트 RAM으로 돌아갑니다.

<a id="vram-budget"></a>

## 🎚️ VRAM 예산

압축으로 모델이 들어가고, 여유 VRAM으로 속도를 되찾습니다. 예산 안의 레이어는 한 번 디코딩된 뒤 그대로 남아(*resident*) 디코딩 비용이 전혀 없습니다:

```python
amafloat.set_budget(pipe.transformer)              # all free VRAM, minus 1 GiB for activations
amafloat.set_budget(pipe.transformer, 256 << 20)   # at most 256 MiB more than fully compressed
amafloat.set_budget(pipe.transformer, 0)           # fully compressed again
```

ComfyUI에서는 노드의 `budget_mb` 입력이 같은 역할을 합니다: `0` = 완전 압축, `-1` = 첫 샘플링 스텝 후 여유분에서 `reserve_mb`를 뺀 값.

- 🎯 가중치 바이트당 계산이 가장 적은 레이어부터 넣습니다(첫 순전파에서 측정. 예: 프롬프트에 대한 크로스 어텐션 K/V). 이들의 디코딩이 가장 숨기기 어렵기 때문입니다.
- 🔁 예산은 언제든 바꿀 수 있고 출력은 비트 단위로 동일합니다.
- ⚡ 예산을 최대로 주면 모델이 BF16 속도로, BF16 메모리를 쓰며 실행됩니다. 4 GB 카드에서 SANA 전체 파이프라인은 `set_budget()`으로 285개 레이어를 모두 상주시킵니다. 이미지당 7.28 s로, BF16의 7.24 s와 실행 간 편차 안에 있습니다.

<a id="lora"></a>

## 🎨 LoRA

압축된 모델 하나에 LoRA를 원하는 만큼 로드하고 이미지마다 활성 LoRA를 고르세요:

```python
amafloat.load_lora(pipe.transformer, "style.safetensors", "style", pipeline=pipe)
amafloat.load_lora(pipe.transformer, "lcm.safetensors", "lcm", pipeline=pipe)
amafloat.set_loras(pipe.transformer, {"style": 0.8, "lcm": 1.0})   # both at once
amafloat.set_loras(pipe.transformer, {"style": 0.5})               # one of them, weaker
amafloat.set_loras(pipe.transformer, {})                           # the base model, bit for bit
amafloat.loras(pipe.transformer)                                   # strength, layers, RAM and VRAM of each
amafloat.unload_lora(pipe.transformer, "lcm")
```

- 💾 **LoRA도 무손실로 압축됩니다.** 비활성 LoRA는 RAM에서 기다리며 VRAM을 쓰지 않습니다. 활성 LoRA는 VRAM에 압축된 채로 있다가 레이어와 함께 디코딩됩니다. `keep="vram"`은 비활성 LoRA를 GPU에 둡니다.
- ➕ **일반 LoRA는 레이어 옆에서 실행됩니다**(`Wx + s·B(Ax)`). 기본 가중치는 건드리지 않습니다.
- 🔀 **DoRA, LoHa, LoKr, 가중치 차이**는 각 가중치를 디코딩한 뒤 병합합니다.
- 🔑 `pipeline=`을 쓰면 diffusers가 다른 학습 도구의 키 이름을 변환합니다. PEFT는 필요 없습니다. 어디에도 맞지 않는 키는 조용히 넘기지 않고 알려 줍니다.
- ✂️ `dtype=torch.bfloat16`은 FP16이나 F32 LoRA를 먼저 반올림합니다. 손실이 있지만 메모리를 덜 씁니다.

| 공개 LoRA 여섯 개 | 형식 | 압축 크기 |
| :--- | :--- | ---: |
| Z-Image(스타일 두 개), FLUX.1 realism | BF16 | 71 % |
| Wan2.1 14B 증류, 랭크 4 | BF16 | 78 % |
| LCM SD 1.5, SDXL cereal box | FP16 | 86-87 % |

각 파일의 처음 40 MB에서 측정(FLUX.1은 전체).

SANA 600M, 1024 px, RTX 3050, 어텐션 프로젝션 224개 모두에 랭크 32 LoRA(파일에서 31.5 MiB, RAM에서 22.8 MiB):

| 활성 LoRA | 스텝 | VRAM |
| :--- | ---: | ---: |
| 0 | 365 ms | |
| 1 | 393 ms (+7 %) | +23 MiB |
| 3 | 407 ms (+10 %) | +69 MiB |

- 첫 LoRA가 가장 비쌉니다. 활성 LoRA는 모두 레이어 출력에 대한 한 번의 패스로 함께 더해집니다.
- 활성 구성을 바꾸는 데 약 20 ms가 걸리고, 강도만 바꾸면 아무것도 다시 만들지 않습니다.
- LoRA 구성 하나가 배치 전체에 적용됩니다.

LoRA, DoRA 등의 변경을 `.amaf` 파일에 영구히 기록하려면 [수정 가이드](../../modifications.md)를 보세요.

---

# 📊 2부 · 결과

모두 **RTX 3050 Laptop GPU**(4 GB, sm_86, 40 W), PyTorch 2.14.1 + CUDA 13.0에서 측정.

<a id="sana-600m"></a>

## 🖼️ SANA 600M · diffusers

[SANA 600M 1024px](https://hf.co/Efficient-Large-Model/Sana_600M_1024px_diffusers), diffusers 0.43.0, 1024×1024, 20스텝, CFG, 시드 42.

📦 **바로 내려받기:** [Sana-600M-1024px-AmaFloat](https://huggingface.co/AmaLS367/Sana-600M-1024px-AmaFloat), 0.81 GB.

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| 최종 잠재 표현 | `f38b0fb58a80e1a3…` | `f38b0fb58a80e1a3…` | ✅ **동일**(최대 절대 차이 0.0) |
| 디코딩된 PNG | | | ✅ **바이트 단위로 동일** |
| VRAM의 트랜스포머 가중치(285개 레이어) | 1124 MiB | **835 MiB** | 압축 68.6 % + 작업 공간 63 MiB |
| 로드 후 할당량(트랜스포머 + VAE) | 1735 MiB | **1453 MiB** | −282 MiB |
| 노이즈 제거 중 최대치 | 1815 MiB | **1535 MiB** | −280 MiB |
| VAE 디코딩 포함 최대치, 타일링 없음 | 3416 MiB | **3136 MiB** | −280 MiB |
| 이미지당 노이즈 제거 시간 | 7.19 s | 7.50 s | +4.3 % |
| 로드(`from_pretrained` + compress + `.to`) | 0.75 s | 1.41 s | +0.66 s, CPU 부호화 |

트랜스포머 스텝만(CFG 배치 2), ms, 교차 3라운드 평균:

| 해상도 | BF16 | AmaFloat | BF16 대비 |
| :--- | ---: | ---: | ---: |
| 512² | 101.2 | 112.9 | +11.6 % |
| 1024² | 348.8 | 356.4 | +2.2 % |
| 2048² | 1352.2 | 1361.5 | **+0.7 %** |

**수치 읽는 법**

- ✅ **같은 이미지.** 디코더가 모든 가중치를 정확히 복원하므로 전체 파이프라인이 곧 BF16 파이프라인입니다. 잠재 표현도 PNG 바이트도 같습니다.
- 💾 **1.1 GB 디노이저에서 −280 MiB.** 압축된 레이어는 BF16 크기의 68.6 %입니다.
- 📈 **이미지가 클수록 디코딩이 쌉니다.** 트랜스포머 전체 디코딩은 해상도와 관계없이 스텝당 약 13 ms이지만 계산량은 픽셀 수에 따라 늘어납니다: 512²에서 +11.6 %, 2048²에서 +0.7 %. 스텝당 수천 토큰을 다루는 비디오 모델은 싼 쪽에 있습니다.

<a id="wan21-13b-in-comfyui"></a>

## 🎬 ComfyUI의 Wan2.1 1.3B

기본 동적 VRAM의 ComfyUI 0.48.0, [`wan2.1_t2v_1.3B_bf16.safetensors`](https://hf.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged), 텍스트에서 비디오로, 480×320, 17프레임, 10스텝, CFG 5, euler.

📦 **바로 내려받기:** [Wan2.1-T2V-1.3B-AmaFloat](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat), 1.95 GB.

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| 잠재 표현 | `361fad6c…` | `361fad6c…` | ✅ **동일** |
| VRAM의 디노이저 가중치(307개 레이어) | 2704 MiB | **1922 MiB** | 압축 68.8 % + 작업 공간 |
| **샘플링 중 최대 VRAM**(`nvidia-smi`) | 3370 MiB | **2474 MiB** | **−896 MiB** |
| 트랜스포머 스텝, ms(12회 평균) | 1829.6 | 1873.2 | +2.4 % |
| … `budget_mb = 768`일 때 | | 1847.6 | +1.0 % |

다음도 비트 단위로 동일합니다: *Save* → *Load Compressed Model*, `budget_mb = -1`, 기존 모델 패처(`--disable-dynamic-vram --bf16-unet`, 잠재 표현은 둘 다 `4755b2fb…`).

**수치 읽는 법**

- 💾 **4 GB 카드에서 900 MiB 가까이 확보**, 전체의 4분의 1입니다. 더 긴 클립, 더 높은 해상도, 또는 모델 옆에 VAE를 둘 여유가 생깁니다.
- ⚖️ 완전 압축 시 **스텝당 +2.4 %**, 768 MiB 예산에서는 +1.0 %.
- 🏎️ **BF16이 들어가지 않으면 BF16보다 빠릅니다.** 기존 패처에서는 BF16 모델이 활성값과 함께 들어가지 않아 ComfyUI가 일부를 호스트 RAM에 둡니다. 이때 AmaFloat는 **스텝당 1.77 s로, 상대는 1.91 s**이며 최대치도 508 MiB 낮습니다(2474 대 2982 MiB).
- 🧠 **ComfyUI는 이런 GPU에서 이 모델을 FP16으로 계산합니다.** AmaFloat는 ComfyUI 자체 변환과 똑같이 반올림해 FP16으로 바로 디코딩하므로 스텝마다 추가 변환이 없고 결과는 여전히 비트 단위로 동일합니다.

<a id="speed-vs-vram-budget"></a>

## 🎚️ 속도 대 VRAM 예산

SANA 600M, 트랜스포머 스텝, ms, 교차 3라운드 평균. *가중치* = 압축 레이어의 VRAM: 압축 + 상주 + 작업 공간. 여기서 BF16 기준은 `requires_grad`를 껐으므로(AmaFloat와 같은 matmul 경로) 차이가 위 표보다 조금 큽니다.

| 예산 | 상주 레이어(512² / 1024²) | 가중치 | 512² | 1024² |
| :--- | :--- | ---: | ---: | ---: |
| BF16 | — | 1124 MiB | 102.2 | 359.3 |
| 0(완전 압축) | 0 / 0 | **835 MiB** | 114.1 (+11.7 %) | 371.9 (+3.5 %) |
| 64 MiB | 18 / 66 | 899 MiB | 112.6 (+10.2 %) | 370.6 (+3.1 %) |
| 128 MiB | 37 / 82 | 963 MiB | 109.9 (+7.5 %) | 369.1 (+2.7 %) |
| 256 MiB | 163 / 162 | 1088 MiB | 105.2 (+3.0 %) | 364.2 (+1.4 %) |
| 전부 | 285 / 285 | 1124 MiB | **102.2 (+0.0 %)** | **361.5 (+0.6 %)** |

스텝 시간은 상주시킨 바이트에 거의 비례해 줄어듭니다. 메모리가 병목인 GPU에서는 디코딩을 어디에 배치하든 메모리 전송으로 값을 치릅니다. 이 직선에서 여러분의 카드에 맞는 지점을 고르세요.

---

# 🔧 3부 · 내부 구조

<a id="how-it-works"></a>

## ⚙️ 작동 원리

1. **CPU에서 한 번만 부호화.** 큰 BF16 가중치는 256값 행으로 채워 AmaFloat의 GEMV 경로와 같은 레이아웃으로 저장합니다. 상위 바이트(부호와 지수 상위 7비트)는 텐서별로 허프만 부호화하고 하위 바이트는 원본 그대로 둡니다. 작은 가중치(< 65536값)는 BF16으로 남습니다.
2. **레이어 그룹별 디코딩.** 연속된 레이어를 최대 16 M 값의 *유닛*으로 묶습니다. forward 사전 훅이 커널 실행 한 번으로 유닛을 두 작업 슬롯 중 하나에 디코딩합니다([`kernels/flat.cu`](../../../crates/amafloat-torch/kernels/flat.cu)). 허프만 스트림마다 스레드 하나, 워프 하나가 행 그룹마다 연속된 512바이트를 씁니다. RTX 3050에서 BF16을 **~93 GB/s**로 쓰며, 같은 텐서의 단순 `copy_`보다 빠릅니다.
3. **별도 스트림에서 프리페치.** 유닛 *i*가 한 슬롯에서 계산되는 동안 유닛 *i + 1*을 다른 슬롯에 디코딩합니다. 유닛 순서는 첫 순전파에서 배웁니다. 64스레드 디코딩 블록은 같은 SM에서 cuBLAS GEMM 블록 옆에 들어갑니다.
4. **원본과 같은 레이아웃.** 디코딩된 뷰는 원래 스트라이드를 유지하므로(cuBLAS와 cuDNN은 스트라이드로 커널을 고름) 모든 GEMM과 합성곱이 BF16 모델과 똑같이 실행됩니다.

<a id="comfyui-integration"></a>

## 🧩 ComfyUI 통합

- 🔌 **ComfyUI 가중치 로더 밖에서.** 압축된 레이어는 `comfy.ops`처럼 forward에서 가중치와 바이어스를 입력 dtype으로 변환하는 일반 `torch.nn` 모듈이 됩니다. 그러면 ComfyUI의 동적 VRAM 로더가 그 가중치를 스테이징하거나 변환하지 않습니다. 바이어스와 다른 모든 파라미터는 계속 ComfyUI가 관리합니다.
- 🎯 **ComfyUI의 dtype으로 디코딩.** 각 레이어를 ComfyUI가 변환할 dtype(`weight_comfy_model_dtype`)으로 바로 디코딩합니다. ComfyUI가 FP16으로 계산할 때 대부분의 레이어는 FP16, 나머지는 BF16입니다. 커널의 FP16 출력은 가장 가까운 짝수로 반올림하며, NaN이 아닌 BF16 값 65 280개 전부에서 `weight.to(torch.float16)`과 대조했습니다.
- 🔄 **모델과 함께 로드되고 언로드됩니다.** `ModelPatcher`의 `ON_LOAD` / `ON_DETACH` 콜백이 압축된 가중치를 GPU로 옮기고 되돌립니다. 언로드하면 그 VRAM이 모두 비워집니다(Wan2.1 1.3B에서 2.2 GB → 17 MB).
- 📏 **측정 기반 자동 예산.** `budget_mb = -1`은 첫 샘플링 스텝 뒤에 정해집니다. 여유 VRAM에서 그 스텝에 측정한 작업 메모리와 `reserve_mb`를 뺀 값입니다.

<a id="where-the-time-goes"></a>

## ⏱️ 시간이 쓰이는 곳

디노이저는 연산이 병목이라(가중치당 수천 토큰) 압축된 가중치가 GEMM을 빠르게 하지는 못합니다. BF16은 스텝마다 각 가중치를 한 번 읽고, AmaFloat는 압축본도 읽고 디코딩 결과도 써서 가중치 바이트의 약 1.7×가 됩니다. 별도 스트림이 일부를 숨기지만 전부는 아닙니다:

- Wan2.1 1.3B에서 디코딩 커널은 1.9 s 스텝 중 31 ms를 씁니다. GEMM은 디코더와 메모리 대역폭을 나누는 동안 ~3 % 오래 걸리고, 계산 스트림은 스텝마다 디코딩을 ~30 ms 기다립니다.
- SANA에서는 트랜스포머 전체 디코딩에 스텝당 13.2 ms가 걸리므로 해상도가 올라가면 비중이 줄어듭니다.

3050에서 시도한 것:

| 방식 | 1024² 스텝, BF16 대비 |
| :--- | ---: |
| 계산 스트림에서 디코딩, 256스레드 블록 | +2.6 % |
| 별도 스트림 프리페치, 256스레드 블록 | +1.9 ~ +2.3 % |
| **별도 스트림 프리페치, 64스레드 블록(기본값)** | **+1.6 ~ +2.5 %** |
| 별도 스트림 디코딩을 SM당 1 / 2 / 4블록으로 제한 | +8.4 / +5.1 / +3.4 % |

- 백그라운드 디코딩을 SM당 몇 블록으로 제한하면 너무 늦게 끝나 계산 스트림이 기다리게 됩니다.
- 별도 스트림의 우선순위를 높여도 차이가 없었습니다.
- diffusers 파라미터는 `requires_grad=True`라서 BF16에서는 `torch.matmul`이 3차원(3-D) 입력을 추가 복사로 접습니다. AmaFloat의 디코딩된 뷰는 grad가 필요 없어 이를 건너뜁니다(SANA에서 스텝당 ~4 ms). 위의 diffusers 표에는 이 효과가 포함되어 있습니다.

<a id="limitations"></a>

## ⚠️ 한계

- 🔤 **가중치 형식.** 원래 `BF16`과 `FP16`인 가중치는 항상 압축합니다. `BF16`이나 `FP16` 값을 담은 `F32` 가중치(예외 ≤1%)는 바로 `F32`로 디코딩하고, 진짜 `F32` 가중치는 건드리지 않습니다. ComfyUI에서는 `int8_tensorwise` 레이어도 압축하지만 다른 양자화 파일은 아닙니다. 사전 양자화된 격자에는 행 우선 연속 텐서가 필요합니다.
- 🧩 **ComfyUI의 기존 패처**(`--disable-dynamic-vram`)는 FP16으로 계산하는 GPU에서 BF16 체크포인트를 로드할 때 FP16으로 바꿉니다. 그때는 `--bf16-unet`으로 시작하세요. 기본 동적 VRAM 모드에는 아무것도 필요 없습니다.
- 🩹 **ComfyUI 자체 LoRA 로더:** 압축 노드나 압축 모델 로더 노드 뒤에 적용하세요. ComfyUI의 패치 계산기는 합쳐진 QKV 조각을 포함해 디코딩된 개별 가중치에 작동합니다. 실험적 bypass 로더는 가중치 행렬 전체를 대상으로 하는 어댑터를 지원합니다. 형태를 바꾸는 패치와 공유 가중치 패치에는 추가 지원이 필요합니다. 압축 체크포인트를 저장하면 기본 가중치가 저장됩니다.
- 🐍 **`torch.compile` / CUDA graph 미지원**: 디코딩 일정이 Python forward 훅에서 실행됩니다.
- 🧪 **추론 전용**(`torch.no_grad()`).

다음 계획: 더 큰 GPU에서 FLUX.1, Wan2.1 14B, SD3.5, 그리고 실제 텍스트 인코더를 쓴 Wan2.1 1.3B.

### 로더 및 어댑터 API

사용자 통합은 `_model`이나 체크포인트의 인코딩 상수를 가져오지 말고 `amafloat.integration`을 사용합니다. `cm.weights()`는 불변 `WeightInfo`(이름, 모듈, 형태, 원본/출력 dtype, 공유 가중치)를 반환합니다. `CompressedCheckpoint(path).empty_state()`는 모델 감지용 meta 텐서를 제공하고, `.state()`는 일반 텐서를 읽으며 압축 가중치는 `amafloat.load`가 소유합니다.

디코딩된 가중치 콜백을 `weight_transform`으로 감싸면 스케줄러 항목 대신 `WeightInfo`를 받습니다. `LoraFactor`, `LoraBranch`, `add_lora_branches`는 `cm.set_factors`를 통해 레이어와 함께 디코딩되는 인자를 지원합니다. `cm.profile_budget(callback)`은 한 번의 패스를 측정한 뒤 메모리 예산을 적용하고, `cm.baking`은 재압축 상태를 보여 주며, `cm.reset_weight(name)`은 모델 로더 이후 오프로드 자리표시자를 복원합니다. 통합별 훅과 클론 상태는 통합 코드에 두세요. ComfyUI 노드와 해당 AmaFloat wheel 모두 이 API를 포함해야 하며, 노드만 설치해서는 이전 wheel이 갱신되지 않습니다.

패스 전에 기준값을 잡는 메모리 측정기는 `cm.profile_budget(budget_factory=make_meter)`를 사용하세요. AmaFloat는 `make_meter`를 호출하기 전에 상주 가중치를 해제하고, 패스 후 반환된 예산 콜백을 평가합니다.

<a id="reproduce"></a>

## 🔁 재현

SANA, 전체 파이프라인([`scripts/diffusion_bench.py`](../../../scripts/diffusion_bench.py)):

```bash
python scripts/diffusion_bench.py embed   --model models/sana-600m-1024 --out out/diff  # text encoder once, on the CPU
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode bf16
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode amaf  # --budget auto | MiB
python scripts/diffusion_bench.py compare --out out/diff                                     # latents identical?
```

측정 방법:

- 프롬프트 임베딩은 한 번만 계산하므로 GPU에는 디노이저와 VAE만 있습니다. SANA의 2.6B Gemma 2 텍스트 인코더는 4 GB에서 이들 옆에 들어가지 않습니다. Wan 실행의 조건은 무작위입니다(11 GB UMT5-XXL 인코더가 테스트 컴퓨터의 디스크에 들어가지 않음). 노이즈 제거 스텝의 비용에는 영향이 없습니다.
- 매 실행 전에 GPU를 ≤ 55 °C로 식히고 BF16과 AmaFloat를 교차 실행합니다. 노트북 GPU는 뜨거워지면서 12스텝 동안 ~5 % 느려지므로, Wan의 스텝 시간은 식힌 GPU에서 시작한 연속 12스텝을 둘 다 같은 순서로 잰 것입니다.
- SANA의 체크포인트는 fp16 변형을 BF16으로 로드한 것이며, BF16 파이프라인이 기준입니다.

LoRAs ([`scripts/bench_lora.py`](../../../scripts/bench_lora.py)):

```bash
python scripts/bench_lora.py models/sana-600m-1024/transformer
```

---

⬅️ [서버](serving.md) · [🌐 모든 언어](../README.md) · [ComfyUI](comfyui.md) ➡️
