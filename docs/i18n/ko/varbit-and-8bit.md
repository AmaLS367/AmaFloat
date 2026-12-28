🌐 [English](../../../docs/varbit-and-8bit.md) · [Русский](../ru/varbit-and-8bit.md) · [简体中文](../zh-CN/varbit-and-8bit.md) · [日本語](../ja/varbit-and-8bit.md) · **한국어** · [Español](../es/varbit-and-8bit.md) · [Português (Brasil)](../pt-BR/varbit-and-8bit.md) · [Français](../fr/varbit-and-8bit.md) · [Deutsch](../de/varbit-and-8bit.md) · [Italiano](../it/varbit-and-8bit.md) · [Türkçe](../tr/varbit-and-8bit.md)

[개요](README.md) · [명령줄](cli.md) · [서버](serving.md) · [디퓨전](diffusion.md) · [ComfyUI](comfyui.md) · [구형 GPU](older-gpus.md) · [숨은 양자화](hidden-quantization.md) · **임의 비트 폭과 8비트** · [모델 벤치마크](model-benchmarks.md) · [커뮤니티 벤치마크](community-benchmarks.md)

> 이 페이지는 번역본입니다. [영어 원문](../../varbit-and-8bit.md)과 내용이 다르면 원문이 우선합니다.

---

# 🔢 임의 비트 폭과 8비트 추론

AmaFloat의 무손실 엔트로피 부호화는 16비트 `BF16`에 한정되지 않습니다. **1부터 64까지 모든 비트 폭**(`4`, `8`, `12`, `16`, `24`, `32`, `64` 등)을 다룹니다. `.amaf` 컨테이너가 모두 압축하고, CPU와 CUDA GEMV는 8비트(`FP8 E4M3`, `FP8 E5M2`, `INT8`, `UINT8`), 16비트(`BF16`, `F16`), 32비트(`F32`) 가중치를 즉석에서 디코딩합니다.

[작동 원리](#how-it-works) · [압축](#compression) · [GPU 추론](#gpu-inference) · [커널 마이크로벤치마크](#kernel-microbenchmark) · [분석](#analysis)

<a id="how-it-works"></a>

## ⚙️ 작동 원리

### 1. 범용 비트 폭 코덱(`amafloat-core::varbit`, `.amaf` v2 이상)

- **MSB 우선 평면.** 모든 `W`비트 값(`1..=64`)을 MSB에서 LSB로 최대 8비트짜리 평면들로 나눕니다: `8 → [8]`, `12 → [8, 4]`, `16 → [8, 8]`, `32 → [8, 8, 8, 8]`, `64 → 8 × [8]`.
- **평면별 모드.** 인코더는 평면마다 기호 빈도를 세고 가장 작은 무손실 표현을 고릅니다:

  | 모드 | 조건 | 페이로드 |
  | :--- | :--- | :--- |
  | `Constant` | 모든 값이 같음 | 0바이트. 확장된 `F32` / `I32` / `I64`의 0인 하위 바이트를 제거 |
  | `Huffman` | 치우친 분포 | 길이 제한 정준 허프만(`MAX_LEN = 12`). 병렬 디코딩을 위해 `u32` 워드 경계에서 독립된 `block_size` 블록으로 나눔 |
  | `Raw` | 엔트로피가 너무 높아 이득 없음 | 비트 단위로 패킹한 정확한 값 |

- **컨테이너.** `amafloat analyze`, `compress`, `decompress`, `verify`는 `.safetensors`의 모든 표준 dtype(`BF16`, `F16`, `F32`, `F64`, `F8_E4M3`, `F8_E5M2`, `I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`, `BOOL`)을 처리하고 `.amaf` v1 파일도 여전히 읽습니다.

### 2. `LB = 8 / 10 / 12`, GEMV를 위해 행렬별로 선택

워프 단위로 엮인 `HgemvLayout` / `Hgemv8Layout`에서 허프만 부호 길이 한도 `LB`는 `hgemv::choose_lb(&hist)`가 **행렬별로** 고릅니다:

| 가중치 | `LB` | LUT | 보충 검사당 기호 수 | 이유 |
| :--- | ---: | ---: | ---: | :--- |
| 16비트 `BF16` | 8 | 256항목 | 4 | 가장 빠름 |
| 8비트 `FP8` / `INT8` | 10 | 1024항목 | 3 | 조밀한 256기호 알파벳은 `LB = 8`에서 크래프트 한계($2^8 = 256$)에 닿아 기호당 8비트(크기 100 %)에 머묾. `LB = 10`은 절감 효과를 거의 다 유지하고(`LB = 12` 대비 크기 +0.6–1.3 pp) 디코딩은 ~15 % 빠름 |
| 8비트, 매우 치우침 | 12 | 4096항목 | 2 | `LB = 12`가 `LB = 10`보다 > 2 % 더 절약할 때만 |

`hgemv8_lb8`, `hgemv8_lb10`, `hgemv8_lb12`는 모두 같은 PTX(`kernels/hgemv.cu`)로 컴파일되고 실행 시 각 행렬의 `lb`로 선택되므로, 16비트와 8비트 가중치를 다시 컴파일하지 않고 나란히 실행합니다. `LB = 10`에서는 청크의 가중치 8개를 3, 3, 2개씩 묶어 디코딩하며, 비트 스트림 자체는 묶음 방식과 무관합니다. Vulkan, Metal, CPU 디코더는 셋 다 지원합니다.

## 📊 벤치마크

모든 측정: **NVIDIA GeForce RTX 3050 Laptop GPU**(4 GB, `sm_86`, 전력 제한 40 W). 8비트 모델은 원본 BF16 가중치를 행별 대칭 absmax로 양자화해(`I8`과 OCP `F8_E4M3`) 행별 `F32` 스케일(`*_scale`)과 함께 만들었습니다. 1D 정규화 / 바이어스 텐서는 그대로 둡니다.

<a id="compression"></a>

### 🗜️ 1. 무손실 `.safetensors` → `.amaf`(8비트 모델)

| 모델 | 8비트 형식 | 원본 | `.amaf` | 비율 | 비트 / 가중치 | 왕복 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3.5-0.8B** | `INT8 (I8)` | 0.878 GB | 0.782 GB | **89.04 %** | 7.127 | 비트 단위로 동일(텐서 734/734, 2.39 GB/s) |
| **Qwen3.5-0.8B** | `FP8 (F8_E4M3)` | 0.878 GB | 0.725 GB | **82.56 %** | 6.610 | 비트 단위로 동일(텐서 734/734, 2.45 GB/s) |
| **LFM3-1.7B** | `INT8 (I8)` | 1.732 GB | 1.530 GB | **88.33 %** | 7.067 | 비트 단위로 동일(텐서 440/440, 1.41 GB/s) |
| **LFM3-1.7B** | `FP8 (F8_E4M3)` | 1.732 GB | 1.434 GB | **82.82 %** | 6.628 | 비트 단위로 동일(텐서 440/440, 1.59 GB/s) |

- **`FP8 (F8_E4M3)`**는 8비트 양자화 위에서 **17.2–17.4 %** 더 줄어듭니다(가중치당 6.61–6.63비트). 4비트 지수가 크게 치우쳐 있기 때문입니다.
- **`INT8 (I8)`**은 **11.0–11.7 %** 더 줄어듭니다(가중치당 7.07–7.13비트).
- 같은 체크포인트의 `F32` 스케일 텐서는 **43–71 %**로 압축됩니다.

<a id="gpu-inference"></a>

### ⚡ 2. 종단 간 GPU 추론(`amafloat-run`, Qwen3.5-0.8B)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/8bit-benchmarks-dark.svg">
  <img src="../../assets/8bit-benchmarks-light.svg" alt="RTX 3050의 Qwen3.5-0.8B: BF16, FP8 E4M3, INT8의 GEMV 가중치 VRAM과 디코딩 속도, 일반과 AmaFloat --hz" width="900">
</picture>

프롬프트 `"The capital of France is"`, 탐욕, 64토큰, 교차 3라운드 평균(2026-12-18). 8비트 가중치는 연산별 CUDA Graphs 경로(`--no-mega`)로 실행됩니다. BF16 `--hz`는 상주형 메가커널에서만 실행되므로 BF16 행에는 두 경로가 모두 있습니다.

| 모드 | GEMV 가중치 | 프로세스 VRAM | 여유 VRAM | 디코딩 | 출력 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **BF16**(연산별) | 1434.1 MiB | 1638 MiB | 2139 / 4096 MiB | 94.47 tok/s (10.59 ms/tok) | `Paris.`(동일) |
| **BF16**(메가커널) | 1434.1 MiB | 1640 MiB | 2137 / 4096 MiB | 103.02 tok/s (9.71 ms/tok) | `Paris.`(동일) |
| **BF16 + `--hz`**(메가커널, `lb=8`) | 988.6 MiB (**−446 MiB**) | 1192 MiB (**−448 MiB**) | 2585 / 4096 MiB | **126.30 tok/s** (**+22.6 %**) | `Paris.`(동일) |
| **FP8 E4M3** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 167.15 tok/s (5.98 ms/tok) | `Paris.`(동일) |
| **FP8 E4M3 + `--hz`** (`lb=10`) | 634.9 MiB (**−84.7 MiB / −11.8 %**) | 838 MiB (**−96 MiB**) | 2939 / 4096 MiB | 125.21 tok/s (7.99 ms/tok) | `Paris.`(동일) |
| **INT8** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 165.40 tok/s (6.05 ms/tok) | `Paris.`(동일) |
| **INT8 + `--hz`** (`lb=10`) | 683.0 MiB (**−36.6 MiB / −5.1 %**) | 902 MiB (**−32 MiB**) | 2875 / 4096 MiB | 124.66 tok/s (8.02 ms/tok) | `Paris.`(동일) |

<a id="kernel-microbenchmark"></a>

### 🔬 3. 행렬별 CUDA 커널 마이크로벤치마크

`gemv-bench hg8`, Qwen3.5-0.8B `F8_E4M3`, `lb=10`(기본값):

| 행렬 | 형태 | 압축 후 | `pgemv8`(일반) | `hgemv8_lb10`(허프만) | 불일치 |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `embed_tokens.weight` | 248320 × 1024 | 85.7 % | 1580.3 µs (160.9 GB/s) | 2362.1 µs (92.3 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_qkv` | 6144 × 1024 | 88.9 % | 43.2 µs (145.7 GB/s) | 56.6 µs (98.9 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_z` | 2048 × 1024 | 96.3 % | 17.6 µs (119.5 GB/s) | 25.0 µs (80.8 GB/s eff.) | 0 |
| `layers.0.linear_attn.out_proj` | 1024 × 2048 | 95.9 % | 16.6 µs (126.7 GB/s) | 20.9 µs (96.1 GB/s eff.) | 0 |
| `layers.0.mlp.down_proj` | 1024 × 3584 | 89.8 % | 26.5 µs (138.8 GB/s) | 32.7 µs (100.7 GB/s eff.) | 0 |

<a id="analysis"></a>

## 🧠 분석과 다음 단계

- ✅ **정확합니다.** 종단 간 실행 7회 모두 같은 탐욕 출력을 내고, `hgemv8_lb10`은 모든 행렬에서 `pgemv8`과 **불일치 0**으로 맞습니다.
- 💾 **VRAM.** `FP8 E4M3`에서 AmaFloat는 0.8B 모델의 사용 중 VRAM을 **96 MiB** 절약하며(4B–7B FP8 모델에서는 ~0.5–0.9 GiB), FP8 자체를 넘는 손실은 없습니다.
- 🐢 **허프만 8비트가 일반 8비트보다 느린 이유:**
  1. 일반 8비트(`pgemv8`)는 이미 BF16의 메모리 전송을 절반으로 줄입니다(~167 tok/s).
  2. 부호가 길수록 보충이 잦습니다: `LB = 12`는 2기호마다, `LB = 10`은 3기호마다, `LB = 8`은 4기호마다 확인합니다.
  3. 디코딩은 ALU / 공유 메모리가 병목입니다. `LB = 8`(보충당 4기호, 크기 이득 없음)조차 `pgemv8`의 x0.77–0.87에 그칩니다.
- ⚡ **융합 LUT(완료).** 이제 `u32` LUT 항목마다 디코딩된 값과 부호 길이가 함께 있습니다(`bf16_bits << 16 | len`, 모든 8비트 형식에서 정확). 그래서 가중치 하나에 서로 의존하는 두 번(`lut` → `val_lut`) 대신 공유 메모리를 한 번만 읽습니다. `pgemv8` 대비 커널 속도가 x0.50–0.60에서 **x0.59–0.67**로 올랐습니다(불일치 0). Qwen3.5-0.8B FP8 `--hz`는 111 tok/s, 일반은 163 tok/s입니다.
- 🚀 **`LB = 10`(완료).** 보충 검사당 2기호 대신 3기호: 커널 속도는 `pgemv8`의 x0.67–0.79(CUDA, 융합 LUT 포함), Vulkan에서 x0.58–0.62(`LB = 12`에서는 x0.45)입니다. Qwen3.5-0.8B `--hz`는 **125 tok/s**(FP8과 INT8), 일반은 167 / 165 tok/s이며 출력은 같습니다. `LB = 10`은 크기를 조금 내줍니다(FP8 GEMV 가중치 `627.0 → 634.9 MiB`, `LB = 12` 대비). 위 표에는 두 변경이 모두 반영되어 있습니다.

차트는 `python3 scripts/render_benchmarks.py`가 [`assets/benchmarks.json`](../../assets/benchmarks.json)으로 그립니다. CI가 `--check`로 실행하며, 차트나 위 표가 JSON과 맞지 않으면 실패합니다.

---

⬅️ [숨은 양자화](hidden-quantization.md) · [🌐 모든 언어](../README.md) · [모델 벤치마크](model-benchmarks.md) ➡️
