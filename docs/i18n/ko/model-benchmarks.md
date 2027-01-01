🌐 [English](../../../docs/model-benchmarks.md) · [Русский](../ru/model-benchmarks.md) · [简体中文](../zh-CN/model-benchmarks.md) · [日本語](../ja/model-benchmarks.md) · **한국어** · [Español](../es/model-benchmarks.md) · [Português (Brasil)](../pt-BR/model-benchmarks.md) · [Français](../fr/model-benchmarks.md) · [Deutsch](../de/model-benchmarks.md) · [Italiano](../it/model-benchmarks.md) · [Türkçe](../tr/model-benchmarks.md)

[개요](README.md) · [명령줄](cli.md) · [서버](serving.md) · [디퓨전](diffusion.md) · [ComfyUI](comfyui.md) · [구형 GPU](older-gpus.md) · [숨은 양자화](hidden-quantization.md) · [임의 비트 폭과 8비트](varbit-and-8bit.md) · **모델 벤치마크** · [커뮤니티 벤치마크](community-benchmarks.md)

> 이 페이지는 번역본입니다. [영어 원문](../../model-benchmarks.md)과 내용이 다르면 원문이 우선합니다.

---

# 📊 모델 벤치마크

독립 실행 메가커널(`amafloat-run`)이 아래 모든 모델을 같은 가중치로 세 가지 방식으로 실행합니다. 이 모델과 GPU에서 측정한 결과이며, 일반적인 가속을 주장하는 것은 아닙니다.

[RTX 3050](#rtx-3050) · [추측 디코딩과 MTP](#speculative-decoding) · [4 GB에서 Gemma 4](#gemma-4-e2b-in-4-gb) · [T4](#t4) · [Nanbeige4.3-3B](#nanbeige43-3b-looped-layers) · [Phi-4-mini / Phi-3.5-mini](#phi-4-mini-and-phi-35-mini) · [Qwen4-35B-A3B](#qwen4-35b-a3b-routed-experts-in-host-ram) · [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b-full-precision-in-48-gb) · [Dory 2.0 4B](#dory-20-4b-four-loops-on-a-t4) · [디스크 크기](#size-on-disk) · [품질](#quality) · [측정 방법](#methodology) · [재현](#reproduce)

## ⚙️ 같은 가중치를 실행하는 세 가지 방식

| 방식 | 명령 | 디스크 | In VRAM |
| :--- | :--- | :--- | :--- |
| **safetensors → BF16** | `amafloat-run --model DIR` | 원본 체크포인트 | BF16 |
| **`.amaf` → BF16** | `--weights model.amaf` | ~67 % | BF16, 로드할 때 디코딩 |
| **`.amaf` → `--hz`** | `--weights model.amaf --hz` | ~67 % | 허프만 부호화, GEMV 안에서 디코딩 |

<a id="rtx-3050"></a>

## 💻 RTX 3050 Laptop · 4 GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-3050-benchmarks-dark.svg">
  <img src="../../assets/rtx-3050-benchmarks-light.svg" alt="RTX 3050: SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B, LFM3-1.7B, Gemma-4-E2B-it의 총 VRAM과 디코딩 속도, BF16 대 AmaFloat --hz" width="900">
</picture>

| 모델 | 방식 | 로드 | VRAM(총) | GEMV 가중치 | 디코딩, tok/s | BF16 대비 | PPL | BF16 대비 로짓 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **SmolLM2-360M** | safetensors → BF16 | 0.54 s | 936 MiB | 690 MiB | 195.5 (195.2–195.6) | — | 9.1807 | — |
| | `.amaf` → BF16 | 0.73 s | 936 MiB | 690 MiB | 195.1 (194.7–195.6) | −0.2 % | — | 동일 |
| | `.amaf` → `--hz` | 1.03 s | **744 MiB** | 510 MiB | **201.9** (201.2–202.6) | +3.3 % | 9.1807 | 동일 |
| **Qwen2.5-0.5B** | safetensors → BF16 | 0.65 s | 1064 MiB | 942 MiB | 153.0 (152.9–153.0) | — | 8.6705 | — |
| | `.amaf` → BF16 | 0.92 s | 1064 MiB | 942 MiB | 152.9 (152.8–153.0) | −0.1 % | — | 동일 |
| | `.amaf` → `--hz` | 1.26 s | **776 MiB** | 649 MiB | **174.3** (173.8–174.6) | +13.9 % | 8.6705 | 동일 |
| **Qwen3-0.6B** | safetensors → BF16 | 0.86 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | — | 12.5496 | — |
| | `.amaf` → BF16 | 1.10 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | 0.0 % | — | 동일 |
| | `.amaf` → `--hz` | 1.51 s | **1320 MiB** | 786 MiB | **147.1** (146.8–147.4) | +15.9 % | 12.5496 | 동일 |
| **Qwen3.5-0.8B** | safetensors → BF16 | 1.00 s | 1640 MiB | 1434 MiB | 101.9 (101.8–101.9) | — | 10.8164 | — |
| | `.amaf` → BF16 | 1.38 s | 1640 MiB | 1434 MiB | 101.9 (101.9–102.0) | 0.0 % | — | 동일 |
| | `.amaf` → `--hz` | 1.85 s | **1192 MiB** | 989 MiB | **121.3** (120.9–121.7) | +19.0 % | 10.8164 | 동일 |
| **LFM3-1.7B** | safetensors → BF16 | 2.39 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | — | 9.6590 | — |
| | `.amaf` → BF16 | 3.12 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | 0.0 % | — | 동일 |
| | `.amaf` → `--hz` | 3.89 s | **2440 MiB** | 2250 MiB | **58.2** (57.8–58.6) | +23.3 % | 9.6590 | 동일 |
| **Gemma-4-E2B-it** | safetensors → BF16 | — | 들어가지 않음 | 4384 MiB | — | — | — | — |
| | `.amaf` → BF16 | — | 들어가지 않음 | 4384 MiB | — | — | — | — |
| | `.amaf` → `--hz` | 7.47 s | **3144 MiB** | 2925 MiB | **42.5** (42.4–42.6) | — | 62.23 | [품질 참고](#quality) |

*GEMV 가중치*는 메가커널이 토큰마다 읽는 행렬입니다(레이어와 임베딩 / `lm_head`). *VRAM(총)*은 여기에 KV 캐시(Llama 계열은 4096토큰), 활성값, CUDA 컨텍스트를 더한 값입니다. 디코딩은 3라운드 평균이고 괄호 안은 최소–최대입니다.

**수치 읽는 법**

- 💾 **`.amaf` → BF16은 디스크만 절약합니다.** 약 33 %입니다. 로드 후에는 safetensors로 실행한 것과 같아서 VRAM도 속도도 같습니다. 로드는 캐시된 safetensors 파일보다 0.2–0.7 s 느립니다. 가중치를 CPU에서 1–4 GB/s로 디코딩하기 때문입니다.
- ⚡ **`.amaf` → `--hz`는 VRAM도 절약합니다.** 192–1056 MiB이며 GEMV 가중치는 26–32 % 줄어듭니다. 토큰마다 읽는 바이트가 적어 디코딩이 빨라지고, 이득은 모델이 클수록 커집니다: SmolLM2-360M +3 %, Qwen2.5-0.5B +14 %, Qwen3-0.6B +16 %, Qwen3.5-0.8B +19 %, **LFM3-1.7B +23 %**. 행렬을 GEMV 레이아웃으로 다시 부호화하므로 로드는 0.5–1.5 s 느립니다.
- 🐢 **SmolLM2-360M의 이득이 가장 작습니다.** GEMV가 짧아서 고정 비용(배리어, 어텐션, 정규화)이 스텝을 지배합니다.
- 🆕 **현재 엔진에서 측정**(2026-12-18, `fad432e`): 기본 HZ2 레이아웃(정방향/역방향 쌍 스트림, 쌍별 높이, `L2::128B` 프리페치 힌트)과 첫 측정 이후의 커널 개선이 들어 있습니다. 그 실행(HZ v1)과 비교해 `--hz`는 모든 모델에서 3–7 % 빠르고(Qwen3.5-0.8B `117.7 → 121.3`, LFM3-1.7B `56.4 → 58.2`, Qwen2.5-0.5B `163.2 → 174.3 tok/s`), BF16은 0–2 % 움직였으며, `--hz` GEMV 가중치는 ~2 % 작고, Gemma-4-E2B-it 로드는 11 s에서 7.5 s로 줄었습니다.

<a id="speculative-decoding"></a>

### ⚡ RTX 3050의 추측 디코딩(`--spec` / `--mtp`)

CUDA 메가커널은 일반 디코딩과 **바이트 단위로 동일한 탐욕 출력**을 내는 T토큰 검증을 지원합니다(`SPEC_T = 4`, BF16, `--hz`, `--kvz`, split-K). `--spec`은 Dory 2.0을 제외한 모든 지원 모델에서 컨텍스트의 프롬프트 룩업으로 초안을 만들고, `--mtp`(Qwen3.5와 SenseNova-Loop, `--spec` 포함, `--kvz`와 함께 쓸 수 없음)는 모델에 내장된 `mtp.*` 헤드로 초안을 만듭니다.

| 모델과 모드 | 작업 | 일반 | 추측 디코딩 | 가속 |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | 코드 편집 | 127 tok/s | **226 tok/s** | ×1.78 |
| **Qwen3-0.6B** (`BF16 --spec`) | 반복 목록 | 127 tok/s | **345 tok/s** | ×2.71 |
| **Qwen3-0.6B** (`--hz --spec`) | 코드 편집 / 반복 목록 | 147 / 149 tok/s | **194 / 304 tok/s** | ×1.33 / ×2.03 |
| **Qwen3.5-0.8B** (`BF16 --spec`) | 코드 편집 | 102 tok/s | **277 tok/s** | ×2.72 |
| **Qwen3.5-0.8B** (`--hz --spec`) | 코드 편집 | 121 tok/s | **246 tok/s** | ×2.04 |
| **Qwen3.5-0.8B**(`BF16 --mtp`, 400 tok) | 이야기 / 요약 / 코드 / 코드 편집 | 102 tok/s | **129 / 133 / 189 / 253 tok/s** | ×1.27 – ×2.49 |
| **Qwen3.5-0.8B**(`--hz --mtp`, 400 tok) | 이야기 / 요약 / 코드 / 코드 편집 | 121 tok/s | 116 / 121 / **171 / 229 tok/s** | 최대 ×1.90 |

탐욕, `--chat`, 최대 400토큰, 일반 / 추측 교차 3라운드 평균. 출력은 모든 라운드에서 바이트 단위로 동일합니다. `--hz`에서는 검증 스텝이 ALU 병목이라 산문에서 초안의 이득이 작습니다. DFlash 2 초안 모델(`--dflash`)은 T4에서 측정했습니다: [Nanbeige4.3-3B와 DFlash 2](#nanbeige-dflash2).

<a id="gemma-4-e2b-in-4-gb"></a>

### 💎 4 GB에서 Gemma 4 E2B

"E2B"는 *유효* 파라미터를 센 것으로 토큰당 약 2 B입니다. 텍스트 디코더 전체는 약 4.7 B입니다:

| 부분 | 파라미터 | BF16 | AmaFloat `--hz` |
| :--- | ---: | ---: | ---: |
| 디코더 레이어 35개 | ~1.9 B | 3590 MiB | |
| 임베딩(262144 × 1536, `lm_head`와 공유) | ~0.4 B | 768 MiB | |
| 레이어별 입력 프로젝션 | ~14 M | 26 MiB | |
| **토큰마다 읽는 GEMV 가중치(VRAM)** | | **4384 MiB** | **2925 MiB** |
| 레이어별 임베딩 표(토큰당 한 행) | ~2.35 B | 4.7 GB, 고정된 호스트 RAM | 같음 |
| **총 VRAM** | | **4 GB에 들어가지 않음** | **3144 MiB**(≈ 600 MiB 여유) |

레이어별 임베딩 표는 토큰마다 17.5 KB 행 하나를 PCIe로 읽으므로 두 경우 모두 호스트 RAM에 둡니다. 이것을 빼도 BF16은 KV 캐시나 활성값을 더하기 전에 이미 4 GB 카드를 넘습니다. `--hz`면 같은 가중치가 여유 있게 들어가고 **42.5 tok/s**로 디코딩합니다.

<a id="t4"></a>

## 🖥️ Tesla T4 · 16 GB: AmaFloat로만 들어가는 7–9B 모델

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/t4-benchmarks-dark.svg">
  <img src="../../assets/t4-benchmarks-light.svg" alt="Tesla T4: AmaFloat --hz로 실행한 Qwen2.5-7B, Qwen3-8B, Qwen3.5-9B의 총 VRAM과 디코딩 속도. BF16은 메모리 부족" width="900">
</picture>

| 모델 | BF16 GEMV 가중치 | BF16 | `--hz` GEMV 가중치 | `--hz` VRAM(총) | `--hz` 디코딩, tok/s | PPL (`--hz`) |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| **Qwen2.5-7B-Instruct** | 14525 MiB | **들어가지 않음** | 9990 MiB | **10344 MiB** | **16.7** (16.5–16.9) | 5.6715 |
| **Qwen3-8B** | ~15620 MiB | **들어가지 않음**(메모리 부족) | 10834 MiB | **11528 MiB** | **15.4** (15.35–15.36) | 6.9200 |
| **Qwen3.5-9B** | ~17076 MiB | **들어가지 않음**(메모리 부족) | 11681 MiB | **12104 MiB** | **15.2**(1회 실행) | 5.5244 |
| **SenseNova-Loop-9B** ³ | ~17076 MiB | **들어가지 않음** | 11549 MiB | **12754 MiB** | **8.3**(1회 실행) | — |

~ 표시된 BF16 GEMV 크기는 형태에서 계산한 값입니다. BF16 실행은 그것을 출력하기 전에 멈춥니다.

³ [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat)는 레이어 32개 중 24개를 두 번 실행하므로 토큰당 레이어 패스가 56회이고, VRAM에는 패스별 KV 캐시(448 MiB)가 포함됩니다. 250토큰이며, [변경 기록](../../../CHANGELOG.md)에 있는 `--kvz` 분할 변경 직전 빌드에서 측정했습니다. `--mtp`(13556 MiB)에서도 텍스트는 같습니다. 모델 자체 `transformers` 코드(BF16)와 비교해 엔진은 64스텝 중 64스텝에서 같은 탐욕 토큰을 고릅니다. `--kvz`는 448 MiB 대신 347 MiB를 쓰고, 100토큰의 로짓이 비트 단위로 동일합니다.

- ⏱️ T4 VM에서 **로드에 130–150 s가 걸립니다.** 가중치를 CPU 코어 2개로 GEMV 레이아웃에 맞춰 다시 부호화하기 때문입니다. 호스트 RAM 최대치는 7–8 GB입니다. 텐서를 매핑된 `.safetensors`에서 바로 읽거나 `.amaf`에서 하나씩 디코딩하므로 RAM보다 큰 모델도 로드됩니다.
- 🐢 **BF16이 들어가는 경우 T4에서 `--hz`는 약 10 % 느립니다**(Qwen3-0.6B: 171 → 153 tok/s, Qwen3.5-0.8B: 144 → 132). T4는 대역폭 바이트당 연산 능력이 작아서 메모리 읽기가 아니라 허프만 스트림 디코딩이 병목이 됩니다. RTX 3050에서는 같은 커널이 BF16보다 3–23 % 빠릅니다. T4에서 얻는 것은 메모리입니다. 다른 방법으로는 들어가지 않는 7–9B 모델이 실행됩니다.

<a id="nanbeige43-3b-looped-layers"></a>

### 🔁 Nanbeige4.3-3B: 반복 레이어

[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B)는 Llama 레이어 22개를 **토큰당 두 번** 실행합니다(`num_loops: 2`). 가중치는 같고, KV 캐시는 패스마다 따로 두며, 패스 사이에 잔차에 최종 정규화를 적용합니다. 토큰마다 레이어를 두 번 읽으므로 토큰당 읽는 양은 6–7B 모델과 비슷합니다.

| 방식 | 로드 | VRAM(총) | GEMV 가중치 | 디코딩, tok/s | BF16 대비 | PPL | BF16 대비 로짓 |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16 | 43.1 s | 8914 MiB | 7953 MiB | 18.7 (18.70–18.73) | — | 21.5205 | — |
| `.amaf` → BF16 | 41.3 s | 8914 MiB | 7953 MiB | 18.7 (18.69–18.70) | −0.1 % | — | 동일 |
| `.amaf` → `--hz` | 76.9 s | **6706 MiB** | 5487 MiB | 15.0 (15.00–15.04) | −19.8 % | 21.5205 | 동일 |

- 💾 **`--hz`는 VRAM을 2.2 GB 절약합니다**(GEMV 가중치 −31 %). T4에서 디코딩은 20 % 느립니다. 각 가중치를 토큰당 두 번 디코딩하고, T4는 허프만 스트림에서 연산이 병목이기 때문입니다(위 참고). 바이트당 연산 능력이 큰 GPU에서는 같은 커널이 다른 모델에서 BF16을 앞섭니다(RTX 3050: +3–23 %). 이 3B 모델은 `--hz`(6.7 GB)로도 4 GB에 들어가지 않아 T4에서만 측정했습니다.
- 🧾 **같은 T4의 `transformers`**(BF16, eager attention): 기본 프롬프트의 다음 토큰 top-5가 같고(4위와 5위만 바뀜), 최상위 로짓 26.9에서 로짓 차이는 0.83 이내(평균 0.19), 같은 1023토큰의 퍼플렉시티는 21.5536 대 21.5205(NLL −0.05 %)입니다. 합산 순서가 다른 레이어 패스 44회를 거친 결과입니다. 작은 무작위 Nanbeige(레이어 3개 × 2회)에서 메가커널은 `transformers` BF16 자체만큼 `fp32` 모델에 가깝습니다(NLL 12.8998, fp32 12.8995, BF16 12.9024). 디코딩, 배치 프리필, `--hz`, `--kvz` 모두 그렇습니다.
- 🧩 FP8 / INT8 / INT4 / GGUF 변형은 이미 양자화되어 있습니다. AmaFloat는 BF16만 압축합니다.

<a id="nanbeige-dflash2"></a>

#### ⚡ DFlash 2 초안 모델을 쓰는 추측 디코딩(T4)

[Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2)는 5레이어 블록 디퓨전 초안 모델입니다(1.745 GB → `.amaf`로 **1.173 GB**, 67.2 %). `--dflash`를 쓰면 메가커널에서 타깃의 은닉 상태를 읽어 7토큰 블록을 작성하고, 4토큰 검증이 앞의 3개를 확인합니다. `--spec`(프롬프트 룩업)과 `--dflash`는 별개의 모드이며, 각각 같은 타깃의 일반 디코딩과 비교합니다:

| 타깃 | 작업 | 일반 | `--spec`(프롬프트 룩업) | `--dflash`(DFlash 2) |
| :--- | :--- | ---: | ---: | ---: |
| `.amaf` → BF16 | 채팅(하늘 색) | 18.7 tok/s | 19.0 tok/s · ×1.01 · 1.30 tok/verify | **24.7 tok/s · ×1.32** · 2.19 tok/verify |
| `.amaf` → BF16 | 코드(ISO 8601 파서) | 18.7 tok/s | 24.3 tok/s · ×1.30 · 1.92 tok/verify | **33.4 tok/s · ×1.79** · 2.85 tok/verify |
| `.amaf` → BF16 | 수학(기차 두 대) | 18.6 tok/s | 23.4 tok/s · ×1.26 · 1.79 tok/verify | **35.3 tok/s · ×1.90** · 3.05 tok/verify |
| `.amaf` → `--hz` | 채팅 | 16.2 tok/s | 15.5 tok/s · ×0.96 · 1.29 tok/verify | **20.1 tok/s · ×1.24** · 2.17 tok/verify |
| `.amaf` → `--hz` | 코드 | 16.1 tok/s | 20.3 tok/s · ×1.26 · 1.93 tok/verify | **28.5 tok/s · ×1.77** · 2.85 tok/verify |
| `.amaf` → `--hz` | 수학 | 16.1 tok/s | 19.2 tok/s · ×1.19 · 1.80 tok/verify | **28.8 tok/s · ×1.79** · 3.05 tok/verify |

> [!NOTE]
> **수치 읽는 법.** "tok/verify"는 검증 한 번이 만드는 토큰 수입니다(수락된 초안과 타깃 자신의 다음 토큰, 최대 4). T4에서 DFlash 한 사이클은 약 **초안 18 ms + 검증 68 ms**(BF16. `--hz`에서는 82–87 ms)이고 일반 스텝은 53 ms이므로, 검증당 약 1.6토큰부터 이득입니다. 프롬프트 룩업은 초안이 공짜라서 약 1.3이 손익분기점이고, 코드와 수학에서만 이를 넘습니다. 출력은 6회 실행 모두에서(이전 빌드의 6회에서도) 일반 디코딩과 **바이트 단위로 동일**하며, 초안은 z-lab의 PyTorch 레퍼런스 초안 모델과 95 %의 위치에서 일치합니다.

- 📏 탐욕, `--chat`, 400토큰, `--ctx 2048`, 그래픽 클록 1590 MHz 고정, 칸마다 1회 실행(일반과 `--spec`은 이전 2라운드 실행과 1 % 이내로 일치). VRAM: 일반 8.4 GB, 초안 모델 포함 12.1 GB(BF16). 이후 드래프터는 임베딩과 `lm_head`를 복사하지 않습니다: BF16에서 10.6 GB, `--hz`에서 7.9 GB.
- 🔩 **T4용 수정 두 가지 덕분에 가능했습니다.** MLP down 프로젝션의 4토큰 검증(4 × 10752개 BF16 입력, 86 KB)이 T4의 공유 메모리 64 KB를 넘어서, 들어가지 않는 토큰은 전역 메모리에 둡니다(`_xg` 검증 빌드, 합산 순서는 같음). 또 `sm_75`의 cuBLAS BF16 GEMM은(BF16 텐서 코어가 없어) 30–55 GB/s에 그쳐, 초안 모델의 8행 GEMM에는 자체 GEMV 커널을 씁니다(초안 78 ms → 18 ms).
- 🧪 **8토큰 검증**(초안 7개 전부)은 검증당 토큰이 더 많지만(2.44 / 3.84 / 4.16) T4에서 108–111 ms가 걸려 세 프롬프트 모두에서 느립니다(18.8 / 29.7 / 32.4 tok/s). 그래서 4토큰 검증을 유지합니다.

<a id="phi-4-mini-and-phi-35-mini"></a>

### 🔷 Phi-4-mini와 Phi-3.5-mini

둘 다 3.8 B Phi-3 디코더입니다(`model_type`은 `phi3`, 합쳐진 `qkv_proj` / `gate_up_proj`, `longrope`). [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct)는 그룹 쿼리 어텐션, 헤드 차원 128 중 96에 RoPE, 공유 임베딩이 있는 200k 어휘를 씁니다. [Phi-3.5-mini-instruct](https://huggingface.co/microsoft/Phi-3.5-mini-instruct)는 96차원 KV 헤드가 32개라서 컨텍스트 4096에서 KV 캐시가 1.5 GB입니다.

| 모델 | 방식 | 로드 | VRAM(총) | GEMV 가중치 | 디코딩, tok/s | BF16 대비 | PPL | BF16 대비 로짓 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **Phi-4-mini-instruct** | safetensors → BF16 | 24–36 s | 8050 MiB | 7316 MiB | 33.7 (33.61–33.70) | — | 6.5479 | — |
| | `.amaf` → BF16 | 31–36 s | 8050 MiB | 7316 MiB | 33.6 (33.59–33.69) | 0.0 % | — | 동일 |
| | `.amaf` → `--hz` | 50–62 s | **5938 MiB** | 5024 MiB | 29.1 (28.91–29.40) | −13.4 % | 6.5479 | 동일 |
| | `.amaf` → `--hz --kvz` | 59 s | **5874 MiB** | 5024 MiB | 28.3(1회 실행) | | | argmax 동일 ¹ |
| **Phi-3.5-mini-instruct** | safetensors → BF16 | 27–35 s | 9042 MiB | 7288 MiB | 34.5 (34.51–34.54) | — | 4.4566 | — |
| | `.amaf` → BF16 | 32–35 s | 9042 MiB | 7288 MiB | 34.5 (34.50–34.51) | 0.0 % | — | 동일 |
| | `.amaf` → `--hz` | 48–53 s | **6930 MiB** | 4977 MiB | 29.8 (29.70–29.92) | −13.7 % | 4.4566 | 동일 |
| | `.amaf` → `--hz --kvz` | 48 s | **6642 MiB** | 4977 MiB | 29.0(1회 실행) | | | 동일 |

¹ `--kvz`가 어텐션 키를 다르게 나누던 0.3.0 이전에 측정했습니다(로짓 차이 0.25 이내). 0.3.0부터는 둘이 같은 분할을 써서 로짓이 비트 단위로 동일합니다([변경 기록](../../../CHANGELOG.md)).

- 💾 **`--hz`는 둘 다 VRAM을 2.1 GB 절약합니다**(GEMV 가중치 −31 %). `--kvz`는 컨텍스트 4096의 KV 캐시를 `512 → 406 MiB`(Phi-4-mini), `1536 → 1222 MiB`(Phi-3.5-mini)로 줄입니다. T4에서 디코딩은 다른 모델과 마찬가지로 13–14 % 느립니다. 메모리가 아니라 허프만 스트림이 병목입니다. 둘 다 `--hz`로도 4 GB에 들어가지 않아 T4에서만 측정했습니다.
- 🧾 **같은 T4의 `transformers` 5.27.1**(BF16, eager attention): 기본 프롬프트의 다음 토큰이 같고(` Paris`), 로짓 차이는 0.375 / 0.25 이내(평균 0.045 / 0.058), 같은 1023토큰의 퍼플렉시티는 `6.5616` 대 `6.5479`(Phi-4-mini, NLL −0.11 %), `4.4608` 대 `4.4566`(Phi-3.5-mini, NLL −0.06 %)입니다. 엔진은 `--ctx 4096`(기본값)까지 longrope의 short 계수를 쓰며, 이는 `transformers`가 그런 길이의 시퀀스에서 하는 것과 같습니다. `--ctx`가 더 크면 전체 컨텍스트에 long 계수를 씁니다.
- 📥 바로 내려받기: [AmaLS367/Phi-4-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-4-mini-instruct-AmaFloat), [AmaLS367/Phi-3.5-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-3.5-mini-instruct-AmaFloat).

<a id="kvz-t4"></a>

### 🗜️ T4의 무손실 KV 캐시(`--kvz`)

BF16 캐시 대 `--kvz`, `--ctx 8192`, 3255토큰 WikiText-2 프롬프트(배치 프리필) 뒤 256토큰 디코딩. SM 클록은 1590 MHz로 고정(`nvidia-smi -lgc 1590`). 고정하지 않으면 같은 실행이 라운드마다 최대 35 % 달라졌습니다. 디코딩: 실행 파일 `95f6fc7`. 퍼플렉시티는 `cf90abe`로 `wiki.test.raw`에서 다시 측정했습니다.

| 모델 | `--ctx 8192`의 KV 캐시 | 컨텍스트 ~3.3k에서 디코딩, ms/token | PPL BF16 캐시 → `--kvz` | 오버플로 풀 |
| :--- | ---: | :--- | :--- | ---: |
| Qwen3-0.6B | 896 → 704 MiB (0.79×) | 8.33 → 9.63 (+15.6 %) | 15.175 → 15.152 | 0.24 MiB |
| Llama-3.2-3B-Instruct | 896 → 705 MiB (0.79×) | 30.93 → 31.81 (+2.9 %) | 9.022 → 9.022 | 0 |
| Qwen2.5-7B-Instruct (`--hz`) | 448 → 356 MiB (0.80×) | 70.91 → 71.17 (+0.4 %) | 4.557 → 4.556 | 0.03 MiB |
| Qwen3-8B (`--hz`) | 1152 → 909 MiB (0.79×) | 76.79 → 77.51 (+0.9 %) | 7.271 → 7.271 | 0.67 MiB |
| Qwen3.5-9B (`--hz`) | 256 → 198 MiB (0.77×) | 75.25 → 76.42 (+1.6 %) | 6.640 → 6.631 | 0.01 MiB |

- 📉 **모델이 클수록 `--kvz`의 비용이 작습니다.** 스텝에서 어텐션 비중이 작아져 캐시 행 디코딩이 가중치 읽기에 묻히기 때문입니다(7–9B에서 +0.4–1.6 %, Qwen3-0.6B에서 +15.6 %).
- 📦 다섯 모델 모두에서 **오버플로 풀은 거의 비어 있습니다**(최대 0.67 MiB, 캐시의 0.1 % 미만). K/V 행이 고정 스트라이드 형식에 들어맞습니다. Llama 3.2와 Qwen2.5-7B(KV 헤드당 q 헤드 7개, 그래서 그룹마다 헤드 하나는 짝 없이 실행)는 KVZ에 새로 추가된 계열입니다.
- 🎯 **퍼플렉시티 차이는 0.2 % 이내입니다.** 캐시 자체는 비트 단위로 정확하며, 차이는 분할된 디코딩 어텐션의 합산 순서에서 나왔습니다. 0.3.0부터 `--kvz`는 일반 캐시와 같은 분할을 쓰므로 로짓이 비트 단위로 동일합니다([README](README.md#kvz) 참고).

디코딩: 4라운드 중앙값, BF16과 `--kvz` 교차 실행. 퍼플렉시티: WikiText-2 테스트에서 처음 1024토큰을 프리필하고 다음 1024토큰을 평가(`--ppl-tokens 2048 --ppl-prefill 1024`)했으므로 위의 PPL 열과 비교할 수 없습니다.

<a id="qwen4-35b-a3b-routed-experts-in-host-ram"></a>

## 🧩 Qwen4-35B-A3B: 호스트 RAM의 라우팅 전문가

Qwen4 MoE: 레이어 40개(Gated DeltaNet + QSA 희소 어텐션), 하이퍼 커넥션 스트림 4개, 전문가 256개(top 8)와 공유 전문가 하나, n-gram 임베딩. BF16으로 114 GB이고 그중 64 GB가 라우팅 전문가입니다. 메가커널은 전문가를 뺀 모든 것을 VRAM에 두고 전문가는 레이어별로 배치합니다. `--expert-vram`(MiB)이 허락하는 만큼 VRAM에, 나머지는 페이지 고정된 호스트 RAM에 두고 GPU가 PCIe로 읽는데, 레이어와 토큰마다 선택된 전문가 8개만 읽습니다. n-gram 표(~40 GB)는 로드하지 않습니다. 토큰에 필요한 16개 행을 매핑된 체크포인트에서 읽고, `.amaf`에서는 그 행이 들어 있는 부호화 블록만 디코딩합니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="L40S에서의 Qwen4-35B-A3B: BF16과 --hz의 전문가 배치별로 라우팅 전문가가 쓰는 호스트 RAM과 디코딩 속도" width="900">
</picture>

**"RTX 5090 예산"**은 32 GB 카드를 흉내 낸 것입니다. `--expert-vram 24000`이 전문가에 24000 MiB를 주고, 모델의 나머지와 캐시, CUDA 컨텍스트를 합쳐 총 ~28 GB가 됩니다.

| 방식 | 전문가: VRAM + 호스트 RAM | VRAM(우리 프로세스) | 호스트 RAM(우리 프로세스) | 로드 | 디코딩, tok/s | BF16 대비 | PPL | BF16 대비 로짓 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16, 5090 예산 | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 34 s | 15.3 (14.3–15.9) | — | 3.9453 | — |
| `.amaf` → BF16, 5090 예산 | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 47 s | 15.4 (14.6–15.8) | +0.5 % | — | 동일 |
| safetensors → `--hz`, 5090 예산 | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 60 s | **22.3** (22.31–22.35) | +46 % | — | 동일 |
| `.amaf` → `--hz`, 5090 예산 | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 62 s | **22.3** (22.27–22.29) | +45 % | 3.9453 | 동일 |
| `.amaf` → `--hz`, VRAM 가득(전문가의 85 %) | 38179 + 6741 MiB | 42308 MiB | 6741 MiB | 61 s | **42.6** (42.52–42.62) | | | 동일 |
| `.amaf` → `--hz`, 모든 전문가를 호스트 RAM에 | 0 + 44920 MiB | **4129 MiB** | 44920 MiB | 67 s | 12.6 (12.57–12.59) | | | 동일 |

- 🗜️ **전문가는 73 %로 압축됩니다.** 61440 MiB가 아닌 44920 MiB입니다. 같은 VRAM 예산에서 호스트 RAM이 17 GB 줄고(64 GB 컴퓨터라면 토큰당 ~20 KB로 ~800k토큰의 KV 캐시를 더 담을 수 있음. QSA가 스텝마다 선택된 ~2k토큰만 읽기 때문), PCIe를 지나는 바이트가 줄어 디코딩이 45 % 빨라집니다.
- 🔌 **PCIe 읽기가 병목입니다.** 호스트 RAM의 전문가 GEMV가 스텝 대부분을 차지합니다. 제로 카피 읽기는 PCIe 4.0의 25 GB/s 중 약 10 GB/s에 이릅니다(`AMAF_Q4_PROFILE=1`은 연산별 시간을 출력). 전문가의 85 %가 VRAM에 있으면 같은 모델이 42.6 tok/s로 디코딩합니다.
- 📄 **`.amaf` → `--hz`는 safetensors → `--hz`만큼 빠릅니다.** 부호화된 파일에서 n-gram 행을 읽는 비용은 측정되지 않을 정도입니다. `.amaf` → BF16은 로드가 13 s 느립니다(로드하면서 디코딩).
- 💬 **채팅**(`--chat`, 사고 끔)은 조리 있게 답합니다. 예를 들어 "Explain in two sentences why the sky is blue."에 레일리 산란을 두 문장으로 설명합니다.

### ⚡ 전문가 캐시: `--expert-cache`

`--expert-cache`를 쓰면 전문가용 VRAM이 최근에 쓴 전문가의 캐시가 됩니다. 토큰마다 호스트가 각 전문가의 선택 빈도(감쇠 카운트)를 읽고, 인기 전문가를 최대 32개까지 별도 스트림의 DMA(제로 카피 읽기보다 ~2.5x 빠름)로 VRAM에 복사해 가장 덜 쓰는 것과 바꿉니다. 복사는 다음 토큰 동안 이루어지고 그다음 토큰부터 쓰입니다. 대화는 같은 소수의 전문가를 계속 고르므로 캐시가 금세 그 대부분을 담습니다.

**CUDA에서는 모든 전문가를 한 번만 보관합니다.** VRAM 아니면 호스트 RAM이며, VRAM에 들어오는 것과 나가는 것이 자리를 바꿉니다. 그 전에는 호스트 RAM이 모든 전문가의 사본을 가졌습니다(Vulkan과 Metal, 그리고 `AMAF_EC_COPIES=1`인 CUDA에서는 지금도 그렇습니다).

L40S, `.amaf` → `--hz`, 같은 실행 파일과 같은 컨테이너, 아래 채팅 프롬프트, 400토큰:

| 전문가 VRAM | 호스트 RAM, 한 번 보관 | 호스트 RAM, 전체 사본 | 디코딩, 한 번 보관 | 디코딩, 전체 사본 |
| ---: | ---: | ---: | ---: | ---: |
| 24000 MiB | **22217 MiB** | 44920 MiB | 57.6 tok/s | 58.8, 59.0 tok/s |
| 24000 MiB, 2337토큰 프롬프트 | **22217 MiB** | 44920 MiB | 49.1 tok/s | 48.8 tok/s |
| 10500 MiB | **35670 MiB** | 44920 MiB | 35.9 tok/s | 37.0 tok/s |

- 💾 **24 GB 예산에서 호스트 RAM이 절반**이고, 디코딩 속도는 0–3 % 내줍니다. 10500 MiB에서 400토큰 전체의 로짓이 비트 단위로 동일합니다. 2337토큰 프롬프트는 2.8 s가 아닌 3.0 s가 걸립니다. n-gram 행의 디스크 캐시가 비어 있던 첫 실행은 48.1 tok/s였고 제외했습니다.
- ↔️ 축출되는 전문가는 새 전문가가 들어오는 동시에 PCIe를 반대 방향으로 지나갑니다. 양쪽에 64개씩 둔 여유 슬롯(전문가의 ~1 %)이 전송 중인 사본을 담습니다.

아래 측정은 모든 전문가의 사본을 보관하던 버전의 것입니다.

L40S, 5090 예산(`--expert-vram 24000`), `.amaf` → `--hz`, `--chat`에 *"Write a detailed technical explanation of how a CPU cache hierarchy works, with code examples in C."*, 400토큰, 2라운드, 방식 교차:

| 배치 | 전문가: VRAM + 호스트 RAM | 호스트 RAM(우리 프로세스) | VRAM에서 처리된 선택 | 디코딩, tok/s | 정적 대비 | 텍스트 |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| 정적: 레이어 전체를 VRAM에 | 23583 + 21337 MiB | 21337 MiB | 52.5 % | 21.8 (21.0–22.7) | — | — |
| `--expert-cache` | 23998(캐시) + 44920 MiB | 44920 MiB | **89.8 %** | **57.1** (57.11–57.13) | **×2.6** | 동일 |

캐시는 프롬프트에서도 배웁니다. 프롬프트 16토큰마다(`AMAF_EC_PREFILL`) 카운트를 읽고 전문가를 복사하므로, 답변이 데워진 캐시로 시작하고 프롬프트 자체도 빨라집니다(Qwen4는 프롬프트를 토큰 단위로 입력). 같은 구성, 2146토큰 프롬프트(이 프로젝트 README의 처음 6000자, 이어서 *"Summarize the document above in detail, section by section."*), 400토큰, 2라운드:

| 배치 | 프롬프트, s | 프롬프트, tok/s | 디코딩, tok/s | VRAM에서 처리된 선택 | 텍스트 |
| :--- | ---: | ---: | :--- | ---: | :--- |
| 정적: 레이어 전체를 VRAM에 | 94.2 | 22.8 | 20.9 (20.4–21.4) | 52.5 % | — |
| `--expert-cache`, 프롬프트에서 배우지 않음 | 99.6 | 21.6 | 45.9 (45.7–46.1) | 57.5 % | 동일 |
| `--expert-cache` | **42.2** | **50.9** | **51.6** (51.4–51.7) | **90.6 %** | 동일 |

- 🎯 **캐시는 ~100토큰 안에 데워집니다.** 라우팅 기록을 재생하면 처음 100토큰에서 적중률 ~80 %, 그 뒤로 ~95 %입니다. 400토큰 동안 전문가 5701개를 복사했습니다(토큰당 ~14개, ~60 MiB).
- 💾 **대가는 호스트 RAM이었습니다.** 44920 MiB로 정적 배치보다 23.6 GB 많았습니다. 지금 CUDA에서는 22217 MiB로 정적 배치와 비슷합니다(위 표).
- ✅ **같은 출력:** 배치는 바이트를 읽는 위치만 바꿉니다. 400토큰 텍스트는 정적 실행과 동일합니다.
- 🎛️ 튜닝(환경 변수): `AMAF_EC_SWAPS`는 토큰당 복사 수(32), `AMAF_EC_DECAY`는 카운트의 토큰당 감쇠(0.95), `AMAF_EC_MARGIN`은 새 전문가가 축출될 것보다 얼마나 더 인기 있어야 하는지(0.5)입니다. `AMAF_EC_COPIES=1`은 모든 전문가의 사본을 호스트 RAM에 둡니다. `AMAF_Q4_ROUTES=file`은 스텝마다 라우팅을 기록합니다.


📥 바로 내려받기: [AmaLS367/Qwen4-35B-A3B-AmaFloat](https://huggingface.co/AmaLS367/Qwen4-35B-A3B-AmaFloat).

<a id="muse-glimmer-15-30b-full-precision-in-48-gb"></a>

## 🌟 Muse Glimmer 1.5 30B: 48 GB에서 전체 정밀도

Muse Glimmer 1.5(`muse_glimmer`, 텍스트 디코더): 밀집, hidden 6656 레이어 52개, 슬라이딩 윈도(2048) RoPE 레이어 39개와 전역 NoPE 레이어 13개, 어텐션 출력에 채널별 시그모이드 게이트가 있는 GQA 32 / 2, 가중치 없는 q / k 정규화(q에 3.87을 곱함), `(1 + w)` 샌드위치 정규화, 임베딩의 가중치 없는 정규화, 0.196을 곱한 로짓에 20의 소프트캡. BF16으로 59.6 GB이고 그중 53126 MiB가 텍스트 디코더 행렬입니다. KV 캐시와 CUDA 컨텍스트를 더하면 BF16에는 80 GB 카드가 필요합니다. `--hz`면 행렬이 36343 MiB가 되어 48 GB 카드에서 실행됩니다. 아래 수치는 CUDA 기준입니다. `--backend vulkan` / `metal`도 같은 모델을 실행합니다(작은 무작위 Muse Glimmer 모델로 CUDA 및 `transformers`와 대조함. 30B 자체는 아직 Vulkan GPU나 Mac에서 실행하지 않음).

NVIDIA A100-SXM4 80 GB와 L40S 48 GB(Modal), 드라이버 620.70, CUDA 12.8. 디코딩: 배치 1, 탐욕, 기본 프롬프트, 400토큰, 3라운드, 방식 교차.

| GPU | 방식 | VRAM(사용 중) | 로드 | 디코딩, tok/s | BF16 대비 | PPL | BF16 대비 로짓 |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| A100 80 GB | safetensors → BF16 | 54747 MiB | 64–105 s | 25.82 (25.82–25.82) | — | 4.8861 | — |
| A100 80 GB | `.amaf` → BF16 | 54747 MiB | 73–94 s | 25.82 (25.81–25.82) | 0.0 % | — | 동일 |
| A100 80 GB | safetensors → `--hz` | **38683 MiB** | 69–83 s | 24.69 (24.68–24.71) | −4.4 % | — | 동일 |
| A100 80 GB | `.amaf` → `--hz` | **38683 MiB** | 80–98 s | 24.70 (24.70–24.71) | −4.3 % | 4.8861 | 동일 |
| A100 80 GB | `.amaf` → `--hz --kvz` | 38683 MiB | | 22.53(1라운드) | −12.7 % | — | 동일 |
| **L40S 48 GB** | **`.amaf` → `--hz`** | **38551 MiB** | 46–79 s | **17.59** (17.59–17.59) | BF16은 들어가지 않음 | 4.8882 | |

- 💾 같은 로짓에 **VRAM 16064 MiB 감소.** 양자화하지 않은 모델을 80 GB GPU 대신 48 GB GPU(L40S, RTX 6000 Ada, A6000)에서 실행할 수 있게 됩니다.
- 🧮 **A100에서는 `--hz`가 4 % 느립니다.** 2 TB/s HBM이 BF16 가중치 53 GB를 충분히 빨리 읽어서, 허프만 디코딩 비용이 절약한 바이트보다 큽니다(25.8 tok/s는 토큰당 53 GB 기준 A100 상한의 70 %). 메모리가 느리면 위의 작은 모델들처럼 반대로 기웁니다.
- 🔁 **PPL은 A100에서 4.8861, L40S에서 4.8882입니다.** 한 GPU에서는 BF16과 `--hz`의 합산 순서가 같지만, GPU가 다르면 SM에 작업을 나누는 방식이 다릅니다.
- 🗜️ `--kvz`: 기본 컨텍스트 4096에서 KV 캐시 208.0 → 175.5 MiB(0.84×), 로짓 동일, 오버플로 행 없음.
- ✅ 실제 체크포인트에서 `transformers` 5.28.0.dev0(BF16, A100)과 대조했습니다. 같은 1023토큰의 퍼플렉시티 4.8935 대 4.8861(NLL 0.1 %), 기본 프롬프트의 다음 토큰 top-4 동일, 마지막 위치 로짓 차이는 평균 0.020 이내(최대 0.19)입니다. 작은 무작위 Muse Glimmer 모델(`scripts/make_tiny_muse.py`, hidden 512와 6656)에서 메가커널은 `transformers` BF16 자체만큼 `f32` `transformers` 모델에 가깝습니다.
- 💬 `--chat`은 모델 자체 템플릿을 렌더링합니다(`transformers`의 `apply_chat_template`과 같은 텍스트). 기본 추론 강도(`xhigh`)에서는 모델이 답하기 전에 비공개로 추론합니다.
- `.amaf` 샤드에는 지각 인코더를 포함한 체크포인트 전체가 들어 있으며, 메가커널은 텍스트 디코더만 로드합니다.

📥 바로 내려받기: [AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat](https://huggingface.co/AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat).

<a id="dory-20-4b-four-loops-on-a-t4"></a>

## 🐟 Dory 2.0 4B: T4에서 네 번 반복

NVIDIA Nemotron-Labs-Dory2.0-4B(`dory2`): hidden 3072인 단일 블록 레이어 52개 중 가운데 24개가 가중치를 공유하며 토큰당 최대 네 번 실행됩니다. 4회 반복이면 블록 패스가 124회입니다: Gated DeltaProduct 56, ReLU² MLP 53, 어텐션 15. 각 패스는 자체 순환 상태나 KV 캐시와 자체 변조를 가집니다.

Tesla T4 16 GB(무료 Colab), 드라이버 580.82, 클록 1590 MHz로 설정. 배치 1, 탐욕, 채팅 프롬프트 하나, 177토큰(모델이 스스로 멈춤), 방식마다 5회 교차 실행, 원본 `.safetensors`에서.

| 방식 | VRAM(사용 중) | 행렬 | 로드 | 디코딩, tok/s(중앙값, 범위) | BF16 대비 | BF16 대비 로짓 |
| :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| BF16 | 8242 MiB | 7666 MiB | 15–16 s | **13.9** (13.86–14.28) | — | — |
| `--hz` | **6066 MiB** | 5267 MiB | 35–37 s | 10.7 (10.57–11.85) | −23 % | 동일 |

| 반복 횟수(`AMAF_LOOPS`, `--hz`, 1회 실행) | 1 | 2 | 3 | 4(기본값) |
| :--- | ---: | ---: | ---: | ---: |
| 디코딩, tok/s | 24.7 | 16.5 | 13.3 | 10.7 |

### 📖 수치 읽는 법

- 💾 **`--hz`는 시간이 아니라 2176 MiB를 절약합니다.** T4에서 BF16보다 23 % 느리므로 메모리가 부족할 때 쓰세요. 더 작은 카드이거나 같은 GPU에 다른 모델이 있을 때입니다. 16 GB 카드에는 BF16이 그대로 들어갑니다.
- 🔁 **반복이 적을수록 빠릅니다.** 모델은 1에서 4회 반복으로 학습되었고 NVIDIA는 두 번을 출발점으로 권합니다: `AMAF_LOOPS=2`. 품질 비교는 [모델 카드](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)에 있습니다. 저희는 속도만 측정했습니다.
- 📥 **배치 프리필:** 1956토큰 프롬프트가 토큰 단위로는 172 s 걸리지만 `--hz`로 16.1 s(BF16은 15.8 s), ×10.7입니다.
- ✅ **llama.cpp와 대조**(아직 열려 있는 Dory 풀 리퀘스트, BF16 GGUF, CPU), 4B를 4회 반복으로: 41개 위치 중 39개에서 다음 토큰이 같고 평균 KL은 8.8e-4입니다. 엔진은 활성값을 BF16으로 두고 llama.cpp는 다른 값들을 반올림하므로 마지막 자릿수가 다릅니다.
- 🧱 GPU 하나의 CUDA만 지원합니다. 아직 안 되는 것: `--kvz`, 추측 디코딩, `--offload`, Vulkan, Metal.

📥 바로 내려받기: [AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat).

<a id="size-on-disk"></a>

## 📦 디스크 크기

`amafloat compress` 다음 `amafloat verify`: 모든 파일이 원본 `.safetensors`로 바이트 단위까지 디코딩됩니다.

| 모델 | `.safetensors` | `.amaf` | 비율 | `verify` 디코딩 |
| :--- | ---: | ---: | ---: | ---: |
| SmolLM2-360M | 723.7 MB | 486.9 MB | 67.3 % | 0.25 s |
| Qwen2.5-0.5B | 988.1 MB | 664.6 MB | 67.3 % | 0.76 s |
| Qwen3-0.6B | 1503.3 MB | 1015.0 MB | 67.5 % | 1.39 s |
| Qwen3.5-0.8B | 1746.9 MB | 1177.3 MB | 67.4 % | 0.81 s |
| LFM3-1.7B | 3457.6 MB | 2324.7 MB | 67.2 % | 1.70 s |
| Gemma-4-E2B-it ³ | 10246.6 MB | 6869.1 MB | 67.0 % | 12.19 s |
| Qwen2.5-7B-Instruct | 15.231 GB | 10.257 GB | 67.3 % | |
| Qwen3-8B | 16.382 GB | 11.088 GB | 67.7 % | |
| Qwen3.5-9B | 19.306 GB | 12.938 GB | 67.0 % | |
| SenseNova-Loop-9B(파일 12개) | 19.319 GB | 12.915 GB | 66.9 % | |
| Dory2.0-4B(샤드 2개) | 8.232 GB | 5.548 GB | 67.4 % | |
| Nanbeige4.3-3B(샤드 2개) | 8.340 GB | 5.616 GB | 67.3 % | 54.0 s ¹ |
| Nanbeige4.3-3B-Dflash2 | 1.745 GB | 1.173 GB | 67.2 % | 10.9 s ¹ |
| Phi-4-mini-instruct(샤드 2개) | 7.672 GB | 5.193 GB | 67.7 % | 31.7 s ¹ |
| Phi-3.5-mini-instruct(샤드 2개) | 7.642 GB | 5.142 GB | 67.3 % | 52.1 s ¹ |
| Qwen4-35B-A3B(샤드 33개) | 113.647 GB | 76.309 GB | 67.1 % | 20.8 s |
| Muse-Glimmer-1.5-30B(샤드 12개) | 59.553 GB | 40.126 GB | 67.4 % | 9.9 s ² |

¹ Colab T4 VM(CPU 코어 2개), ² Modal(16 vCPU)에서 측정. 나머지 시간은 노트북에서 잰 것입니다.

³ [숨은 양자화](hidden-quantization.md) 감지 이전의 값입니다. 오디오와 비전 타워가 양자화되어 있으며, 지금의 `compress`는 6.494 GB(63.4 %)를 씁니다.

Gemma 4 파일에는 비전과 오디오 타워가, Muse Glimmer 샤드에는 지각 인코더가 포함됩니다. 메가커널은 텍스트 디코더만 로드합니다.

<a id="quality"></a>

## 🔍 품질

- ✅ **RTX 3050, BF16으로 들어가는 모든 모델**(SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B, LFM3-1.7B): `--hz`와 `.amaf` → BF16 모두 마지막 위치 로짓이 BF16 실행과 비트 단위로 일치하고, `--hz` 퍼플렉시티는 BF16과 같습니다.
- ✅ **Qwen4-35B-A3B**: 모든 방식이 BF16 로짓과 비트 단위로 같고 퍼플렉시티도 같습니다. CPU 레퍼런스 구현(`qwen4.rs`, 작은 무작위 Qwen4로 `transformers`와 대조함: 평균
  |diff| 은 fp32 대비 로짓에서 0.005로 `transformers` BF16 자체와 같음)과 메가커널의 차이는
  합산 순서가 다른 40개 레이어를 거쳐 평균 0.11(최대 0.73)이며 argmax는 같습니다.
- 🔬 **Gemma-4-E2B-it**는 4 GB 카드에서 비교할 BF16 실행이 없습니다. 메가커널을 `transformers` 모델의 독립적인 `f32` NumPy 구현과 대조했습니다. 테스트 프롬프트의 다음 토큰 top-5가 같고, 로그 확률은 로짓의 BF16 반올림 범위 안이며, 같은 64토큰의 퍼플렉시티는 93.6 대 93.2입니다(이전 WikiText-2 파일 기준, [측정 방법](#methodology) 참고). WikiText 퍼플렉시티가 높은 것(62.23)은 지시 튜닝된 체크포인트로 원시 텍스트를 평가했기 때문이며 커널 탓이 아닙니다.
- 🔬 **T4, 7–9B 모델**: 모든 `.amaf` 샤드를 바이트 단위로 검증했고, `.amaf`에서 실행한 `--hz`는 원본 `.safetensors`에서 실행한 `--hz`와 같은 로짓을 냅니다. Qwen3.5-9B는 그룹 DeltaNet 헤드(키 헤드 16개에 값 헤드 32개)를 씁니다. 같은 커널 경로를, 그룹 구성이 같고 BF16으로 들어가는 Qwen3.5-4B에서 T4의 `transformers`와 대조했습니다. 다음 토큰 top-5가 같고, 로짓 차이는 0.16 이내(로짓 ~18에서의 BF16 반올림), 같은 1023토큰의 퍼플렉시티는 6.4536 대 6.4487(`transformers` 5.27.1)입니다.

<a id="methodology"></a>

## 🧪 측정 방법

| | RTX 3050 Laptop | Tesla T4 | NVIDIA L40S | NVIDIA A100 |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** | 4 GB, `sm_86` | 15360 MiB, `sm_75`, ~320 GB/s | 48 GB, `sm_89`, PCIe 4.0 x16 | SXM4 80 GB, `sm_80`, ~2 TB/s |
| **장소** | 로컬 노트북 | 무료 Colab | Modal | Modal |
| **드라이버, CUDA** | 620.85, 13.5 | 580.82, 13.0 | 620.70, 12.8 | 620.70, 12.8 |
| **CPU, 호스트 RAM** | | 2코어, 12 GB | 16 vCPU | 8 vCPU, 96 GB |
| **라운드** | 3, 방식 교차 | 3(Qwen3.5-9B: 1), 편차 < 2.5 % | 3, 방식 교차 | 3, 방식 교차 |

- **디코딩**: 배치 1, 탐욕, 기본 프롬프트, 400토큰(`--ignore-eos`). 평균이며 괄호 안은 최소–최대. RTX 3050에서는 매 실행 전에 GPU를 55 °C까지 식힙니다(최대 90 s, 유휴 하한은 ~56 °C). 노트북 GPU는 뜨거우면 ~10 % 느려집니다. RTX 3050 모음의 마지막 실행은 2026-12-18(`fad432e`)입니다.
- **퍼플렉시티**: 배포된 그대로의 WikiText-2 테스트(wikitext-2-raw-v1의 `wiki.test.raw`, SHA-256 `173c87a5…7dd08`, llama.cpp가 평가하는 파일), 처음 1024토큰 중 1023개 평가(`--ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024`. `scripts/benchmark.py --ppl wikitext2`가 내려받아 확인). 2026-12-19까지는 같은 테스트 분할이지만 글 순서가 다른 사본을 썼습니다(텍스트는 같고 처음 1024토큰이 다름). 이 페이지의 모든 퍼플렉시티는 `wiki.test.raw`로 다시 측정했으며(T4: Colab, `cf90abe`. L40S: Modal), 디코딩과 VRAM 수치는 그대로입니다.
- **로짓**: 기본 프롬프트의 마지막 위치 로짓을 safetensors BF16 실행과 비교합니다(`--dump-logits` / `--ref-logits`). Qwen4의 BF16 실행은 같은 전문가 배치를 씁니다.

<a id="reproduce"></a>

## 🔁 재현

```bash
cargo build --release
amafloat compress models/qwen3-0.6b/model.safetensors out/bench/qwen3-0.6b.amaf
amafloat verify   models/qwen3-0.6b/model.safetensors out/bench/qwen3-0.6b.amaf
amafloat-run --model models/qwen3-0.6b --max-tokens 400 --ignore-eos                                            # safetensors -> BF16
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --max-tokens 400 --ignore-eos       # .amaf -> BF16
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --hz --max-tokens 400 --ignore-eos  # .amaf -> --hz
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --hz --ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024
```

Qwen4-35B-A3B:

```bash
amafloat compress Qwen4-35B-A3B/model-00001-of-00033.safetensors amaf/model-00001-of-00033.amaf     # each shard
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --max-tokens 400 --ignore-eos  # experts beyond 24000 MiB in host RAM
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --expert-cache --chat --prompt "..." --max-tokens 400 --ignore-eos  # expert cache
```

명령 하나로 여러분의 GPU나 CPU를 측정하려면 [커뮤니티 벤치마크](community-benchmarks.md)를 참고하세요.

차트는 `python3 scripts/render_benchmarks.py`(표준 라이브러리만 사용)가 [`assets/benchmarks.json`](../../assets/benchmarks.json)으로 그립니다. 수치는 거기와 위 표를 함께 바꾸세요. CI가 `--check`로 스크립트를 실행하며, 차트나 표가 JSON과 맞지 않으면 실패합니다.

---

⬅️ [임의 비트 폭과 8비트](varbit-and-8bit.md) · [🌐 모든 언어](../README.md) · [커뮤니티 벤치마크](community-benchmarks.md) ➡️
