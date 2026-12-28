🌐 [English](../../../docs/hidden-quantization.md) · [Русский](../ru/hidden-quantization.md) · [简体中文](../zh-CN/hidden-quantization.md) · [日本語](../ja/hidden-quantization.md) · **한국어** · [Español](../es/hidden-quantization.md) · [Português (Brasil)](../pt-BR/hidden-quantization.md) · [Français](../fr/hidden-quantization.md) · [Deutsch](../de/hidden-quantization.md) · [Italiano](../it/hidden-quantization.md) · [Türkçe](../tr/hidden-quantization.md)

[개요](README.md) · [명령줄](cli.md) · [서버](serving.md) · [디퓨전](diffusion.md) · [ComfyUI](comfyui.md) · [구형 GPU](older-gpus.md) · **숨은 양자화** · [임의 비트 폭과 8비트](varbit-and-8bit.md) · [모델 벤치마크](model-benchmarks.md) · [커뮤니티 벤치마크](community-benchmarks.md)

> 이 페이지는 번역본입니다. [영어 원문](../../hidden-quantization.md)과 내용이 다르면 원문이 우선합니다.

---

# 🕵️ 숨은 양자화: BF16 / F32로 배포된 양자화 가중치

Hub의 많은 체크포인트가 평범한 `BF16`이나 `F32`처럼 보이지만 그렇지 않습니다. 양자화(GPTQ, QAT, FP8, MXFP4)한 뒤 업로드 전에 넓은 dtype으로 **역양자화**했거나, `BF16` 모델을 `F32`로 저장한 것입니다. 모든 값이 여전히 정확히 `bf16(code × scale)`이거나 32비트로 채운 `BF16` 값이므로 저장된 비트 대부분에는 정보가 없습니다.

AmaFloat는 이런 가중치를 **메타데이터 없이 자동으로** 찾아 본래 모습, 즉 작은 코드와 공유 스케일로 저장합니다. 디코딩하면 디스크(`.amaf` v4)와 VRAM(`amafloat-torch`) 모두에서 모든 값이 비트 단위로 복원됩니다.

> [!NOTE]
> 4 GB보다 큰 체크포인트의 전체 모델 GPU 벤치마크는 아직입니다. 여기 수치는 디스크의 전체 파일, 큰 체크포인트에서 떼어 낸 개별 텐서, RTX 3050 Laptop GPU(4 GB)에서 실행한 작은 모델의 것입니다.

[찾는 것](#what-it-finds) · [디스크 결과](#results-on-disk) · [VRAM 결과](#results-in-vram) · [내부 구조](#under-the-hood) · [한계](#limitations) · [재현](#reproduce)

<a id="what-it-finds"></a>

## 🔎 찾는 것

| 경우 | 발견된 곳 | 저장 방식 |
| :--- | :--- | :--- |
| **정수 코드 × 스케일**, 행, 열, 또는 32 / 64 / 128개 그룹별(대칭 또는 영점 포함, int2 … int8) | Gemma 4 E2B 오디오 / 비전 타워, GPTQ 디퓨전 UNet, QAT int4 체크포인트 | `row_int`, `col_int`, `group_int` |
| **FP8 E4M3 × 스케일**, 128 × 128 블록 또는 행별 | BF16으로 역양자화된 FP8 체크포인트(DeepSeek / Qwen FP8 방식) | `tile_e4m3`, `row_e4m3` |
| **FP4 E2M1 × 2^e**, 행 방향 또는 열 방향 32가중치별 | BF16으로 역양자화된 MXFP4 / NVFP4 체크포인트(gpt-oss) | `group_e2m1`, `tile_e2m1` |
| **F32로 저장된 BF16 값**(하위 16비트가 0) | Z-Image-Turbo 트랜스포머 | `f32_wide+…`(상위 절반은 모든 BF16 코덱을 거침) |
| **F32로 저장된 FP16 값** | Whisper, CLIP(VRAM에서) | `amafloat-torch`에서 F32로 바로 디코딩 |

평범한 `BF16` 가중치는 일반 허프만 코덱(`bf16_hi_huff`)에 맡깁니다. 검출기는 격자가 더 작고 정확히 복원될 때만 전환합니다. 실제로 학습된 가중치에서는 잘못 작동하지 않습니다. LFM3-1.7B와 Qwen3.5-0.8B는 그대로이고 taesd의 `F32` 디코더도 건드리지 않습니다.

<a id="results-on-disk"></a>

## 🗜️ 디스크 결과(`.safetensors` → `.amaf`)

**절약**은 원본 파일에서 사라진 비율입니다(높을수록 좋음).

### 전체 파일

| 모델 | 안에 숨은 것 | 원본 | 이전(허프만) | **검출 적용** | **절약** | 왕복 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Gemma 4 E2B-it** | 오디오 타워는 행별 int2 / int4, 비전 타워는 행별 int8(텐서 232개) | 10.246 GB | 6.868 GB (33.0%) | **6.494 GB** | **36.6%** | 비트 단위로 동일 |
| **EdgeDiffusion UNet**(SD-Turbo, GPTQ) | int8 레이어 107개 + int4 레이어 45개, 영점 있는 128 그룹: 152개 모두 발견 | 1.284 GB | 0.867 GB (32.5%) | **0.805 GB** | **37.3%** | 비트 단위로 동일 |
| **Z-Image-Turbo** 트랜스포머, 샤드 3/3 | `F32`로 저장된 `BF16`(텐서 98개, 하위 절반이 100% 0) | 4.672 GB | 1.585 GB (66.1%) | **1.585 GB** | **66.1%** | 비트 단위로 동일, 98/98 |
| LFM3-1.7B | 없음(대조군) | 3.458 GB | 2.325 GB | 2.325 GB | 32.8% | — |
| Qwen3.5-0.8B | 없음(대조군) | 1.747 GB | 1.177 GB | 1.177 GB | 32.6% | — |

### 완전히 양자화된 체크포인트의 개별 텐서

| 체크포인트 | 텐서 | 검출 결과 | BF16 | 허프만 | **격자** | **절약** | 예외 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **gpt-oss-20b** (MXFP4 → BF16) | `layers.0.mlp.experts.down_proj` `[32, 2880, 2880]` | `tile_e2m1`, 32 × 1 | 530.8 MB | 367.1 MB · 11.07 b/w | **163.1 MB · 4.92 b/w** | **69.3%** | 0 |
| **Gemma 4 12B QAT** (int4 → BF16) | `layers.0.self_attn.k_proj` `[2048, 3840]` | `group_int`, 32 | 15.7 MB | 10.4 MB · 10.62 b/w | **4.6 MB · 4.69 b/w** | **71%** | 0.038% |
| **Qwen3-32B** (FP8 → BF16) | `layers.0.self_attn.k_proj` `[1024, 5120]` | `tile_e4m3`, 128 × 128 | 10.5 MB | 7.1 MB · 10.77 b/w | **4.5 MB · 6.79 b/w** | **57%** | 0.239% |
| gpt-oss-20b | `layers.0.self_attn.k_proj`(어텐션은 양자화되지 않음) | — | 2.9 MB | 허프만 | — | — | — |

Gemma 4 E2B 타워 안: int2 행은 **1.9–2.0 b/w**(허프만: ~10.5), int4 행은 **~3.6**, int8 행은 **~6.35**(허프만: 10.8). 예외는 0–0.08%.

**수치 읽는 법**

- 🧩 **일부만 양자화된 모델은 몇 퍼센트포인트를 얻습니다.** Gemma 4 E2B는 오디오와 비전 인코더(10 GB 중 ~1 GB)만 양자화되었고, 언어 모델은 평범한 `BF16`이라 평소의 ~33%입니다. EdgeDiffusion은 대부분의 레이어가 int8이라 약 8비트가 필요합니다.
- 🚀 **완전히 양자화된 모델이 가장 많이 얻습니다.** 모든 행렬이 int4 / FP4 / FP8에서 역양자화된 체크포인트라면 절약이 ~33%에서 **57–71%**로 뜁니다. 파일은 원래 양자화 모델과 비슷한 크기로 줄면서도 `BF16` 바이트를 정확히 복원합니다.
- 📦 **`F32`로 저장된 `BF16`**은 평면 코덱으로 이미 ~66% 작았습니다(0인 하위 절반은 비용이 없음). `f32_wide`는 `var_bit`보다 확실히 나을 때만 켜지고(예: 하위 절반에 예외가 있거나 상위 절반이 격자일 때), 0-예외인 단순 BF16-in-F32는 `.amaf` v3로 남습니다. VRAM 이득은 아래에 있습니다.
- ✅ **모든 파일을 검증합니다.** 각 격자는 쓰기 전에 다시 디코딩해 비교하고, 읽을 때마다 텐서별 CRC-32를 확인합니다.

<a id="results-in-vram"></a>

## 🎮 VRAM 결과(`amafloat-torch`)

`amafloat.compress(module)`은 이제 `F32`와 `FP16` 가중치도 받고 격자를 스스로 찾습니다. `BF16` / `FP16` 값을 담은 `F32` 가중치는 **바로 `F32`로** 디코딩되므로 모델은 원래 정밀도로 계속 계산하고 출력은 **비트 단위로 동일**합니다. 격자 가중치는 패킹된 2 / 4 / 8비트 코드와 스케일로 VRAM에 있고, 역양자화 커널이 각 레이어 직전에 정확한 가중치를 복원합니다.

### 전체 모델(RTX 3050 Laptop GPU, 4 GB)

| 모델 | 가중치 | 기준 가중치 → AmaFloat | 최대 VRAM | 순전파 시간 | 출력 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **CLIP ViT-L/14** | `F32`에 담긴 `FP16` 값(219개 레이어) | 1631 → **881 MiB** (−46%) | 1707 → **955 MiB** | 311.9 → 340.8 ms (+9%) | **비트 단위로 동일** |
| **whisper-tiny** | `F32`에 담긴 `FP16` 값(69개 레이어, 공유 임베딩) | 144 → **123 MiB** | 214 → **191 MiB** | 26.8 → 28.6 ms (+7%) | **비트 단위로 동일** |
| **Qwen3-0.6B** | `BF16`(197개 레이어, 공유 임베딩) | 1137 → **957 MiB** | 1396 → **1216 MiB** | 48.9 → 58.5 ms | **비트 단위로 동일** |
| taesd(대조군) | 진짜 `F32` | 그대로 둠 | 273 = 273 MiB | 47.6 ≈ 47.3 ms | 동일 |

### 레이어 하나, 실제 텐서: 디코딩 + GEMM 대 일반 `BF16` GEMM

| 텐서 | 저장 형식 | VRAM(BF16 → 허프만 → **격자**) | 디코딩 | 4096토큰(GEMM) | 1토큰(GEMV) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-32B FP8 `k_proj` | `tile_e4m3` | 10.0 → 6.9 → **5.1 MiB** | 0.12 ms | **1.01×** | 2.6× |
| Gemma 12B QAT `k_proj` | `group_int` / 32 | 15.0 → 10.1 → **4.7 MiB** | 0.13 ms | **1.01×** | 2.4× |
| gpt-oss-20b 전문가 `down_proj` | `tile_e2m1` 32 × 1 | 15.8 → 11.1 → **4.9 MiB** | 0.19 ms | **1.03×** | 2.5× |

두 표의 모든 행에서 출력은 `BF16` 레이어와 비트 단위로 동일합니다.

**수치 읽는 법**

- 🎯 **디퓨전은 GEMM을 실행하고, 디코딩은 그 뒤에 숨습니다.** 4096토큰에서 디코딩은 0.12–0.19 ms, GEMM은 4–5 ms라서 일반 레이어의 **1.01–1.03×**입니다(허프만: 0.98–1.04×). 격자 가중치는 VRAM을 **`BF16`보다 3× 적게** 쓰고, 허프만보다도 최대 2.3× 적게 씁니다.
- 🧮 **VRAM이 가장 많이 줄어드는 것은 `F32` 모델입니다.** CLIP-L은 계속 `F32`로 계산하면서 가중치 메모리를 46% 덜 씁니다. Z-Image-Turbo(`F32` 가중치 24.6 GB)라면 VRAM이 대략 8.4 GB입니다(아직 전체를 실행해 보지는 않음).
- 🐢 **한 토큰씩 처리하는 용도는 아직 대상이 아닙니다.** 단일 토큰 GEMV 전에 가중치 전체를 디코딩하면 2.4–2.6×가 듭니다. LLM 디코딩에는 GEMV 자체에서 코드를 읽는 방식이 필요합니다(엔진의 메가커널이 허프만 가중치에 그렇게 함). 융합 격자 GEMV가 다음 단계입니다.

<a id="under-the-hood"></a>

## 🔧 내부 구조

### 격자 코덱(`amafloat-core::rowint`)

모든 값은 다음 식으로 복원됩니다

```
bf16_rne( value(code) × scale[unit] )         then the exceptions are written over it
```

IEEE `f32` 곱셈과 가장 가까운 짝수로의 반올림을 쓰며, CPU와 CUDA 커널의 규칙이 같습니다. `value(code)`는 정수 `code + base`(base = `code_min`, 비대칭 GPTQ 그룹은 유닛별 `i16` 오프셋)이거나 부동소수점 코드북의 항목입니다(FP8 E4M3: 패턴 256개, FP4 E2M1: 16개).

- **유닛은 행렬의 타일입니다.** 행(`1 × cols`), 열(`rows × 1`), 그룹(`1 × g`, g = 32 / 64 / 128, g가 행을 나누지 못하면 마지막 그룹이 짧음), 타일(`h × w`: 128 × 128 FP8 블록, 32 × 1 MXFP4 그룹). 3D 텐서는 `[d0, d1·d2]`(합성곱)와 `[d0·d1, d2]`(쌓인 전문가) 두 가지로 시도합니다.
- **스케일 맞추기.** 각 값과 그 코드는 허용되는 스케일 구간을 정합니다(BF16 반올림 구간을 코드로 나눈 것). 스케일은 가장 많은 구간이 겹치는 곳에 둡니다. 그러면 벗어난 값은 맞춤을 끌고 가지 않고 예외가 됩니다. 맞춤은 비트 비용으로 순위를 매깁니다(더 촘촘한 격자가 더 많이 빗나가는 일은 없으므로 빗나간 수로 순위를 매기면 `s/2`가 뽑혀 코드가 두 배가 됨).
- **값싼 기각.** 각 레이아웃 / 코드북은 먼저 표본 유닛 16개로 시험합니다(서로 다른 값의 수도 빠르게 셈). 평범한 가중치는 여기서 탈락하므로 찾을 것이 없는 모델 전체도 몇 초면 끝납니다(LFM3-1.7B: 2 s).
- **`-0.0`.** 정수 코드에서는 전용 기호를 받습니다(가짜 양자화 텐서에 아주 많음). 부동소수점 코드북에는 원래 있습니다.
- **예외.** 텐서의 최대 1%(인덱스 `u32` + 원본 비트). 위 체크포인트에서는 0–0.24%.
- **두 가지 척도.** 디스크에서는 코드를 엔트로피 부호화하고(`Metric::Coded`), VRAM에서는 고정 2 / 4 / 8비트로 패킹합니다(`Metric::Packed`). 그래서 다른 레이아웃이 뽑힐 수 있습니다(gpt-oss 전문가: 디스크의 `col_int`는 VRAM에서 8비트 코드가 들고 `tile_e2m1`은 4).

### `.amaf` v4

새 페이로드 `row_int` / `col_int` / `group_int` / `tile_int`, `row_e4m3` / `tile_e4m3`, `group_e2m1` / `tile_e2m1`, `f32_wide`(상위 절반이 내부 `BF16` 페이로드인 `F32` 텐서와 하위 절반의 예외). 이 중 하나를 쓸 때만 파일을 v4로 쓰고, 아니면 이전 빌드도 읽을 수 있는 v3로 남깁니다. (v5와 v6은 기반 모델 대비 델타와 패킹된 양자화 가중치용 그룹별 표를 추가합니다.)

### `amafloat-torch`

| 원본 가중치 | In VRAM | 디코딩 결과 |
| :--- | :--- | :--- |
| `BF16` | 허프만 데이터, 가중치가 격자면 격자 코드 | `BF16`(`set_dtype`이면 `FP16`) |
| `FP16` | 16비트 값의 허프만 데이터 | `FP16` |
| `BF16` 값을 담은 `F32`(예외 ≤ 1%) | 상위 절반의 허프만 데이터 + 예외 | `F32`(정확) |
| `FP16` 값을 담은 `F32`(예외 ≤ 1%) | `FP16` 값의 허프만 데이터 + 예외 | `F32`(정확) |
| 진짜 `F32` | 그대로 둠 | — |

공유 가중치(임베딩 + LM 헤드)는 모든 모듈이 항목 하나를 함께 씁니다. 작업 슬롯 크기는 모델에 맞추고, 스트리밍이 절약보다 VRAM을 더 쓰는 가장 큰 가중치는 디코딩된 채 둡니다(`pin_large=True`).

<a id="limitations"></a>

## ⚠️ 한계

- **완전히 양자화된 체크포인트는 전체 파일이 아니라 개별 텐서로 측정했습니다**(gpt-oss-20b, Gemma 4 12B QAT, Qwen3-32B FP8). Z-Image-Turbo는 샤드 3개 중 3번째로 확인했습니다.
- 큰 경우(Z-Image-Turbo `F32`, gpt-oss-20b)는 **아직 전체 모델 GPU 벤치마크가 없습니다.** 기준 모델이 4 GB GPU에 들어가지 않습니다.
- **LLM 엔진은 아직 VRAM에서 격자를 쓰지 않습니다.** `amafloat-run`은 `.amaf` v4 파일을 정확히 디코딩하지만 격자 텐서는 로드할 때 `BF16` / 허프만으로 펼쳐집니다. 융합 격자 GEMV를 계획하고 있습니다.
- **`amafloat-torch` 격자에는 행 우선 연속 가중치가 필요합니다.** 다른 레이아웃은 허프만으로 처리합니다.
- `f32`가 아닌 스케일 규칙으로 역양자화된 FP8 가중치나, `f32`에서 정확하지 않은 `E4M3` 그룹 스케일(NVFP4)의 FP4는 예외가 더 많거나 감지되지 않을 수 있습니다.

<a id="reproduce"></a>

## 🔁 재현

```bash
# On disk: compress, verify bit for bit, inspect the encodings
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat info model.amaf

# What the detector finds in a file (no file written)
cargo run --release -p amafloat-core --example rowint_scan -- model.safetensors

# In VRAM: baseline vs amafloat (bit-identical outputs, peak VRAM, time)
python scripts/bench_torch_wide.py clip models/clip-vit-large-patch14
python scripts/bench_torch_wide.py whisper models/whisper-tiny
python scripts/bench_torch_wide.py taesd models/taesd
python scripts/bench_torch_wide.py lm models/qwen3-0.6b

# One layer: decode + GEMM / GEMV vs BF16, grid vs Huffman (one tensor per file)
python scripts/bench_grid_layers.py tensor.safetensors --tokens 4096,1
```

NVIDIA GeForce RTX 3050 Laptop GPU(4 GB, `sm_86`), CUDA 13, PyTorch 2.14에서 측정. 레이어 시간은 예열 후 50회 평균입니다. 프로세스에서 처음 측정한 구성은 몇 퍼센트 느리게 나올 수 있어(낮은 클록) 두 순서로 반복했습니다.

---

⬅️ [구형 GPU](older-gpus.md) · [🌐 모든 언어](../README.md) · [임의 비트 폭과 8비트](varbit-and-8bit.md) ➡️
