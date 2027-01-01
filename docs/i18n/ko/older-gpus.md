🌐 [English](../../../docs/older-gpus.md) · [Русский](../ru/older-gpus.md) · [简体中文](../zh-CN/older-gpus.md) · [日本語](../ja/older-gpus.md) · **한국어** · [Español](../es/older-gpus.md) · [Português (Brasil)](../pt-BR/older-gpus.md) · [Français](../fr/older-gpus.md) · [Deutsch](../de/older-gpus.md) · [Italiano](../it/older-gpus.md) · [Türkçe](../tr/older-gpus.md)

[개요](README.md) · [명령줄](cli.md) · [서버](serving.md) · [디퓨전](diffusion.md) · [ComfyUI](comfyui.md) · **구형 GPU** · [숨은 양자화](hidden-quantization.md) · [임의 비트 폭과 8비트](varbit-and-8bit.md) · [모델 벤치마크](model-benchmarks.md) · [커뮤니티 벤치마크](community-benchmarks.md)

> 이 페이지는 번역본입니다. [영어 원문](../../older-gpus.md)과 내용이 다르면 원문이 우선합니다.

---

# 🕰️ 오래된 GPU, 전체 정밀도 가중치: GTX 10xx, P100과 친구들

**여러분의 GTX 1060은 아직 끝나지 않았습니다.** 3, 6, 8 GB 카드에서 VRAM이 3분의 1 줄어드는 것은 *out of memory*와 실행되는 모델의 차이입니다. AmaFloat는 **아무것도 양자화하지 않고** 그 3분의 1을 돌려줍니다. 가중치는 GPU에 무손실 압축된 채로 있고 답은 BF16과 비트 단위로 같습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/older-gpus-vram-dark.svg">
  <img src="../../assets/older-gpus-vram-light.svg" alt="카드 용량 대비 BF16과 AmaFloat --hz의 총 VRAM: LFM3-1.7B는 3 GB 카드에, Phi-3.5-mini는 8 GB 카드에 --hz로만 들어감" width="900">
</picture>

**시작:** [내 카드 찾기](#find-your-card) · [들어가는 모델](#what-fits) · [2분 만에 시작](#vulkan) · [Pascal의 CUDA](#cuda) · [OpenGL로 Fermi](#opengl)

**다음:** [내 카드 결과 알리기](#report) · [문제 해결](#troubleshooting) · [ComfyUI](#comfyui) · [내부 구조](#under-the-hood)

> [!IMPORTANT]
> ✅ **실제 GTX 1080에서 동작합니다.** Linux에서 나온 커뮤니티 보고([#52](https://github.com/AmaLS367/AmaFloat/issues/52))에 따르면 BF16, `--hz`, `--spec`의 텍스트가 같고 빠른 프롬프트 처리도 동작합니다. Windows, P100, 이 카드들에서의 ComfyUI는 아직 확인되지 않았습니다. 카드가 있나요? [명령 네 개](#report)가 다음 사용자에게 도움이 됩니다.

---

<a id="find-your-card"></a>

## 🔍 내 카드 찾기

| 내 GPU | 계열 | ⚡ CUDA 메가커널 | 🌋 Vulkan |
| :--- | :--- | :--- | :--- |
| **GTX 16xx, RTX 20xx 이상**, T4 | Turing+ · `sm_75+` | ✅ [일반 빌드](serving.md#2-build) | ✅ `pip install amafloat` |
| **Titan V, V100** | Volta · `sm_70` | 🧪 CUDA 12로 만든 일반 빌드 | 🧪 시도해 보세요 |
| **GTX 1050 – 1080 Ti**, Titan Xp, P4, P40, P100 | Pascal · `sm_60` / `sm_61` | ✅ [**Pascal 빌드**](#cuda) | 🧪 시도해 보세요 |
| **GTX 750 Ti, 9xx** | Maxwell · `sm_5x` | — | 🧪 시도해 보세요 |
| **GTX 6xx / 7xx**, GT 730 (GK208) | Kepler · `sm_3x` | — | 🎲 [드라이버가 허락하면](#vulkan) |
| **GTX 4xx / 5xx**, GT 730 (GF108) | Fermi · `sm_2x` | — | — Vulkan 드라이버 없음, 대신 ✅ [**OpenGL**](#opengl) |

✅ 측정함 · 🧪 될 것 같지만 아직 보고 없음 · 🎲 가능성 낮음

네, GT 730이 두 번 나옵니다. 서로 다른 칩 두 개가 같은 이름으로 팔렸습니다. 어느 계열인지 확인하려면:

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv     # 6.1 means sm_61, Pascal
```

<a id="what-fits"></a>

## 🎒 들어가는 모델

| 내 카드 | 모델 | BF16 | AmaFloat `--hz` | |
| :--- | :--- | ---: | ---: | :--- |
| **2–3 GB** · GTX 1050, 1060 3 GB | Qwen3-0.6B | 1672 MiB | **1320 MiB** | 더 긴 채팅도 여유 있음 |
| | Qwen3.5-0.8B | 1640 MiB | **1192 MiB** | 더 긴 채팅도 여유 있음 |
| **3 GB** · GTX 1060 3 GB | **LFM3-1.7B** | 3496 MiB ❌ | **2440 MiB** ✅ | **AmaFloat로만 가능** |
| **4–6 GB** · GTX 1050 Ti, 1060 6 GB | **Gemma 4 E2B** | 가중치만 4384 MiB | **3144 MiB** ✅ | 4 GB에서는 **AmaFloat로만 가능** |
| **8 GB** · GTX 1070, 1080 | Phi-4-mini | 8050 MiB, 꽉 참 | **5938 MiB** ✅ | 2 GB 여유 |
| | **Phi-3.5-mini** | 9042 MiB ❌ | **6930 MiB** ✅ | **AmaFloat로만 가능** |
| **16 GB** · P100 | **Qwen2.5-7B** | 메모리 부족 | **10344 MiB** ✅ | **AmaFloat로만 가능** |

**수치 읽는 법**

- 💾 **절약량은 어느 GPU에서나 같습니다.** 가중치 크기가 어떤 GPU에서든 똑같으므로, RTX 3050과 T4에서 잰 이 총량은 여러분의 카드에도 좋은 기준입니다. 같은 GPU로 데스크톱을 쓴다면 여유를 조금 남겨 두세요.
- 🏎️ **여기서 오래된 카드는 느린 카드가 아닙니다.** 디코딩은 주로 메모리 속도에 달려 있고, GTX 1060 6 GB는 사양상 **192 GB/s**로 저희가 벤치마크하는 RTX 3050 Laptop(실측 ~172 GB/s)과 비슷합니다.
- ⚖️ ***솔직한 한계:*** 가중치를 푸는 데는 연산도 필요한데 Pascal은 연산이 약한 편입니다. 일부 GPU에서는 둘 다 들어갈 때 `--hz`가 BF16보다 느립니다. 130 W로 제한한 GTX 1080에서 LFM3-1.7B는 `--hz`로 **69.7 tok/s**(BF16은 62.5), Qwen3-0.6B는 139.9(BF16은 143.2), `--hz --spec`으로는 **273**입니다([#52](https://github.com/AmaLS367/AmaFloat/issues/52)).

<a id="vulkan"></a>

## 🌋 2분 만에 시작: Vulkan

Rust도, CUDA 툴킷도, 컴파일할 것도 없습니다. **먼저 이것부터 해 보세요:**

```bash
pip install amafloat
amafloat doctor                  # does it see your card?
amafloat run Qwen/Qwen3-0.6B     # chat
```

<details>
<summary><b>Pascal보다 오래된 카드인가요? 드라이버부터 확인하세요</b></summary>

AmaFloat에는 다음 기능이 `true`이고 서브그룹이 32인 Vulkan 1.2가 필요합니다:

```bash
vulkaninfo | grep -E 'deviceName|apiVersion|shaderInt64|bufferDeviceAddress |scalarBlockLayout|storageBuffer16BitAccess|subgroupSize '
```

Linux에서 `vulkaninfo`는 `vulkan-tools` 패키지에 들어 있습니다.

</details>

<a id="cuda"></a>

## ⚡ 최대 성능: Pascal의 CUDA 메가커널

`--mtp`와 메가커널을 원하시나요? NVIDIA는 CUDA 13에서 Pascal을 뺐지만 **CUDA 12로는 아직 빌드되며**, 저희도 지원합니다.

**필요한 것:** [Rust](https://rustup.rs), CUDA **12.4–12.9** 툴킷, 이를 지원하는 NVIDIA 드라이버(Pascal은 580 시리즈가 마지막).

### 🐧 Linux

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
AMAF_PTX_ARCH=60 CUDA_COMPUTE_CAP=70 CUDARC_CUDA_VERSION=12060 \
  cargo build --release -p amafloat-cli -p amafloat-engine
```

CUDA 12.6 기준입니다. 12.4라면 `12040`, 12.8이라면 `12080`을 쓰세요. 툴킷이 특이한 위치에 있나요? `CUDA_ROOT=/path/to/cuda`를 추가하세요.

<a id="windows"></a>

### 🪟 Windows

**먼저 설치할 것:**

- 🧰 [Visual Studio 2022 Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe)(**Desktop development with C++** 포함)
- 🦀 [Rust](https://rustup.rs), [Git](https://git-scm.com), Python
- 🟩 [CUDA Toolkit 12.6](https://developer.nvidia.com/cuda-toolkit-archive), **13이 아닙니다**. *Custom*을 고르고, 드라이버가 더 새 버전이면 드라이버 선택을 해제하세요

그다음 시작 메뉴에서 **x64 Native Tools Command Prompt for VS 2022**를 여세요(PowerShell 아님):

```bat
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat

set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
set "CUDA_ROOT=%CUDA_PATH%"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "NVCC_APPEND_FLAGS=-allow-unsupported-compiler"
set "AMAF_PTX_ARCH=60"
set "CUDA_COMPUTE_CAP=70"
set "CUDARC_CUDA_VERSION=12060"

nvcc --version
cargo build --release -p amafloat-cli -p amafloat-engine
```

`nvcc --version`이 12.6이라고 나와야 합니다. 첫 빌드는 시간이 걸리니 물이라도 끓이세요. ☕

> [!NOTE]
> 🧪 **이중으로 미개척지.** 이 빌드도, Windows + Pascal의 메가커널도 아직 아무도 시도하지 않았습니다. 메가커널에는 *cooperative launch*가 필요한데, 이 카드들에서 Windows 드라이버가 허용하는지 모릅니다. 거부하면 [알려 주세요](#report). [Vulkan 엔진](#vulkan)에는 필요 없습니다.

> [!TIP]
> **이 빌드는 Pascal에만 쓰세요.** 새 카드에서도 돌지만 느립니다. RTX 3050에서 약 5 %(Qwen3-0.6B `--hz`), `--spec`에서는 16–18 % 느립니다. 새 카드에는 [일반 빌드](serving.md#2-build)가 어울립니다.

<details>
<summary><b>오래된 PC에 Rust가 없나요? 다른 PC에서 Docker로 빌드하세요</b></summary>

```bash
scripts/build_colab.sh --pascal      # → target/colab-pascal/amafloat-<commit>-pascal.tar.gz
```

아카이브를 옮겨 압축을 푸세요. 오래된 PC에는 드라이버와 CUDA 12 라이브러리만 있으면 되고 컴파일러는 필요 없습니다.

</details>

<a id="opengl"></a>

## 🧟 Vulkan도 CUDA도 없나요? OpenGL

예전에는 여기 Fermi 옆에 “이제 쉴 때”라고 적었습니다. 그런데 **GT 730 2 GB**(GF108, 2010년 칩)가 Linux에 포함된
오픈 소스 드라이버로 SmolLM2-135M을 전체 BF16 정밀도에서 **18 tok/s**로 실행했습니다.

OpenGL 엔진에는 **Linux와 OpenGL 4.3**만 있으면 됩니다. 툴킷도, 독점 드라이버도, 셰이더 컴파일러도 필요 없습니다:

```bash
cargo build --release -p amafloat-engine --no-default-features --features opengl --bin amafloat-run --bin amafloat-serve

hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir models/smollm2-135m
target/release/amafloat-run --backend opengl --model models/smollm2-135m --chat --prompt "Why is the sky blue?"
```

| GT 730 (GF108, 2 GB DDR3, nouveau), SmolLM2-135M-Instruct | 프롬프트 | 생성 |
| :--- | ---: | ---: |
| 짧은 대화(입력 16토큰) | 46 tok/s | **17.8 tok/s** |
| 긴 프롬프트(입력 713토큰) | 45 tok/s | **13.4 tok/s** |

**수치 읽는 법**

- 🐌 **카드는 최고 속도도 아니었습니다.** nouveau는 700 MHz 대신 405 MHz에 두며, 저희는 바꾸지 않았습니다.
- 🧩 **실행되는 것:** BF16 가중치의 Llama 계열 모델(Llama, SmolLM2, Mistral, Qwen2, Qwen3). `.safetensors` 또는
  `.amaf`에서, `amafloat-run`과 `amafloat-serve`로.
- ⚖️ ***솔직한 한계:*** 가중치는 VRAM에 **압축 없이** 올라갑니다. `--hz`, `--kvz`, 추측 디코딩은 없습니다:
  `.amaf`는 디스크 공간만 절약합니다. Vulkan이 있다면 [Vulkan](#vulkan)을 쓰세요.
- 🎯 **CPU와 대조 확인:** 실제 모델에서 32단계 동안 logits 차이는 최대 0.38이며, 가장 유력한 토큰은
  두 토큰이 거의 동점일 때만 바뀝니다. 같은 테스트가 RTX 3050과 Intel UHD에서도 통과합니다.

GPU가 여러 개라면 `--device N`으로 고르세요. `AMAF_GL_PROFILE=1`은 시간이 어디에 쓰이는지 보여 줍니다.

<a id="report"></a>

## 🏁 내 카드 결과 알리기: 명령 네 개

```bash
pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

P="$(printf 'The history of computing began long before electronics. %.0s' {1..30})"
run() { target/release/amafloat-run --model models/qwen3-0.6b --ctx 1024 --max-tokens 100 --ignore-eos --prompt "$P" "$@"; }

nvidia-smi
run                        # 1️⃣ plain BF16
run --hz                   # 2️⃣ compressed weights
run --hz --spec            # 3️⃣ compressed + speculative decoding
AMAF_PREFILL=0 run --hz    # 4️⃣ the prompt token by token
```

<details>
<summary><b>🪟 Windows에서 똑같이 하기</b></summary>

빌드했던 명령 프롬프트 창에서:

```bat
pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

set "P=The history of computing began long before electronics. People used tables, gears and looms to calculate. Then came relays, vacuum tubes and transistors, and every step made machines smaller and faster."
set "R=target\release\amafloat-run --model models/qwen3-0.6b --ctx 1024 --max-tokens 100 --ignore-eos"

nvidia-smi
%R% --prompt "%P%"
%R% --prompt "%P%" --hz
%R% --prompt "%P%" --hz --spec
set "AMAF_PREFILL=0"
%R% --prompt "%P%" --hz
```

</details>

- 🎯 **1, 2, 3이 같은 텍스트를 출력하나요?** 무손실이 제대로 작동하는 것입니다. 여러분의 GTX가 🧪에서 ✅로 바뀝니다.
- 🔁 **4만 단어 한두 개가 다른가요?** 괜찮습니다. 같은 수를 다른 순서로 더하기 때문입니다.
- 🚨 **엉뚱한 글이 나오거나, 똑같은 두 실행의 결과가 다른가요?** 진짜 Pascal 버그를 찾은 것입니다. 저희가 가장 원하는 보고입니다.

잘 됐든 멈췄든 전체 출력을 첨부해 **[📬 이슈를 열어](https://github.com/AmaLS367/AmaFloat/issues/new/choose)** 주세요. 어느 쪽이든 이 페이지에 도움이 됩니다.

<a id="troubleshooting"></a>

## 🛠️ 문제 해결

<details>
<summary><b>문제가 생겼을 때</b></summary>

| 메시지 | 해결 |
| :--- | :--- |
| `... is sm_61, this build needs sm_75+` | 일반 빌드입니다. `AMAF_PTX_ARCH=60`과 CUDA 12로 다시 빌드하세요. |
| `nvcc cannot target sm_60, use a CUDA 12 toolkit` | `nvcc`가 CUDA 13의 것입니다. `CUDA_ROOT`를 CUDA 12 툴킷으로 지정하세요. |
| `the NVIDIA driver is older than the CUDA toolkit` | 드라이버를 업데이트하거나(580 시리즈까지) 더 오래된 CUDA 12를 쓰세요. |
| `batched prefill off (...)` | 답은 정확하고 긴 프롬프트만 느려집니다. 꼭 알려 주세요. Pascal에서 이런 일이 생기는지 알고 싶습니다. |
| `--dflash`가 cuBLAS 오류로 멈춤 | 같은 원인입니다. `--spec`에는 필요 없습니다. |
| `need ... shared bytes per block, device limit ...` | 이 모델의 MLP가 BF16으로는 이 카드에 너무 넓습니다. `--hz`를 써 보세요. 그 입력을 절반 공간에 담습니다. |
| Windows에서 첫 실행 시 `NOT_SUPPORTED` | 드라이버가 이 카드에서 cooperative launch를 허용하지 않을 수 있습니다. [Vulkan](#vulkan)을 쓰고 꼭 보고해 주세요. |
| `--engine candle` 실패 | 예상된 일입니다. `sm_70`이 필요합니다. 어차피 기본 엔진이 더 빠릅니다. |

</details>

<a id="comfyui"></a>

## 🎨 GTX 10xx의 ComfyUI

그림도 됩니다. `amafloat-torch` wheel은 **0.2.1부터** `sm_60`용으로 컴파일되어 wheel 하나로 Pascal 이후를 모두 지원합니다. PyTorch 자체도 여러분의 카드를 지원해야 하므로 CUDA 12.6 빌드를 고르세요. Pascal에서의 ComfyUI 보고는 아직 없습니다.

👉 [노드 설치하기](comfyui.md#-install)

<a id="under-the-hood"></a>

## 🔬 내부 구조: Pascal에 필요했던 것

- 🚦 **새 신호등.** 메가커널은 블록들이 매 단계마다 서로를 기다리는 하나의 긴 GPU 프로그램입니다. 새 GPU에는 이를 위한 전용 명령이 있고, Pascal에서는 메모리 펜스와 원자적 카운터가 그 일을 합니다.
- 🧠 **서로 말하지 않는 캐시.** Pascal에서는 한 코어의 L1 캐시가 다른 코어가 방금 쓴 것을 알아채지 못합니다. 그래서 블록이 조용히 옛 값을 읽고 엉뚱한 답을 낼 수 있었습니다. Pascal 빌드는 그런 데이터를 공유 L2에서 읽습니다. 가중치는 바뀌지 않으므로 빠른 경로를 그대로 씁니다.
- 🧮 **믿되 검증하라.** 빠른 프롬프트 처리는 cuBLAS의 BF16 행렬 곱에 기댑니다. Pascal에서 엔진은 먼저 아주 작은 곱을 시험해 답을 확인하고, 틀리거나 없으면 프롬프트를 토큰 단위로 처리합니다.
- 🤖 **계속 작동합니다.** CI가 모든 커널을 `sm_60`용으로 컴파일하고 어셈블하므로, 새 GPU를 위한 변경이 오래된 GPU용 빌드를 몰래 깨뜨릴 수 없습니다.

---

⬅️ [ComfyUI](comfyui.md) · [🌐 모든 언어](../README.md) · [숨은 양자화](hidden-quantization.md) ➡️
