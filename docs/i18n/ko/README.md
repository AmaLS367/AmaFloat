🌐 [English](../../../README.md) · [Русский](../ru/README.md) · [简体中文](../zh-CN/README.md) · [日本語](../ja/README.md) · **한국어** · [Español](../es/README.md) · [Português (Brasil)](../pt-BR/README.md) · [Français](../fr/README.md) · [Deutsch](../de/README.md) · [Italiano](../it/README.md) · [Türkçe](../tr/README.md)

**개요** · [명령줄](cli.md) · [서버](serving.md) · [디퓨전](diffusion.md) · [ComfyUI](comfyui.md) · [구형 GPU](older-gpus.md) · [숨은 양자화](hidden-quantization.md) · [임의 비트 폭과 8비트](varbit-and-8bit.md) · [모델 벤치마크](model-benchmarks.md) · [커뮤니티 벤치마크](community-benchmarks.md)

> 이 페이지는 번역본입니다. [영어 원문](../../../README.md)과 내용이 다르면 원문이 우선합니다.

---

<p align="center">
  <img src="../../readme/amafloat-avatar.webp" width="260" height="260" alt="AmaFloat 프로젝트 엠블럼">
</p>

<h1 align="center">AmaFloat</h1>

<p align="center"><strong>BF16 가중치 무손실 압축 및 추론 런타임: 비트 단위로 정확한 가중치, ~33% 적은 VRAM, 더 빠른 디코딩</strong></p>

<p align="center">
  <a href="https://github.com/AmaLS367/AmaFloat/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/AmaLS367/AmaFloat/ci.yml?branch=master&style=flat-square&logo=githubactions&logoColor=white&label=CI" alt="CI"></a>
  <a href="https://pypi.org/project/amafloat/"><img src="https://img.shields.io/badge/PyPI-pip%20install%20amafloat-3775A9?style=flat-square&logo=pypi&logoColor=white" alt="PyPI"></a>
  <a href="https://github.com/AmaLS367/AmaFloat"><img src="https://img.shields.io/badge/Rust-2024%20Edition-000000?style=flat-square&logo=rust&logoColor=white" alt="Rust"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/CUDA-sm__75%2B-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA sm_75+"></a>
  <a href="#vulkan-engine"><img src="https://img.shields.io/badge/Vulkan-1.2-AC162C?style=flat-square&logo=vulkan&logoColor=white" alt="Vulkan 1.2"></a>
  <a href="#metal-engine"><img src="https://img.shields.io/badge/Metal-3%20(Apple%20Silicon)-000000?style=flat-square&logo=apple&logoColor=white" alt="Metal 3"></a>
  <a href="#cpu-benchmarks"><img src="https://img.shields.io/badge/CPU-x86__64%2FARM64-0EA5E9?style=flat-square" alt="CPU"></a>
  <a href="#mistralrs"><img src="https://img.shields.io/badge/mistral.rs---isq%20amaf-38BDF8?style=flat-square" alt="mistral.rs ISQ amaf"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Precision-Lossless%20BF16-4F46E5?style=flat-square" alt="Lossless BF16"></a>
  <a href="../../../LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0 License"></a>
</p>

<p align="center">
  <a href="https://hf.co/collections/AmaLS367/amafloat"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Ready--to--run%20.amaf%20models-FFD21E?style=for-the-badge" alt="AmaFloat models on Hugging Face"></a>
  <a href="https://modelscope.ai/profile/AmaLs367"><img src="https://img.shields.io/badge/ModelScope-Ready--to--run%20.amaf%20models-624AFF?style=for-the-badge" alt="AmaFloat models on ModelScope"></a>
  <br>
  <sub>SmolLM2 · Qwen2.5 / 3 / 3.5 / 4 · LFM3 · Gemma 4 · Phi-3.5 / 4-mini · Nanbeige 4.3 · SenseNova-Loop · Dory 2.0 · Muse Glimmer 1.5 — 4 GB 노트북부터 16 GB T4에서 도는 Qwen3.5-9B, Qwen4-35B-A3B, Muse Glimmer 1.5 30B까지</sub>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_colab.ipynb"><img src="https://img.shields.io/badge/Colab-Run%20on%20a%20free%20T4-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
  <a href="https://kaggle.com/kernels/welcome?src=https://github.com/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_kaggle.ipynb"><img src="https://img.shields.io/badge/Kaggle-Run%20on%20a%20free%20T4-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Open in Kaggle"></a>
  <br>
  <sub>브라우저에서 체험하기: Colab의 미리 빌드된 CUDA 아카이브로 무료 T4에서 BF16과 <code>--hz</code> 비교</sub>
</p>

<p align="center">
  <a href="#quick-start">빠른 시작</a> ·
  <a href="#benchmarks">벤치마크</a> ·
  <a href="#speculative-decoding">추측 디코딩과 MTP</a> ·
  <a href="#bit-split">Bit-Split</a> ·
  <a href="#qwen4-moe">Qwen4 MoE</a> ·
  <a href="#variants">모델 변형</a> ·
  <a href="#diffusion">디퓨전과 ComfyUI</a> ·
  <a href="#speech">음성</a> ·
  <a href="#vulkan-engine">Vulkan &amp; Metal</a> ·
  <a href="#mistralrs">mistral.rs</a> ·
  <a href="serving.md">서버</a> ·
  <a href="older-gpus.md">구형 GPU</a> ·
  <a href="#how-it-works">작동 원리</a> ·
  <a href="#roadmap">로드맵</a>
</p>

**AmaFloat**는 BF16 LLM과 디퓨전 모델을 위한 무손실 압축 코덱이자 멀티 백엔드 추론 런타임으로, 순수 Rust, CUDA, Vulkan, Metal로 작성되었습니다. **비트 단위로 동일한 출력, ~33% 적은 VRAM, 더 빠른 디코딩**을 제공합니다.

각 BF16 가중치는 일률적인 16비트 대신 지수부에 실제로 필요한 비트만 받습니다. 가중치는 VRAM에 허프만 부호화된 상태로 남아 있고, GEMV 커널 안의 레지스터에서 즉석으로 디코딩됩니다. 캘리브레이션 데이터도, 퍼플렉시티 손실도, 양자화 오차도 없습니다.

- 🎯 **비트 단위로 정확한 무손실 BF16(~67% 크기).** `.amaf`에서 가중치를 BF16 크기의 **66.9–67.7%**로 압축합니다(텐서마다 CRC-32. 파일은 v3이며, [숨은 양자화](hidden-quantization.md), 기반 모델 대비 델타, 패킹된 양자화 가중치에 필요할 때만 v4–v6). 왕복 후 **SHA-256이 비트 단위로 동일**하고, 퍼플렉시티 손실도 캘리브레이션 데이터셋도 없습니다.
- 🚀 **더 빠른 디코딩, 그리고 들어가지 않던 모델도 이제 최고 속도로 실행됩니다.**
  - **RTX 5080 16 GB:** VRAM에 들어가는 4B–7B 모델에서 **+16.8% ~ +27.2%** 빠르고(`Qwen3-4B` `108.5 → 131.2`, `Gemma 4 E4B` `83.7 → 97.8`, `Mistral-7B-v0.2` `65.7 → 83.6 tok/s`, **2.0–3.7 GiB** 절약), 8B–9B 모델에서는 가중치가 넘치지 않고 모두 VRAM에 남아 **×15.0 ~ ×27.1** 빠릅니다(`Llama-3.1-8B` `5.3 → 79.4`, `Qwen3-8B` `2.6 → 70.6`, `Qwen3.5-9B` `3.0 → 71.1 tok/s`).
  - **RTX 3050 4 GB:** **Gemma 4 E2B**가 `3144 MiB`에서 무손실로 **42.5 tok/s**로 실행됩니다(BF16은 가중치만 `4384 MiB`가 필요해 들어가지 않습니다). **LFM3-1.7B**는 메가커널에서 **+23.3%** 빨라지고(`47.2 → 58.2 tok/s`), `mistral.rs`에서는 24개 레이어를 모두 GPU에 두어 **×16.7** 빨라집니다.
  - *솔직한 한계:* 0.6B급 초소형 모델은 아주 빠르거나 ALU가 약한 GPU에서 ALU가 병목이 될 수 있습니다(`+15.9%` RTX 3050, `+2.0%` RTX 4080M, `−8.3%` RTX 5080, `−34.8%` RTX 2050, `~−10%` T4). 가장 큰 가속은 1.7B 이상 모델이나 VRAM이 빠듯할 때 나옵니다.
- ⚡ **무손실 가속 기능 일체.** **추측 디코딩(`--spec` / `--mtp`)**은 **×2.5–×2.7**에 이르고(Qwen3.5-0.8B 코드 편집에서 `102 → 277 tok/s`, 출력은 바이트 단위로 동일), **무손실 KV 캐시(`--kvz`)**는 KV VRAM을 **0.77–0.81×**로 줄이며, **MoE 전문가 캐시(`--expert-cache`)**는 114 GB짜리 **Qwen4-35B-A3B**를 32 GB GPU 예산에서 **57.1 tok/s**(**×2.6**)로 실행합니다.
- 🎨 **`diffusers`와 ComfyUI에서 비트 단위로 동일한 디퓨전.** 바로 끼워 쓰는 `amafloat-torch`는 4 GB 카드에서 SANA 600M의 VRAM을 **−280 MiB**(2048²에서 스텝 `+0.7%`), Wan2.1 1.3B의 최대 VRAM을 **−896 MiB** 줄이고, 적응형 VRAM 예산(`set_budget`)도 제공합니다.
- 🗣️ **4 GB 노트북에서 음성 합성.** Qwen3-TTS가 `amafloat-tts`나 OpenAI 음성 API로 10개 언어를 말합니다. BF16이 들어가지 않는 곳에서 1.7B 모델이 **실시간의 1.8배**로 작동합니다([자세히](#speech)).
- 🌐 **한 줄 설치와 폭넓은 생태계.** `pip install amafloat`(Windows와 Linux의 Vulkan), 이식 가능한 CUDA 메가커널(`sm_75+`), Apple Silicon용 Metal 3, OpenAI / Ollama / Anthropic API 서버(`amafloat serve`), `mistral.rs --isq amaf`, 순수 Rust `.amaf` 코덱(`amafloat-core`, ML/GPU 의존성 없음).

---

<a id="quick-start"></a>

## 🚀 빠른 시작

[PyPI에서 AmaFloat를 설치](https://pypi.org/project/amafloat/)하고 터미널 채팅을 시작하세요. PyPI wheel에는 **Windows x64**와 **Linux x86-64 (glibc 2.39+)**용 **Vulkan** 엔진이 들어 있습니다. Rust 컴파일러도 CUDA 툴킷도 필요 없고, Vulkan GPU 드라이버와 `curl`만 있으면 됩니다.

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

예시 모델은 **호환되는 아무 Hugging Face 모델 ID, 단축 이름(`amafloat models`), 로컬 디렉터리**로 바꿀 수 있습니다. Hub에서 처음 실행할 때 AmaFloat는 준비된 `.amaf` 가중치가 있으면 내려받고, 없으면 BF16 `.safetensors`를 내려받아 샤드별로 무손실 압축해 로컬 캐시(`~/.amafloat/models`)에 저장합니다.

메시지를 입력하고 Enter를 누르세요. `/clear`로 새 대화를 시작하고 `/exit`로 종료합니다.

### OpenAI / Ollama / Anthropic API 서버 시작하기

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

아무 OpenAI 클라이언트나 `http://127.0.0.1:8080/v1`에 연결하세요(같은 서버가 Ollama `/api/chat`과 Anthropic `/v1/messages`도 처리합니다).

> [!TIP]
> **CUDA 메가커널(`--mtp`, `--offload`, `--bit-split`, 여러 GPU, NVIDIA 최대 처리량)이 필요하신가요?** `cargo build --release -p amafloat-cli -p amafloat-engine`으로 소스에서 빌드하세요. [소스 빌드](cli.md#source-builds)를 참고하세요.
>
> 🕰️ **GTX 1060 같은 오래된 카드인가요?** 무엇이 들어가고 어떻게 실행하는지 보세요: [오래된 GPU, 전체 정밀도 가중치](older-gpus.md).
>
> 🧟 **Fermi에서도 돌아갑니다.** 2010년의 GT 730(Vulkan도 CUDA도 없음)이 전체 정밀도 BF16 가중치로 18 tok/s로 대화합니다: [OpenGL 백엔드](older-gpus.md#opengl).
>
> **[CLI 패키지 가이드](cli.md)** · [독립 실행형 ZIP 다운로드](https://github.com/AmaLS367/AmaFloat/releases/latest) · [서버와 클라이언트 가이드](serving.md) · [vLLM](vllm.md) · [음성 합성](speech.md) · [디퓨전과 ComfyUI](diffusion.md) · [숨은 양자화](hidden-quantization.md)

---

### 백엔드 지원

| 백엔드 | 상태 | 비고 |
| :--- | :--- | :--- |
| **CUDA** (`sm_75+`) | ✅ 지원 | 상주형 메가커널(`amafloat-run` / `amafloat-serve`), 추측 디코딩(`--spec` / `--mtp` / `--dflash`. `--spec` / `--dflash`는 Vulkan에서도 가능), `mistral.rs --isq amaf`. `sm_75` PTX 덕분에 빌드 하나가 Turing 이후 모든 NVIDIA GPU에서 실행됩니다(T4, A10/A10G, A100, L4, H100, B200, RTX 20xx–50xx). `sm_70` V100은 CUDA 12에서 미검증입니다. **Pascal**(GTX 10xx, P100)에는 전용 빌드가 있습니다: [CUDA 12로 만든 `sm_60`](older-gpus.md), 🧪 아직 해당 GPU에서 실행해 보지 않았습니다. |
| **Vulkan** (`1.2`) | ✅ 지원 | `pip install amafloat`와 독립 실행형 ZIP의 기반입니다(AMD, Intel, NVIDIA에서 `--backend vulkan`). Llama 계열, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer 1.5, 전문가를 호스트 가시 메모리에 두는 Qwen4 MoE를 지원하며, BF16, `--hz`, `--kvz`, 배치 프리필, 스냅샷을 쓸 수 있습니다([자세히](#vulkan-engine)). |
| **Metal** (`Metal 3`) | ✅ 지원 | Apple Silicon(`--backend metal`): 같은 엔진과 생성된 MSL 커널(`ops.comp` → SPIR-V → MSL), Vulkan의 모든 모델과 옵션([자세히](#metal-engine)). M3 Max에서 BF16과 `--hz`의 logits가 동일합니다([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50)). 속도는 아직 튜닝하지 않았습니다. |
| **OpenGL** (`4.3`) | ✅ 지원 | Linux, `--backend opengl`, 소스 빌드: Vulkan도 최신 CUDA도 없는 GPU용. BF16 Llama 계열 모델(`--hz` 없음). Fermi 세대 GT 730이 SmolLM2-135M을 18 tok/s로 실행합니다([가이드](older-gpus.md#opengl)). 신규이며 아주 오래된 GPU를 위한 것입니다. |
| **CPU** | ✅ 지원 | `mistral.rs --cpu --dtype bf16 --isq amaf`(공유 `HgemvLayout`으로 RAM ~46% 절감), `amafloat-run --engine candle --cpu`, `amafloat bench`. |
| **PyTorch / ComfyUI** | ✅ 지원 | `amafloat-torch`(`crates/amafloat-torch`, `import amafloat`)와 `diffusers` / Wan2.1 / SANA용 [`comfyui/`](../../../comfyui) 노드([자세히](#diffusion)). |

---

<a id="benchmarks"></a>

## 📊 벤치마크

별도 언급이 없으면 메인테이너의 GPU 측정은 **NVIDIA GeForce RTX 3050 Laptop GPU(4 GB, `sm_86`, 실측 최대 ~172 GB/s, 전력 제한 40 W)**에서 했습니다.

> [!TIP]
> **내 컴퓨터에서 측정하기:** `python3 scripts/benchmark.py`를 실행하고(명령 하나, GPU 또는 CPU만으로도 가능) 결과를 공유해 주세요. 커뮤니티 제출 전체: [docs/community-benchmarks.md](community-benchmarks.md).
>
> **다른 모델이 필요하신가요?** [압축/벤치마크를 요청](https://github.com/AmaLS367/AmaFloat/issues/new?template=model_request.yml)하세요. 모델 이름만 적으면 됩니다.

### RTX 5080 16 GB(4B–9B): VRAM 안에서 더 빠르고, BF16이 넘치면 ×15–×27

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="RTX 5080 16 GB 커뮤니티 벤치마크: Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B, Qwen3.5-9B의 총 VRAM과 디코딩 속도, BF16 대 AmaFloat --hz" width="900">
</picture>

배치 1 탐욕 디코딩, 400토큰, Windows 11([커뮤니티 실행 #4–#9](community-benchmarks.md#rtx-5080-4b-9b)):

| 모델 | BF16 디코딩 | `--hz` 디코딩 | 가속 | VRAM Δ | BF16 대비 로짓 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3-4B-Instruct-2507** | `108.5 tok/s` | **`131.2 tok/s`** | **+21.0%** | `−2080 MiB` | 동일 |
| **Gemma-4-E4B-it** | `83.7 tok/s` | **`97.8 tok/s`** | **+16.8%** | `−2142 MiB` | 동일 |
| **Mistral-7B-Instruct-v0.2** | `65.7 tok/s` | **`83.6 tok/s`** | **+27.2%** | `−3808 MiB` | `\|diff\|` ≤ 0.094 |
| **Llama-3.1-8B-Instruct** | `5.3 tok/s` *(넘침)* | **`79.4 tok/s`** | **×15.0** | `−2838 MiB` | `\|diff\|` ≤ 0.109 |
| **Qwen3-8B** | `2.6 tok/s` *(넘침)* | **`70.6 tok/s`** | **×27.1** | `−2541 MiB` | `\|diff\|` ≤ 0.188 |
| **Qwen3.5-9B** | `3.0 tok/s` *(넘침)* | **`71.1 tok/s`** | **×23.4** | `−2160 MiB` | `\|diff\|` ≤ 0.125 |

### 무손실 가중치 압축(`.safetensors` → `.amaf`)

<p align="center">
  <img src="../../readme/compression.webp" width="960" alt="BF16 .safetensors 가중치를 .amaf로 압축: Qwen3.5-0.8B 1.747 → 1.177 GB, LFM3-1.7B 3.458 → 2.325 GB, 왕복 후 SHA-256 비트 단위로 동일">
</p>

| 모델 | BF16 크기 | `.amaf` 크기 | 비율 | 왕복 검증 |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3.5-0.8B** | `1.747 GB` | `1.177 GB` | **67.4 %** | 비트 단위로 동일(SHA-256) |
| **LFM3-1.7B** | `3.458 GB` | `2.325 GB` | **67.2 %** | 비트 단위로 동일 |

디스크 압축 전체 표(최대 **Qwen4-35B-A3B**: `113.647 → 76.309 GB`, **67.1%**. **Muse Glimmer 1.5 30B**: `59.553 → 40.126 GB`, **67.4%**): [docs/model-benchmarks.md#size-on-disk](model-benchmarks.md#size-on-disk).

> [!TIP]
> **8비트(`FP8` / `INT8`), 임의 비트 폭(`1..=64`), 숨은 양자화**: `.amaf`는 `.safetensors`의 모든 dtype을 처리하고(`FP8 E4M3`에서 `~82.6%`, `INT8`에서 `~88.3–89.0%`, 텐서별 CRC-32. [docs/varbit-and-8bit.md](varbit-and-8bit.md) 참고), 역양자화된 격자(`int2`–`int8`, `FP8 E4M3`, `FP4 E2M1`)와 F32에 담긴 BF16 가중치를 자동으로 감지합니다(완전히 양자화된 체크포인트에서 `57–71%` 절약. [docs/hidden-quantization.md](hidden-quantization.md) 참고). 새 부호화가 필요 없는 파일은 v3로 남습니다.

<a id="mistralrs"></a>

### `mistral.rs`에서의 종단 간 측정(`--features cuda`, `flash-attn` 없음)

`IsqType::AmaFloat`(`--isq amaf`)로 통합되어 선형 프로젝션과 공유 임베딩을 압축하고, 호환되지 않는 형태나 dtype은 자동으로 `UnquantLinear`로 처리합니다.

#### Qwen3.5-0.8B(`ISQ AmaFloat x187`, 건너뜀 0, CUDA Graphs 활성)

<p align="center">
  <img src="../../readme/mistral-qwen.webp" width="960" alt="mistral.rs에서의 Qwen3.5-0.8B: VRAM 512 MiB 감소, 여유 공간 420 MiB 증가, KV 캐시 컨텍스트 2.2–2.6배, 디코딩 6.8% 향상">
</p>

| 지표 | 순수 BF16(`--dtype bf16`) | AmaFloat(`--dtype bf16 --isq amaf`) | 차이 |
| :--- | :--- | :--- | :--- |
| **VRAM 점유(시작 시)** | `2031 MiB` | `1519 MiB` | **−512 MiB** |
| **시작 후 여유 VRAM(`run`)** | `1751 MiB` | `2171 MiB` | **+420 MiB** |
| **자동 KV 캐시 예산** | `48 MiB`(`4,096` tok) | `107–127 MiB`(`9,056–10,784` tok) | **컨텍스트 ×2.2–2.6** |
| **디코딩(`bench`, 128 tok @ d4, 3회)** | `100.0 ± 0.1 T/s` (`10.00 ms/tok`) | `106.8 ± 0.1 T/s` (`9.36 ms/tok`) | **+6.8 % 빠름** |
| **프리필 / TTFT(`bench`, 64 tok)** | `21.07 ms` (`3037.4 T/s`) | `39.84 ms` (`1606.4 T/s`) | +18.77 ms(임시 압축 해제) |
| **프리필 / TTFT(`bench`, 256 tok)** | `58.53 ms` (`4374.3 T/s`) | `76.94 ms` (`3327.2 T/s`) | +18.41 ms(임시 압축 해제) |

#### LFM3-1.7B(BF16 `3.3 GB`: 4 GB VRAM에 넣는 사례)

<p align="center">
  <img src="../../readme/mistral-lfm3.webp" width="960" alt="4 GB GPU에서의 LFM3-1.7B: BF16은 24개 레이어 중 6개를 CPU로 내리고, AmaFloat는 24개 모두 GPU에 유지, 디코딩 16.7배 향상">
</p>

| 지표 | 순수 BF16(`--dtype bf16`) | AmaFloat(`--dtype bf16 --isq amaf -n 0:24`) | 차이 |
| :--- | :--- | :--- | :--- |
| **4 GB GPU에 100% 들어감(24/24 레이어)** | **아니요**(`3439 MiB`, KV용으로 `0 MiB` 남음) | **예**(`ISQ AmaFloat x154`, 24개 모두 GPU) | **4 GB에 들어감** |
| **VRAM 점유(GPU에 24개 레이어)** | `3439 MiB` | `2415 MiB` | **−1024 MiB** |
| **시작 후 여유 VRAM** | `0 MiB`(전부 GPU로는 시작 불가) | `1345 MiB`(KV `16 MiB` / 컨텍스트 `512` 포함) | **+1345 MiB** |
| **작동하는 레이어 배치** | `18 GPU + 6 CPU`(자동 오프로드) | `24 GPU + 0 CPU` | **CPU 오프로드 없음** |
| **디코딩(`bench`, 64 tok @ d4, 2회)** | `3.1 ± 0.0 T/s` (`321.90 ms/tok`) | `51.7 ± 0.1 T/s` (`19.35 ms/tok`) | **×16.7 빠름** |
| **프리필 / TTFT(`bench`, 64 tok)** | `506.95 ms` (`126.2 T/s`) | `82.16 ms` (`779.0 T/s`) | **×6.2 빠름** |
| **프리필 / TTFT(`bench`, 256 tok)** | `1052.17 ms` (`243.4 T/s`) | `140.03 ms` (`1828.2 T/s`) | **×7.5 빠름** |

> [!NOTE]
> **`mistral.rs`에서의 정확도**: `dequantize_w()`, `M > 1` cuBLAS matmul, `embedding_forward`가 BF16과 **비트 단위로 동일함**을 `mistralrs-quant` CUDA 테스트로 검증했습니다. 사실을 묻는 탐욕 디코딩은 단어 하나까지 일치합니다. 긴 탐욕 생성은 로짓이 거의 같을 때만 갈라질 수 있는데, `hgemv`와 `UnquantLinear`의 `gemv`/cuBLAS 사이에 BF16 FMA 합산 순서가 다르기 때문입니다.

<a id="cpu-benchmarks"></a>

#### CPU(`mistral.rs --cpu --dtype bf16`, Intel Core i5-11400H의 Qwen3.5-0.8B, 6C/12T)

<p align="center">
  <img src="../../readme/cpu.webp" width="960" alt="CPU에서의 Qwen3.5-0.8B: RAM 46% 감소, 디코딩 속도는 동일">
</p>

`mistralrs bench --cpu --dtype bf16 --prompt-len 64 --gen-len 32`로 측정했습니다(`ISQ AmaFloat x187`). 메모리는 `/proc/<pid>/status`에서 읽었습니다(`--prompt-len 16 --gen-len 16`). 종단 간 `mistral.rs --cpu`는 같은 디코딩 속도로 정상 상태 RAM을 **~46%** 줄입니다. 반면 단독 `amafloat bench`에서는 즉석 디코딩이 속도를 내주고(메모리 대역폭이 병목인 AVX2+FMA 벡터화 BF16 GEMV 대비 `−79%` ~ `−84%`) 가중치를 `~31%` 줄입니다([커뮤니티 CPU 결과](community-benchmarks.md#cpu-results) 참고).

| 지표 | 순수 BF16(`--dtype bf16`) | AmaFloat(`--dtype bf16 --isq amaf`) | 차이 |
| :--- | :--- | :--- | :--- |
| **정상 상태 RSS(로드 후 / bench)** | `3.3–3.4 GiB` | `1.78–1.87 GiB` | **−1.5 GiB (~−46 %)** |
| **로드 시 최대 RSS(`VmHWM`, 일시적)** | `~3.88 GiB` | `~3.92 GiB` | ISQ 부호화 중에만 일시적으로 발생 |
| **TTFT / 프리필(`bench`, 64 tok)** | `54.3 ± 4.8 T/s` (`1188 ms`) | `40.7 ± 1.1 T/s` (`1575 ms`) | ~25 % 느림(임시 압축 해제) |
| **디코딩(`bench`, 32 tok @ d4)** | `1.5 ± 0.1 T/s` (`648 ms/tok`) | `1.5 ± 0.0 T/s` (`656 ms/tok`) | 디코딩 속도 동일 |

<a id="megakernel"></a>

### 독립 실행 상주형 메가커널(`amafloat-run --hz`)

<p align="center">
  <img src="../../readme/megakernel.webp" width="960" alt="허프만 부호화 가중치를 쓰는 독립 메가커널의 이전 벤치마크"><br>
  <em>이전 실행입니다. 아래 표는 <a href="model-benchmarks.md#rtx-3050">RTX 3050 벤치마크 모음</a>의 수치입니다.</em>
</p>

Qwen3.5-0.8B 디코딩, 배치 1, BF16, RTX 3050 Laptop 4 GB(실측 최대 ~172 GB/s):

| 엔진 | tok/s | ms/token | BF16 메모리 상한 대비 |
| :--- | :--- | :--- | :--- |
| candle 레퍼런스 | `58.1` | `17.2` | 51 % |
| 연산별 CUDA 커널 + CUDA graph | `93.6` | `10.7` | 82 % |
| 상주형 메가커널(`amafloat-run` 기본값) | `101.9` | `9.81` | 89 % |
| **메가커널, VRAM 안의 허프만 부호화 가중치(`--hz`)** | **`121.2`** | **`8.25`** | **BF16 상한 초과** |

- **대역폭 상한(roofline)**: 토큰당 가중치 1.505 GB 읽기 / 172 GB/s = 8.75 ms. DeltaNet 상태가 토큰당 ~36 MB의 `f32` 읽기와 쓰기를 더합니다(8.96 ms, 메가커널은 그 91%에 도달). 교차 실행 3라운드 × 400토큰의 평균, 2026-12-18.
- **비트 정확성과 VRAM(`--hz`)**: 로짓과 400토큰 탐욕 텍스트가 BF16과 비트 단위로 동일합니다. VRAM `1640 → 1192 MiB`(기본 HZ2 레이아웃에서 행렬 `1434 → 989 MiB`), **디코딩 속도 +19.0%**([벤치마크 모음](model-benchmarks.md#rtx-3050)에서 `101.9 vs 121.3 tok/s`).
- **WikiText-2 퍼플렉시티**(`wiki.test.raw`, 2047토큰): 메가커널 `12.6243`, `--hz` `12.6243`, 연산별 `12.6377`, candle `12.6363`([model-benchmarks.md](model-benchmarks.md#rtx-3050)의 `10.8164`는 처음 1023토큰을 평가한 값).

---

### 지원 모델(CUDA, Vulkan, Metal)

하나의 엔진이 주요 오픈 웨이트 아키텍처를 모두 실행합니다. BF16, `--hz`(VRAM에서 압축), `--kvz`(압축 KV 캐시), 배치 프리필을 지원하며 로짓은 BF16과 비트 단위로 동일합니다(Dory 2.0: CUDA에서 `--hz`와 배치 프리필, `--kvz`는 아직 미지원):

| 계열 | `model_type` | 주요 아키텍처 특징 | 측정 하이라이트 |
| :--- | :--- | :--- | :--- |
| **Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon** | `llama`, `mistral`, `qwen2`, `qwen3`, `k2_horizon` | RMSNorm(그룹 RMSNorm 포함), GQA, RoPE(`default` / `linear` / `llama3`), 선택적 q/k/v 바이어스와 q/k 정규화, 슬라이딩 윈도, SwiGLU, `K % 256 ≠ 0` 네이티브 지원 | **RTX 3050:** Qwen3-0.6B `126.9 → 147.1 tok/s (+15.9%, −352 MiB)`, Qwen2.5-0.5B `153.0 → 174.3 (+13.9%, −288 MiB)`, SmolLM2-360M `195.5 → 201.9 (+3.3%, −192 MiB)`<br>**T4 16 GB:** Qwen2.5-7B(`10344 MiB`)와 Qwen3-8B(`11528 MiB`)가 무손실로 들어감 |
| **Qwen3.5** | `qwen3_5*` | Gated DeltaNet + 게이트 어텐션 하이브리드, 선택적 MTP 헤드(`--mtp`) | **RTX 3050:** `101.9 → 121.3 tok/s (+19.0%, −448 MiB)`<br>**RTX 5080:** Qwen3.5-9B `3.0 → 71.1 tok/s (×23.4)` |
| **SenseNova-Loop** | `sensenova_loop` | Qwen3.5 레이어 중 일부 구간을 토큰당 두 번 실행(가중치 공유, 패스마다 별도 캐시), 하이퍼 커넥션으로 섞이는 두 개의 잔차 스트림, YaRN RoPE, 선택적 MTP 헤드(`--mtp`) | **T4 16 GB:** [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) `12754 MiB`에서 `8.3 tok/s`(BF16은 들어가지 않음). 64스텝 중 64스텝에서 모델 자체 코드와 같은 탐욕 토큰 |
| **Dory 2.0** | `dory2` | 반복형 하이브리드: 단일 블록 레이어 52개 중 24개가 토큰당 최대 4번 실행(가중치 공유, 패스마다 별도 상태), Gated DeltaProduct, 어텐션, ReLU² MLP 블록, 패스별 변조. CUDA, 단일 GPU. `--kvz`와 추측 디코딩은 아직 미지원 | **T4 16 GB:** [Dory2.0-4B](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat) `8242 → 6066 MiB`, 비트 단위로 동일한 로짓(`13.9 → 10.7 tok/s`) |
| **LFM3** | `lfm3` | 게이트 짧은 합성곱(폭 ≤ 8), 헤드별 시그모이드 어텐션 게이트, 부분 회전/슬라이딩 레이어, 샌드위치 정규화 | **RTX 3050:** LFM3-1.7B `47.2 → 58.2 tok/s (+23.3%)`, VRAM `3496 → 2440 MiB` |
| **Gemma 4(밀집)** | `gemma4` | GeGLU, 샌드위치 정규화, q/k/v RMSNorm, 슬라이딩(`head_dim 256`) + 전역(`head_dim 512`, 비례 RoPE), 공유 KV, 고정된 호스트 RAM의 레이어별 입력, 로짓 소프트캡 | **RTX 3050 4 GB:** **Gemma-4-E2B-it** `3144 MiB`에서 `42.5 tok/s`(BF16은 가중치에 `4384 MiB`가 필요해 들어가지 않음)<br>**RTX 5080:** **Gemma-4-E4B-it** `83.7 → 97.8 tok/s (+16.8%)` |
| **Phi-3 / Phi-3.5 / Phi-4-mini** | `phi3` | 합쳐진 `qkv_proj` / `gate_up_proj`, 부분 회전, LongRoPE(short/long 계수), `head_dim 96` | **T4:** Phi-4-mini `8050 → 5938 MiB`, Phi-3.5-mini `9042 → 6930 MiB`, 비트 단위로 동일한 로짓 |
| **Nanbeige 4.3** | `nanbeige` | 반복되는 Llama 레이어(토큰당 `num_loops`회 패스, 가중치 공유, 패스별 KV 캐시) | **T4:** Nanbeige4.3-3B `8914 → 6706 MiB`(`−2.2 GB`), 비트 단위로 동일한 로짓 |
| **Qwen4 MoE** | `qwen4_moe*` | 레이어 40개(DeltaNet + QSA 희소 어텐션), 하이퍼 커넥션 스트림 4개, 라우팅 전문가 256개(top 8), n-gram 임베딩 | **L40S(32 GB 예산):** **Qwen4-35B-A3B** `--expert-cache`로 `57.1 tok/s`(정적 배치 대비 **×2.6**) |
| **Muse Glimmer 1.5** | `muse_glimmer` | 밀집 레이어 52개(슬라이딩 윈도 RoPE + 전역 NoPE, 3:1), 채널별 시그모이드 어텐션 게이트, 가중치 없는 q/k 정규화, `(1 + w)` 샌드위치 정규화, 정규화된 임베딩, hidden 6656, 로짓 배수 + 소프트캡 | **L40S 48 GB:** **Muse-Glimmer-1.5-30B** `38551 MiB`에서 `17.6 tok/s`(BF16은 `54747 MiB`가 필요해 들어가지 않음)<br>**A100 80 GB:** BF16 `25.8` 대 `--hz` `24.7 tok/s`, `−16064 MiB` |

RTX 3050, T4, L40S의 모든 수치를 나란히 보기: [docs/model-benchmarks.md](model-benchmarks.md).

<details>
<summary><strong>메가커널 구현 세부 사항과 현재 한계</strong></summary>

- **스트림 레이아웃 v2(HZ2, 기본값) + `L2::128B` 프리페치**: CUDA 메가커널은 행을 쌍으로 디코딩하고(같은 영역에서 정방향 + 역방향, 쌍마다 별도 높이) `sm_75+`에서 `L2::128B` 프리페치 힌트를 씁니다(`HZ_L2B=0`으로 끔). v1(`AMAF_HZ2=0`)과 비교해 가중치는 ~2% 줄고(Qwen3-0.6B `802.5 → 785.8 MiB`, Qwen3.5-0.8B `1006.4 → 988.6 MiB`, Gemma 4 E2B `2959.3 → 2924.7 MiB`) 로드는 ~9% 빨라지며 로짓은 비트 단위로 동일합니다. T4의 Qwen3-4B `--hz`에서 `L2::128B`는 DRAM 읽기를 `7.87 → 7.49 GB/tok`로 줄였습니다(`26.3 → 26.8 tok/s`). [research/hz2/README.md](../../../research/hz2/README.md) 참고.
- **`K % 256 ≠ 0` 네이티브 지원**(SmolLM2 hidden 960, Qwen2.5 hidden 896): `HgemvLayout`은 8값 청크에 연속 번호를 매기고 레인을 회전시켜 제로 패딩을 저장하지 않습니다(`mega_hz_anyk`). 엔진은 디코딩 윈도를 추정해 네이티브 K와 패딩된 K 중 하나를 고릅니다(`AMAF_HZ_KPAD=0/1`로 강제). Qwen2.5-0.5B는 네이티브로 갑니다(이전의 패딩 대 네이티브 비교: `147.7 → 158.2 tok/s`, `870 → 806 MiB`. 현재 모음: `174.3 tok/s`, `776 MiB`). SmolLM2는 패딩을 유지합니다.
- **쉬는 블록을 활용하는 디코딩 어텐션**: 헤드 수가 메가커널 블록 수보다 적으면 각 헤드의 키를 여러 블록으로 나눕니다. `--kvz` 유무와 관계없이 같은 개수로 나눕니다(합산의 반올림이 여기에 따라 달라지기 때문). 컨텍스트 ~3.6k의 Qwen3-0.6B: `13.5 → 11.0 ms/token`.
- **아직 미지원**: Gemma 4 MoE / `attention_k_eq_v` 변형, 64 / 96 / 128 / 256 이외의 `head_dim`(Gemma 4 전역 어텐션은 512도 가능), Llama 계열의 `yarn` RoPE, `hidden_size > 4096`, 8비트 가중치, Llama 계열의 `--no-mega`.

</details>

---

<a id="speculative-decoding"></a>

## ⚡ 추측 디코딩(`--spec`)과 MTP(`--mtp`)

CUDA 메가커널에는 Llama 계열, Qwen3.5, SenseNova-Loop, LFM3, Gemma 4, Phi-3/4, Nanbeige, Muse Glimmer, Qwen4 MoE를 위한 **T토큰 검증 경로(`SPEC_T = 4`)**가 있습니다(BF16, `--hz`, `--kvz`, split-K). 모든 GEMV는 전체 후보 토큰에 대해 가중치를 한 번만 읽거나 디코딩하면서 디코딩 시의 합산 순서를 그대로 유지합니다. 그래서 **탐욕 출력은 일반 디코딩과 바이트 단위로 동일**합니다. `amafloat-serve`는 **샘플링 요청**에도 추측 디코딩을 합니다. 모든 토큰은 정확한 logits에서 샘플링되고 드래프트는 실제로 뽑힌 토큰일 때만 인정되므로, 같은 seed는 같은 텍스트를 냅니다.

- **`--spec`(프롬프트 룩업)**: 현재 컨텍스트에서 오버헤드 없이 n-gram으로 초안을 만들고, 수락률이 낮으면 EMA로 자동 후퇴합니다. Dory 2.0을 제외한 모든 지원 모델에서 작동합니다.
- **`--mtp`(다중 토큰 예측, Qwen3.5와 SenseNova-Loop)**: 모델에 내장된 `mtp.*` 헤드를 로드해(`--spec` 포함. BF16과 `--hz` 지원, `--kvz` 불가) 자유 텍스트, 요약, 코드에서 여러 토큰을 미리 작성합니다.
- **`--dflash <dir>`(DFlash 2 초안 모델)**: CUDA 또는 `--backend vulkan`에서 [DFlash 2](https://github.com/z-lab/dflash) 블록 디퓨전 초안 모델(예: [Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2), `.amaf` 또는 `.safetensors`)을 Llama 계열, Muse Glimmer, Qwen4 타깃과 함께 실행합니다(예: [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), [Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant). 이 둘은 GPU 한 개; 드래프트 모델은 대상 모델의 임베딩과 `lm_head`를 그대로 쓰며, `--hz`에서는 행렬 대부분이 CUDA에서 압축된 채로 유지됩니다). 메가커널에서 타깃의 은닉 상태를 읽어 7토큰 블록을 작성하고, 4토큰 검증이 그중 3개를 확인합니다(`--spec` 포함. BF16과 `--hz` 지원, `--kvz` 불가).
- **`--assistant <dir>` (Gemma 4 어시스턴트)**: Google의 작은 드래프트 모델([E2B](https://huggingface.co/google/gemma-4-E2B-it-assistant), [E4B](https://huggingface.co/google/gemma-4-E4B-it-assistant))을 CUDA GPU 한 개에서 Gemma 4와 함께 씁니다. 대상 모델의 KV 캐시를 직접 참조하고 드래프트당 약 0.4 ms가 걸리며, 그 확신도에 따라 한 단계에서 0, 1, 3개 중 몇 개를 검증할지 정합니다(`--spec` 포함; BF16과 `--hz` 지원, `--kvz`와 `--bit-split`은 미지원).

**RTX 3050 Laptop (4 GB)**에서 측정, 탐욕 디코딩, **바이트 단위로 동일한 출력**:

| 모델과 모드 | 작업 | 기준 | 추측 디코딩 | 가속 |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | 코드 편집 | `127 tok/s` | **`226 tok/s`** | **×1.78** |
| **Qwen3-0.6B** (`BF16 --spec`) | 반복 목록 | `127 tok/s` | **`345 tok/s`** | **×2.71** |
| **Qwen3-0.6B** (`--hz --spec`) | 코드 편집 / 반복 목록 | `147 / 149 tok/s` | **`194 / 304 tok/s`** | **×1.33 / ×2.03** |
| **Qwen3.5-0.8B** (`BF16 --spec`) | 코드 편집 | `102 tok/s` | **`277 tok/s`** | **×2.72** |
| **Qwen3.5-0.8B** (`--hz --spec`) | 코드 편집 | `121 tok/s` | **`246 tok/s`** | **×2.04** |
| **Qwen3.5-0.8B**(`BF16 --mtp`, 400 tok) | 이야기 / 요약 / 코드 / 코드 편집 | `102 tok/s` | **`129 / 133 / 189 / 253 tok/s`** | **×1.27 – ×2.49** |
| **Qwen3.5-0.8B**(`--hz --mtp`, 400 tok) | 이야기 / 요약 / 코드 / 코드 편집 | `121 tok/s` | `116 / 121 /` **`171 / 229 tok/s`** | **최대 ×1.90** |
| **Gemma-4-E2B-it** (`--hz --assistant`, 256 tok) | 이야기 / 설명 / 코드 | `42 / 42 / 43 tok/s` | **`44 / 55 / 59 tok/s`** | **×1.05 – ×1.37** |

같은 GPU에서 `amafloat-serve`를 통한 **샘플링 요청**(`top_p 0.95`, 최대 300토큰, 각 1회, **추측 없이 얻은 것과 같은 텍스트**):

| 모델과 방식 | 작업 | `T = 0` | `T = 0.7` | `T = 1.0` |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (`BF16 --mtp`) | 이야기 | `101 → 139 tok/s` (×1.37) | `95 → 106` (×1.12) | `83 → 87` (×1.05) |
| | 코드 | `101 → 202` (×2.00) | `96 → 161` (**×1.68**) | `93 → 136` (**×1.47**) |
| | 코드 수정 | `100 → 241` (×2.41) | `96 → 212` (**×2.21**) | `94 → 177` (**×1.88**) |
| **Qwen3.5-0.8B** (`--hz --mtp`) | 이야기 | `122 → 118` (×0.97) | `114 → 103` (×0.90) | `98 → 89` (×0.91) |
| | 코드 | `121 → 180` (×1.48) | `115 → 149` (×1.30) | `111 → 129` (×1.16) |
| | 코드 수정 | `119 → 214` (×1.79) | `115 → 194` (**×1.69**) | `112 → 163` (**×1.45**) |
| **Qwen3-0.6B** (`BF16 --spec`) | 이야기 | `122 → 118` (×0.97) | `118 → 111` (×0.95) | `114 → 110` (×0.96) |
| | 코드 | `122 → 144` (×1.18) | `118 → 133` (×1.13) | `117 → 143` (×1.23) |
| | 코드 수정 | `121 → 279` (×2.30) | `117 → 244` (**×2.09**) | `117 → 259` (**×2.21**) |

**T4에서의 Nanbeige4.3-3B**(`.amaf`, 400토큰), 프롬프트 룩업과 DFlash 2를 각각 일반 디코딩과 비교:

| 타깃 | 작업 | 일반 | `--spec`(프롬프트 룩업) | `--dflash`(DFlash 2) |
| :--- | :--- | ---: | ---: | ---: |
| **BF16** | 채팅 / 코드 / 수학 | `18.7 / 18.7 / 18.6 tok/s` | `19.0 / 24.3 / 23.4 tok/s` (×1.01 – ×1.30) | **`24.7 / 33.4 / 35.3 tok/s`** (**×1.32 – ×1.90**) |
| **`--hz`** | 채팅 / 코드 / 수학 | `16.2 / 16.1 / 16.1 tok/s` | `15.5 / 20.3 / 19.2 tok/s` (×0.96 – ×1.26) | **`20.1 / 28.5 / 28.8 tok/s`** (**×1.24 – ×1.79**) |

자세한 내용, 사이클당 비용, 8토큰 검증 실험: [Nanbeige4.3-3B와 DFlash 2](model-benchmarks.md#nanbeige-dflash2).

```bash
amafloat-run --model models/qwen3.5-0.8B --hz --mtp --chat --prompt "Refactor this function..."
amafloat-serve --model models/qwen3.5-0.8B --hz --mtp   # greedy 및 샘플링 API 요청
amafloat-run --model models/nanbeige4.3-3b --dflash models/nanbeige4.3-3b-dflash2 --chat --prompt "Write a parser..."
```

---

<a id="bit-split"></a>

## ✂️ 가중치 VRAM은 절반 이하, 출력은 그대로(`--bit-split`)

`--bit-split`은 각 가중치의 상위 비트만 VRAM에 두고(**BF16 크기의 43–44 %**) 나머지 비트는 호스트 RAM으로 옮깁니다. VRAM의 잘린 모델이 다음 토큰들의 초안을 쓰면, 정확한 모델이 한 번의 패스로 모두 검사합니다. 모든 토큰이 정확한 가중치에서 나오므로 탐욕 출력은 일반 실행과 **비트 단위로 동일**합니다.

```bash
amafloat run ./models/my-model --bit-split     # CUDA build
amafloat serve ./models/my-model --bit-split   # API server
amafloat run ./models/my-model --bit-split grid   # 34 % of the BF16 size, slower
```

| RTX 3050 Laptop 4 GB | 모드 | VRAM의 가중치 | 최대 VRAM | 디코딩 | 비트 단위로 동일 |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Qwen3-0.6B** | BF16 | `1137 MiB` | `1750 MiB` | `122.1 tok/s` | ✅ |
| | `--hz` | `786 MiB` | `1430 MiB` | `142.4 tok/s` | ✅ |
| | **`--bit-split`** | **`502 MiB`** | **`1206 MiB`** | **`80.7 tok/s`** | ✅ |
| | `--hz --offload 11` (PCIe) | `558 MiB` | `1206 MiB` | `36.3 tok/s` | ✅ |
| | `--hz --offload 11` (CPU) | `558 MiB` | `1206 MiB` | `53.4 tok/s` | ❌ |
| **Gemma 4 E2B** | BF16 | `4384 MiB` | 들어가지 않음 | — | — |
| | `--hz` | `2925 MiB` | `3350 MiB` | `42.4 tok/s` | ✅ |
| | **`--bit-split`** | **`1895 MiB`** | **`2328 MiB`** | **`24.5 tok/s`** | ✅ |
| | `--hz --offload 6` (PCIe) | `2416 MiB` | `2998 MiB` | `13.7 tok/s` | ✅ |
| | `--hz --offload 6` (CPU) | `2416 MiB` | `2998 MiB` | `21.6 tok/s` | ❌ |
| **Gemma 4 E4B** | BF16 | `8859 MiB` | 들어가지 않음 | — | — |
| | **`--bit-split grid`** | **`3002 MiB`** | **`3439 MiB`** | **`10.4 tok/s`** | ✅ |

- **수치 읽는 법:** 최대 VRAM이 같을 때 Qwen3-0.6B는 PCIe 경유 `--offload`보다 **×2.2 빠르게** 디코딩합니다. 버스를 한 번 오갈 때 최대 12토큰을 검사하기 때문입니다. 이 프롬프트들에서 초안의 77–97 %가 맞았습니다. 틀린 초안은 시간만 들 뿐 정확도에는 영향이 없습니다.
- **언제 쓰나:** `--hz`로도 모델이 들어가지 않을 때. 들어간다면 `--hz`가 더 빠릅니다.
- **VRAM을 더 줄이려면:** `--bit-split grid`는 가중치의 성긴 격자만 VRAM에 둡니다. **BF16 크기의 34 %**(`grid-small`: 30–31 %)이며 출력은 똑같이 정확합니다. Qwen3-0.6B는 최대 `1126 MiB`에 65 tok/s, Gemma 4 E2B는 `1930 MiB`에 21 tok/s입니다. 같은 실행에서 `--bit-split`보다 15–18 % 느리고 호스트 RAM을 40 % 더 씁니다([수치](cli.md#smaller-still---bit-split-grid)).
- **💎 4 GB 노트북에서 Gemma 4 E4B:** BF16 가중치 8.7 GiB가 `--bit-split grid`로 10.4 tok/s로 실행되며, 페이지 고정 호스트 RAM은 3.0 GiB입니다([수치](cli.md#smaller-still---bit-split-grid)).
- **비용:** 비트를 옮길 뿐 더 잘 압축하는 것은 아닙니다. 호스트 RAM에 가중치당 반 바이트가 페이지 고정됩니다: Qwen3-0.6B `284 MiB`, Gemma 4 E2B `1.1 GiB`. 프롬프트 처리는 BF16의 약 1.4×만큼 걸립니다.
- **API 서버에서:** 샘플링, 구조화된 출력, 도구 호출, logprobs가 작동하며 같은 시드에서 BF16 서버와 같은 답을 냅니다. 초안은 요청 샘플러의 사본으로 추측합니다. Qwen3-0.6B는 탐욕에서 80 tok/s, 온도 0.6에서 59–69, 1.0에서 45입니다.
- **적용 범위:** CUDA GPU 하나, 한 번에 요청 하나, 모든 밀집 모델: 어텐션 전용 모델, LFM3, Qwen3.5, 반복형인 Nanbeige, SenseNova-Loop, Dory 2.0. Qwen4 MoE에는 대신 `--expert-cache`가 있습니다. T4에서 Dory 2.0 4B의 가중치는 `grid`로 7666이 아닌 2665 MiB입니다([수치](cli.md#bit-split-recurrent)). 지원하지 않는 조합은 오류로 중단됩니다. 자세히: [docs/cli.md](cli.md#half-the-vram-for-the-weights---bit-split).

<details>
<summary><strong><code>--bit-split</code> 작동 원리</strong></summary>

- **VRAM 안:** 부호, 지수, 가수 7비트 중 상위 3비트. 부호와 지수 상위 비트는 `--hz`처럼 허프만 부호화됩니다. 초안은 빠진 비트를 해당 범위의 중간값으로 채웁니다.
- **호스트 RAM 안:** 가수 하위 4비트. 검사할 때 청크 단위로 GPU에 보내 VRAM의 비트와 합쳐 원래 BF16 가중치로 만들고, 쓴 뒤 버립니다.
- **구조적으로 정확:** 검사는 일반 실행과 같은 합산 순서로 BF16 커널을 돌리므로 토큰뿐 아니라 로짓도 비트 단위로 일치합니다.
- **검증:** BF16의 모든 비트 패턴이 분할 후에도 보존됩니다. 실제 모델 다섯 개와 초안이 많이 거부되는 합성 모델에서 토큰과 모든 로짓을 비교했습니다. Gemma 4 E2B는 BF16 가중치가 들어가지 않아 `--hz`와 비교했습니다. Gemma 4 E4B는 기준 실행과 비교하지 않았지만 같은 코드를 씁니다.

</details>

---

<a id="qwen4-moe"></a>

## 🧩 소비자용 하드웨어의 대형 MoE: Qwen4-35B-A3B

**Qwen4-35B-A3B**(레이어 40개, 라우팅 전문가 256개 top-8, n-gram 임베딩)는 **BF16으로 114 GB**입니다(디스크의 `.amaf`는 `76.3 GB`). AmaFloat는 공유 레이어를 VRAM에 두고 레이어마다 활성 전문가 8개만 호스트 RAM에서 PCIe로 가져옵니다. **`--hz`**로 라우팅 전문가를 **73%**로 압축해(`61440 → 44920 MiB`) 32 GB GPU 예산(`--expert-vram 24000`)에서 호스트 RAM을 **17 GiB** 줄이고 디코딩을 **+45%** 높입니다(`15.3 → 22.3 tok/s`).

**`--expert-cache`**를 더하면 전문가용 VRAM 예산이 DMA로 갱신되는 동적 인기 전문가 캐시가 됩니다. 전문가 선택의 **89.8%**가 VRAM에서 해결되어 출력은 그대로인 채 디코딩이 **`57.1 tok/s`(×2.6)**까지 올라갑니다. CUDA에서는 각 전문가를 VRAM이나 호스트 RAM 중 한 곳에만 한 번 보관합니다. 이 예산에서 호스트 RAM은 `44920 MiB` 대신 **`22217 MiB`**이고, 속도는 약 2%만 내줍니다. 모든 전문가를 호스트 RAM에 두면 모델은 단 **`4129 MiB` VRAM**에서 실행됩니다(`12.6 tok/s`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="L40S에서의 Qwen4-35B-A3B: BF16과 --hz의 전문가 배치별로 라우팅 전문가가 쓰는 호스트 RAM과 디코딩 속도" width="900">
</picture>

배치와 프리필 전체 벤치마크: [docs/model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram).

### 💻 같은 모델을 4 GB 노트북에서

**RTX 3050 4 GB와 RAM 16 GB**에서는 전문가를 NVMe SSD에서 스트리밍하고, 자주 쓰는 것은 RAM과 VRAM에 캐시하며, 다음 레이어의 것은 미리 읽습니다. 양자화 없이 **약 7 tok/s**입니다(소스에서 CUDA 빌드).

```bash
python3 scripts/run_qwen4.py   # GPU와 RAM에 맞는 설정을 고릅니다
```

동작 원리, 측정, 제한 사항: [docs/i18n/ko/qwen4-laptop.md](qwen4-laptop.md).

### 🎬 같은 노트북에서 소리가 있는 영상

**MiniMax H3 pruned**와 32B 텍스트 인코더(**BF16 기준 91.7 GB**)가 ComfyUI에서 소리가 있는 5초 영상(960×544)을 **약 11분**에 만듭니다. 양자화 없이 4스텝 turbo LoRA를 쓰고, 가중치는 SSD에서 읽습니다. 워크플로와 측정값(영어): [docs/big-models-laptop.md](big-models-laptop.md#minimax-h3).

---

<a id="kvz"></a>

## 🗜️ 무손실 KV 캐시(`--kvz`)

`--kvz`는 K와 V 캐시 행을 즉석에서 **비트 단위로 정확하게** 압축합니다(행당 `2 × head_dim` 대신 `1.5 × head_dim + 8`바이트 → KV VRAM **0.77–0.81×**, Muse Glimmer는 0.84×). 드문 이상값에는 필요할 때 커지는 오버플로 풀을 씁니다. **CUDA, Vulkan, Metal**에서 Llama 계열, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer, Qwen4를 지원합니다(Dory 2.0 제외).

| 모델 | 컨텍스트 | KV 캐시(BF16 → `--kvz`) | 비율 | 디코딩 영향 | 오버플로 풀 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-8B** (`--hz`, T4) | `8192` | `1152 → 909 MiB` | **0.79×** | `+0.9%` (`76.79 → 77.51 ms/tok`) | `0.67 MiB` |
| **Qwen2.5-7B** (`--hz`, T4) | `8192` | `448 → 356 MiB` | **0.80×** | `+0.4%` (`70.91 → 71.17 ms/tok`) | `0.03 MiB` |
| **Qwen3.5-9B** (`--hz`, T4) | `8192` | `256 → 198 MiB` | **0.77×** | `+1.6%` (`75.25 → 76.42 ms/tok`) | `0.01 MiB` |
| **SenseNova-Loop-9B** (`--hz`, T4) | `8192` | `448 → 347 MiB` | **0.77×** | — | `0 MiB` |
| **Llama-3.2-3B** (T4) | `8192` | `896 → 705 MiB` | **0.79×** | `+2.9%` (`30.93 → 31.81 ms/tok`) | `0 MiB` |
| **Qwen3-0.6B** (RTX 3050) | `4096` | `448 → 354 MiB` | **0.79×** | `10.66 → 12.15 ms/tok`(컨텍스트 ~3.9k) | `0.28 MiB` |
| **Gemma 4 E2B** (`--hz`, RTX 3050) | `4096` | `72 → 57 MiB` | **0.80×** | `+0.0%`(`27.18 → 27.19 ms/tok`, 컨텍스트 ~3.9k) | `0.05 MiB` |

<details>
<summary><strong><code>--kvz</code> 작동 원리와 모델별 세부 사항</strong></summary>

- 각 행은 값마다 부호 + 가수 1바이트와, 행의 최대 지수에 대한 4비트 지수 코드를 저장하고, 이스케이프된 지수를 최대 3개 담는 8바이트 헤더를 더합니다. 이스케이프가 더 많은 행은 필요에 따라 커지는 오버플로 풀에 원본 그대로 들어갑니다(공간이 모자란 프리필 청크는 확장 후 다시 실행).
- 배치 프리필은 BF16과 비트 단위로 동일한 캐시를 씁니다. 디코딩 어텐션은 GQA 쿼리 헤드 쌍마다 각 K/V 행을 한 번만 가져와 디코딩하고 키를 블록에 나눕니다. 0.3.0부터는 `--kvz` 유무와 관계없이 분할이 같아 로짓이 비트 단위로 동일합니다. 그 전에는 합산 순서가 다를 수 있었습니다(`|ΔPPL| ≤ 0.2%`).
- RTX 3050에서 컨텍스트 `8192`일 때 Qwen3.5-0.8B(`head_dim 256`, `0.77×`)는 `96 → 74 MiB`로 줄고, ~6.7k토큰에서 디코딩이 `12.66 → 11.15 ms/tok`이 됩니다(KVZ가 키를 쉬는 블록에 나누기 때문). Qwen4에서는(`--kv-host`를 쓸 때도) QSA가 선택된 KVZ 행만 쓰고 디코딩합니다.

</details>

---

<a id="cachez"></a>

## 💬 압축 대화 캐시(`--cachez`)

`amafloat-serve`는 이전 채팅을 호스트 RAM에 보관하므로 돌아갈 때 프리필을 건너뜁니다. `--cachez`는 이를 **비트 단위로 정확하게, 약 ⅔ 공간에** 저장합니다. `--cache-ram`에 1.5×의 채팅이 들어가고, 복원된 채팅은 같은 토큰과 로짓으로 이어집니다. 대화 캐시가 있는 모든 엔진(CUDA, Vulkan, Metal)에서 KV 행과 순환 상태(Gated DeltaNet, 짧은 합성곱)를 압축합니다.

| RTX 3050 Laptop, i5-11400H | 캐시된 채팅 | 채팅당 RAM(일반 → `--cachez`) | 비율 | 디코딩 | 채팅 전환 추가 시간 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5-0.8B**(DeltaNet + 어텐션) | `1.0k tokens` | `32.2 → 22.4 MiB` | **0.70×** | `100.1 → 100.1 tok/s` | `+0.02 s` |
| | `2.7k tokens` | `52.5 → 35.0 MiB` | **0.67×** | `97.9 → 97.9 tok/s` | `+0.03 s` |
| **Qwen3-0.6B**(어텐션 전용) | `1.0k tokens` | `115 → 75 MiB` | **0.65×** | `112.9 → 112.8 tok/s` | `+0.06 s` |
| | `2.7k tokens` | `305 → 197 MiB` | **0.64×** | `98.0 → 95.0 tok/s` | `+0.12 s` |

- **무엇이 압축되나:** KV 행은 **0.65×**로, Gated DeltaNet 상태(Qwen3.5-0.8B는 채팅이 아무리 짧아도 18 MiB)는 **0.73–0.74×**로 줄어듭니다.
- **비용:** 저장된 채팅은 낮은 우선순위 스레드가 백그라운드에서 압축하며, 끝나기 전에도 복원할 수 있습니다. 채팅으로 돌아올 때는 압축 해제만 기다리면 됩니다. 전환 직후 이전 채팅을 압축하는 첫 0.5초가량은 디코딩이 최대 3 % 느려질 수 있습니다(표는 바로 그 구간인 48토큰을 보여 줍니다). 압축되기 전까지 저장된 채팅 최대 두 개가 `--cache-ram`과 별도로 원래 크기를 차지합니다.
- **`--kvz`와 함께:** 둘을 같이 쓸 수 있어, 진행 중인 채팅은 VRAM을 덜 쓰고 저장된 채팅은 RAM을 덜 씁니다. `--kvz` 행은 일반 행으로 저장되고 복원할 때 다시 부호화됩니다. Qwen3.5-0.8B에서 1.0k–2.7k토큰 채팅으로 돌아오는 데 둘 다 켜고 0.10–0.13 s가 걸립니다.
- **검증:** 저장 → 압축 → 복원 후 모든 상태의 SHA-256, 그리고 중간에 열 번 축출되는 Qwen3.5-0.8B 200토큰 탐욕 실행의 모든 로짓. BF16과 `--hz`에서, `--kvz` 유무 모두 확인했습니다.

<details>
<summary><strong><code>--cachez</code> 작동 원리</strong></summary>

- **KV 행:** 채널 평균 대비 지수, 채널의 평소 부호 대비 부호, 가수 최상위 비트를 rANS로 부호화합니다. 문맥은 채널 분포의 모양입니다. 나머지 가수 여섯 비트는 무작위로 보여 그대로 저장합니다.
- **DeltaNet 상태:** 상태는 외적의 감쇠 합이며 일부 레이어에서는 저랭크에 가깝습니다. 각 128 × 128 행렬은 양자화된 저랭크 인수와 모든 값까지의 정확한 정수 거리로, 또는 행과 열 스케일에서 예측한 지수로 저장하며, 둘 중 작은 쪽을 씁니다.
- **안전성:** 모든 조각에 CRC-32가 붙습니다. 하나라도 맞지 않으면 서버는 그 항목을 버리고 프롬프트를 다시 실행합니다.
- **VRAM에는 쓰지 않음:** 진행 중인 상태는 압축하지 않습니다. 고정 크기 형식은 1.5 GB 모델에서 약 2 MiB만 줄여 주고, 커널이 상태를 제자리에서 갱신하므로 들어가지 않은 값은 되살릴 수 없습니다.

</details>

---

<a id="variants"></a>

## 🧬 모델 변형(`--base`, `--variant`)

모델을 편집한 사본(abliteration 등 저랭크 편집)은 디스크를 거의 차지하지 않고 VRAM도 모델의 일부만 씁니다. 둘 다 **비트 단위로 정확**합니다. 델타는 파생된 `.safetensors`를 바이트 단위로 복원합니다.

```bash
# On disk: only the difference from the base model
amafloat compress --base base/model.safetensors derived/model.safetensors derived.amaf
amafloat decompress derived.amaf restored.safetensors --base base/model.safetensors

# In VRAM: serve both, the request's "model" picks one
amafloat-serve --model base --hz --variant heretic=derived.amaf
```

| LFM3-1.7B + LFM3-1.7B-heretic | 변형 없이 | 변형 사용 |
| :--- | ---: | ---: |
| 디스크의 두 번째 모델 | `3.458 GB` | **`17.2 MB`** |
| 두 모델의 VRAM 가중치(`--hz`) | `4500 MiB`(4 GB에 들어가지 않음) | **`2805 MiB`** |
| 디코딩, RTX 3050 | `58.5 tok/s` | `58.2 tok/s` |

- **디스크:** 기반과 같은 텐서는 참조로 두고, 편집된 행렬은 랭크 1 인수 쌍과 가중치별 정확한 보정으로 저장합니다. 여기서는 286개 텐서 중 242개가 동일하고 44개가 델타이며, 부호화에 13 s가 걸립니다.
- **VRAM:** 동일한 텐서는 한 번만 로드하고, 편집된 행렬만 별도의 압축 사본을 갖습니다. 커널은 그대로이며, 변형의 출력은 파생 모델을 단독 실행한 것과 같습니다.

> [!NOTE]
> 델타는 편집이 저랭크일 때 효과가 있습니다. 일반적인 파인튜닝은 모든 가중치를 독립적으로 바꾸므로 `compress --base`는 그런 텐서를 평소대로 저장합니다. `--variant`는 CUDA 메가커널의 LFM3용이며 `--kvz`, `--spec`, `--parallel`, `--gpus`와 함께 쓸 수 없습니다.

---

## 🧩 압축 모델에 LoRA, DoRA, Heretic 적용 (`amafloat mod`)

LoRA, rsLoRA, DoRA, IA³, Heretic, 델타 또는 교체 가중치를 `.amaf` 모델을 풀지 않고 적용합니다. 새 모델로
병합하거나, 모델 옆에 오버레이로 둡니다.

```bash
amafloat mod merge ./model ./model-styled -m ./my-lora@0.8
amafloat mod overlay ./model ./styled -m ./my-lora@0.8 && amafloat run ./model --overlay ./styled
```

수정이 건드리지 않는 가중치는 비트가 그대로 유지되며, 오버레이는 병합과 같은 비트를 냅니다.
가이드와 측정값: [docs/modifications.md](modifications.md).

---

<a id="diffusion"></a>

## 🎨 디퓨전 모델: `diffusers`와 ComfyUI

**`amafloat-torch`**는 PyTorch의 모든 `Linear`, `Conv`, `Embedding` 레이어의 BF16 가중치를 허프만 부호화 상태로 VRAM에 두고(BF16의 ~69%), 실행 직전에 별도 CUDA 스트림에서 각 그룹을 미리 가져와 디코딩합니다. **잠재 표현은 비트 단위로, PNG는 바이트 단위로 동일**합니다. 여유 VRAM이 있으면 **`set_budget()`**으로 가장 자주 쓰는 레이어를 BF16으로 디코딩된 채 둘 수 있습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB: diffusers의 SANA 600M과 ComfyUI의 Wan2.1 1.3B에서 디노이저 가중치의 VRAM과 생성 중 최대 VRAM, BF16 대 AmaFloat" width="900">
</picture>

| 작업(RTX 3050 4 GB) | 디노이저 VRAM | 최대 VRAM | 스텝 오버헤드 | BF16 대비 출력 |
| :--- | ---: | ---: | ---: | :--- |
| **SANA 600M** (`diffusers`, 1024²) | `1124 → 835 MiB` | `1815 → 1535 MiB` (**−280 MiB**) | `+2.2%`(2048²에서 `+0.7%`) | **바이트 단위로 동일한 PNG** |
| **Wan2.1 1.3B** (`ComfyUI`, 480×320×17f) | `2704 → 1922 MiB` | `3370 → 2474 MiB` (**−896 MiB**) | `+2.4%`(768 MiB 예산에서 `+1.0%`) | **비트 단위로 동일한 잠재 표현** |

```python
import amafloat
amafloat.compress(pipe.transformer)   # one line: Huffman-coded weights in VRAM, bit-identical output
amafloat.set_budget(pipe.transformer) # optional: fill free VRAM with resident BF16 layers for full speed
```

`diffusers` API 전체, `save`/`load`, ComfyUI 노드, 예산별 속도 곡선: [docs/diffusion.md](diffusion.md)와 [comfyui/README.md](comfyui.md).

<sub>🎨 여러 LoRA를 동시에, 무손실 압축으로 저장하고, 비활성 LoRA는 VRAM을 쓰지 않습니다: <a href="diffusion.md#lora">Multi-LoRA</a>(<code>amafloat-torch</code> 0.3.0부터).</sub>

### ComfyUI 노드 설치

ComfyUI 폴더에서 명령 하나면 되고 컴파일할 것이 없습니다([Windows 포터블](comfyui.md#-install), [그림 가이드](comfyui.md)):

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

### ComfyUI용 커뮤니티 체크포인트

[GavChap](https://github.com/GavChap)이 OpenMOSS-Team의 [MOSS Image Base](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_base_bf16.amaf.safetensors)와 [MOSS Image SFT](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_sft_bf16.amaf.safetensors)를 AmaFloat로 변환했습니다. 각 체크포인트는 10.16 GB에서 7.00 GB로 줄었습니다(31.18% 감소).

GavChap의 테스트에서 SFT는 LoRA 유무와 관계없이 BF16 기준과 픽셀 단위로 동일한 이미지를 만들었습니다. 설정 방법과 검증 내용은 [모델 카드](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat)를 참고하세요.

---

<a id="speech"></a>

## 🗣️ 음성 합성: Qwen3-TTS

**`amafloat-tts`**와 `amafloat-serve`의 **`/v1/audio/speech`**는 [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts)로 10개 언어를 말하며, 4 GB 노트북에서 실시간보다 빠릅니다. 가중치는 VRAM에서 허프만 부호화된 상태로 유지됩니다. **1.7B 모델은 BF16으로는 4 GB에 들어가지 않지만, 압축하면 실시간의 1.8배 속도로 작동합니다.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="RTX 3050 4 GB: Qwen3-TTS의 VRAM 가중치와 속도, BF16과 AmaFloat 비교" width="900">
</picture>

| 모델(RTX 3050 4 GB) | VRAM의 가중치 | 속도, 실시간 대비 배수 | 첫 오디오 | BF16 대비 출력 |
| :--- | ---: | ---: | ---: | :--- |
| **[0.6B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-CustomVoice-AmaFloat)**, 준비된 목소리 9개 | `1056 → 725 MiB` (**−31%**) | `2.5 → 2.8` | `279 → 261 ms` | **바이트 단위로 같은 오디오** |
| **[1.7B VoiceDesign](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat)**, 설명으로 만드는 목소리 | BF16은 들어가지 않음 → `1982 MiB` | `1.8` | `414 ms` | **바이트 단위로 같은 오디오** (T4) |

그 밖에 같은 9가지 목소리와 말투 지시를 지원하는 [1.7B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-CustomVoice-AmaFloat), **짧은 녹음에서 목소리를 복제하는** [0.6B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-Base-AmaFloat)와 [1.7B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-Base-AmaFloat)(`--ref-audio`)도 있습니다.

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --features cuda
hf download AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat --local-dir models/tts
./target/release/amafloat-tts --model models/tts --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

[🔊 모델 페이지에서 듣기](https://huggingface.co/collections/AmaLS367/amafloat-voice-6b3627ab8edf9a7e5fc6233a) · 목소리, 서버 옵션, 원본과의 비교: [docs/speech.md](speech.md)

<sub><code>pip install -U amafloat</code>(0.4.0 이상)로 Windows와 Linux에 Vulkan용 <code>amafloat-tts</code>가 설치됩니다. Linux의 NVIDIA에서는 <a href="https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz"><code>amafloat-colab.tar.gz</code></a>의 CUDA 프로그램이 더 빠르며 CUDA 13 라이브러리가 필요합니다.</sub>

---

<a id="vulkan-engine"></a>

## 🌐 크로스 플랫폼 백엔드: Vulkan과 Metal

### Vulkan 엔진(`amafloat-run --backend vulkan` / `pip install amafloat`)

고속 엔진의 연산 목록을 **AMD, Intel, NVIDIA** GPU에서 실행합니다. BF16과 `--hz`의 GEMV 합산 순서가 같아 로짓이 비트 단위로 동일합니다. Llama 계열, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4(밀집), Muse Glimmer 1.5, Qwen4 MoE(`--expert-vram`, `--expert-cache`, `--kv-host`)와 `--kvz`, 배치 프리필, 대화 스냅샷을 지원합니다.

| 모델(RTX 3050 Laptop, Vulkan) | BF16 디코딩 | `--hz` 디코딩 | 배치 프리필(`~2.3k` tok) | CPU 레퍼런스 대비(200스텝) |
| :--- | ---: | ---: | ---: | :--- |
| **Qwen3-0.6B** | `112 tok/s` | **`116 tok/s`** | `806 / 770 tok/s` (**×6.1 / ×5.9**) | max \|Δlogit\| 0.56 |
| **Qwen3.5-0.8B** | `93 tok/s` | **`97 tok/s`** | `1220 / 1134 tok/s` (**×8.9 / ×8.2**) | max \|Δlogit\| 0.38 |
| **Gemma 4 E2B**(`--hz`만) | — | **`35 tok/s`** | `353 tok/s` (**×8.8**) | max \|Δlogit\| 0.94(CUDA 대비) |
| **Qwen4 MoE**(6레이어 테스트) | — | — | `3611 tok/s` (**×4.7**) | max \|Δlogit\| 0.60 |

```bash
cargo build --release -p amafloat-engine --no-default-features --features vulkan --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --backend vulkan --hz --chat --prompt "Hi"
target/release/vk-check --model models/qwen3-0.6b --chat --both   # compare against CPU reference
```

<details>
<summary><strong>Vulkan 엔진 기술 세부 사항과 장치 요구 사항</strong></summary>

- **실행 모델**: 토큰의 각 연산이 compute dispatch 하나가 되며(`shaders/ops.comp`가 버퍼 장치 주소로 연산 표를 읽음), dispatch 사이에 배리어를 두고 명령 버퍼에 한 번만 기록합니다. RTX 3050에서는 CUDA 메가커널이 여전히 빠릅니다(Qwen3-0.6B, BF16/`--hz`에서 `127/147` 대 `112/116`). dispatch 배리어 때문에 연산 사이에 GPU가 쉬기 때문입니다.
- **배치 프리필**: 프롬프트를 최대 256토큰 청크로 처리합니다(`AMAF_VK_PF_SECS`, `AMAF_VK_PF_MB`, 16토큰에서 시작하고 자동 폴백이 있는 지연 버퍼 확장, 16개 항목 LRU 그래프 캐시, `AMAF_VK_PREFILL=0`으로 끔). Intel UHD (TGL)에서 프리필이 `10 → 28 tok/s`로 빨라집니다(534토큰). 배치로 처리한 프롬프트는 토큰 단위 처리와 반올림이 다릅니다. BF16에는 배치용 VRAM이 남지 않고 `--hz`에는 남으면 logits가 다를 수 있으며, 양쪽 모두 `AMAF_VK_PREFILL=0`이면 비트 단위로 동일합니다.
- **`--kvz`와 스냅샷**: 비트 단위로 동일한 KVZ(`Gemma 4 E2B`, `--ctx 2048`: KV `36 → 27.6 MiB`. `Qwen3-0.6B`, 300토큰: 오버플로 109 KB). 스냅샷은 모든 모델에서, `--kvz`와 함께도 작동합니다.
- **요구 사항**: 버퍼 장치 주소, 스칼라 블록 레이아웃, 16비트 스토리지, `shaderInt64`, 서브그룹 크기 32를 갖춘 Vulkan 1.2(wave64는 32레인 클러스터 두 개로 실행). 빌드에는 `glslc`가 필요합니다(`GLSLC=path`). `lavapipe`는 지원하지 않습니다. AMD에서는 실행되지만 아직 튜닝하지 않았습니다. Strix Halo 보고는 [#25](https://github.com/AmaLS367/AmaFloat/issues/25), Radeon RX 9070 보고는 [#48](https://github.com/AmaLS367/AmaFloat/issues/48)에 있습니다. Intel UHD (TGL)는 올바르게 실행됩니다(Gemma 4 E2B에서 `0.2 tok/s`).
- **검증**: `AMAF_REQUIRE_VULKAN=1` / `scripts/check.sh --vulkan`(`.github/workflows/vulkan-hw.yml`에도 반영).

</details>

<a id="metal-engine"></a>

### Metal 엔진(`amafloat-run --backend metal`)

> [!NOTE]
> Mac 없이 개발했습니다. 생성된 MSL 3.0은 CPU 에뮬레이터에서 테스트하고, Metal 호스트 코드는 `aarch64-apple-darwin`용으로 컴파일합니다. 실제 하드웨어에서의 첫 실행(M3 Max, Qwen3-0.6B와 Qwen3-8B)에서 BF16과 `--hz`의 logits가 동일했습니다. `--hz`는 가중치 메모리를 28–30% 절약하지만 디코딩 속도는 BF16의 35–42%입니다([결과](../../community-benchmarks.md#12-apple-m3-max)). 벤치마크와 튜닝을 환영합니다!

`amafloat-gpu`의 `device.rs` API 위에서 완전히 같은 Rust 엔진(`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`)을 공유하며, `ops.comp`는 빌드 시 컴파일됩니다(`glslc` → `spirv-cross --force-temporary` → MSL 3.0). 통합 메모리인 Apple Silicon에서는 모든 버퍼가 공유 스토리지를 씁니다(Qwen4 전문가, `--kv-host`, 프리필 작업 공간이 제로 카피). Vulkan의 모든 모델과 플래그를 지원합니다(`--hz`, `--kvz`, 배치 프리필, 스냅샷, `amafloat-serve`).

| Metal 경로 검증(CPU MSL 에뮬레이터) | 레퍼런스 대비(teacher forcing) | BF16 대 `--hz` | KVZ 대 일반 KV |
| :--- | :--- | :---: | :---: |
| **Qwen3-0.6B** | max \|Δlogit\| 0.28(CPU 레퍼런스), 탐욕 동일 | 비트 단위로 동일 | 비트 단위로 동일 |
| **Qwen3.5-0.8B** | max \|Δlogit\| 0.47, 탐욕 동일 | 비트 단위로 동일 | 비트 단위로 동일 |
| **Gemma 4 E2B** `--hz` | max \|Δlogit\| 0.63(CUDA 메가커널 대비) | — | — |
| **Qwen4 MoE**(6레이어 테스트) | max \|Δlogit\| 0.06 (Vulkan: 0.06) | 비트 단위로 동일 | — |
| **2레이어 합성 테스트 모음**(Qwen3, LFM3, Nanbeige, Phi-3, Qwen4) | 전체 `cargo test` 모음(`KVZ`, `--kv-host`, `--expert-cache`, 프리필 폴백, 스냅샷) | ✅ | ✅ |

```bash
# On macOS (needs `brew install shaderc spirv-cross`):
cargo build --release -p amafloat-engine --no-default-features --features metal --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --hz --chat --prompt "Hi"   # metal is default on macOS without CUDA
```

<details>
<summary><strong>Metal 에뮬레이터와 macOS 빌드 참고 사항</strong></summary>

- Apple GPU의 threadgroup 메모리는 32 KB입니다(bf16으로 준비하는 행렬 입력은 `K` = 15360까지 들어가며, Muse Glimmer 30B의 MLP처럼 더 넓은 입력은 디바이스 메모리에 준비합니다). `AMAF_MTL_CORES`는 추정한 GPU 코어 수를 덮어쓰고, `AMAF_MTL_U64=1`은 64비트 스트림 빌드를 고릅니다.
- Linux CPU 에뮬레이터 검사: `AMAF_TEST_BACKEND=metal cargo test --release -p amafloat-engine --no-default-features --features metal-emu --test vulkan_synthetic`.

</details>

<a id="vulkan-metal"></a>

### 독립 GPU 커널(`amafloat-gpu`)

`mistral.rs` 커널 세트(`hgemv` + 바이어스, `dequant_bf16`, `gather_rows`)와 8비트 `hgemv8`(`LB = 8 / 10 / 12`)을 Vulkan compute(GLSL → SPIR-V)와 Metal(MSL)로 구현했으며 `reference.rs`와 비트 단위로 일치합니다.

`gpu-bench`(Vulkan, RTX 3050 Laptop, Qwen3.5-0.8B 레이어 0 행렬, 허프만 대 일반 BF16):

| 행렬 | BF16 | 허프만(Vulkan) | Vulkan 가속 | CUDA (`gemv-bench hg`) |
| :--- | ---: | ---: | ---: | ---: |
| `mlp.gate_up` 7168×1024 | `92.0 us` | `98.1 us`(`--gps 32`에서 `71.5 us`) | x0.94–1.26 | x1.29 |
| `mlp.down` 1024×3584 | `46.3 us` | `37.2 us` | x1.24 | x1.26 |
| `delta.in_proj` 8192×1024 | `102.5 us` | `81.2 us` | x1.26 | x1.28 |
| `delta.out_proj` 1024×2048 | `27.6 us` | `23.8 us` | x1.16 | x1.17 |
| `lm_head` 248320×1024 | `3027 us` | `2165–2266 us` | **x1.34–1.40** | x1.31 |

<details>
<summary><strong><code>amafloat-gpu</code> 명령과 하드웨어 참고 사항</strong></summary>

```bash
cargo run --release -p amafloat-gpu --bin gpu-bench -- list                      # Vulkan devices
cargo run --release -p amafloat-gpu --bin gpu-bench -- --device 1 all           # check + benchmark
cargo run --release -p amafloat-gpu --bin gpu-bench -- --backend metal all      # on macOS
cd crates/amafloat-gpu && tools/metal-emu/run.sh ../../models/qwen3.5-0.8B      # MSL on the CPU
```

- RTX 3050(FTZ 복제본)과 Intel UHD (TGL) iGPU(`DenormPreserve`)에서 비트 단위 정확성을 확인했습니다. Intel UHD는 SIMD32 레지스터 스필(333회) 때문에 BF16보다 ~10× 느립니다.
- 8비트(`LB = 10`, FP8 / INT8 기본값): Vulkan에서 일반 8비트 대비 x0.58–0.62(`LB = 12`에서는 x0.45), CUDA x0.67–0.79. `AMAF_VK_STATS=1`은 파이프라인 통계를 출력합니다.

</details>

---

<a id="how-it-works"></a>

## ⚙️ 작동 원리

각 BF16 값은 **8비트 상위 바이트**(부호 + 지수 8비트 중 상위 7비트, 학습된 신경망에서 크게 치우침)와 **8비트 하위 바이트**(지수 마지막 비트 + 가수 7비트, 엔트로피가 거의 균일)로 이루어집니다.

```
BF16 weight [16 bits] ──┬──► High byte (sign + exp[7:1])   ──► Canonical Huffman (len ≤ 8, 256-entry LUT)
                        └──► Low byte  (exp[0] + mantissa) ──► Stored raw (natural row-major order)
```

`mistral.rs`(`AmaFloatLayer`)에서 가중치는 VRAM에 압축된 채로 남고 연산 종류별로 처리됩니다:

```
                   ┌── M == 1 (Decode) ─────► amafloat_hgemv (register Huffman decode + FMA + bias)
AmaFloatLayer ─────┼── M > 1  (Prefill) ────► amafloat_dequant_bf16 (temp BF16) ─► cuBLAS matmul ─► drop
                   └── Embedding lookup ────► amafloat_gather_rows (O(1) slice, warp-per-row decode)
```

<details>
<summary><strong>기술 심화: GPU 레이아웃, 레지스터 디코딩, 배치 프리필, 추측 검증</strong></summary>

- **레이아웃(`crates/amafloat-core/src/hgemv.rs` &amp; `hgemv2.rs`)**: 상위 바이트는 정준 허프만(`≤ 8`비트 → 256항목 공유 메모리 LUT), 하위 바이트는 원본 그대로. 행은 `R = 4`씩 묶이고 그룹은 슬라이스로 묶이며, 레인당 독립 비트 스트림 4개를 워드 열로 배치해 병합 로드가 가능합니다. HZ2(CUDA 메가커널 기본값)는 정방향과 역방향 스트림을 쌍으로 묶고 쌍별 높이와 `L2::128B` 프리페치 힌트를 씁니다.
- **디코딩 루프와 스케줄링**: 64비트 왼쪽 정렬 레지스터 버퍼를 한 워드 앞서 채웁니다. FMA는 `dot8` 계산 순서를 지킵니다. 메가커널 워프는 원자적 작업 큐에서 슬라이스를 가져오고, 그리드 배리어 전에 첫 슬라이스를 L2에 데워 둡니다.
- **임의 행 접근(임베딩)**: 메가커널에서는 4그룹마다 비트 오프셋(~3.8 MB)을 두고, `mistral.rs`(`amafloat_gather_rows`)에서는 추가 VRAM 없이 O(1) 슬라이스 탐색과 행당 워프 하나로 디코딩합니다.
- **레지스터 / 전력**: 레지스터 `128`개, SM당 블록 `2`개, 스필 `0`. 40 W RTX 3050 Laptop에서 디코더는 ALU가 병목입니다(BF16의 `~1560 MHz` 대비 `~1360 MHz`).
- **배치 프리필**: 토큰별 연산 표를 `AMAF_PREFILL_T`(512, `--hz`에서는 한 번 디코딩한 행렬을 청크 2개에, `--offload`에서는 한 번 복사한 행렬을 청크 4개에 사용) 청크로 처리합니다. GEMV는 `pf_stage` → `pf_dequant` → cuBLAS GEMM → `pf_finish`가 되고, `sm_80+`에서는 FlashAttention-2 방식의 텐서 코어 어텐션(`fattn.cu`)을 씁니다.
- **추측 검증(`SPEC_T = 4`)**: 후보 토큰 4개에 대해 각 가중치를 한 번만 디코딩하며 디코딩 시 합산 순서를 그대로 지킵니다. DeltaNet/합성곱 링은 스냅샷에서 수락된 상태로 복원되어 탐욕 출력이 바이트 단위로 동일합니다.
- **마이크로벤치마크**: `gemv-bench hg`는 허프만과 BF16을 따로 비교합니다(RTX 3050에서 `x1.17–1.31`). `-DHZ_TRACE`를 쓴 `--profile`은 블록별 타임라인을 보여 줍니다.

</details>

---

<a id="architecture"></a>

## 🏗️ 아키텍처와 저장소 구조

| 구성 요소 | 역할 |
| :--- | :--- |
| [`crates/amafloat-core`](../../../crates/amafloat-core) | 순수 Rust(ML/GPU 의존성 없음) 허프만, varbit(`1..=64`비트), 숨은 양자화 격자 코덱(`rowint.rs`), `.amaf` 컨테이너(v3–v6, v1과 v2도 읽음. 텐서별 CRC-32), safetensors 리더, 엔트로피 통계, GPU 레이아웃(`hgemv.rs`, `hgemv2.rs`), rayon CPU GEMV / 역양자화 / 행 수집(`cpu.rs`) |
| [`crates/amafloat-cli`](../../../crates/amafloat-cli) | `amafloat` CLI: `run`, `serve`, `benchmark`, `pull`, `models`, `list`, `doctor`, `analyze`, `compress`, `decompress`, `verify`, `check`, `info`, `bench`, `scan`([가이드](cli.md)) |
| [`crates/amafloat-mods`](../../../crates/amafloat-mods) | `.amaf` 모델의 가중치 수정(LoRA, DoRA, IA³, Heretic, 델타, 교체): CPU와 CUDA에서 병합과 오버레이([문서](modifications.md)) |
| [`crates/amafloat-scan`](../../../crates/amafloat-scan) | `amafloat scan`의 패턴 스캐너: `.gguf`, `.safetensors`, `.amaf` 모델에서 압축 가능한 구조를 찾아 바이트로 환산합니다([문서](cli.md#pattern-scan)) |
| [`crates/amafloat-engine`](../../../crates/amafloat-engine) | CUDA 상주형 메가커널(`fast.rs`, `fast_q4.rs`, `mega.cu`, `--spec`/`--mtp`, `--kvz`, 배치 프리필), Vulkan과 Metal 엔진(`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`), candle 레퍼런스(`qwen35.rs`, `llama.rs`, `qwen4.rs`), `amafloat-run`, OpenAI/Ollama/Anthropic용 `amafloat-serve`, `gemv-bench`, `vk-check` |
| [`crates/amafloat-gpu`](../../../crates/amafloat-gpu) | Vulkan(`amafloat.comp`, `vulkan.rs`)과 Metal(`amafloat.metal`, `metal.rs`) 커널(BF16 / 8비트 GEMV, 역양자화, 수집), `device.rs` 뒤의 통합 엔진 커널(`ops.comp` → SPIR-V / MSL), CPU 복제본(`reference.rs`), `gpu-bench`, MSL CPU 에뮬레이터(`tools/metal-emu`, `emu.rs`) |
| [`crates/amafloat-cuda`](../../../crates/amafloat-cuda) | CLI와 PyTorch 어댑터가 함께 쓰는 CUDA 블록/사전 디코더, VRAM 측정, 수식 탐색. Python과 PyTorch 없이 빌드됩니다 |
| [`crates/amafloat-torch`](../../../crates/amafloat-torch) | PyTorch / `diffusers` 패키지 **`amafloat-torch`**(`import amafloat`, PyPI의 `amafloat` CLI 패키지와 별개): VRAM의 허프만 부호화 BF16/FP16/F32 가중치와 패킹된 사전 양자화 격자 가중치를 그룹별로 디코딩(`kernels/flat.cu`). 별도 스트림 프리페치, 공유 가중치, `pin_large`, `save` / `load`, `set_budget`, [`comfyui/`](../../../comfyui)의 ComfyUI 노드 포함([docs/diffusion.md](diffusion.md), [docs/hidden-quantization.md](hidden-quantization.md)) |
| `mistralrs-quant` 통합 | `AmaFloatLayer`(`QuantMethod`), `IsqType::AmaFloat`(`--isq amaf`), CUDA 커널(`amafloat_hgemv`, `amafloat_dequant_bf16`, `amafloat_gather_rows`), `amafloat_core::cpu`를 통한 CPU 경로, `UnquantLinear` 폴백 |

---

<a id="roadmap"></a>

## 🗺️ 로드맵

### ⚡ 속도

BF16 디코딩이 이미 메모리 대역폭에 걸리는 환경에서는 `--hz`가 BF16보다 확실히 빨라야 합니다. CUDA 밖에서는 아직 그렇지 않은데, Huffman 디코더가 한계이기 때문입니다. 아래 작업 모두 출력은 비트 단위로 동일하게 유지합니다.

- [ ] 디코더 벤치마크: 여러 GEMV 커널 변형을 짧은 명령 하나로 측정(AMD·Apple GPU 테스터용)
- [ ] Metal `--hz` 디코딩: M3 Max에서 BF16 속도의 32–42%([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50), [#51](https://github.com/AmaLS367/AmaFloat/issues/51)). 먼저 64비트 스트림(`AMAF_MTL_U64=1`), 그다음 커널별 프로파일
- [ ] Muse Glimmer 30B의 Metal BF16 디코딩: M3 Max에서 128토큰 동안 2.0 tok/s, llama.cpp는 약 7.1([#51](https://github.com/AmaLS367/AmaFloat/issues/51)). 먼저 넓은 GEMV 입력을 디바이스 메모리에서 읽는 비용을 측정: 더 작은 모델로 있을 때와 없을 때 비교(`AMAF_VK_XCAP`)
- [ ] Metal, 대형 모델의 장시간 실행: 같은 모델이 16토큰에서는 4.1 tok/s, 128토큰에서는 2.0. 원인 파악(메모리 압박, 발열 또는 우리 코드)
- [ ] AMD의 Vulkan `--hz` 디코딩: RX 9070에서 Qwen3-4B / 8B가 BF16 대비 +4.8% / +6.0%에 불과([#48](https://github.com/AmaLS367/AmaFloat/issues/48)), Strix Halo의 Qwen4-35B-A3B는 13.9 tok/s([#25](https://github.com/AmaLS367/AmaFloat/issues/25)). `op_gemv_hz`의 SGPR 스필(64비트 나눗셈)은 제거됨. 실제 카드에서 다시 측정
- [ ] `--hz`를 쓰는 초소형 모델: RX 9070에서 Qwen3.5-0.8B −13.5%, M3 Max에서 Qwen3-0.6B −57.9%
- [ ] Metal의 prefill: GEMM에 SIMD-group 행렬 명령 사용(M3 Max의 Qwen3-8B BF16은 241 tok/s, llama.cpp는 더 긴 프롬프트에서 827; Muse Glimmer 30B는 177토큰에서 5–24 tok/s, 실행마다 편차)
- [ ] Vulkan의 prefill: cooperative matrix GEMM과 prefill attention 커널
- [ ] `--hz` prefill: 지금은 청크마다 모든 행렬을 먼저 BF16으로 디코딩(RX 9070의 Qwen3-4B에서 −8% ~ −30%)
- [ ] `--hz` 로딩 시간: 시작할 때마다 가중치를 다시 압축하지 말고 GPU 레이아웃을 `.amaf`에 저장(RX 9070의 Qwen3-8B: 12.4초, BF16 5.1초)

### 다음 작업

- [ ] basalt / strata 엔진 지원
- [ ] Vulkan: 밀집 모델용 `--offload`
- [ ] Windows: 실제 PC에서 TUI와 ComfyUI 설치 프로그램 확인

### 이후

- [ ] 확산 모델: FLUX.1 / Wan 14B / SD3.5 벤치마크(넓은 모델의 LoRA 속도 포함)
- [ ] Qwen4의 블록 단위 `.amaf` 읽기를 넘어서는 압축 n-gram 테이블: 일반 작업용 빠른 O(1) 조회

### `--bit-split` 확장

- [ ] RAM보다 큰 MoE: 드물게 쓰는 전문가의 정확한 비트를 SSD에 저장
- [ ] `--offload`와 함께: grid의 일부 레이어도 호스트 RAM에 두어 4 GB에서 7–8B 밀집 모델 실행
- [ ] `--kvz`와 함께, 같은 VRAM에서 더 긴 컨텍스트
- [ ] `.amaf`의 Gemma 4: 레이어별 임베딩을 행 단위로 읽기
- [ ] `--gpus`
- [ ] Vulkan과 Metal

### 하드웨어 대기

- [ ] Metal: `--parallel`용 다중 토큰 GEMV

### 연구

- [ ] 가중치별 엔트로피를 넘어 다른 행으로부터 가중치 예측

### 실험

약속이 아니라 만들어 측정해 볼 아이디어입니다. 같은 출력에서 더 빠를 때만 남깁니다.

- 🧪 `--bit-split`: Huffman 코드 없는 일반 5–6비트 가중치로 만든 드래프트. 드래프트가 시간의 절반 이상을 차지하며 메모리 대역폭이 아니라 디코딩이 한계
- 🧪 `--bit-split`: 가중치 한 번 순회에 4토큰 대신 8토큰을 검증해 긴 드래프트가 이득이 되게 하기

<details>
<summary><strong>완료된 마일스톤(19개)</strong></summary>

- [x] 코덱과 컨테이너: `.safetensors` ↔ `.amaf`(텐서별 CRC-32, `1..=64` 임의 비트 폭, 8비트 `FP8`/`INT8` GEMV, 숨은 양자화 `rowint` / `f32_wide`), CPU 레퍼런스(`amafloat-core`)
- [x] PyPI의 `amafloat` CLI(`pip install amafloat`)와 GitHub Release 독립 실행형 ZIP. `run`, `serve`, `benchmark`, `pull`, `doctor`, 코덱 도구 포함
- [x] 빠른 BF16 상주형 CUDA 메가커널(상한의 ~90%)과 `--hz` VRAM 내 허프만 디코딩(HZ2 쌍 스트림 + `L2::128B` 프리페치)
- [x] `HgemvLayout`의 `K % 256 ≠ 0` 네이티브 지원(제로 패딩 없음)
- [x] 아키텍처: Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon, Qwen3.5(DeltaNet + 게이트 어텐션), LFM3, Gemma 4(밀집), Phi-3 / Phi-3.5 / Phi-4-mini, Nanbeige 4.3(반복 레이어), Dory 2.0(반복 레이어, CUDA), Qwen4-35B-A3B MoE(`--expert-cache`, `--kv-host`), Muse Glimmer 1.5 30B
- [x] 추측 디코딩(Dory 2.0을 제외한 모든 메가커널 모델의 `--spec` 프롬프트 룩업), Qwen3.5와 SenseNova-Loop의 MTP 헤드(`--mtp`), DFlash 2 초안 모델(`--dflash`, Nanbeige4.3-3B에서 ×1.24–×1.90), 바이트 단위로 동일한 출력
- [x] `amafloat-serve`의 동시 요청 배치 처리(`--parallel`, 단계당 최대 4개 요청, logits 비트 단위 동일; CUDA와 Vulkan에서 Qwen4 MoE를 포함한 모든 모델; `--kvz`와도, CUDA에서는 `--bit-split`과도 함께 사용)
- [x] CUDA 메가커널, `serve`, `benchmark`의 다중 GPU 레이어 분할(`--gpus 0,1`, `--gpu-layers`로 불균등 분할)
- [x] 밀집 모델의 CPU/RAM 레이어 오프로드(`--offload`): PCIe 경유로 비트 단위로 동일하게, 또는 CPU에서. CUDA 메가커널
- [x] 비트 분할 가중치([`--bit-split`](#bit-split)): BF16 가중치 크기의 43–44 %를 VRAM에(`grid`는 34 %), 나머지 비트는 호스트 RAM에. 비트 단위로 동일한 탐욕 출력, 모든 밀집 모델. CUDA 메가커널
- [x] 배치 프리필(cuBLAS GEMM + `sm_80+` FlashAttention-2 방식 텐서 코어 커널)
- [x] CUDA, Vulkan, Metal의 무손실 압축 KV 캐시(`--kvz`)
- [x] OpenAI / Ollama / Anthropic 서버(`amafloat-serve`): 스트리밍, 도구 호출, 구조화된 출력(`llguidance`), logprobs, `n`, 대화 캐시(`--cachez`: 무손실 압축)
- [x] `mistral.rs` 통합(CUDA와 CPU에서 `--isq amaf`)
- [x] Vulkan 백엔드(`amafloat-run` / `amafloat-serve --backend vulkan` + `amafloat-gpu` 커널): 배치 프리필(×4.7–×8.9), `--kvz`, 스냅샷, Qwen4 MoE
- [x] Metal 백엔드(`--backend metal`): CPU 에뮬레이션과 `aarch64-apple-darwin` 빌드로 검증한 MSL 3.0 커널과 엔진
- [x] OpenGL 백엔드(`--backend opengl`, Linux): Vulkan 없는 GPU에서 BF16 Llama 계열 모델, Fermi GT 730에서 테스트
- [x] 디퓨전(`amafloat-torch` + ComfyUI 노드): SANA 600M(`−280 MiB`), Wan2.1 1.3B(`−896 MiB`), `set_budget` VRAM 하이브리드
- [x] GPU 없는 CI: rustfmt, clippy `-D warnings`, 테스트, `--engine mock`으로 SDK 검증, 컨테이너에서 CUDA PTX 빌드

</details>

---

<a id="contributing"></a>

## 🤝 기여하기

버그 보고, 여러분 하드웨어의 벤치마크(특히 Apple Silicon과 AMD GPU), 새 아키텍처를 환영합니다. [CONTRIBUTING.md](../../../CONTRIBUTING.md)를 참고하세요. `scripts/check.sh`는 CI가 하는 검사를 GPU 없이 실행합니다. 변경 내역: [CHANGELOG.md](../../../CHANGELOG.md).

---

<a id="prior-art"></a>

## 📚 선행 연구와 라이선스

| 프로젝트 | 관계 |
| :--- | :--- |
| **DFloat11** | LLM용 엔트로피 부호화 무손실 가중치 압축 |
| **[NWC](https://github.com/parda21/NWC)** | 신경망 가중치 압축 |
| **[nf12](https://github.com/dphnAI/nf12)** | 부동소수점 가중치의 무손실/준무손실 압축 |
| **[ZipServ](https://github.com/HPMLL/ZipServ_ASPLOS26)** | LLM 서빙을 위한 빠른 GPU 압축 해제 |
| **[q12h](https://github.com/wcarsond/q12h)** | 가중치와 FlashAttention KV 캐시를 위한 고정 스트라이드 무손실 bf16(Q12KV). AmaFloat 무손실 KV 캐시 압축에 영감을 줌 |
| **[mistral.rs](https://github.com/EricLBuehler/mistral.rs)** | `--isq amaf` 통합을 담은 고성능 Rust LLM 추론 엔진 |

[Apache-2.0](../../../LICENSE) 라이선스로 배포됩니다.

---

[🌐 모든 언어](../README.md) · [명령줄](cli.md) ➡️
