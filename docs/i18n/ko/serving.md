🌐 [English](../../../docs/serving.md) · [Русский](../ru/serving.md) · [简体中文](../zh-CN/serving.md) · [日本語](../ja/serving.md) · **한국어** · [Español](../es/serving.md) · [Português (Brasil)](../pt-BR/serving.md) · [Français](../fr/serving.md) · [Deutsch](../de/serving.md) · [Italiano](../it/serving.md) · [Türkçe](../tr/serving.md)

[개요](README.md) · [명령줄](cli.md) · **서버** · [디퓨전](diffusion.md) · [ComfyUI](comfyui.md) · [구형 GPU](older-gpus.md) · [숨은 양자화](hidden-quantization.md) · [임의 비트 폭과 8비트](varbit-and-8bit.md) · [모델 벤치마크](model-benchmarks.md) · [커뮤니티 벤치마크](community-benchmarks.md)

> 이 페이지는 번역본입니다. [영어 원문](../../serving.md)과 내용이 다르면 원문이 우선합니다.

---

# 🛰️ OpenAI, Ollama, Anthropic API로 AmaFloat 모델 제공하기

`amafloat-serve`는 AmaFloat 엔진(CUDA 메가커널, Vulkan, Metal)에서 모델을 실행하고 HTTP로 세 가지 API를 동시에 제공합니다: OpenAI(`/v1/chat/completions`), Ollama(`/api/chat`), Anthropic(`/v1/messages`). 그중 하나를 쓰는 클라이언트라면 무엇이든 연결됩니다: Unsloth Studio, Open WebUI, Python 패키지 `openai`, `ollama`, `anthropic`, `curl` 등.

> [!NOTE]
> 가중치는 VRAM에 무손실 압축된 채로 있습니다(`--hz`). 출력은 BF16과 비트 단위로 같고 메모리는 약 2/3입니다.

- 📋 [1. 요구 사항](#1-requirements)
- 🔨 [2. 빌드](#2-build)
- 📥 [3. 모델 준비](#3-get-a-model)
- 🚀 [4. 서버 시작](#4-start-the-server)
- ✅ [5. 작동 확인](#5-check-that-it-works)
- 🦥 [6. Unsloth Studio 연결](#6-connect-unsloth-studio)
- 🔌 [7. 다른 클라이언트](#7-other-clients)
- 🌐 [8. 다른 컴퓨터에서 접속](#8-access-from-another-machine)
- 📖 [9. API 레퍼런스](#9-api-reference)
- ⚠️ [10. 한계](#10-limitations)
- 🛠️ [11. 문제 해결](#11-troubleshooting)

<a id="1-requirements"></a>

## 📋 1. 요구 사항

**가장 빠른 방법(CUDA 툴킷이나 Rust 불필요):** PyPI 패키지를 설치하거나(`pip install amafloat`) [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest)에서 ZIP을 내려받아(Windows x64와 Linux x86-64 glibc 2.39+, AMD / Intel / NVIDIA의 Vulkan 1.2 드라이버, `curl`) `amafloat serve owner/model`을 실행하세요. [CLI 가이드](cli.md)를 참고하세요.

**소스 빌드용**(CUDA 메가커널, `--mtp`, macOS의 Metal에 필요):

- **CUDA (NVIDIA):** Turing 이상(`sm_75+`: T4, RTX 20xx–50xx, A10, A100, L4, H100 등), CUDA 툴킷(12.x 또는 13.x)과 맞는 드라이버(`nvidia-smi`), Linux 또는 Windows. GTX 10xx와 P100은 [구형 NVIDIA GPU](older-gpus.md)를 참고하세요.
- **Vulkan (AMD / Intel / NVIDIA):** Vulkan 1.2 드라이버와 `glslc`(shaderc / Vulkan SDK).
- **Metal (Apple Silicon):** Metal 3을 지원하는 macOS, `glslc`, `spirv-cross`(`brew install shaderc spirv-cross`. 아직 Apple 하드웨어에서 실행하지 않음).
- **CPU / Mock 전용:** GPU 툴킷 불필요(`--no-default-features`).
- **Rust:** [rustup](https://rustup.rs)으로 설치하세요.

<a id="2-build"></a>

## 🔨 2. 빌드

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
cargo build --release -p amafloat-cli -p amafloat-engine                                              # CUDA (default)
# Or without CUDA:
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan  # Vulkan
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/metal   # Metal (macOS)
```

`target/release/`에 실행 파일 세 개가 만들어집니다:

| 실행 파일 | 용도 |
| :--- | :--- |
| `amafloat` | 채팅, 모델 다운로드, 서버 시작, `.safetensors`를 `.amaf`로 압축([가이드](cli.md)) |
| `amafloat-run` | 명령줄에서 프롬프트 하나 실행(속도, VRAM, 퍼플렉시티) |
| `amafloat-serve` | 서버(OpenAI, Ollama, Anthropic API) |

CUDA 툴킷은 `CUDA_ROOT`, `CUDA_PATH`, `CUDA_HOME`, `PATH` 또는 표준 경로에서 자동으로 찾습니다(`.cargo/config.toml`은 `CUDA_COMPUTE_CAP`과 `CUDARC_CUDA_VERSION`만 설정). CUDA 13+의 Windows에서는 Visual Studio x64 Native Tools 프롬프트(`vcvars64.bat`)에서 `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"`(`candle-kernels`에 필요)를 설정해 빌드하고, `cargo run` 없이 컴파일된 `.exe`를 직접 실행한다면 `<CUDA>\bin\x64`를 `PATH`에 추가하세요.

**GTX 10xx나 P100인가요?** CUDA 12로 만든 전용 빌드가 필요합니다. [구형 NVIDIA GPU](older-gpus.md)를 참고하세요.

첫 빌드는 시간이 걸립니다. 대부분 candle의 CUDA 커널 컴파일입니다. 2코어 컴퓨터에서 약 25분 걸립니다.

<a id="3-get-a-model"></a>

## 📥 3. 모델 준비

**방법 A: 준비된 모델.** Hugging Face의 [AmaFloat 컬렉션](https://hf.co/collections/AmaLS367/amafloat)에는 이미 `.amaf`로 압축되고 설정과 토크나이저가 포함된 모델이 있습니다:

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
- `AmaLS367/SenseNova-Loop-9B-AmaFloat`(AmaFloat 0.3.0 필요)
- `AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat`(CUDA로 소스 빌드한 AmaFloat 0.3.0 필요)
- `AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat`(VRAM 약 38 GB)
- `AmaLS367/Qwen4-35B-A3B-AmaFloat`(MoE, 76 GB: VRAM에 들어가지 않는 전문가는 호스트 RAM에서 실행)

`--hz`에서 가중치는 BF16 크기의 약 2/3, 파라미터 10억 개당 대략 1.35 GB의 VRAM을 씁니다. KV 캐시와 버퍼용으로 약 1 GB를 더 남겨 두세요. Qwen4-35B-A3B는 예외입니다. 모든 전문가를 호스트 RAM에 두면 VRAM 4129 MiB와 CUDA 컨텍스트만 쓰고, 들어가지 않는 전문가는 호스트 RAM이 담습니다(최대 44920 MiB, [model-benchmarks.md](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram) 참고).

**방법 B: 직접 압축하기.** 원본 BF16 모델을 내려받은 뒤 가중치를 압축하세요:

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir models/qwen3.5-0.8B
./target/release/amafloat compress models/qwen3.5-0.8B models/qwen3.5-0.8B-amaf
# Optional bit-exact check, one shard at a time:
./target/release/amafloat verify models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors \
    models/qwen3.5-0.8B-amaf/model.safetensors-00001-of-00001.amaf
```

디렉터리는 `.amaf` 샤드 디렉터리로 압축되며 `.safetensors` 파일마다 하나씩 만들어집니다. 원본 디렉터리는 보관하세요. 서버가 거기서 `config.json`, `tokenizer.json`, 채팅 템플릿을 읽습니다.

**지원 아키텍처:** Qwen3.5, SenseNova-Loop, Qwen4 MoE, Dory 2.0(CUDA 전용), Muse Glimmer 1.5, 그리고 Llama 계열 모델(Llama, Mistral, Qwen2/2.5, Qwen3, K2 Horizon, Phi-3 / Phi-3.5 / Phi-4-mini, LFM3, Gemma 4, Nanbeige 4.3). 가중치는 BF16이어야 합니다.

<a id="4-start-the-server"></a>

## 🚀 4. 서버 시작

```bash
# Option A (the downloaded directory has both the .amaf files and the config)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat \
    --weights models/Qwen3.5-0.8B-AmaFloat --hz

# Option B (config from the original directory, weights from the compressed one)
./target/release/amafloat-serve --model models/qwen3.5-0.8B \
    --weights models/qwen3.5-0.8B-amaf --hz
```

준비되면 다음과 같이 출력합니다:

```
megakernel: 32 blocks, 121 ops, context 8192
load: 4.73s
chat template: tokenizer_config.json
listening on http://127.0.0.1:8080/v1
```

이제 서버가 `http://127.0.0.1:8080/v1`에 있습니다. 요청마다 프리필과 디코딩 속도를 한 줄로 출력합니다.

<a id="options"></a>

### 옵션

| 옵션 | 기본값 | 의미 |
| :--- | :--- | :--- |
| `--model <dir>` | 필수 | `config.json`, `tokenizer.json`, 토크나이저 설정이 있는 디렉터리 |
| `--weights <path>...` | 모델의 `*.safetensors` | `.amaf` 파일 또는 `.amaf` 샤드 디렉터리 |
| `--hz` | 꺼짐 | 가중치를 VRAM에 압축해 둠(권장). 없으면 가중치가 VRAM에 BF16으로 있음 |
| `--kvz` | 꺼짐 | 무손실 압축 KV 캐시(KV VRAM `~0.77–0.81×`). Llama 계열, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer, Qwen4 지원, Dory 2.0 불가 |
| `--spec` | 끔 | 프롬프트 조회 드래프트를 이용한 추측 디코딩. greedy·샘플링 요청, 구조화 출력, logprobs 지원(CUDA 메가커널; Vulkan은 attention 전용 Llama 계열과 `--kvz` 없는 Qwen4; 같은 seed면 끈 것과 같은 출력) |
| `--mtp` | 꺼짐 | Qwen3.5와 SenseNova-Loop 전용(CUDA 메가커널, `--spec` 포함, `--kvz`와 함께 쓸 수 없음): `mtp.*` 헤드로 초안 작성 |
| `--dflash <dir>` | 꺼짐 | DFlash 2 초안 모델(`config.json` + `.amaf` 또는 `.safetensors`). Nanbeige 4.3 같은 Llama 계열 타깃과 GPU 하나의 Muse Glimmer / Qwen4용(CUDA 메가커널 또는 Vulkan, `--spec` 포함, `--kvz` / `--mtp`와 함께 쓸 수 없음) |
| `--assistant <dir>` | 끔 | Google의 Gemma 4 어시스턴트(`google/gemma-4-E2B-it-assistant` / `-E4B-`)를 해당 Gemma 4의 드래프트 모델로 사용(GPU 한 개의 CUDA 메가커널, `--spec` 포함, `--kvz` / `--bit-split` / `--parallel`과 함께 쓸 수 없음) |
| `--backend <api>` | `cuda`(빌드에 있으면), 없으면 `metal` / `vulkan` | GPU 백엔드: `cuda`, `vulkan`, `metal` 또는 [`opengl`](older-gpus.md#opengl)(Linux, 아주 오래된 GPU) |
| `--device <n>` | 첫 번째 외장 GPU | Vulkan 장치 번호(`gpu-bench list` 순서, 또는 `AMAF_VK_DEVICE`) |
| `--engine <name>` | `fast` | `fast`, `candle`(`--cpu`로 CPU 레퍼런스), `mock`([GPU 없는 클라이언트 테스트](#mock-engine)) |
| `--ctx <n>` | 4096 | Llama 계열과 Qwen4 모델의 컨텍스트 길이(KV 캐시). Qwen3.5는 항상 8192 |
| `--host <addr>` | `127.0.0.1` | 수신 주소. `0.0.0.0`은 모든 인터페이스 |
| `--port <n>` | `8080` | 포트 |
| `--alias <name>` | 디렉터리 이름 | `/v1/models`가 알려 주는 모델 ID |
| `--api-key <key>` | 없음 | `Authorization: Bearer <key>`(또는 `x-api-key: <key>`)를 요구. 여러 키를 받으려면 반복하거나 쉼표로 구분. `AMAFLOAT_API_KEY`도 가능 |
| `--cors-origin <url>` | 모든 출처 | CORS로 허용할 브라우저 출처. 예: `http://localhost:3000`. 여러 개면 반복 |
| `--parallel <n>` | 1 | 동시에 생성하는 요청 수(1–4), [요청 처리 방식](#conversation-cache) 참고. 각각 VRAM에 `--ctx` 토큰의 자체 KV 캐시를 가짐 |
| `--max-queue <n>` | 64 | 모델을 기다리는 요청이 이 수를 넘으면 `Retry-After`와 함께 `503`(0: 제한 없음) |
| `--rate-limit <n>` | 꺼짐 | 클라이언트 IP별 분당 요청 수. 넘으면 `Retry-After`와 함께 `429`. `/health`와 `/metrics`는 제외 |
| `--no-access-log` | 꺼짐 | HTTP 요청마다 한 줄씩 출력(클라이언트, 메서드, 경로, 상태, 시간)하지 않음 |
| `--config <file>` | 없음 | TOML 또는 JSON 파일에서 옵션 읽기([아래](#config-file)) |
| `--chat-template-kwargs <json>` | `{}` | 기본 채팅 템플릿 변수. 예: `'{"enable_thinking": true}'` |
| `--reasoning-format <fmt>` | `deepseek` | `deepseek`: 사고 내용을 `reasoning_content`로 보냄. `none`: `content`에 남김 |
| `--cache-slots <n>` | 8 | 호스트 RAM에 보관하는 이전 대화 수([대화 캐시](#conversation-cache)). 0이면 끔 |
| `--cache-ram <MiB>` | 4096 | 그 대화들에 쓰는 호스트 RAM |
| `--cachez` | 꺼짐 | RAM의 약 ⅔로 무손실 압축([대화 캐시](#conversation-cache)) |
| `--gpus <ids>` | GPU 하나 | CUDA: 레이어를 여러 GPU로 분할. 예: `0,1`. `--gpu-layers 10,18`로 GPU별 레이어 수 지정([자세히](cli.md#several-gpus)) |
| `--variant <name=path>` | 없음 | LFM3, CUDA: 모델의 편집본을 함께 제공([모델 변형](#model-variants)) |
| `--offload [N]` | 꺼짐 | 밀집 모델, CUDA: 마지막 N개 레이어를 호스트 RAM에. 숫자가 없으면 VRAM에 들어가지 않는 만큼([자세히](cli.md#models-larger-than-vram)) |
| `--offload-mode <mode>` | `pcie` | `pcie`: GPU가 PCIe로 읽음. `cpu` / `cpu-hz`: CPU가 BF16 / 압축 가중치로 계산 |
| `--bit-split [MODE]` | 꺼짐 | 밀집 모델(Qwen4 MoE 불가), CUDA: BF16 가중치의 약 44 %를 VRAM에(`grid`는 34 %), 나머지 비트는 호스트 RAM에 두고 BF16과 같은 답. `--hz`나 `--spec`과 함께 쓸 수 없음([자세히](cli.md#half-the-vram-for-the-weights---bit-split)) |
| `--expert-vram <MiB>` | 여유 VRAM | Qwen4 전용: 라우팅 전문가용 VRAM. 나머지는 호스트 RAM에 남음 |
| `--expert-cache` | 꺼짐 | Qwen4 전용: 가장 많이 쓰는 전문가를 전문가용 VRAM으로 옮김(24 GB 예산에서 디코딩 ×2.6). CUDA에서는 각 전문가를 VRAM이나 호스트 RAM에 한 번만 보관하고, Vulkan / Metal에서는 호스트 RAM이 모두 보관 |
| `--reserve <MiB>` | 1024 | Qwen4 전용: 전문가를 배치할 때 비워 둘 VRAM |
| `--kv-host` | 꺼짐 | Qwen4 전용: KV 캐시를 호스트 RAM에(긴 컨텍스트) |

<a id="model-variants"></a>

### 모델 변형

`--variant NAME=PATH`(반복 가능)는 모델의 편집본을 함께 제공합니다. `PATH`는 델타 `.amaf`(`amafloat compress --base`), 일반 가중치(`.amaf` / `.safetensors`), 또는 그런 파일의 디렉터리입니다. 기반과 같은 텐서는 VRAM에서 공유됩니다.

```bash
amafloat-serve --model models/lfm3-1.7b --hz --variant heretic=heretic.amaf
```

`model`이 `heretic`인 요청은 그 가중치로 실행되고, 다른 이름은 기반 모델로 실행됩니다. `/v1/models`와 `/api/tags`는 둘 다 보여 줍니다. 전환에는 수십 밀리초가 걸리며, 모델마다 대화 캐시에 자체 항목을 둡니다. CUDA 메가커널의 LFM3 전용이며 `--parallel`, `--spec`, `--kvz`, `--mtp`, `--dflash`, `--gpus`와 함께 쓸 수 없습니다.

<a id="config-file"></a>

### 설정 파일

모든 옵션은 TOML(또는 `.json`) 파일로도 줄 수 있습니다. 키는 긴 옵션 이름이고, 목록은 옵션을 반복한 것과 같습니다. 명령줄 옵션이 파일보다 우선합니다.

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

### 종료

`Ctrl-C`나 `SIGTERM`(`systemctl stop`, `docker stop`)은 새 연결을 막고 스트림을 포함해 진행 중인 요청을 끝까지 처리합니다. `Ctrl-C`를 한 번 더 누르면 즉시 종료합니다.

### 예시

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

## ✅ 5. 작동 확인

```bash
curl http://127.0.0.1:8080/health
# {"status":"ok"}

curl http://127.0.0.1:8080/v1/models

curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "temperature": 0
}'
```

`"stream": true`를 추가하면 답을 토큰 단위로 받습니다(Server-Sent Events).

<a id="6-connect-unsloth-studio"></a>

## 🦥 6. Unsloth Studio 연결

Linux의 Unsloth Studio 2026.12.5에서 테스트했습니다.

**1. Studio를 설치하고 시작합니다.** 자세한 내용은 [Unsloth 문서](https://unsloth.ai/docs/get-started/install/linux)를 참고하세요.

```bash
curl -fsSL https://unsloth.ai/install.sh | sh
unsloth studio -p 8888
```

Studio를 AmaFloat와의 채팅에만 쓴다면 몇 GB짜리 PyTorch를 건너뛸 수 있습니다: `curl -fsSL https://unsloth.ai/install.sh | UNSLOTH_NO_TORCH=1 sh`. 그러면 Studio에서 학습은 할 수 없습니다.

`http://127.0.0.1:8888`을 열고 처음 실행할 때 비밀번호를 만드세요.

**2. `amafloat-serve`를 시작합니다.** [4절](#4-start-the-server)처럼 포트 8080(또는 Studio와 다른 아무 포트)에서 실행하세요.

**3. 연결을 추가합니다.**

1. Studio에서 **Settings**(왼쪽 아래 톱니바퀴) → **Connections**를 엽니다.
2. **Add a connection** 아래에서 **Custom**을 고릅니다.
3. 다음을 입력합니다:
   - **Connection name**: `AmaFloat`(아무 이름).
   - **API type**: `OpenAI Chat Completions`(기본값).
   - **Base URL**: `http://127.0.0.1:8080/v1`.
   - **API key**: 서버를 `--api-key`로 시작하지 않았다면 비워 두세요.
4. **Load available models**를 클릭합니다. Studio가 `/v1/models`를 읽고 모델에 체크합니다.
5. **Add connection**을 클릭합니다. 연결이 **Connected**로 표시됩니다.

**4. 채팅합니다.** Settings를 닫고 메시지 상자의 모델 선택기(**Select model**)를 클릭한 뒤 **AmaFloat** 탭에서 모델을 고르세요. Studio의 샘플링 설정(temperature, top-p, top-k, min-p, 페널티, 최대 토큰)이 서버로 전달됩니다.

Studio의 **Search**와 **Tools** 버튼은 도구 호출을 씁니다. 서버는 Qwen, Gemma 4, Muse Glimmer 모델에서 이를 지원합니다([도구 호출](#tool-calls) 참고).

<a id="7-other-clients"></a>

## 🔌 7. 다른 클라이언트

OpenAI 호환 클라이언트에는 다음 설정을 쓰세요:

| 설정 | 값 |
| :--- | :--- |
| Base URL | `http://127.0.0.1:8080/v1` |
| API key | `--api-key`의 키. `--api-key`가 없으면 아무 텍스트(무시됨) |
| 모델 | `/v1/models`의 ID(디렉터리 이름 또는 `--alias`) |

**테스트한 클라이언트.** 아래 클라이언트를 모두 2026-12-09에 Qwen3.5-0.8B와 여기 적힌 단계로 `amafloat-serve`에서 확인했습니다:

| 클라이언트 | 버전 | 확인한 내용 |
| :--- | :--- | :--- |
| Unsloth Studio | 2026.12.5 | 연결 테스트, 모델 목록, 기록이 있는 채팅, 스트리밍 |
| Open WebUI | 0.14.0 (Docker) | API 키를 쓴 연결 확인, 채팅, 스트리밍, 채팅 제목과 후속 질문 |
| SillyTavern | 1.19.1 | 연결, 모델 목록, 채팅, 스트리밍 |
| LibreChat | 0.8.9 (Docker) | 사용자 지정 엔드포인트, 모델 목록, 채팅, 채팅 제목 |
| Continue | CLI 1.5.47 | 헤드리스 모드의 답변(`cn -p`) |
| `openai` (Python) | 3.66.0 | `models.list`, 채팅, 스트리밍 |
| LangChain (`langchain-openai`) | 1.8.8 | `invoke`, `stream` |

다른 OpenAI 호환 클라이언트도 같은 설정으로 작동하겠지만 테스트하지는 않았습니다.

### Python(`openai` 패키지)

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

Open WebUI는 보통 Docker에서 실행됩니다. 컨테이너 안에서 `127.0.0.1`은 컨테이너 자신이므로, 호스트의 서버에 닿을 방법이 필요합니다.

**Linux(테스트함):** 컨테이너를 호스트 네트워크에서 실행하세요. 그러면 `127.0.0.1`이 호스트가 되고, 서버는 계속 `127.0.0.1`에서만 수신할 수 있습니다. 8080은 `amafloat-serve`가 쓰므로 Open WebUI 자체 포트는 3000으로 옮깁니다:

```bash
docker run -d --name open-webui --network host -e PORT=3000 \
    -v open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main
```

`http://127.0.0.1:3000`을 연 다음:

1. **Settings** → **Connections**를 엽니다(관리자 영역).
2. **+**(**Add Connection**) → **OpenAI-Compatible (Chat Completions)**를 클릭합니다.
3. **URL**을 `http://127.0.0.1:8080/v1`로 설정합니다. **Auth**는 **Bearer**로 두고 API 키를 입력합니다(서버가 `--api-key` 없이 실행 중이면 아무 텍스트).
4. **Verify Connection**을 클릭합니다. Open WebUI에 "Server connection verified"가 표시됩니다.
5. **Save**를 클릭합니다. 새 채팅의 모델 선택기에 모델이 나타납니다.

**macOS와 Windows(Docker Desktop):** Open WebUI의 평소 `-p 3000:8080`을 그대로 두고 URL로 `http://host.docker.internal:8080/v1`을 쓰세요. Linux에서도 `--add-host=host.docker.internal:host-gateway`와 서버의 `--host 0.0.0.0`으로 작동하지만, 방화벽이 Docker 브리지를 막으면 안 됩니다. `ufw`는 기본으로 막습니다. 그 경우 연결 확인이 시간 초과되므로 위처럼 `--network host`를 쓰세요.

### SillyTavern

1. 플러그 아이콘(**API Connections**)을 클릭합니다.
2. **API**: **Chat Completion**.
3. **Chat Completion Source**: **Custom (OpenAI-compatible)**.
4. **Custom Endpoint (Base URL)**: `http://127.0.0.1:8080/v1`. 서버가 키를 쓰면 **Custom API Key**에 입력하세요.
5. **Connect**를 클릭합니다. 상태가 **Valid**로 바뀌고 **Available Models**에 모델이 보입니다.

SillyTavern은 대화 중간에 시스템 메시지를 보냅니다. Qwen3.5를 비롯한 일부 채팅 템플릿은 시스템 메시지를 맨 앞에서만 받습니다. 템플릿이 메시지를 거부하면 서버가 받아들여지는 위치로 옮겨 프롬프트를 다시 렌더링합니다([9절](#9-api-reference) 참고).

### LibreChat

`librechat.yaml`에 사용자 지정 엔드포인트를 추가하세요:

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

LibreChat을 다시 시작한 뒤 모델 메뉴에서 **AmaFloat** → 모델을 고르세요.

LibreChat의 Docker 구성은 API를 컨테이너에서 실행하므로 `127.0.0.1`에 Open WebUI와 같은 문제가 있습니다. Linux에서 `api` 서비스를 호스트 네트워크에 두고 다음 `docker-compose.override.yml`로 테스트했습니다:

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

Docker Desktop에서는 대신 `baseURL: 'http://host.docker.internal:8080/v1'`을 쓰세요.

### Continue

Continue의 `config.yaml`(`~/.continue/config.yaml`)에 모델을 넣으세요:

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

Continue CLI(`cn -p "..." --config config.yaml`)로 테스트했습니다. VS Code와 JetBrains 확장도 같은 `config.yaml`을 읽지만 테스트하지 않았습니다. 에이전트 모드에서는 [도구 호출](#tool-calls)에 나온 모델이면 도구를 호출할 수 있습니다.

<a id="8-access-from-another-machine"></a>

## 🌐 8. 다른 컴퓨터에서 접속

기본적으로 서버는 같은 컴퓨터의 연결만 받습니다. 방법은 두 가지입니다:

- **SSH 터널**(권장): 클라이언트 컴퓨터에서 `ssh -N -L 8080:127.0.0.1:8080 user@gpu-host`를 실행하고 거기서 `http://127.0.0.1:8080/v1`을 쓰세요.
- **네트워크에서 수신:** `--host 0.0.0.0 --api-key <secret>`으로 실행하고 그 키로 `http://<gpu-host>:8080/v1`에 연결하세요. 서버는 평문 HTTP를 씁니다. 신뢰할 수 있는 네트워크에서만 쓰거나 앞에 TLS 리버스 프록시를 두세요.

<a id="9-api-reference"></a>

## 📖 9. API 레퍼런스

| 메서드 | 경로 | 설명 |
| :--- | :--- | :--- |
| `GET` | `/health` | 모델이 로드되면 `{"status":"ok"}` |
| `GET` | `/v1/models` | 모델과 `--variant` 사본. `meta.n_ctx`가 컨텍스트 길이 |
| `POST` | `/v1/chat/completions` | 채팅. SSE는 `stream` |
| `POST` | `/v1/completions` | 원시 텍스트 완성. SSE는 `stream` |
| `POST` | `/v1/audio/speech` | 음성 합성(음성 모델일 때, [문서](speech.md)) |
| `POST` | `/apply-template` | `{"prompt": ...}` 반환: 모델이 보게 될 채팅 프롬프트 |
| `POST` | `/tokenize` | `{"content": ..., "with_pieces": bool}` → `{"tokens": [...]}` |
| `POST` | `/detokenize` | `{"tokens": [...]}` → `{"content": ...}` |
| `GET` | `/metrics` | Prometheus 카운터: 요청, 토큰, 시간, 대기열, 캐시 |
| `POST` | `/v1/messages` | Anthropic Messages API([아래](#anthropic-api)) |
| `POST` | `/v1/messages/count_tokens` | Anthropic: 프롬프트 길이 |
| `GET` / `POST` | `/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `/api/chat`, `/api/generate` | Ollama API([아래](#ollama-api)) |

**지원하는 요청 필드(OpenAI):** `messages`, `prompt`, `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`(문자열 또는 목록), `stream`, `stream_options.include_usage`, `chat_template_kwargs`, `tools`, `tool_choice`, `response_format`, `n`(최대 16), `logprobs`, `top_logprobs`(최대 20), `logit_bias`, `echo`(`/v1/completions`), 그리고 OpenAI에 없는 두 필드: `json_schema`(llama.cpp와 같은 스키마)와 `grammar`(llguidance 방언의 [Lark 문법](https://github.com/guidance-ai/llguidance/blob/main/docs/syntax.md)). 다른 필드는 무시됩니다.

- **`n`:** 후보는 `seed`, `seed + 1`, ... 시드로 차례대로 생성됩니다. 프롬프트는 한 번만 처리합니다.
- **`logprobs`:** 모델 자체 분포의 로그 확률(샘플링 설정, `logit_bias`, 제약을 적용하기 전). `/v1/completions`는 구 API처럼 `logprobs: <k>`를 받습니다.
- **`echo`**(`/v1/completions`): 텍스트가 프롬프트로 시작합니다. `logprobs`를 쓰면 프롬프트 토큰에도 로그 확률이 붙고(첫 번째는 `null`), `max_tokens: 0`이면 그것만 반환하므로 퍼플렉시티 측정기가 됩니다. 이때 프롬프트는 `amafloat-run --ppl`처럼 빈 캐시에서 한 토큰씩 입력되어 둘의 퍼플렉시티가 같습니다(Qwen3-0.6B `--hz`, WikiText-2 `wiki.test.raw`, 1023토큰: 양쪽 모두 `12.5496`).
- **`logit_bias`:** `{"<token id>": bias}`를 로짓에 더합니다. `-100`은 토큰을 금지합니다. ID는 `/tokenize`로 알 수 있습니다.

- **샘플링 기본값**은 모델의 `generation_config.json`에서 옵니다. `temperature: 0`은 탐욕 디코딩입니다.
- **`max_tokens`**의 기본값은 채팅에서는 남은 컨텍스트, `/v1/completions`에서는 16입니다(OpenAI API와 같음).
- **채팅 템플릿:** 모델 자체의 Jinja 템플릿(`chat_template.jinja` 또는 `tokenizer_config.json`의 `chat_template`)을 `transformers`와 같은 방식으로 렌더링합니다. 템플릿이 없는 모델은 특수 토큰에 따라 ChatML이나 Llama 3을 씁니다.
- **사고 모델**(Qwen3, Qwen3.5, Qwen4)은 템플릿 기본값을 따릅니다. Qwen3.5는 사고가 꺼져 있고 Qwen3은 켜져 있습니다. `"chat_template_kwargs": {"enable_thinking": true}`로 요청마다 켜고 끌 수 있습니다. 서버를 `--reasoning-format none`으로 실행하지 않는 한 사고 텍스트는 `content`와 별도로 `reasoning_content`에 담깁니다.
- **메시지 내용**은 문자열이거나 `{"type": "text"}` 파트의 목록입니다. `developer` 역할은 `system`으로 처리합니다.
- **엄격한 템플릿:** 채팅 템플릿이 메시지를 거부하면 서버가 재배열해 프롬프트를 다시 렌더링합니다. 앞쪽 시스템 메시지는 하나로 합치고, 뒤의 시스템 메시지는 사용자 메시지로 바꾸며, 같은 역할이 이어지는 메시지는 합칩니다. 사용자 메시지가 남지 않으면 시스템 메시지를 사용자 메시지로 바꿉니다. 그래도 실패할 때만 템플릿의 오류(400)를 돌려줍니다.
- **`finish_reason`**은 `stop`(시퀀스 끝, 정지 문자열, 문법의 끝), `length`(`max_tokens` 도달 또는 컨텍스트 가득 참), `tool_calls` 중 하나입니다.
- **오류**는 OpenAI 형식입니다: `{"error": {"message": ..., "type": "invalid_request_error", "code": 400}}`.

<a id="tool-calls"></a>

### 🧰 도구 호출

요청에 `tools`가 있으면 모델의 채팅 템플릿이 프롬프트에 써 넣습니다. 모델이 도구를 호출하면 응답에 OpenAI 형식의 `tool_calls`와 `finish_reason: "tool_calls"`가 들어갑니다. OpenAI API처럼 결과를 `tool` 메시지로 돌려보내세요.

| 호출 형식 | 모델 |
| :--- | :--- |
| `<tool_call>{"name": ..., "arguments": ...}</tool_call>` | Qwen2.5, Qwen3 |
| `<tool_call><function=...><parameter=...>` | Qwen3.5, Qwen4 |
| `<\|tool_call>call:name{...}<tool_call\|>` | Gemma 4 |
| `<atem:function_calls><atem:invoke name="...">` | Muse Glimmer 1.5 |

- **스트리밍:** 호출 앞의 텍스트는 평소처럼 스트리밍됩니다. 호출 자체는 모델이 다 쓴 뒤 `arguments` 문자열 전체를 담은 청크 하나로 도착합니다.
- **`tool_choice`:** `"auto"`(기본값)는 모델이 결정하게 하며, 형식이 잘못된 호출은 일반 `content`로 반환됩니다. `"required"` 또는 `{"type": "function", "function": {"name": ...}}`는 문법으로 답을 반드시 호출로 만듭니다. JSON 형식에서는 인자가 도구의 스키마를 따르고, 다른 형식에서는 문법이 함수 이름과 호출 구조만 고정하고 인자 유형은 고정하지 않습니다. `"none"`은 도구를 프롬프트에서 뺍니다.
- 다른 모델(SmolLM2, 채팅 템플릿 없는 LFM3 등)은 템플릿이 지원할 때만 프롬프트에 도구가 들어가고, 호출은 텍스트로 돌아옵니다.

> [!TIP]
> Qwen3-0.6B, Qwen3.5-0.8B, Gemma 4 E2B에서 호출, 도구 결과, 최종 답변의 흐름을 스트리밍 여부와 관계없이 모두 테스트했습니다.

<a id="structured-output"></a>

### 🧩 구조화된 출력

`response_format`은 답을 유효한 JSON으로 만듭니다:

```json
{"response_format": {"type": "json_object"}}
{"response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {
  "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
  "required": ["name", "age"]}}}}
```

서버는 스키마가 허용하지 않는 토큰을 모두 가립니다([llguidance](https://github.com/guidance-ai/llguidance)). 사고 모델은 먼저 사고하고, 제약은 `</think>` 다음부터 시작합니다. `/v1/completions`, Ollama의 `format`, `grammar` 필드에서도 똑같이 작동합니다.

> [!TIP]
> 프롬프트에서도 모델에게 필드를 알려 주세요. 마스크는 토큰을 지울 뿐이라서, 스키마가 금지한 필드를 넣고 싶어 하는 모델은 남은 것 중에서 계속 고릅니다(예: 숫자의 자릿수를 계속 늘림).

<a id="ollama-api"></a>

### 🦙 Ollama API

Ollama만 쓰는 클라이언트는 `http://127.0.0.1:8080`에 연결합니다(`/v1` 없이). `/api/chat`과 `/api/generate`는 Ollama처럼 기본으로 NDJSON을 스트리밍하고, `"stream": false`면 객체 하나를 돌려줍니다. 지원: `messages`(`tool_calls`, `tool_name`, `thinking` 포함), `tools`, `format`(`"json"` 또는 스키마), `think`, `system`, `raw`, 그리고 `options`의 `temperature`, `top_p`, `top_k`, `min_p`, `num_predict`, `stop`, `seed`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`. `/api/tags`, `/api/ps`, `/api/show`는 로드된 모델을 설명합니다. 요청의 `model` 필드는 [`--variant`](#model-variants)를 쓸 때만 의미가 있고, 다른 이름은 모두 로드된 모델로 실행됩니다.

```bash
curl http://127.0.0.1:8080/api/chat -d '{"model": "x", "stream": false,
  "messages": [{"role": "user", "content": "Hi!"}]}'
```

<a id="anthropic-api"></a>

### 🅰️ Anthropic API

`POST /v1/messages`는 Anthropic Messages 요청을 받습니다: `system`, 텍스트·`tool_use`·`tool_result`·`thinking` 블록이 있는 `messages`, `tools`(`input_schema`), `tool_choice`(`auto`, `any`, `tool`, `none`), `thinking`(`enabled` / `disabled`: 템플릿의 `enable_thinking`), `max_tokens`, `stop_sequences`, `temperature`, `top_p`, `top_k`, `stream`. 스트리밍은 일반적인 이벤트(`message_start`, `content_block_*`, `message_delta`, `message_stop`)를 보냅니다. API 키는 `x-api-key`에 넣습니다. 사고 블록의 `signature`는 비어 있습니다.

```python
import anthropic
client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="none")
msg = client.messages.create(model="x", max_tokens=512,
                             messages=[{"role": "user", "content": "Hi!"}])
```

<a id="conversation-cache"></a>

### 요청 처리 방식

- **한 번에 하나, 또는 최대 네 개(`--parallel <n>`).** 기본적으로 모델 하나가 요청을 차례로 처리하고 나머지는 대기열에서 기다립니다. `--parallel 4`면 최대 네 개를 함께 생성합니다. 한 스텝이 가중치를 한 번 읽고(`--hz`면 디코딩도 한 번) 모든 요청에 다음 토큰을 줍니다. 스텝의 로짓은 그 요청을 혼자 실행했을 때와 비트 단위로 동일하므로 탐욕 답변은 이웃 요청에 좌우되지 않습니다. (프롬프트 자체의 결과는 마지막 비트가 다를 수 있습니다. 아래 *프롬프트 속도* 참고.) 프롬프트는 스텝 사이에 청크로 처리되므로, 긴 프롬프트는 다른 요청을 늦추지만 멈추지는 않습니다. 혼자인 요청은 `--spec`을 써도 최고 속도로 실행됩니다. 대가는 VRAM입니다. `--ctx` 토큰의 KV 캐시가 `n`개 필요합니다(Qwen3.5, Qwen4, Dory 2.0, LFM3의 DeltaNet·컨볼루션 상태 포함). GPU 한 개의 CUDA 메가커널: 모든 모델; 또는 `--backend vulkan`: 그 엔진이 실행하는 모든 모델. `--mtp`, `--dflash`, `--assistant`, `--gpus`와는 함께 쓸 수 없습니다. Metal에서도 동작하지만 아직 이득은 없습니다. 커널이 요청마다 가중치를 한 번씩 읽기 때문입니다. Metal에서 Qwen4와 `--parallel`의 `--kvz`는 검증되지 않았습니다.
  - 🗜️ **`--kvz`:** 모든 요청의 캐시가 하나의 오버플로 풀을 공유합니다. 끝난 요청이 남긴 내용은 그 슬롯이 다시 쓰일 때 버려집니다.
  - 🪓 **`--bit-split`**(CUDA): 요청들의 드래프트를 함께 검사하므로 정확한 가중치가 모두를 위해 PCIe를 한 번만 건넙니다. greedy 답변은 `--bit-split`만 쓴 것과 같습니다. 한 요청의 드래프트들은 이미 검사를 공유하므로 이득은 작습니다: Qwen3-0.6B `grid`에서 짧은 요청 6개가 6.7초 대신 6.4초(RTX 3050).
  - 🧩 **Qwen4 MoE:** 밀집 행렬은 단계마다 한 번, 라우팅된 전문가는 요청마다 한 번 읽습니다. `--expert-cache`는 모든 요청에 적용되고, `--kv-host`면 모든 요청의 KV 캐시가 호스트 RAM에 있습니다. 전문가 자동 배치는 추가 캐시 공간을 남겨 둡니다.

  RTX 3050 Laptop에서 요청 하나의 스텝과 둘, 넷의 스텝 비교(중앙값 ms. 프롬프트는 CUDA 600토큰, Vulkan 200토큰), 그리고 전체 가속:

  | CUDA | 요청 1개 | 요청 2개 | 요청 4개 | 총 tok/s, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 8.24 | 9.36 | 11.55 | ×1.8 / ×2.9 |
  | Qwen3-0.6B `--hz` | 7.05 | 8.80 | 13.64 | ×1.6 / ×2.1 |
  | Qwen3.5-0.8B BF16 | 10.05 | 11.00 | 13.76 | ×1.8 / ×2.9 |
  | Qwen3.5-0.8B `--hz` | 8.37 | 10.15 | 14.53 | ×1.6 / ×2.3 |
  | LFM3-1.7B BF16 | 21.31 | 22.00 | 24.88 | ×1.9 / ×3.4 |
  | LFM3-1.7B `--hz` | 17.19 | 20.45 | 27.43 | ×1.7 / ×2.5 |
  | SmolLM2-360M `--hz` | 5.15 | 6.52 | 9.64 | ×1.6 / ×2.1 |
  | Gemma 4 E2B `--hz` | 24.83 | 36.60 | 47.51 | ×1.4 / ×2.1 |

  | Vulkan | 요청 1개 | 요청 2개 | 요청 4개 | 총 tok/s, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 9.75 | 12.87 | 15.00 | ×1.5 / ×2.6 |
  | Qwen3-0.6B `--hz` | 9.00 | 12.40 | 14.92 | ×1.5 / ×2.4 |
  | Qwen3.5-0.8B BF16 | 11.63 | 14.71 | 16.84 | ×1.6 / ×2.8 |
  | Qwen3.5-0.8B `--hz` | 10.55 | 14.26 | 17.33 | ×1.5 / ×2.4 |
  | LFM3-1.7B `--hz` | 20.80 | 25.50 | 37.31 | ×1.6 / ×2.2 |
  | Gemma 4 E2B `--hz` | 29.01 | 37.87 | 53.89 | ×1.5 / ×2.2 |

  **수치 읽는 법.** 요청 한두 개는 2토큰 스텝, 서너 개는 4토큰 스텝을 씁니다. 그래서 세 번째 요청에서 스텝이 길어지고 네 번째는 거의 공짜입니다. `--hz`는 BF16보다 이득이 작습니다. 단일 스텝이 이미 더 빠르고, 디코딩한 가중치를 요청마다의 입력과 곱하는 일은 요청 수에 따라 늘기 때문입니다.
- **접두사 재사용.** 서버는 이미 처리한 토큰을 보관하고, 새 프롬프트에서는 겹치지 않는 부분만 처리합니다. 어텐션 전용 모델(Llama 계열, Qwen2/3, Gemma 4)은 공통 접두사가 모두 해당되므로, 답을 다시 생성하거나 `n`의 다른 후보를 만드는 데 프리필 한 토큰만 듭니다.
- **대화 캐시.** 다른 대화로 전환할 때 서버는 모델 상태(사용 중인 KV 행과 DeltaNet, 합성곱 상태)를 호스트 RAM에 복사합니다. 한도는 대화 `--cache-slots`개와 `--cache-ram` MiB이며 가장 오래 쓰지 않은 것부터 버립니다. 대화로 돌아오면 다시 처리하지 않고 상태를 복사해 옵니다. 상태를 되돌릴 수 없는 Qwen3.5, Qwen4, LFM3, Dory 2.0과, CUDA에서 슬라이딩 윈도 어텐션을 쓰는 모델(Gemma 4, Muse Glimmer. 프롬프트 청크 하나쯤만 되돌릴 수 있음, [KV 링](cli.md#kv-rings))의 경우, 서버는 각 대화 끝의 어시스턴트 턴 직전 상태도 저장합니다. Qwen3.5 템플릿이 이전 어시스턴트 턴을 고쳐 쓰더라도 다음 턴, 다시 생성한 답, `n`이 모두 거기서 시작합니다. `--kvz`와 함께, Qwen4에서는 `--expert-cache`, `--kv-host`, `--gpus`와도 작동합니다.
- **압축 대화 캐시(`--cachez`).** 저장된 상태가 RAM을 약 ⅔만 차지하므로 같은 `--cache-ram`에 1.5배의 대화가 들어가고, 복원된 대화는 비트 단위로 똑같이 이어집니다. 백그라운드 스레드가 압축하므로 저장 비용은 `--cachez`가 없을 때와 같습니다. 6코어 노트북에서 1k–3k토큰 채팅은 압축 해제 때문에 전환이 0.02–0.12 s 길어집니다. 압축하는 동안 디코딩은 최대 3 % 느려집니다. 아직 압축되지 않은 상태 최대 두 개가 `--cache-ram`과 별도로 공간을 씁니다. `/metrics`는 사용 중인 RAM을 `amafloat_cache_bytes`로, `--cachez`가 없을 때의 양을 `amafloat_cache_raw_bytes`로 보여 줍니다. 수치: [README](README.md#cachez).
- **프롬프트 속도.** 프롬프트는 최대 512토큰(`--hz`에서는 1024) 배치로 GEMM 처리되어 디코딩보다 몇 배나 빠릅니다. 프롬프트 결과의 마지막 비트는 배치가 어떻게 나뉘는지에 달려 있습니다. 즉 여유 VRAM(배치 크기를 정함)과 프롬프트 중 이미 캐시에 있던 양입니다. 그래서 긴 탐욕 답변은 `--parallel` 유무와 관계없이 이전 요청 기록에 따라 다른 방향으로 갈 수 있습니다.
- **취소.** 클라이언트 연결이 끊기면 생성이 멈춥니다.

<a id="mock-engine"></a>

### 🧪 GPU 없이 클라이언트 테스트하기(`--engine mock`)

`--engine mock`은 가중치를 로드하지 않고 GPU도 필요 없습니다. 모델 디렉터리의 `config.json`과 `tokenizer.json`만 있으면 됩니다. "모델"은 대화의 마지막 `<<reply>>...<</reply>>` 텍스트(없으면 `Hello from the mock model.`)를 토큰 단위로 답하므로, 클라이언트, 에이전트 루프, 도구 호출 왕복을 정해진 출력으로 테스트할 수 있습니다. 나머지는 모두 실제 서버입니다: 채팅 템플릿, 스트리밍, 사고 분리, 도구 호출 파싱, 문법, 대화 캐시. `AMAF_MOCK_TOKEN_MS=50`은 토큰마다 지연을 줍니다.

```bash
./target/release/amafloat-serve --engine mock --model models/qwen3-0.6b --port 8080
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"<<reply>><think>2+2</think>It is 4.<</reply>>"}]}'
# "content": "It is 4.", "reasoning_content": "2+2"
```

[`scripts/test_serve.py`](../../../scripts/test_serve.py)는 이 방식으로 서버를 띄워 공식 Python 클라이언트 `openai`, `anthropic`, `ollama`로 테스트합니다(채팅, 스트리밍, 사고, 도구, 도구 선택 강제, JSON 스키마, logprobs, logit bias, `n`, 정지, 오류, 캐시, 속도 제한, 대기열 제한, 정상 종료, 설정 파일, CORS). 약 10초 걸립니다:

```bash
cargo build --release -p amafloat-engine --bin amafloat-serve
uv run scripts/test_serve.py            # -k <name> for one test, --model <dir> for another tokenizer
```

> [!TIP]
> 컴퓨터에 CUDA 툴킷이 없나요? 서버는 없이도 빌드되며 mock 엔진(과 `--cpu`의 candle)만 포함합니다. CI는 푸시할 때마다 이 방식으로 테스트합니다:
>
> ```bash
> cargo build --release -p amafloat-engine --no-default-features --bin amafloat-serve
> ```
>
> `AMAFLOAT_SERVE_BIN=<path>`로 `test_serve.py`가 다른 빌드를 쓰게 할 수 있습니다.

<a id="10-limitations"></a>

## ⚠️ 10. 한계

- 도구 호출은 [도구 호출](#tool-calls)에 나온 형식만 지원합니다.
- 구조화된 출력에는 바이트 수준 또는 바이트 폴백 BPE 토크나이저가 필요합니다(지원 모델은 모두 갖추고 있음).
- 텍스트 전용: 이미지와 오디오는 지원하지 않습니다.
- 동시에 생성하는 요청은 최대 4개입니다(`--parallel`). `--mtp`, `--dflash`, `--assistant`, `--gpus` 또는 Qwen4 전문가를 SSD에서 스트리밍할 때(`AMAF_Q4_SSD`)는 사용할 수 없으며 요청이 하나씩 실행됩니다. 한 요청의 `n`개 선택지는 차례로 생성됩니다.
- 프롬프트 평가(`echo`와 `logprobs`)는 끝날 때까지 다른 요청을 기다리게 합니다.
- 추측 디코딩은 한 번에 요청 하나만 생성하는 한 greedy와 샘플링 요청(temperature, 페널티, 문법, logit bias, logprobs)을 모두 지원합니다. 모든 토큰은 정확한 logits에서 샘플링되고 드래프트는 뽑힌 토큰일 때만 인정되므로, 같은 seed는 켜든 끄든 같은 답을 냅니다. temperature가 높을수록 드래프트가 덜 맞습니다. CUDA 메가커널은 `--spec` / `--mtp` / `--dflash`, Vulkan은 `--spec` / `--dflash`(attention 전용 Llama 계열, `--dflash`의 Muse Glimmer, Qwen4; `--kvz` 없이; RTX 3050에서 4토큰 검증은 약 1.4–1.5단계 비용). `--dflash`에서는 RAM 캐시에서 복원한 대화(되감을 수 없는 엔진)는 다음 새 대화까지 드래프트 없이 디코딩합니다.
- Metal(`--backend metal`)은 CPU 에뮬레이션과 `aarch64-apple-darwin` 빌드로 검증했으며 Apple Silicon 하드웨어에서는 아직 튜닝하지 않았습니다. `--engine candle --cpu`는 CPU에서 돌지만 느린 레퍼런스 구현입니다.

<a id="11-troubleshooting"></a>

## 🛠️ 11. 문제 해결

| 증상 | 원인과 해결 |
| :--- | :--- |
| `bind 127.0.0.1:8080` 오류 | 포트가 이미 쓰이고 있습니다(다른 llama-server, Jupyter 등). `--port 8081`을 쓰세요 |
| 로드 중 `out of memory` | 가중치가 VRAM에 들어가지 않습니다. `--hz`, 더 작은 `--ctx`, 더 작은 모델을 쓰세요. Qwen4는 `--expert-vram`을 낮추세요 |
| `prompt has N tokens; the context is M` | 대화가 컨텍스트보다 깁니다. `--ctx`를 늘리거나(Llama 계열과 Qwen4) 새 채팅을 시작하세요 |
| Studio: "No /models endpoint at this URL" | base URL은 `/v1`로 끝나야 합니다. 예: `http://127.0.0.1:8080/v1` |
| Docker의 클라이언트가 연결되지 않거나 연결 확인이 시간 초과됨 | 컨테이너 안에서 `127.0.0.1`은 컨테이너입니다. Linux에서는 `--network host`로 실행하고 Docker Desktop에서는 `host.docker.internal`을 쓰세요. [Open WebUI](#open-webui) 참고 |
| `401 invalid API key` | 서버가 `--api-key`로 시작되었습니다. 클라이언트에 같은 키를 넣으세요 |
| `429 rate limit ... exceeded` | 이 IP의 분당 요청이 `--rate-limit`을 넘었습니다. `Retry-After`초 기다리거나 한도를 올리세요 |
| `503 server busy` | 이미 `--max-queue`개의 요청이 기다리고 있습니다(기본은 한 번에 하나씩 처리). 나중에 다시 시도하거나 `--parallel` 또는 `--max-queue`를 올리세요 |
| 답이 온통 사고 내용이고 `content`가 비어 있음 | 모델이 사고하다가 `max_tokens`를 다 썼습니다. `max_tokens`를 늘리거나 `chat_template_kwargs`로 사고를 끄세요 |
| `no chat template ... /v1/chat/completions disabled` | 모델에 채팅 템플릿도 알려진 특수 토큰도 없습니다(베이스 모델). `/v1/completions`를 쓰세요 |
| 첫 빌드가 candle 커널에서 실패함 | `nvcc --version`이 작동하는지, 필요하면 `CUDA_PATH` / `CUDA_ROOT`가 설정됐는지, Windows/CUDA 13+에서는 `vcvars64.bat`와 `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"`가 활성화됐는지 확인하세요 |

---

⬅️ [명령줄](cli.md) · [🌐 모든 언어](../README.md) · [디퓨전](diffusion.md) ➡️
