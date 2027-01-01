🌐 [English](../../../docs/cli.md) · [Русский](../ru/cli.md) · [简体中文](../zh-CN/cli.md) · [日本語](../ja/cli.md) · **한국어** · [Español](../es/cli.md) · [Português (Brasil)](../pt-BR/cli.md) · [Français](../fr/cli.md) · [Deutsch](../de/cli.md) · [Italiano](../it/cli.md) · [Türkçe](../tr/cli.md)

[개요](README.md) · **명령줄** · [서버](serving.md) · [디퓨전](diffusion.md) · [ComfyUI](comfyui.md) · [구형 GPU](older-gpus.md) · [숨은 양자화](hidden-quantization.md) · [임의 비트 폭과 8비트](varbit-and-8bit.md) · [모델 벤치마크](model-benchmarks.md) · [커뮤니티 벤치마크](community-benchmarks.md)

> 이 페이지는 번역본입니다. [영어 원문](../../cli.md)과 내용이 다르면 원문이 우선합니다.

---

# 💻 AmaFloat 명령줄: 채팅, 서버, 압축

**`pip install` 한 번, 명령 하나면 전체 정밀도 모델이 터미널에서 답합니다.** `amafloat`는 모델을 내려받고, 채팅하고, API를 제공하고, 가중치를 압축합니다. 양자화는 전혀 하지 않습니다. 가중치는 GPU에서 무손실 압축 상태로 있다가 원래 BF16 비트로 디코딩됩니다.

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

**1부 · 사용하기:** [설치와 채팅](#install-and-chat) · [모델 고르기](#choose-a-model) · [다운로드](#downloads-and-offline-use) · [API 서버](#start-a-local-api-server) · [모든 명령](#commands)

**2부 · 더 큰 모델 넣기:** [어떤 옵션?](#fit-a-bigger-model) · [`--offload`](#models-larger-than-vram) · [`--bit-split`](#half-the-vram-for-the-weights---bit-split) · [`--bit-split grid`](#smaller-still---bit-split-grid) · [여러 GPU](#several-gpus)

**3부 · 파일 다루기:** [코덱](#codec-commands) · [패턴 스캔](#pattern-scan)

**4부 · 빌드와 문제 해결:** [소스 빌드](#source-builds) · [문제 해결](#troubleshooting)

> [!TIP]
> **한 줄 요약:** `amafloat run owner/model`은 호환되는 모든 Hugging Face 모델과 채팅하고, `amafloat serve owner/model`은 같은 모델을 OpenAI, Ollama, Anthropic API로 제공합니다.

---

# 🚀 1부 · 사용하기

<a id="install-and-chat"></a>

## 📦 설치와 채팅

wheel은 **Windows x64**와 **glibc 2.39 이상의 Linux x86-64**를 지원하며 **Vulkan**에서 실행됩니다. Vulkan 1.2를 지원하는 GPU 드라이버와 다운로드용 `curl`이 PATH에 있어야 합니다. Rust 컴파일러도 CUDA 툴킷도 필요 없습니다.

메시지를 입력하고 Enter를 누르세요. 제목, 목록, 표, 코드가 서식대로 표시되며 답이 스트리밍되고, 끝에 토큰 수와 속도가 나옵니다. 모델은 턴 사이에도 로드된 채로 있고, 채팅 기록은 세션 동안 유지됩니다.

| 키 또는 명령 | 동작 |
| :--- | :--- |
| `Alt+Enter`, `Ctrl+J`, 또는 `\` 다음 `Enter` | 줄바꿈 |
| `Up` / `Down` | 이전 메시지 |
| `Esc` | 답변을 멈추고 작성된 내용은 유지 |
| `Ctrl+C` | 답변을 멈추거나 입력을 지움, 두 번 누르면 종료 |
| `/clear` | 새 대화 시작 |
| `/help`, `/exit` | 모든 키 보기, 모델 언로드 후 종료 |

입력이나 출력이 파이프로 연결되면 `run`은 인터페이스 없이 일반 텍스트를 출력합니다. 색을 끄려면 `NO_COLOR=1`을 설정하세요.

<details>
<summary><b>Python 없이: 독립 실행형 ZIP</b></summary>

[GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest)에서 플랫폼에 맞는 ZIP을 내려받아 실행 파일 세 개를 모두 같은 폴더에 푸세요. 그 폴더에서 아래의 `amafloat` 대신 Linux는 `./amafloat`, Windows PowerShell은 `.\amafloat.exe`를 쓰면 됩니다.

</details>

| 실행 파일 | 용도 |
| :--- | :--- |
| `amafloat` | 채팅, 다운로드, 서버, 압축 |
| `amafloat-run` | 프롬프트 하나 또는 벤치마크, 모든 추론 설정 제공 |
| `amafloat-serve` | API 서버, 모든 서버 설정 제공([가이드](serving.md)) |

> [!NOTE]
> PyTorch / diffusers / ComfyUI 확장은 별도 패키지 `amafloat-torch`입니다. [디퓨전 가이드](diffusion.md)를 참고하세요.

<a id="choose-a-model"></a>

## 🤗 모델 고르기

`amafloat models`가 출력하는 단축 이름은 선택 사항입니다. [AmaFloat 컬렉션](https://hf.co/collections/AmaLS367/amafloat) 밖의 호환 저장소도 미리 등록하지 않고 쓸 수 있습니다.

| 입력 | 예시 |
| :--- | :--- |
| Hugging Face 저장소 | `amafloat run HuggingFaceTB/SmolLM2-135M-Instruct` |
| Hugging Face URL | `amafloat run https://huggingface.co/AmaLS367/LFM3-1.7B-AmaFloat` |
| 단축 이름 | `amafloat run lfm3:1.7b` |
| 로컬 디렉터리 | `amafloat run ./models/my-model` |
| 단일 가중치 파일 | `amafloat run ./models/my-model/model.amaf` |

샤드로 나뉜 체크포인트에는 디렉터리를 쓰세요. 로컬 디렉터리에는 `config.json`, `tokenizer.json`, 가중치가 필요합니다. 단일 `.amaf`나 `.safetensors` 파일도 같은 설정과 토크나이저가 옆에 있어야 합니다. 모델에 `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`이 있으면 함께 두세요.

엔진은 Llama, Mistral, Qwen2/2.5, Qwen3, Qwen3.5, SenseNova-Loop, Dory 2.0(CUDA 전용), Qwen4 MoE, LFM3, Gemma 4, Muse Glimmer 1.5, Nanbeige, Phi-3, K2 Horizon 계열의 설정을 지원합니다. [아키텍처 분기](../../../crates/amafloat-engine/src/lib.rs)와 [모델 유형](../../../crates/amafloat-engine/src/llama.rs)을 참고하세요. 채팅에는 지시 튜닝된 모델을 고르세요.

> [!IMPORTANT]
> 채팅과 서버에는 온전한 BF16 또는 AmaFloat 가중치가 필요합니다. GGUF 파일, 이미 양자화된 체크포인트, 어댑터만 있는 저장소는 직접 쓸 수 없습니다.

<a id="downloads-and-offline-use"></a>

## 📥 다운로드와 오프라인 사용

```bash
amafloat pull HuggingFaceTB/SmolLM2-135M-Instruct
amafloat list
```

`pull`은 추론을 시작하지 않고 모델을 준비하며 마지막 줄에 디렉터리를 출력합니다. 같은 모델 ID를 `run`, `serve`, `benchmark`에 쓰면 오프라인으로 재사용합니다.

1. AmaFloat는 Hub 리비전을 고정하고, 가중치를 내려받기 전에 모델 설정을 확인합니다. 설정, 토크나이저, 가중치는 저장소 루트에 있어야 합니다.
2. 저장소에 `.amaf` 파일이 있으면 바로 내려받습니다. 없으면 BF16 `.safetensors` 샤드를 하나씩 내려받아 무손실 압축된 `.amaf` 파일을 쓰고, 압축이 성공하면 임시 원본 샤드를 지웁니다.
3. AmaFloat는 다운로드 크기를 확인하고, Hub가 다이제스트를 제공하면 SHA-256을 검증합니다. 전송이 끊기면 명령을 다시 실행해 큰 파일을 이어받으세요.

💾 **디스크 공간:** 변환 중에는 압축된 모델과 가장 큰 원본 샤드 하나만큼의 공간이 필요합니다. BF16 체크포인트를 처음 받을 때는 원본 가중치를 그대로 전송합니다. 준비된 `.amaf` 저장소를 쓰면 다운로드 용량도 줄어듭니다.

📁 **캐시:** 홈 디렉터리의 `~/.amafloat/models`. 다른 디렉터리를 쓰려면 CLI 실행 전에 `AMAFLOAT_MODELS`를 설정하세요.

🔑 **비공개 또는 접근 제한 저장소:** Hugging Face에서 접근 권한을 받고 환경 변수 `HF_TOKEN`을 설정하세요.

> [!NOTE]
> **로컬 입력은 바뀌지 않습니다.** 로컬 BF16 체크포인트를 실행하면 압축된 가중치는 GPU 메모리에만 있고 원본 옆에 새 `.amaf` 파일을 쓰지 않습니다. 압축본을 저장하려면 [코덱 명령](#codec-commands)을 쓰세요.

<a id="start-a-local-api-server"></a>

## 🛰️ 로컬 API 서버 시작하기

먼저 터미널 채팅을 종료해 GPU 메모리를 비우세요. 서버를 시작하고 터미널을 열어 두세요.

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

OpenAI base URL로 `http://127.0.0.1:8080/v1`을 쓰세요. Hub 모델이면 서버는 여러분이 넘긴 모델 인자를 그대로 쓰며, 단축 이름도 마찬가지입니다. 정확한 ID는 `http://127.0.0.1:8080/v1/models`에서 확인하세요.

두 번째 터미널에서 Bash나 PowerShell 7.3+로 이 요청을 시험해 보세요.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"HuggingFaceTB/SmolLM2-135M-Instruct","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64}'
```

같은 프로세스가 `/api/chat`에서 Ollama, `/v1/messages`에서 Anthropic도 제공합니다. Ctrl+C로 멈춥니다. 포트를 바꾸려면 `amafloat pull`이 출력한 디렉터리로 동봉된 서버를 직접 실행하세요. 아래 두 경로를 그 디렉터리로 바꾸면 됩니다.

```bash
amafloat-serve --model ./models/my-model --weights ./models/my-model --hz --port 9000
```

원본 safetensors만 있는 로컬 디렉터리라면 `--weights`를 빼세요. 클라이언트 설정, 인증, 스트리밍, 고급 옵션은 [서버 가이드](serving.md)를 참고하세요. 서버 실행 파일은 wheel과 ZIP에 이미 들어 있습니다.

<a id="commands"></a>

## 📋 모든 명령

| 명령 | 용도 |
| :--- | :--- |
| `amafloat run owner/model` | 터미널 대화 시작 |
| `amafloat serve owner/model` | 로컬 API로 모델 제공 |
| `amafloat benchmark owner/model` | 출력 128토큰으로 압축 가중치의 GPU 생성 속도 측정 |
| `amafloat pull owner/model` | 채팅을 시작하지 않고 모델 다운로드와 준비 |
| `amafloat list` | 현재 캐시의 온전한 모델 목록 |
| `amafloat models` | 단축 이름과 해당 Hub 저장소 목록 |
| `amafloat doctor` | 실행 파일 경로, curl, GPU 확인. 캐시 위치와, 드라이버가 알려 주면 사용 가능한 GPU 메모리도 표시 |
| `amafloat compress`, `decompress`, `verify`, `check`, `info`, `analyze`, `bench` | 가중치 파일 다루기([코덱 명령](#codec-commands)) |
| `amafloat mod info`, `merge`, `overlay`, `set`, `list` | `.amaf` 모델에 LoRA, DoRA, IA³, Heretic 등의 수정 적용([가이드](../../modifications.md)) |
| `amafloat scan` | 모델에서 압축 가능한 패턴 찾기([패턴 스캔](#pattern-scan)) |

모델을 생략하면 `run`, `serve`, `benchmark`는 `qwen3:0.6b`를 씁니다. 공통 옵션은 다음과 같습니다:

| 옵션 | 의미 |
| :--- | :--- |
| `--ctx N` | 컨텍스트 길이. 기본값은 사용 가능한 메모리로 추정 |
| `--backend NAME` | `cuda`, `vulkan`, `metal` 또는 `opengl`(설치된 엔진에 포함된 경우) |
| `--offload [N]`, `--offload-mode MODE` | 마지막 레이어들을 호스트 RAM에([자세히](#models-larger-than-vram)), CUDA 빌드 |
| `--bit-split [MODE]` | 각 가중치의 일부를 호스트 RAM에([자세히](#half-the-vram-for-the-weights---bit-split)), CUDA 빌드 |
| `--gpus 0,1`, `--gpu-layers 10,18` | 레이어를 여러 GPU로 분할([자세히](#several-gpus)), CUDA 빌드 |
| `--overlay DIR` | 모델을 로드할 때 적용하는 LoRA 및 기타 수정([가이드](../../modifications.md)) |

사용법은 `amafloat help`나 `amafloat run --help`로 볼 수 있습니다.

---

# 🎒 2부 · 더 큰 모델 넣기

<a id="fit-a-bigger-model"></a>

## 🧭 어떤 옵션?

`amafloat run`, `serve`, `benchmark`는 이미 가중치를 VRAM에 압축해 둡니다(엔진 실행 파일에서는 `--hz`). 그것으로 부족할 때:

| 상황 | 사용할 것 | 출력 |
| :--- | :--- | :--- |
| 레이어 몇 개가 안 들어감 | [`--offload`](#models-larger-than-vram) | PCIe 경유로 비트 단위로 동일 |
| 훨씬 많이 모자람, 밀집 모델 | [`--bit-split`](#half-the-vram-for-the-weights---bit-split), 그다음 [`grid`](#smaller-still---bit-split-grid) | BF16과 같은 탐욕 출력 |
| NVIDIA GPU가 하나 더 있음 | [`--gpus`](#several-gpus) | 같은 가중치, 레이어 분할 |
| Qwen4 MoE | `amafloat-run`과 `amafloat-serve`의 `--expert-vram`, `--expert-cache`([옵션](serving.md#options)). Vulkan에서도 가능 | 동일 |

> [!IMPORTANT]
> `--offload`, `--bit-split`, `--gpus`는 소스에서 만든 **CUDA 빌드**가 필요합니다. [소스 빌드](#source-builds)를 참고하세요. PyPI wheel과 릴리스 ZIP은 Vulkan을 쓰며 이 기능을 포함하지 않습니다.

<a id="models-larger-than-vram"></a>

## 🧳 VRAM보다 큰 모델: `--offload`

`--offload`는 밀집 모델의 마지막 레이어들을 호스트 RAM에 둡니다.

```bash
target/release/amafloat run ./models/my-model --offload
target/release/amafloat run ./models/my-model --offload 12 --offload-mode cpu
```

숫자가 없으면 엔진이 로드하면서 여유 VRAM을 재고, 들어가지 않는 레이어를 오프로드합니다. 숫자를 주면 그만큼 오프로드합니다. KV 캐시, 정규화, 임베딩, 출력 헤드는 VRAM에 남습니다. 이 플래그들은 `serve`, `benchmark`, `amafloat-run`, `amafloat-serve`에서도 작동합니다.

| `--offload-mode` | 오프로드된 레이어를 계산하는 쪽 | 호스트 RAM | 출력 |
| :--- | :--- | :--- | :--- |
| `pcie`(기본값) | GPU가 PCIe로 가중치를 읽음 | `--hz`면 압축됨 | VRAM에 둔 모델과 비트 단위로 동일 |
| `cpu` | CPU가 BF16 가중치로 계산 | BF16 전체 크기 | 가중치는 같고 합산 순서가 다름 |
| `cpu-hz` | CPU가 허프만 부호화 가중치로 계산 | BF16의 약 70 % | 가중치는 같고 합산 순서가 다름 |

RTX 3050 Laptop(PCIe 4.0 x8), i5-11400H, 듀얼 채널 DDR4-3200에서 측정:

| 모델 | In VRAM | `pcie` | `cpu` | `cpu-hz` |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B `--hz`, 28개 레이어 모두 오프로드 | 142 tok/s | 17.2 tok/s | 29–32 tok/s | 9.0 tok/s |
| LFM3-1.7B BF16, `--ctx 4096`, 레이어는 `--offload`가 선택 | 측정하지 않음 | 20.0 tok/s | 32.6 tok/s | 측정하지 않음 |

**수치 읽는 법**

- 🔌 **속도는 토큰당 읽는 바이트 수에 달렸습니다.** `pcie`는 PCIe 링크가, `cpu`는 RAM 대역폭이 한계입니다.
- 🐢 **`cpu-hz`는 쓸 곳이 좁습니다.** RAM은 `pcie --hz`만큼 쓰면서 여기서는 더 느렸으므로, PCIe가 느리고 CPU가 빠를 때만 시도해 볼 만합니다.
- 🧹 `cpu`와 `cpu-hz`를 쓸 때는 CPU를 많이 쓰는 다른 프로그램을 닫으세요.

**알아 두면 좋은 점**

- 📥 배치로 처리되는 프롬프트는 항상 GPU에서 실행됩니다. 오프로드된 행렬은 청크마다 한 번씩 VRAM으로 복사됩니다.
- 🎯 프롬프트 청크 길이는 가중치 형식과 여유 VRAM에 따라 정해지며, 로짓의 마지막 비트가 달라질 수 있습니다. 비트 단위로 비교하려면 두 실행에서 `AMAF_PREFILL_T`를 같은 값으로 맞추세요.
- ⚡ `--spec`, `--mtp`, `--dflash`, `--parallel`에는 `pcie`가 필요합니다. 여러 토큰에 대해 오프로드된 가중치를 한 번만 읽습니다.
- 💾 오프로드 후 호스트 RAM 여유가 1 GiB 미만이 될 상황이면 로드가 오류로 중단됩니다(Linux).
- 🧱 `--gpus`, `--variant`, 8비트 가중치, SenseNova-Loop, Dory 2.0에서는 쓸 수 없습니다. Qwen4 MoE는 대신 전문가를 오프로드합니다(`--expert-vram`, `--expert-cache`).

<a id="half-the-vram-for-the-weights---bit-split"></a>

## ✂️ 가중치 VRAM을 절반으로: `--bit-split`

`--bit-split`은 모든 BF16 가중치를 둘로 나눕니다. 부호, 지수, 가수 상위 3비트는 `--hz`처럼 엔트로피 부호화되어 VRAM에 남습니다. 나머지 4비트는 페이지 고정된 호스트 RAM으로 갑니다.

> [!IMPORTANT]
> 이것은 VRAM 절약 모드이지 더 나은 압축률이 아닙니다. 비트는 GPU를 떠날 뿐 사라지지 않습니다. VRAM과 호스트 RAM을 합치면 `--hz`가 VRAM에만 두는 양과 비슷합니다. `--hz`로 모델이 들어가면 `--hz`를 쓰세요. 더 빠릅니다.

```bash
target/release/amafloat run ./models/my-model --bit-split
target/release/amafloat run ./models/my-model --bit-split grid   # a third of the BF16 size
target/release/amafloat-run --model ./models/my-model --bit-split 3 --split-draft 11 --prompt "Hello"
```

**작동 원리**

1. VRAM의 가중치만으로도 잘린 모델이 됩니다. 이 모델이 다음 토큰들의 초안을 씁니다(기본 11개).
2. 그다음 GPU가 정확한 모델을 전체 초안에 대해 한꺼번에 실행합니다. 호스트 RAM에서 하위 비트를 BF16 기준 최대 64 MiB 청크로 복사하고(행렬 하나가 더 크면 그 이상), VRAM의 비트와 합친 뒤 쓴 청크는 버립니다.
3. 정확한 모델이 처음으로 다르게 고르는 지점까지 토큰을 받아들이고, 그 토큰은 정확한 모델의 선택으로 바꿉니다.

모든 토큰이 정확한 가중치에서 나오므로 탐욕 출력은 일반 BF16 실행과 같습니다. 틀린 초안은 시간만 잃습니다.

| 옵션 | 기본값 | 의미 |
| :--- | :--- | :--- |
| `--bit-split [MODE]` | 꺼짐, 값을 생략하면 `3` | VRAM에 남는 것: 가수 상위 `3` 또는 `4`비트(`4`는 BF16 크기의 절반을 넘고 여기서는 더 느렸음), 또는 [격자](#smaller-still---bit-split-grid): `grid`, `grid-small` |
| `--split-draft N` | `11` | 검사당 초안 토큰 수: 3, 7, 11, … 31(`amafloat-run`만) |

RTX 3050 Laptop 4 GB(PCIe 4.0 x8)와 i5-11400H에서 측정. 프롬프트 3개의 평균, 실행은 교차. 최대 VRAM은 GPU 전체 값으로 가중치, KV 캐시, 버퍼, CUDA 컨텍스트를 포함합니다.

**Qwen3-0.6B**, 160토큰, BF16 가중치 1136.8 MiB:

| 모드 | VRAM의 가중치 | 최대 VRAM | 디코딩 | 가중치와 합산이 정확한가 |
| :--- | ---: | ---: | ---: | :--- |
| BF16 | 1136.8 MiB | 1750 MiB | 122.1 tok/s | 예 |
| `--hz` | 785.8 MiB | 1430 MiB | 142.4 tok/s | 예 |
| **`--bit-split`** | **501.6 MiB (44.1 %)** | **1206 MiB** | **80.7 tok/s** | **예** |
| `--bit-split 4` | 572.7 MiB (50.4 %) | 1270 MiB | 74.8 tok/s | 예 |
| `--hz --offload 11` | 557.6 MiB | 1206 MiB | 36.3 tok/s | 예 |
| `--hz --offload 11 --offload-mode cpu` | 557.6 MiB | 1206 MiB | 53.4 tok/s | 아니요, 합산 순서가 다름 |

**Gemma 4 E2B**, 96토큰, `--ctx 1024`, BF16 가중치 4384 MiB(4 GB에 들어가지 않음):

| 모드 | VRAM의 가중치 | 최대 VRAM | 디코딩 | 가중치와 합산이 정확한가 |
| :--- | ---: | ---: | ---: | :--- |
| `--hz` | 2924.7 MiB | 3350 MiB | 42.4 tok/s | 예 |
| **`--bit-split`** | **1895.4 MiB (43.2 %)** | **2328 MiB** | **24.5 tok/s** | **예** |
| `--hz --offload 3` | 2670.1 MiB | 3094 MiB | 21.0 tok/s | 예 |
| `--hz --offload 3 --offload-mode cpu` | 2670.1 MiB | 3094 MiB | 29.4 tok/s | 아니요, 합산 순서가 다름 |
| `--hz --offload 6` | 2415.9 MiB | 2998 MiB | 13.7 tok/s | 예 |
| `--hz --offload 6 --offload-mode cpu` | 2415.9 MiB | 2998 MiB | 21.6 tok/s | 아니요, 합산 순서가 다름 |

**수치 읽는 법**

- 🚀 **`--offload` 대비 ×2.2.** 최대 VRAM이 같을 때 `--bit-split`은 Qwen3-0.6B를 PCIe 경유 `--offload`의 2.2배 속도로 디코딩합니다. 버스를 한 번 오갈 때 최대 12토큰을 처리하기 때문입니다.
- 🎯 **속도는 수락된 초안의 비율을 따라가므로** 텍스트에 따라 다릅니다. Qwen3 프롬프트 세 개에서 77–89 %에 74–89 tok/s, Gemma 4에서 80–97 %에 23–25 tok/s였습니다.
- ⚖️ ***솔직한 한계:*** 레이어 두세 개만 옮겨도 들어간다면 `--offload-mode cpu`가 더 빠를 수 있습니다.
- 💾 **호스트 RAM:** 가중치당 반 바이트가 실행 내내 페이지 고정됩니다. Qwen3-0.6B는 284 MiB, Gemma 4 E2B는 1.1 GiB입니다. 프로세스 전체 RAM은 디코딩 중 각각 약 0.6–0.9 GiB와 1.5–1.6 GiB, 로드 중 최대 1.2 GiB와 3.1 GiB였습니다. 여유가 1 GiB 미만이 될 상황이면 오류로 중단됩니다(Linux).
- 🧮 **검사 버퍼:** Qwen3-0.6B는 103 MiB, Gemma 4 E2B는 122 MiB의 VRAM을 가중치와 별도로 쓰며 최대치에 포함되어 있습니다. 가장 큰 행렬에 따라 커집니다. Qwen2.5-7B 행렬이면 397 MiB입니다.
- 📄 **Gemma 4:** 레이어별 임베딩(E2B에서 4.4 GiB)은 `.safetensors` 파일에 남아 토큰당 한 행씩 읽습니다. 그래서 `.amaf` 가중치는 거부되고, 디스크가 느리면 디코딩도 느려집니다.
- 🎲 **API 서버:** `amafloat serve ./models/my-model --bit-split`은 샘플링, 페널티, 구조화된 출력, 도구 호출, logprobs, 대화 캐시와 함께 작동합니다. 답은 같은 시드의 BF16 서버와 같습니다. 초안은 요청의 샘플러와 난수를 복사해 토큰을 고르므로 대부분의 추측이 맞습니다. Qwen3-0.6B는 탐욕에서 80 tok/s, 온도 0.6에서 59–69 tok/s, 1.0에서 45 tok/s였습니다(BF16: 116–123).
- ⏱️ 토큰은 최대 12개씩 묶여 도착하고, 프롬프트 처리는 BF16의 약 1.4배 걸립니다.
- 🧱 **적용 범위:** CUDA 메가커널의 GPU 하나, 밀집 모델, 서버에서는 `--parallel`과도 함께 사용 가능. 나머지는 모두 오류로 중단됩니다: `--hz`, `--kvz`, `--offload`, `--gpus`, `--variant`, `--spec`, `--mtp`, `--dflash`, `--profile`, 그리고 Qwen4 MoE(거기서는 `--expert-cache`가 PCIe로 덜 읽습니다).

<a id="smaller-still---bit-split-grid"></a>

### 🔬 더 작게: `--bit-split grid`

`--bit-split grid`는 VRAM에 44 % 대신 **BF16 크기의 약 34 %**를 두고, `grid-small`은 30–31 %를 둡니다. 둘 다 `--bit-split 3`보다 디코딩이 느리고 호스트 RAM을 더 쓰므로 기본 모드가 들어가지 않을 때 쓰세요.

- **VRAM 안:** 모든 가중치를 행마다 간격이 하나인 격자로 내림합니다. 간격은 행 RMS의 0.12(`grid`) 또는 0.18(`grid-small`)에 가까운 2의 거듭제곱입니다. 격자 위치의 상위 비트는 허프만 부호화하고 최하위 2비트는 그대로 저장합니다.
- **호스트 RAM 안:** 격자가 버린 나머지. 큰 가중치는 몇 비트, 0에 가까운 가중치는 최대 10비트이고, 평균은 가중치당 5.7(`grid`) 또는 6.1(`grid-small`)비트입니다. 둘을 합치면 0, 비정규 수, Inf, NaN을 포함한 모든 BF16 패턴이 복원됩니다.
- **검사는 같습니다:** GPU가 정확한 BF16 가중치를 청크별로 복원하고, 그것이 모든 토큰을 결정합니다.

> [!IMPORTANT]
> 더 잘 압축하는 것이 아니라 더 많은 비트를 호스트 RAM으로 옮기는 것입니다. VRAM과 RAM을 합치면 BF16 크기의 약 70 %로, `--hz`가 VRAM에만 두는 양보다 조금 많습니다.

같은 노트북에서 측정, 모든 모드 교차 실행, 프롬프트 3개의 평균. 호스트 RAM은 실행 내내 페이지 고정됩니다.

**Qwen3-0.6B**, 160토큰:

| 모드 | VRAM의 가중치 | 최대 VRAM | 호스트 RAM | 디코딩 | 초안 수락률 | 로드 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1136.8 MiB | 1766 MiB | – | 121.0 tok/s | – | 1.2 s |
| `--bit-split 3` | 501.6 MiB (44.1 %) | 1222 MiB | 284 MiB | 76.2 tok/s | 79 % | 1.7 s |
| **`--bit-split grid`** | **386.5 MiB (34.0 %)** | **1126 MiB** | **403 MiB** | **64.8 tok/s** | 79 % | 3.0 s |
| `--bit-split grid-small` | 353.8 MiB (31.1 %) | 1094 MiB | 435 MiB | 58.1 tok/s | 68 % | 3.4 s |
| `--hz --offload 14` | 495.3 MiB | 1158 MiB | 291 MiB | 30.5 tok/s | – | 1.5 s |
| `--hz --offload 17` | 433.1 MiB | 1094 MiB | 353 MiB | 25.7 tok/s | – | 1.6 s |

**Gemma 4 E2B**, 96토큰, `--ctx 1024`:

| 모드 | VRAM의 가중치 | 최대 VRAM | 호스트 RAM | 디코딩 | 초안 수락률 | 로드 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--hz` | 2982.4 MiB | 3374 MiB | – | 41.1 tok/s | – | 11.7 s |
| `--bit-split 3` | 1895.4 MiB (43.2 %) | 2346 MiB | 1087 MiB | 25.6 tok/s | 96 % | 8.3 s |
| **`--bit-split grid`** | **1471.0 MiB (33.6 %)** | **1930 MiB** | **1527 MiB** | **21.1 tok/s** | 92 % | 13.4 s |
| `--bit-split grid-small` | 1316.0 MiB (30.0 %) | 1770 MiB | 1690 MiB | 19.9 tok/s | 86 % | 13.8 s |
| `--hz --offload 10` | 2145.3 MiB | 2704 MiB | 837 MiB | 9.4 tok/s | – | 11.8 s |

**Gemma 4 E4B**, 96토큰, `--ctx 1024`, BF16 가중치 8859 MiB, 카드 메모리의 두 배 이상:

| 모드 | VRAM의 가중치 | 최대 VRAM | 호스트 RAM | 디코딩 | 초안 수락률 | 로드 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--bit-split 3` | 들어가지 않음 | – | – | – | – | – |
| **`--bit-split grid`** | **3001.5 MiB (33.9 %)** | **3439 MiB** | **3100 MiB** | **10.4 tok/s** | 83 % | 23.9 s |
| `--bit-split grid-small` | 2671.3 MiB (30.2 %) | 3215 MiB | 3397 MiB | 9.4 tok/s | 72 % | 23.7 s |

**수치 읽는 법**

- 💾 `--bit-split 3`과 비교해 `grid`는 최대 VRAM을 Qwen3-0.6B에서 96 MiB, Gemma 4 E2B에서 416 MiB 줄이고 속도는 15–18 % 내줍니다.
- 💎 **4 GB 카드에서 BF16 가중치 8.7 GiB.** Gemma 4 E4B는 `grid`로 10.0–11.1 tok/s로 디코딩합니다. `grid-small`은 최대 VRAM을 224 MiB 더 줄이지만 틀린 초안이 많아 8.4–11.3 tok/s입니다. 둘 다 세 프롬프트 모두에서 같은 텍스트를 냈습니다. 들어가지 않아서 비교할 BF16 실행은 없습니다.
- 🚀 PCIe 경유 `--offload`보다 VRAM을 덜 쓰면서 두 배 넘게 빠릅니다.
- 📏 Gemma 4의 가중치 크기에는 작은 레이어별 행렬이 포함됩니다. 위의 이전 표에서 `--hz`와 `--offload` 행에는 빠져 있습니다(`--hz`에서 58 MiB).
- ⏱️ **시간이 쓰이는 곳:** Qwen3-0.6B의 검사 한 번은 `--bit-split 3`보다 PCIe로 40 % 더 많이 복사하고 가중치 복원에 두 배 걸립니다. 14 ms가 아닌 29 ms, 초당 BF16 약 40 GB입니다. Gemma 4 E2B에서는 58 ms가 아닌 99 ms입니다.
- 📈 **로드 중 RAM:** 프로세스 최대치는 Qwen3-0.6B 1.2 GiB, Gemma 4 E2B 3.2 GiB, Gemma 4 E4B 5.6 GiB였습니다(`grid`, 매핑된 모델 파일 제외).
- 🧮 **검사 버퍼:** VRAM을 Qwen3-0.6B 117 MiB, Gemma 4 E2B 136 MiB, Gemma 4 E4B 187 MiB 쓰며 최대치에 포함되어 있습니다.

<a id="kv-rings"></a>

### 🛟 더 긴 컨텍스트: KV 링

슬라이딩 윈도 어텐션 레이어는 마지막 토큰들만 읽습니다(Gemma 4 E4B에서 512개). CUDA에서는 이 레이어의 KV 캐시가 링이 되어 `--ctx`와 관계없이 윈도와 프롬프트 청크 하나만 담습니다. 윈도가 있는 Gemma 4, Muse Glimmer, LFM3, Mistral 모델에서 가중치 형식과 관계없이 기본으로 켜져 있습니다.

**Gemma 4 E4B**, `--bit-split`, RTX 3050 4 GB:

| `--ctx` | KV 캐시, 전체 | KV 캐시, 링 | 링 사용 시 최대 VRAM |
| ---: | ---: | ---: | ---: |
| 4096 | 224 MiB | **96.5 MiB** | 3439 MiB (`grid`) |
| 8192 | 448 MiB, 들어가지 않음 | **170.5 MiB** | 3503 MiB (`grid`) |
| 20480 | 1120 MiB, 들어가지 않음 | **362.5 MiB** | 3681 MiB (`grid`) |
| 36864 | 2016 MiB, 들어가지 않음 | **618.5 MiB** | 3631 MiB (`grid-small`) |

**수치 읽는 법**

- 🎯 **같은 출력.** 프롬프트 청크 길이(`AMAF_PREFILL_T`)가 같으면 토큰과 로짓이 전체 캐시와 비트 단위로 동일합니다. 링 끝을 넘긴 E4B와 네 계열 모두의 합성 모델에서 확인했습니다.
- 🚀 **같은 속도:** Gemma 4 E2B `--hz`는 링이 있으면 37.1 tok/s, 없으면 37.0으로 디코딩합니다.
- 🐢 **VRAM이 거의 차면 긴 프롬프트가 느려집니다.** 여유 VRAM이 줄면 프롬프트 청크도 작아지고, `--bit-split`은 청크마다 가중치를 한 번 복사합니다. `grid`의 E4B는 `--ctx 4096`과 최대 64 청크에서 124 tok/s로, 16 청크에서는 33 tok/s로 프롬프트를 읽습니다. 20480과 36864 행은 짧은 프롬프트로 실행한 것으로, 컨텍스트가 들어간다는 뜻이지 채우는 속도를 보여 주는 것은 아닙니다.
- 🗜️ **`--kvz`는 링을 끕니다.** 컨텍스트 전체를 압축해 보관하므로, 이 모델들에서는 컨텍스트가 윈도보다 훨씬 길어지면 링보다 VRAM을 더 씁니다.
- 🔧 `AMAF_KV_RING=0`으로 전체 캐시로 되돌릴 수 있습니다. 링은 `--gpus`, Vulkan, Metal에서는 쓰이지 않습니다.

<a id="bit-split-recurrent"></a>

### 🔁 순환 모델과 반복 모델

`--bit-split`은 LFM3, Qwen3.5, Nanbeige, SenseNova-Loop, Dory 2.0도 실행합니다. 초안은 LFM3, Qwen3.5, SenseNova-Loop, Dory 2.0의 순환 상태를 바꾸므로, AmaFloat는 초안 이전의 사본을 두었다가 검사 결과가 나오면 수락된 토큰만 다시 재생합니다. 반복 모델은 패스마다 같은 행렬을 읽고, 검사할 때마다 그 하위 비트를 PCIe로 복사합니다.

프롬프트 3개의 평균, 160토큰, `--ctx 1024`. **RTX 3050 Laptop 4 GB:**

| 모델 | 모드 | VRAM의 가중치 | 최대 VRAM | 호스트 RAM | 디코딩 | 초안 수락률 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **LFM3-1.7B** | BF16 | 3296.7 MiB | 3527 MiB | – | 46.9 tok/s | – |
| | `--hz` | 2250.0 MiB | 2631 MiB | – | 57.6 tok/s | – |
| | **`--bit-split 3`** | **1425.8 MiB (43 %)** | **1769 MiB** | **824 MiB** | **31.9 tok/s** | 81 % |
| | `--bit-split grid` | 1163.7 MiB (35 %) | 1515 MiB | 1097 MiB | 28.3 tok/s | 86 % |
| **Qwen3.5-0.8B** | BF16 | 1434.1 MiB | 1735 MiB | – | 99.8 tok/s | – |
| | `--hz` | 988.6 MiB | 1351 MiB | – | 117.4 tok/s | – |
| | **`--bit-split 3`** | **630.0 MiB (44 %)** | **1063 MiB** | **359 MiB** | **68.2 tok/s** | 82 % |
| | `--bit-split grid` | 499.5 MiB (35 %) | 935 MiB | 492 MiB | 52.8 tok/s | 73 % |

**Tesla T4 16 GB** (Colab):

| 모델 | 모드 | VRAM의 가중치 | 최대 VRAM | 호스트 RAM | 디코딩 | 초안 수락률 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Dory 2.0 4B** | BF16 | 7665.8 MiB | 8053 MiB | – | 14.1 tok/s | – |
| | `--hz` | 5267.4 MiB | 5909 MiB | – | 10.7 tok/s | – |
| | **`--bit-split 3`** | **3350.9 MiB (44 %)** | **3993 MiB** | **1916 MiB** | **6.9 tok/s** | 80 % |
| | `--bit-split grid` | 2665.1 MiB (35 %) | 3321 MiB | 2631 MiB | 6.2 tok/s | 77 % |
| **Nanbeige4.3-3B** | BF16 | 7953.0 MiB | 8405 MiB | – | 18.6 tok/s | – |
| | `--hz` | 5435.6 MiB | 6133 MiB | – | 13.6 tok/s | – |
| | **`--bit-split 3`** | **3447.4 MiB (43 %)** | **4091 MiB** | **1988 MiB** | **7.1 tok/s** | 65 % |
| | `--bit-split grid` | 2619.5 MiB (33 %) | 3293 MiB | 2828 MiB | 6.9 tok/s | 60 % |
| **SenseNova-Loop 9B** | `--hz` | 11549.3 MiB | 12757 MiB | – | 9.1 tok/s | – |
| | **`--bit-split 3`** | **7280.3 MiB (43 %)** | **8575 MiB** | **4269 MiB** | **5.5 tok/s** | 88 % |
| | `--bit-split grid` | 5763.1 MiB (34 %) | 7107 MiB | 5942 MiB | 4.2 tok/s | 86 % |

**수치 읽는 법**

- 🎯 **비트 단위로 동일:** 첫 프롬프트의 탐욕 토큰 96개와 그 로짓 전부가 모든 모델과 두 모드에서 BF16 실행과 일치합니다. SenseNova-Loop는 BF16 가중치가 T4에 들어가지 않아 `--hz`와 비교했습니다.
- 💾 **얻는 것은 VRAM, 치르는 값은 속도입니다.** 디코딩은 BF16 속도의 37–68 %입니다. 시간의 대부분은 PCIe가 아니라 초안에 들어갑니다. RTX 3050의 LFM3-1.7B에서 한 라운드의 57 %, T4의 Dory 2.0과 Nanbeige에서 약 65 %입니다.
- 🧮 **검사 버퍼**는 상태 사본을 포함해 3050 모델에서 106–151 MiB, Dory 2.0과 Nanbeige에서 198–225 MiB, SenseNova-Loop에서 424–466 MiB입니다. 최대치에 포함되어 있습니다.

<a id="several-gpus"></a>

## 🔗 모델을 여러 CUDA GPU로 나누기: `--gpus`

`--gpus`는 모델 하나를 여러 NVIDIA 카드에서 실행합니다. 어느 한 장에도 들어가지 않는 모델용입니다.

```bash
target/release/amafloat run Qwen/Qwen3-0.6B --gpus 0,1
target/release/amafloat benchmark Qwen/Qwen3-0.6B --gpus 0,1 --gpu-layers 10,18
```

같은 플래그가 `serve`, `amafloat-run`, `amafloat-serve`에서 작동합니다. 서로 다른 CUDA 번호를 두 개 이상, 실행 순서대로, `CUDA_VISIBLE_DEVICES` 기준으로 적으세요. 기본값은 연속된 레이어를 고르게 나눕니다. 용량이 다른 카드라면 GPU마다 양의 레이어 수를 하나씩, 합이 모델의 레이어 수가 되도록 주세요. 첫 GPU는 임베딩과 공유 출력 가중치를 담습니다. 공유되지 않는 출력 헤드는 MTP가 첫 GPU에 필요로 하지 않는 한 마지막 GPU에 놓입니다. 각 카드에는 자체 캐시와 작업 공간도 필요합니다.

각 단계는 토큰마다 순서대로 실행됩니다. 모델 용량은 늘지만 전송 지연이 더해질 수 있습니다. 전송을 호스트 RAM으로 돌리려면 `AMAF_GPU_HOST_COPY=1`을 쓰세요. 단일 GPU와 비트 단위로 비교하려면 두 실행 모두 `AMAF_PREFILL=0`으로 설정하고 같은 종류의 GPU를 쓰세요. 트레이스 비교는 [Kaggle 노트북](../../../notebooks/amafloat_kaggle.ipynb)을 참고하세요.

CUDA 파이프라인은 BF16과 `--hz` 가중치, 선택적 `--kvz`를 Llama 계열, Qwen3.5, SenseNova-Loop, LFM3, Muse Glimmer, Gemma 4, Qwen4 MoE에서 지원합니다.

- 💎 **Gemma 4:** 공유 KV 행은 필요할 때 GPU 경계를 넘습니다. `--kvz`를 쓰면 자동 분할이 공유 레이어와 그 KV 원본을 마지막 GPU에 둡니다. 수동 분할도 그렇게 해야 합니다.
- 🔁 **반복 모델**(Nanbeige, SenseNova-Loop 등): `--gpu-layers`에서 물리 레이어를 한 번씩만 세세요. 각 패스는 가중치를 재사용하고 자체 KV 상태를 가집니다. Dory 2.0은 GPU 하나에서만 실행됩니다.
- 🧩 **Qwen4 MoE:** `--expert-vram`과 `--reserve`는 GPU별로 적용됩니다. 각 단계가 자체 전문가와 캐시를 관리합니다.

**추측 디코딩.** 프롬프트 룩업 추측 디코딩은 엔진 실행 파일에서 `--spec`을 쓰세요. 예:

```bash
target/release/amafloat-run --model /path/to/model --gpus 0,1 --hz --spec
```

MTP 가중치가 있는 Qwen3.5와 SenseNova-Loop 모델은 `--mtp`를 쓸 수 있습니다. 호환되는 pre-norm Llama 계열 모델과 Muse Glimmer, Qwen4(GPU 하나)는 `--dflash /path/to/draft`를 쓸 수 있습니다(CUDA 또는 `--backend vulkan`, Metal 불가). 두 초안 방식 모두 첫 GPU를 쓰며 `--kvz`를 꺼야 합니다. Gemma 4에는 전용 드래프트 모델이 있습니다: `--assistant /path/to/gemma-4-E2B-it-assistant` (CUDA, GPU 한 개; BF16 또는 `--hz`). 반복 모델과 MTP는 여러 GPU에서 프롬프트를 토큰 단위로 처리합니다.

다중 GPU 실행은 8비트 가중치, 연산별 프로파일링, `--no-mega`를 지원하지 않습니다.

<details>
<summary><b>기여자용 테스트</b></summary>

CUDA 체크아웃에서 추측 검증과 롤백을 확인하려면 Gemma 4와 반복 모델의 합성 테스트를 실행하세요. 가능하면 CUDA 장치 0과 1을 씁니다. GPU가 하나면 두 단계를 같은 장치에서 실행하므로 출력된 번호를 확인하세요.

```bash
AMAF_PREFILL=0 cargo test --release -p amafloat-engine --lib split_ -- \
  --ignored --nocapture --test-threads=1 --skip split_logits --skip split_qwen4
```

Qwen4 MoE는 `AMAF_TEST_MODEL`을 작은 BF16 체크포인트의 절대 경로로 설정하고 `AMAF_PREFILL=0`과 함께 `cargo test --release -p amafloat-engine --lib split_qwen4 -- --ignored --nocapture`를 실행하세요. 기준 모델은 전문가 오프로드로 GPU 하나에 들어가야 합니다.

</details>

---

# 🗜️ 3부 · 파일 다루기

<a id="codec-commands"></a>

## 📦 코덱 명령

이 명령들은 로컬 파일을 직접 다루며 GPU가 필요 없습니다. `compress`, `decompress`, `check`, `info`는 샤드 디렉터리도 받습니다.

```bash
amafloat analyze model.safetensors
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat info model.amaf
amafloat check model.amaf
amafloat decompress model.amaf restored.safetensors
```

> [!TIP]
> `verify`가 통과할 때까지 원본을 보관하세요.

`verify`는 원본과 비교합니다. `check`는 파일을 디코딩하고 텐서 체크섬이 있으면 확인합니다. CPU GEMV 비교에는 `amafloat bench model.safetensors`를 쓰세요.

다른 모델을 조금 고친 모델이라면 `--base`가 차이만 저장합니다(단일 파일만. 디코딩하려면 기반 모델이 필요):

```bash
amafloat compress --base base.safetensors derived.safetensors derived.amaf
amafloat verify derived.safetensors derived.amaf --base base.safetensors
amafloat decompress derived.amaf restored.safetensors --base base.safetensors
```

<a id="pattern-scan"></a>

## 🔎 패턴 스캔

`amafloat scan`은 `.gguf`, `.safetensors`, `.amaf` 모델에서 무손실 부호화에 쓸 수 있는 구조를 찾고 순 VRAM 절약량을 바이트로 셉니다. 모델은 절대 바꾸지 않습니다.

```bash
amafloat scan model.gguf                  # or .amaf, .safetensors, or a directory of shards
amafloat scan a.gguf b/ --json scan.json  # several models, JSON report
amafloat scan model.gguf --codecs-only    # just the implemented lossless codecs
cargo run --release -p amafloat-cli --features cuda -- scan model.gguf --gpu   # also check on the GPU
```

`--codecs-only`는 통계 탐색 없이 가중치를 부호화하고 디코딩해 절약량을 셉니다. 일반 `scan`은 같은 일을 하면서 미래의 코덱에 쓸 만한 패턴도 찾습니다.

VRAM 기준값은 옆에 있는 `config.json`의 실제 적용되는 `tie_word_embeddings` 설정을 따르며, 기본값은 엔진과 같습니다. 이 메타데이터가 없으면 저장된 각 텐서를 따로 계산합니다. 임베딩과 출력 헤드의 바이트가 같은 것은 별도의 디스크 중복 제거 기회입니다. 같다는 것만으로 VRAM을 공유하는 것은 아닙니다. JSON 보고서는 이 가정을 `detectorConfig.allocationPolicy`에 기록합니다.

| 상태 | 의미 |
| :--- | :--- |
| `encoded` | 모든 텐서를 CPU에서 부호화하고 비트 단위로 디코딩함 |
| `measured` | `--gpu` 사용 시: GPU에서도 디코딩해 비교했고, 드라이버의 여유 메모리 카운터가 최대 1 GiB 표본에서 계산된 절약량의 90 % 이상을 보여 줌 |
| `potential` | 절약량 추정은 있지만 아직 코덱이 없는 구조: 따로 표시하며 VRAM 합계에 더하지 않음 |
| `disk` | 파일 크기만 절약. 예: 동일한 임베딩과 `lm_head` 바이트를 한 번만 저장. 실행 시 공유 여부는 따로 판단 |

> [!NOTE]
> 이것은 연구 도구입니다. 아직 이 코덱들을 추론에 쓰는 런타임은 없고, 더 작은 표현은 디코딩이 더 오래 걸릴 수 있습니다.

### 🧩 VRAM 합계에 포함되는 코덱

| 코덱 | 하는 일 |
| :--- | :--- |
| `shared_dict` | 여러 레이어에서 같은 역할을 하는 F32 텐서의 공통 사전 |
| `block_huffman` | 같은 유형의 텐서가 공유하는 허프만 표 |
| `block_rans` | 가중치 그룹마다 문맥을 두는 범위 비대칭 수 체계(rANS) |
| `lo_given_hi` | `.amaf` BF16 텐서의 압축되지 않은 하위 바이트에서 상위 다섯 비트. 표는 상위 바이트로 선택 |

### 🔭 가능성으로 보고되는 패턴

| 패턴 | 찾는 것 |
| :--- | :--- |
| `row_formula` | 다른 행이나 열의 짧은 가중합으로 표현되는 행이나 열. 예: GQA 그룹의 두 쿼리 헤드에서 같은 차원. 식을 맞출 때 쓰지 않은 위치에서 측정하고 계수 비용을 뺍니다. 이 때문에 0.6B 모델 스캔에 약 3분이 걸립니다 |
| `head_pair` | 같은 구조를 직접 확인: 그룹 쿼리 어텐션에서 헤드 `2i`와 `2i+1`은 `q_proj`의 행과 `o_proj`의 열이 비슷하므로 행마다 스케일만 저장하고 인덱스는 필요 없음 |
| `prev_layer` | 각 텐서를 한 레이어 아래의 같은 텐서로 예측(`a · previous + b`)하며, 평균으로 예측하는 것보다 더 절약되는 부분만 셉니다. LayerNorm 가중치는 서로를 따라갑니다 |
| `neuron_link` | MLP 행렬을 뉴런 단위로 맞춤(`gate_proj`와 `up_proj`의 행 `i`, `down_proj`의 열 `i`). 각 벡터를 앞서 디코딩한 벡터들로 예측합니다 |

부동소수점 텐서(safetensors와 GGUF), 양자화된 GGUF 텐서, `.amaf` 텐서의 저장 섹션에는 AmaBits의 검출기도 실행하고 텐서끼리 비교합니다(중복, 상관된 쌍, 비슷한 행 묶음). ID와 바이트 수는 AmaBits의 심층 스캔과 일치합니다. `row_formula`는 AmaBits에서 온 것이 아닙니다.

<details>
<summary><b>내부 구조: 코덱 세부 사항과 수치에 포함되는 것</b></summary>

- **`block_huffman`**은 필드마다 여러 크기의 길이 제한 허프만 표와 고정 폭 저장을 비교합니다. Q2_K는 슈퍼블록 최솟값을 스케일과 따로 부호화합니다. Q4_K와 Q5_K는 각 그룹의 스케일과 최솟값에서 구한 영점을 이용해 인접 쌍을 부호화합니다. Q3_K 하위 스케일과 Q6_K 가중치는 나뉜 비트 평면에서 다시 조립해 쌍으로 부호화합니다. 패킹되지 않은 BF16과 F16에서는 상위 바이트의 4비트가 하위 바이트의 표를 고릅니다.
- **TQ1_0의 `block_huffman`:** 0의 개수가 고정된 정준 블록에서는 256개 트릿 전체의 0 위치를 함께 순위로 매깁니다. 0이 84개면 두 블록이 부호 포함 803비트에 스케일이 더해집니다. 각 스트림은 독립적으로 부호화된 FP16 스케일로 시작하고, 이후 스케일은 비트 패턴의 차이로 저장합니다.
- **`block_rans`:** Q4_0, Q5_0, Q8_0, Q4_K, Q5_K에서는 32가중치 그룹마다 첫 극단 코드의 위치를 기록하고, 극단이 없는 그룹은 별도 경우로 둡니다. 그 앞뒤 위치는 서로 다른 분포를 씁니다. Q6_K는 하위 블록 스케일을 씁니다. BF16, F16, I8, FP8에서는 256개 값 그룹을 평균 크기로 분류하고 그 클래스를 스트림에 저장합니다.
- **유형마다 결과 하나.** 두 블록 코덱이 모두 실행되면 스캐너는 둘 다 검증하고 더 작은 것만 셉니다. GPU는 유형마다 선택된 코덱을 디코딩합니다.
- **모든 것을 셉니다.** JSON 지표 `huffmanBytes`와 `ransBytes`에는 표, 오프셋, 정렬, 패딩이 포함됩니다. 스트림 길이는 Q2_K와 Q3_K가 16블록, Q4_K부터 Q6_K까지 32, 나머지 지원 양자화가 128, 스칼라가 2048값입니다. 청크는 최대 32 MiB입니다. 모든 블록 유형이 최대 8 MiB의 디코딩 윈도 하나를 공유하며, 이는 `summary.vramNetBytes`와 `summary.vramNetPct`에 포함됩니다. GPU 표본은 저장 버퍼를 윈도와 따로 측정합니다.
- **두 번 세지 않습니다.** BF16이나 FP16 값만 담은 F32 텐서는 `shared_dict`에서 제외합니다. AmaFloat가 이미 16비트 가중치로 저장하기 때문입니다. 동일한 텐서는 `compress`가 한 번만 저장합니다. 그 밖의 dtype은 건너뜁니다.

</details>

---

# 🛠️ 4부 · 빌드와 문제 해결

<a id="source-builds"></a>

## 🔨 소스 빌드

### 🌋 Vulkan

Rust와 `glslc`를 설치한 뒤 저장소 루트에서 다음 명령을 실행하세요.

```bash
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan --bin amafloat --bin amafloat-run --bin amafloat-serve
target/release/amafloat doctor
```

### ⚡ CUDA 메가커널

CUDA 툴킷과 그 버전을 지원하는 드라이버를 설치하세요. Windows 설정과 [GTX 10xx / P100](older-gpus.md) 전용 빌드를 포함한 [CUDA 빌드 안내](serving.md#2-build)를 참고하세요. CLI와 엔진은 기본 feature로 빌드합니다.

```bash
cargo build --release -p amafloat-cli -p amafloat-engine
target/release/amafloat run ./models/my-model
```

### 🦀 mistral.rs

별도의 [mistral.rs 통합](README.md#mistralrs)은 자체 실행 파일을 씁니다. 통합 워크스페이스 `mistral.rs-amafloat`에서 CUDA는 켜고 Flash Attention은 끈 채 빌드하세요.

```bash
cargo build --release -p mistralrs-cli --bin mistralrs --features cuda
./target/release/mistralrs run --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
./target/release/mistralrs run --cpu --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
```

<a id="troubleshooting"></a>

## 🩹 문제 해결

| 증상 | 해결 |
| :--- | :--- |
| **No matching distribution** | OS와 CPU 아키텍처를 확인하세요. Linux에서는 `ldd --version`이 glibc 버전을 보여 줍니다. 다른 환경이라면 [소스에서 빌드](#source-builds)하세요 |
| **GPU check failed** | `amafloat doctor`를 실행하고 Vulkan 드라이버를 확인하세요. PyPI wheel은 NVIDIA GPU에서도 Vulkan을 씁니다. `--backend`는 설치된 엔진에 포함된 백엔드만 고를 수 있습니다 |
| **메모리 부족** | `amafloat run owner/model --ctx 1024`나 더 작은 모델을 써 보세요. CUDA 빌드라면 [2부](#fit-a-bigger-model)를 보세요 |
| **컨텍스트 가득 참** | `/clear`를 쓰거나 메모리가 허락하면 `--ctx`를 늘리세요. 같은 플래그가 `serve`와 `benchmark`에서도 작동합니다 |
| **실행 파일 없음** | 실행 파일 세 개를 한곳에 두세요. pip로 설치했다면 패키지를 설치한 환경을 활성화하세요 |

다른 문제인가요? 전체 출력을 첨부해 [이슈를 열어](https://github.com/AmaLS367/AmaFloat/issues/new/choose) 주세요.

---

⬅️ [개요](README.md) · [🌐 모든 언어](../README.md) · [서버](serving.md) ➡️
