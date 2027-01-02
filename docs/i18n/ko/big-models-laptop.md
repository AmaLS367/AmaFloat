🌐 [English](../../../docs/big-models-laptop.md) · [Русский](../ru/big-models-laptop.md) · [简体中文](../zh-CN/big-models-laptop.md) · [日本語](../ja/big-models-laptop.md) · **한국어** · [Español](../es/big-models-laptop.md) · [Português (Brasil)](../pt-BR/big-models-laptop.md) · [Français](../fr/big-models-laptop.md) · [Deutsch](../de/big-models-laptop.md) · [Italiano](../it/big-models-laptop.md) · [Türkçe](../tr/big-models-laptop.md)

[개요](README.md) · [명령줄](cli.md) · [서버](serving.md) · [디퓨전](diffusion.md) · [ComfyUI](comfyui.md) · [구형 GPU](older-gpus.md) · [숨은 양자화](hidden-quantization.md) · [임의 비트 폭과 8비트](varbit-and-8bit.md) · [모델 벤치마크](model-benchmarks.md) · [커뮤니티 벤치마크](community-benchmarks.md)

> 이 문서는 번역본입니다. [영어 원문](../../big-models-laptop.md)과 다르면 원문이 맞습니다.

---

# 💻 4 GB 노트북에서 큰 모델 돌리기

그래픽 카드보다 몇 배나 큰 모델을 **양자화 없이** 평범한 노트북 한 대에서 실행합니다.
**VRAM 4 GB의 RTX 3050, RAM 16 GB, NVMe SSD**입니다. AmaFloat는 가중치를 무손실 압축으로 보관하고,
들어가지 않는 부분은 모델이 도는 동안 SSD에서 읽습니다.

| 모델 | 원본 BF16 가중치 | AmaFloat의 디스크 크기 | 노트북 결과 |
| :--- | ---: | ---: | :--- |
| 🎬 [**MiniMax H3 pruned**](#minimax-h3): 소리 있는 영상 | 91.7 GB ¹ | 63.5 GB | **5초 클립에 약 11분** |
| 💬 [**Qwen4-35B-A3B**](#qwen4): 텍스트 | 114 GB | 76.3 GB ² | **초당 약 7토큰** |

<sub>¹ 영상 모델 40.2 GB와 텍스트 인코더 51.5 GB. ² 그 외에 첫 실행 때 쓰는 44.8 GB 전문가 파일.</sub>

> [!TIP]
> 둘 다 Linux와 NVMe SSD가 필요합니다. 노트북을 단단한 곳에 놓고 전원을 연결하면 부담이 덜합니다.

<a id="minimax-h3"></a>

## 🎬 MiniMax H3: 소리 있는 영상

[결과](#h3-results) · [실행](#h3-run) · [어떻게 들어가나](#h3-how) · [제한 사항](#h3-limitations)

[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)는 영상과 사운드트랙을 함께 만듭니다. 여기서는
[Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3)의 **가지치기 버전**과 4스텝 **turbo LoRA**를 ComfyUI에서 씁니다.
프롬프트, 영상 모델, VAE가 모두 노트북에서 클릭 한 번으로 실행됩니다.

<img src="../../assets/h3-laptop-fox.webp" alt="클립의 여섯 프레임: 밤의 눈 덮인 숲에서 붉은 여우가 새해 불꽃놀이를 바라본다" width="900">

<a id="h3-results"></a>

### 📊 결과

960×544, 24 fps 124프레임, 소리 포함. *Run*을 누른 때부터 MP4가 완성될 때까지:

| 단계 | 시간 |
| :--- | ---: |
| 모델 로딩, 프롬프트 읽기(32B 텍스트 인코더) | 21 s |
| 생성, 약 130 s씩 4스텝 | 8 min 38 s |
| 영상과 소리 디코딩, MP4 쓰기 | 2 min 3 s |
| **클립 전체** | **11 min 2 s** |

최대 VRAM: **3554 MiB**(카드의 모든 것 포함). RAM: 최대 8.4 GiB(시스템 파일 캐시 제외).

**수치 읽는 법**

- 🎯 **아무것도 양자화하지 않았습니다.** 영상 모델과 텍스트 인코더의 모든 레이어는 실행 전에 정확한 BF16 값으로 복원됩니다.
- ⚡ **turbo LoRA 덕분에 쓸 만해집니다.** 없으면 20스텝만 50분이 걸렸습니다. 8스텝에서는 클립이 21분 걸렸고,
  같은 프롬프트와 시드에서 4스텝과 차이를 보지 못했습니다.
- 🔁 **반복됩니다.** 두 번째 장면은 10 min 51 s였습니다.

<a id="h3-run"></a>

### 🚀 실행

약 75 GB의 빈 디스크, 최신 ComfyUI, `amafloat-torch` **0.4.1 이상**의
[AmaFloat 노드](comfyui.md#-install)가 필요합니다.

**1. 파일을 내려받아** ComfyUI의 `models` 폴더에 넣습니다.

| 파일 | 폴더 | 크기 |
| :--- | :--- | ---: |
| [minimax_h3_fl2va_pruned_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Pruned-AmaFloat) | `diffusion_models` | 27.9 GB |
| [qwen3vl_32b_minimax_h3_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Text-Encoder-AmaFloat) | `text_encoders` | 35.6 GB |
| [minimax_h3_video_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 5.2 GB |
| [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 0.6 GB |
| [minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/loras) | `loras` | 2.0 GB |

LoRA 이름에 *8step*이 있지만 제작자는 4스텝에도 권장합니다.

**2. 워크플로를 엽니다.** [`minimax-h3-4gb-laptop.json`](../../../comfyui/workflows/minimax-h3-4gb-laptop.json)을 ComfyUI
캔버스로 끌어다 놓습니다. 위 결과는 이 파일로 얻었습니다.

**3. 프롬프트를 쓰고**(노드 *Prompt, size and length*) **Run**을 누릅니다. 소리도 묘사하세요.

> [!IMPORTANT]
> **먼저 라이선스를 확인하세요.** MiniMax H3 라이선스는 유럽 연합, 영국, 대한민국, 미국에서의 사용을 허용 범위에 포함하지
> 않으며, 가중치와 그것으로 만든 영상 모두에 해당합니다.

<a id="h3-how"></a>

### ⚙️ 어떻게 들어가나

- 💾 **가중치는 SSD에 남습니다.** 매 스텝에서 레이어를 시스템 파일 캐시를 거치지 않고 몇 개 앞서 읽어, 압축된 채 GPU로
  보내고 실행 직전에 거기서 디코딩합니다.
- 🧠 **빈 RAM은 캐시로 씁니다.** 들어가는 만큼의 레이어가 스텝 사이에 RAM에 남습니다. 캐시는 VAE가 시작하기 전에 반환합니다.
- 📖 **텍스트 인코더는 프롬프트당 한 번 읽습니다.** 토큰 표는 RAM에 남고, 프롬프트에 필요한 행만 찾습니다.
- 🎨 **LoRA는 RAM에서 레이어 옆으로 실행되므로** SSD의 가중치는 바뀌지 않습니다.

모두 자동입니다. 가중치가 빈 RAM에 들어가지 않으면 노드가 SSD로 전환합니다.

<a id="h3-limitations"></a>

### ⚠️ 제한 사항

- 🐧 **Linux 전용.** 다른 시스템에서는 가중치가 RAM에 들어가야 합니다.
- 🏃 **4스텝의 빠른 움직임**은 걷는 여우의 발처럼 거친 입자가 보일 수 있습니다.
- 🔈 **소리가 작을 수 있습니다.** 모델 자체의 사운드트랙이며 증폭하지 않았습니다.
- 🔍 **정확성:** 가중치는 비트 단위로 정확합니다. 완성된 영상은 여기에 들어가지 않는 BF16 실행과 비교하지 않았습니다.
- 🌡️ **GPU는 87 °C에 도달**하며 35 W 전력 제한에 걸립니다. 이 실행에서는 스텝 동안 CPU를 반 코어로 제한해 같은 GPU
  클록에서 약 15 °C 낮게 유지했습니다.

<a id="qwen4"></a>

## 💬 Qwen4-35B-A3B: 텍스트

[결과](#results) · [실행](#run-it) · [내부 동작](#under-the-hood) · [무엇이 빠르게 했나](#what-made-it-faster) · [제한 사항](#limitations)

**BF16으로 114 GB**인 35B mixture-of-experts 모델이 **RTX 3050 4 GB**와 **RAM 16 GB** 노트북에서
**초당 약 7토큰**으로 디코딩합니다. 양자화 없이 모든 가중치가 BF16 값을 유지합니다. VRAM과 RAM에 들어가지 않는 것은
모델이 도는 동안 SSD에서 읽습니다.

> [!NOTE]
> 이 모드는 라우팅된 전문가를 NVMe SSD에서 스트리밍합니다. 소스에서 CUDA 빌드와 NVIDIA GPU 한 장이 필요합니다. 모든
> 전문가가 들어갈 RAM이 있다면 대신 [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram)를 쓰세요. 훨씬 빠릅니다.

<a id="results"></a>

### 📊 결과

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="RTX 3050 4 GB 노트북에서 최적화를 거칠 때마다의 Qwen4-35B-A3B 디코딩 속도: 초당 3.85에서 7.07토큰" width="900">
</picture>

RTX 3050 Laptop 4 GB(PCIe 4.0 x8), Intel Core i5-11400H, RAM 16 GB, Kingston NV3 1 TB NVMe, Linux.
`.amaf` 가중치와 `--hz`, 컨텍스트 1024, 전문가용 RAM 8000 MiB와 VRAM 400 MiB.

| 단계 | 디코딩, tok/s |
| :--- | ---: |
| 전문가를 SSD에서 RAM으로 읽고 GPU가 PCIe로 읽음 | 3.85 |
| + 다음 레이어의 전문가를 예측해 미리 읽기 | 4.32 |
| + 자주 쓰는 전문가를 DMA로 VRAM에 복사 | 6.1–6.3 |
| + 예측 복사를 한 번에 하나만 대기열에 | 6.6 |
| + 레이어당 예측을 8개 대신 6개 | **7.07** |

**수치 읽는 법**

- 🎯 **모든 단계에서 같은 텍스트입니다.** 배치, 예측, 복사 순서는 바이트가 *언제* 도착하는지만 바꿉니다.
- 🏆 **7.07은 최고 실행입니다**(27토큰 프롬프트 뒤 127토큰). 노트북을 식히는 유휴 휴식을 넣으면 약 6.7을 기대하세요.
- ⏳ **시작:** 로딩 34 s. 첫 버전에서 27토큰 프롬프트는 6.1 s 걸렸습니다.
- 📚 **긴 프롬프트:** 3730토큰을 12.6 s(296 tok/s), 10,480토큰을 28.6 s(366 tok/s, 컨텍스트 11264, 전문가용 RAM 6000 MiB와
  VRAM 104 MiB)에 읽습니다.
- 🧠 **32K 컨텍스트:** `--ctx 32768`이면 런처가 KV 캐시를 RAM에 둡니다(`--kv-host`). 13,207토큰을 43 s, 31,677토큰을
  112 s에 읽고, 생성 속도는 약 6.6 tok/s입니다(각 1회 측정, `--kvz`, 전문가용 RAM 8500 MiB와 VRAM 320 MiB).
- 📦 **디스크:** `.amaf` 체크포인트 72 GiB와 약 100 s 동안 한 번 쓰는 44.8 GB 전문가 파일.

<a id="run-it"></a>

### 🚀 실행

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # shows the chosen settings and the command
python3 scripts/run_qwen4.py               # interactive chat
```

[`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py)는 빈 VRAM과 RAM을 확인하고, 전문가가 들어가지 않으면 SSD 모드를
고르며, 두 캐시 크기를 정하고, 바이너리가 없으면 빌드합니다. 이 노트북에서는 `--kvz`와 4096토큰 컨텍스트, 전문가용 RAM
8448 MiB와 VRAM 320 MiB를 고릅니다. 위 속도는 런처가 아니라 아래 수동 설정으로 측정했습니다.

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> 먼저 브라우저 등 GPU 프로그램을 닫으세요. 엔진은 전문가 캐시 전에 약 3.3 GB의 VRAM이 필요하고, RAM 1 GB를 비울 때마다
> 전문가가 약 230개 더 들어갑니다.

<a id="under-the-hood"></a>

### ⚙️ 내부 동작

#### 애초에 왜 들어가나

모델은 40개 레이어입니다. 30개는 Gated DeltaNet(고정 크기 순환 상태), 10개는 QSA 희소 어텐션을 씁니다. 각 레이어에는
전문가가 256개 있고, 토큰 하나는 **레이어당 8개만** 씁니다. 10240개 중 320개, 약 1.4 GB입니다. 그래서 모든 토큰에 필요한
부분은 GPU 가까이에 두고, 전문가는 필요할 때 옮깁니다.

| 데이터 | 크기 | 위치 |
| :--- | ---: | :--- |
| 공유 가중치, 순환 상태, 버퍼, CUDA 컨텍스트 | ~2.6 GB | VRAM |
| 출력 헤드(`lm_head`) | ~0.7 GB | VRAM |
| 어텐션 레이어 10개의 KV 캐시 | < 0.1 GB | VRAM |
| 가장 자주 쓰는 약 90개 전문가 | 400 MiB | VRAM |
| 그다음 약 1800개 전문가(18 %) | 8000 MiB | 페이지 잠금 RAM |
| 전문가 10240개 전체 | 44.8 GB | SSD(전문가 파일) |
| 토큰 임베딩, n-gram 테이블(~40 GB) | 행만 | 체크포인트에서 읽음 |

#### 더 작은 전문가: `--hz`

각 전문가 행렬은 BF16 가중치의 상위 부분(부호, 지수, 가수 상위 비트)을 Huffman 부호화하고, 하위 비트는 그대로
저장합니다. GPU는 행렬-벡터 곱 안에서 이를 디코딩합니다. 무손실이며 전문가를 BF16 크기의 **73 %**로 줄여, SSD에서
읽는 양과 PCIe로 보내는 양이 줄어듭니다.

#### 전문가 파일

처음 사용할 때 전문가를 GPU가 읽는 배치 그대로, 각각 4096바이트 오프셋에 별도 파일로 한 번 씁니다. 하나를 읽는 것은
`O_DIRECT` 읽기 한 번으로, 운영체제 페이지 캐시 없이 페이지 잠금 슬롯에 바로 들어갑니다. 파일은 체크포인트와 배치에
묶여 있고, 각 전문가는 처음 읽을 때 CRC-32로 검사합니다.

#### 멈추고 묻는 커널 하나

토큰 전체가 상주 CUDA 커널 하나에서 처리됩니다. 레이어의 라우터가 돌기 전에는 어떤 전문가가 필요한지 알 수 없으므로,
커널은 매핑된 호스트 메모리의 우편함으로 CPU와 대화합니다.

```mermaid
sequenceDiagram
    participant G as GPU kernel
    participant C as CPU
    participant S as SSD
    G->>G: run the layer's router, pick 8 experts
    G->>C: mailbox: these 8, and my guess for the next layer
    C->>S: read the ones missing from RAM
    C->>G: DMA into VRAM, then answer with 8 addresses
    C-->>S: meanwhile read the guessed ones
    G->>G: compute the experts, go to the next layer
```

커널이 실행 중에도 슬롯이 다시 채워질 수 있어서, 커널은 전문가 가중치를 L1 캐시를 거치지 않고 읽으며, 슬롯은 그것을 읽는
스텝 안에서는 재사용되지 않습니다.

#### 캐시 두 개, 규칙 하나

RAM 슬롯과 VRAM 슬롯 모두 **가장 많이 쓰이며 최근 사용에 가중치를 더 둔** 전문가를 유지합니다(토큰당 0.98 감쇠).
대화는 같은 전문가를 계속 고르므로 캐시가 빨리 데워집니다.

#### 다음 레이어 예측

레이어가 전문가를 고른 직후, 커널은 지금의 은닉 상태(이 레이어 전문가 출력을 더하기 전)로 **다음 레이어의 라우터**를
실행합니다(MIT 라이선스 프로젝트 moepath에서 가져온 아이디어). GPU가 아직 계산하는 동안 CPU가 그 전문가들을 읽기
시작합니다.

예측은 타이밍에만 영향을 줍니다. 무엇을 계산할지는 실제 라우터가 정하고, 틀린 예측은 헛읽기일 뿐입니다. 필요한 읽기가
항상 예측보다 먼저이며, 아직 시작하지 않은 예측은 취소됩니다. 8개 중 6개만 예측하는 이유도 같습니다. 가능성이 가장 낮은
것은 자주 틀리고 맞는 것의 SSD와 PCIe 시간을 빼앗습니다.

#### n-gram 임베딩과 토큰 임베딩

Qwen4는 2번 레이어에 해시된 2-gram, 3-gram 조회를 더합니다. 약 40 GB 테이블에서 토큰당 16행입니다. 테이블은 절대 통째로
올리지 않습니다. CPU는 매핑된 체크포인트에서 16행을 읽고, 그것이 있는 `.amaf` 블록만 디코딩합니다. 토큰 임베딩도
토큰당 한 행씩 같은 방식이며(`AMAF_Q4_EMBED_HOST=1`), VRAM 약 1 GB가 비워집니다.

#### 긴 프롬프트

64토큰 이상의 프롬프트는 레이어 단위로 처리합니다. 수천 토큰(한 패스)이 한 레이어를 지난 뒤 다음 레이어가 시작하므로,
각 전문가는 토큰마다가 아니라 패스마다 한 번 읽습니다. 그동안 전문가 캐시의 VRAM(더 긴 프롬프트는 `lm_head`의 것도)을
버퍼에 빌려주고 나중에 돌려받습니다.

#### 노트북을 시원하게 유지하기

기다리는 동안 어느 쪽도 전력으로 헛돌지 않습니다. 커널은 10 µs마다, CPU 스레드는 20 µs마다 우편함을
확인합니다(`AMAF_Q4_SSD_NAP`). 한 비교에서 CPU는 19에서 16–17.5 W, 72에서 63–68 °C로, GPU는 36에서 33–35 W로
내려갔고, 속도는 0–3 % 손해였습니다.

<a id="what-made-it-faster"></a>

### 🔬 무엇이 빠르게 했나

4.3 tok/s일 때의 한계는 SSD가 아니라 GPU가 RAM의 전문가를 PCIe로 읽는 것(약 8 GB/s)이었습니다. DMA 복사는 12.4 GB/s에
이르고 필요한 레이어보다 먼저 달릴 수 있어서, 작은 VRAM 캐시가 크게 도움이 됩니다. 7 tok/s에서 토큰 하나는 약 141 ms로,
**SSD 대기 67 ms, 복사 대기 36 ms**, 나머지가 계산입니다.

| 시도한 것 | 결과 |
| :--- | :--- |
| 레이어당 4 / 6 / 8 / 12 / 16개 예측 | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| 모든 커널 배리어에서 헛도는 대신 잠자기 | 속도 동일, 1.3 W 감소 |
| 다른 캐시 축출 규칙(LRU, 다른 감쇠) | SSD 읽기량 차이 약 10 % 이내 |
| 전문가를 더 압축 | `--hz`가 이미 쓰는 것 외의 구조는 찾지 못함 |

<a id="limitations"></a>

### ⚠️ 제한 사항

- 🔒 **CUDA, GPU 한 장.** Vulkan, Metal, `--gpus`, `--expert-cache`에서는 쓸 수 없습니다.
- 🚫 **추측 디코딩 없음:** 전문가가 SSD에 있으면 `--spec`과 `--dflash`는 작동하지 않습니다.
- 🔍 **정확성:** 스트리밍은 `qwen4-tiny`와 합성 모델에서 메모리 내 실행과 비트 단위로 비교했습니다. 35B 실행 자체의
  logits는 기준 구현과 비교하지 않았습니다.
- 📝 **묶음 처리한 프롬프트**는 스트리밍 여부와 상관없이 토큰별 처리와 logits가 약간 다릅니다. 두 실행을 비교하려면 같은
  `AMAF_PREFILL_T` 또는 `AMAF_PREFILL=0`을 지정하세요.
- 🌡️ **SSD 속도가 중요합니다.** 뜨거워지면 속도를 낮추는 드라이브는 디코딩을 느리게 합니다.

### 🎛️ 설정

| 변수 | 기본값 | 의미 |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | 꺼짐 | 전문가 파일. 처음 사용할 때 기록 |
| `AMAF_Q4_SSD_RAM` | 6144 | 전문가용 페이지 잠금 RAM(MiB) |
| `AMAF_Q4_SSD_VRAM` | 0 | 전문가용 VRAM(MiB) |
| `AMAF_Q4_CPU` | 0 | GPU와 함께 전문가를 계산하는 CPU 스레드 수(예: 6). `--hz`와 `AMAF_Q4_SSD_VRAM` 필요. AVX2를 지원하는 x86-64, AVX-512 VBMI에서는 훨씬 빠름 |
| `AMAF_Q4_EMBED_HOST` | 0 | 토큰 임베딩을 체크포인트에 남김 |
| `AMAF_Q4_HEAD_HOST` | 0 | `lm_head`를 RAM에 둠: VRAM 약 0.7 GB 절약, 더 느림 |
| `AMAF_Q4_SSD_GUESS` | 1 | 다음 레이어의 전문가를 미리 읽기 |
| `AMAF_Q4_SSD_GUESS_K` | 6 | 예측 개수 |
| `AMAF_Q4_SSD_THREADS` | 8 | 읽기 스레드 수. 각 스레드는 전문가의 한 조각씩 읽음 |
| `AMAF_Q4_SSD_PIECE` | 256 | 한 번에 읽는 전문가의 KiB |
| `AMAF_Q4_SSD_PEEK` | 1 | 1: `AMAF_Q4_CPU` 사용 시 SSD 읽기를 기다리는 동안 아직 도착하지 않은 전문가를 뺀 상태로 다음 레이어의 전문가를 다시 예측(정확도가 더 높음). `--kvz`와는 함께 쓸 수 없음. 0: 끔 |
| `AMAF_Q4_SSD_REUSE_ROUTE` | 1 | SSD 요청의 전문가 ID와 가중치를 재사용. 0이면 MoE up에서 다시 계산 |
| `AMAF_Q4_SSD_NAP` | 20 | CPU 폴링 간격(µs). 0은 헛돌기 |
| `AMAF_Q4_PROFILE` | 꺼짐 | 연산별 시간 출력 |

CUDA GPU에서 두 라우팅 경로를 비교하려면
`cargo test --release -p amafloat-engine --test ssd_experts_cuda -- --nocapture`를 실행하세요.
이 테스트는 logits를 메모리 내 모델과 비트 단위로 비교합니다. `guess 1`과 같은 캐시 크기에서 `reuse 0`과 `reuse 1`
실행을 비교하세요. 노트북 모델의 디코딩 시간을 재려면 위 명령에서 두 설정을 번갈아 쓰고
`--ignore-eos --max-tokens 128`을 붙입니다. 별도 실행에서 `AMAF_Q4_PROFILE=1`로 `moe.ssd`와 `moe.up`을 함께 확인하세요.

### 📐 측정 방법

- ⏱️ **디코딩 속도**는 프롬프트 뒤의 greedy 디코딩이며, 컴퓨터 한 대, `--hz`, 컨텍스트 1024입니다. 처음 두 단계는
  마지막 세 단계보다 이른 빌드로 측정했습니다.
- 🔁 **실행 간 편차**는 몇 %이며, 그 정도 차이는 결과가 아닙니다.
- 🌡️ 실행 전에 노트북을 식혔습니다.

### 🔁 재현

```bash
AMAF_Q4_SSD_GUESS=0 ...            # no guessing (first stage, with AMAF_Q4_SSD_VRAM=0)
AMAF_Q4_SSD_VRAM=0 ...             # experts read over PCIe
AMAF_Q4_SSD_GUESS_K=8 ...          # guess all 8
```

이것을 [실행](#run-it)의 명령 앞에 붙이고 `--max-tokens 128`을 더하세요. 차트는
`python3 scripts/render_benchmarks.py`가 [`assets/benchmarks.json`](../../assets/benchmarks.json)에서 그립니다.
