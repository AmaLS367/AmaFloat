🌐 [English](../../../docs/big-models-laptop.md#qwen4) · [Русский](../ru/qwen4-laptop.md) · [简体中文](../zh-CN/qwen4-laptop.md) · [日本語](../ja/qwen4-laptop.md) · **한국어** · [Español](../es/qwen4-laptop.md) · [Português (Brasil)](../pt-BR/qwen4-laptop.md) · [Français](../fr/qwen4-laptop.md) · [Deutsch](../de/qwen4-laptop.md) · [Italiano](../it/qwen4-laptop.md) · [Türkçe](../tr/qwen4-laptop.md)

[개요](README.md) · [명령줄](cli.md) · [서버](serving.md) · [디퓨전](diffusion.md) · [ComfyUI](comfyui.md) · [구형 GPU](older-gpus.md) · [숨은 양자화](hidden-quantization.md) · [임의 비트 폭과 8비트](varbit-and-8bit.md) · [모델 벤치마크](model-benchmarks.md) · [커뮤니티 벤치마크](community-benchmarks.md)

> 이 문서는 번역본입니다. [영어 원문](../../big-models-laptop.md#qwen4)과 다르면 원문이 맞습니다.

---

# 💻 4 GB 노트북에서 Qwen4-35B-A3B

[결과](#results) · [실행하기](#run-it) · [내부 동작](#under-the-hood) · [빨라진 이유](#what-made-it-faster) · [제한 사항](#limitations)

35B mixture-of-experts 모델(**BF16으로 114 GB**)이 **RTX 3050 4 GB**와 **RAM 16 GB** 노트북에서 **초당 약 7 토큰**으로 디코딩합니다. 양자화하지 않으며 모든 가중치는 BF16 값을 그대로 유지합니다. VRAM과 RAM에 들어가지 않는 부분은 모델이 실행되는 동안 SSD에서 읽습니다.

> [!NOTE]
> 이 모드는 라우팅된 전문가를 NVMe SSD에서 스트리밍합니다. 소스에서의 CUDA 빌드와 NVIDIA GPU 1개가 필요합니다. 모든 전문가를 담을 호스트 RAM이 있다면 대신 [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram)를 사용하세요. 훨씬 빠릅니다.

<a id="results"></a>

## 📊 결과

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="RTX 3050 4 GB 노트북에서 각 최적화 후의 Qwen4-35B-A3B 디코딩 속도: 초당 3.85에서 7.07 토큰" width="900">
</picture>

RTX 3050 Laptop 4 GB(PCIe 4.0 x8), Intel Core i5-11400H, RAM 16 GB, Kingston NV3 1 TB NVMe, Linux. `.amaf` 가중치와 `--hz`, 컨텍스트 1024, 전문가용 RAM 8000 MiB와 VRAM 400 MiB.

| 단계 | 디코딩, tok/s |
| :--- | ---: |
| 전문가를 SSD에서 RAM으로 읽고 GPU가 PCIe로 읽음 | 3.85 |
| + 다음 레이어의 전문가를 추측해 미리 읽기 | 4.32 |
| + 자주 쓰는 전문가를 DMA로 VRAM에 복사 | 6.1–6.3 |
| + 추측한 복사는 대기열에 하나만 | 6.6 |
| + 레이어당 8개 대신 6개 추측 | **7.07** |

**수치 읽는 법**

- 🎯 **모든 단계에서 출력 텍스트가 같습니다.** 배치, 추측, 복사 순서는 바이트가 *언제* 도착하는지만 바꿉니다.
- 🏆 **7.07은 가장 좋았던 실행입니다**(27 토큰 프롬프트 뒤 127 토큰). 노트북을 덜 뜨겁게 하는 대기 중 절전을 켜면 약 6.7을 예상하세요.
- ⏳ **시작:** 로드 34 s. 27 토큰 프롬프트는 첫 버전에서 6.1 s 걸렸습니다.
- 📚 **긴 프롬프트:** 3878 토큰은 17.6 s(220 tok/s), 10477 토큰은 55 s(190 tok/s, 컨텍스트 10752, 전문가용 RAM 6000 MiB와 VRAM 104 MiB)에 읽습니다.
- 📦 **디스크:** `.amaf` 체크포인트 72 GiB와 44.8 GB 전문가 파일(약 100 s에 걸쳐 한 번만 기록).

<a id="run-it"></a>

## 🚀 실행하기

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # 선택된 설정과 명령 표시
python3 scripts/run_qwen4.py               # 대화형 채팅
```

[`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py)는 여유 VRAM과 RAM을 확인해, 전문가가 들어가지 않으면 SSD 모드를 고르고, 두 캐시의 크기를 정하며, 바이너리가 없으면 빌드합니다. 이 노트북에서는 4096 토큰 컨텍스트와 `--kvz`, 전문가용 RAM 8448 MiB와 VRAM 320 MiB를 선택합니다. 위 속도는 런처 설정이 아니라 아래 수동 설정으로 측정했습니다:

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> 먼저 브라우저와 GPU를 쓰는 다른 프로그램을 닫으세요. 엔진은 전문가 캐시 외에 약 3.3 GB의 VRAM이 필요하며, RAM을 1 GB 비울 때마다 전문가를 약 230개 더 담을 수 있습니다.

<a id="under-the-hood"></a>

## ⚙️ 내부 동작

### 애초에 어떻게 들어가는가

모델은 40개 레이어이며, 30개는 Gated DeltaNet(고정 크기 순환 상태), 10개는 QSA 희소 어텐션을 씁니다. 레이어마다 전문가가 256개 있고, 토큰 하나는 **레이어당 8개만** 사용합니다. 10240개 중 320개, 약 1.4 GB입니다. 그래서 모든 토큰에 필요한 부분은 GPU 가까이에 두고 전문가는 필요할 때 옮깁니다.

| 데이터 | 크기 | 위치 |
| :--- | ---: | :--- |
| 공유 가중치, 순환 상태, 버퍼, CUDA 컨텍스트 | ~2.6 GB | VRAM |
| 출력 헤드(`lm_head`) | ~0.7 GB | VRAM |
| 어텐션 레이어 10개의 KV 캐시 | < 0.1 GB | VRAM |
| 가장 자주 쓰는 전문가 약 90개 | 400 MiB | VRAM |
| 그다음 전문가 약 1800개(18 %) | 8000 MiB | 페이지 잠금 RAM |
| 전체 전문가 10240개 | 44.8 GB | SSD(전문가 파일) |
| 토큰 임베딩, n-gram 테이블(약 40 GB) | 필요한 행만 | 체크포인트에서 읽음 |

### 더 작은 전문가: `--hz`

각 전문가 행렬을, BF16 가중치의 상위 부분(부호, 지수, 가수 상위 비트)을 Huffman 부호화한 것과 그대로 저장한 하위 비트로 나눕니다. GPU는 행렬-벡터 곱 안에서 이를 디코딩합니다. 무손실이며 전문가를 BF16 크기의 **73 %** 로 줄여, SSD에서 읽는 양과 PCIe로 보내는 양이 줄어듭니다.

### 전문가 파일

처음 사용할 때 전문가를 GPU가 읽는 레이아웃 그대로 별도 파일에 한 번 기록하며, 각 전문가는 4096바이트 경계에 놓입니다. 하나를 불러오는 것은 `O_DIRECT` 읽기 한 번으로, OS 페이지 캐시를 거치지 않고 페이지 잠금 슬롯에 바로 들어갑니다. 파일은 체크포인트와 레이아웃에 묶이며, 각 전문가는 처음 읽을 때 CRC-32로 검사합니다.

### 멈춰서 물어보는 하나의 커널

토큰 전체가 하나의 상주 CUDA 커널에서 실행됩니다. 레이어의 라우터가 돌기 전에는 어떤 전문가가 필요한지 알 수 없으므로, 커널은 매핑된 호스트 메모리의 메일박스로 CPU와 통신합니다:

```mermaid
sequenceDiagram
    participant G as GPU 커널
    participant C as CPU
    participant S as SSD
    G->>G: 레이어 라우터 실행, 전문가 8개 선택
    G->>C: 메일박스: 이 8개와 다음 레이어 추측
    C->>S: RAM에 없는 것 읽기
    C->>G: VRAM으로 DMA 후 주소 8개 응답
    C-->>S: 그동안 추측한 것 읽기
    G->>G: 전문가 계산 후 다음 레이어로
```

커널이 실행 중일 때 슬롯이 다시 채워질 수 있으므로, 커널은 전문가 가중치를 L1 캐시를 거치지 않고 읽으며, 슬롯을 읽는 스텝 안에서는 그 슬롯을 재사용하지 않습니다.

### 두 개의 캐시, 하나의 규칙

RAM 슬롯과 VRAM 슬롯 모두 **가장 많이 쓰이고 최근 사용에 더 큰 가중치를 둔** 전문가를 유지합니다(토큰당 0.98 감쇠). 대화는 같은 전문가를 계속 고르므로 캐시가 빨리 데워집니다.

### 다음 레이어 추측

레이어가 전문가를 고른 직후, 커널은 현재의 은닉 상태(이 레이어 전문가를 더하기 전)로 **다음 레이어의 라우터**를 실행합니다(MIT 라이선스 프로젝트 moepath의 아이디어). GPU가 계산하는 동안 CPU가 그 전문가들을 읽기 시작합니다.

추측은 시간에만 영향을 줍니다. 무엇을 계산할지는 실제 라우터가 정하며, 틀린 추측은 헛된 읽기일 뿐입니다. 필요한 읽기가 항상 추측보다 먼저이고, 아직 시작하지 않은 추측 읽기는 취소됩니다. 8개 중 6개만 추측하는 이유도 이것입니다. 가능성이 가장 낮은 것은 자주 틀리고, 맞는 것에 쓸 SSD와 PCIe 시간을 빼앗습니다.

### n-gram 임베딩과 토큰 임베딩

Qwen4는 2번 레이어에 해시된 2-gram과 3-gram 조회를 더합니다. 약 40 GB 테이블에서 토큰당 16행입니다. 테이블은 통째로 불러오지 않습니다. CPU가 매핑된 체크포인트에서 그 16행을 읽고, 해당 행이 든 `.amaf` 블록만 디코딩합니다. 토큰 임베딩도 토큰당 한 행씩 같은 방식이며(`AMAF_Q4_EMBED_HOST=1`), VRAM을 거의 1 GB 비워 줍니다.

### 긴 프롬프트

64 토큰 이상의 프롬프트는 레이어별로 처리합니다. 수천 개의 토큰(한 패스)이 한 레이어를 모두 지난 뒤 다음 레이어가 시작되므로, 각 전문가를 토큰마다가 아니라 패스마다 한 번 읽습니다. 그동안 전문가 캐시의 VRAM과, 더 긴 프롬프트에서는 `lm_head`의 VRAM도 버퍼에 빌려주고 나중에 돌려받습니다.

### 노트북을 시원하게

기다리는 동안 어느 쪽도 최대 전력으로 헛돌지 않습니다. 커널은 10 µs마다, CPU 스레드는 20 µs마다 메일박스를 확인합니다(`AMAF_Q4_SSD_NAP`). 한 비교에서 CPU는 19 W에서 16–17.5 W로, 72에서 63–68 °C로, GPU는 36 W에서 33–35 W로 낮아졌고 속도 손실은 0–3 %였습니다.

<a id="what-made-it-faster"></a>

## 🔬 빨라진 이유

4.3 tok/s일 때의 한계는 SSD가 아니라 GPU가 PCIe로 RAM의 전문가를 읽는 속도(약 8 GB/s)였습니다. DMA 복사는 12.4 GB/s에 이르고 필요한 레이어보다 앞서 진행할 수 있어, 작은 VRAM 캐시가 크게 도움이 됩니다. 7 tok/s에서 토큰 하나는 약 141 ms이며, **SSD 대기 67 ms, 복사 대기 36 ms**, 나머지는 계산입니다.

| 시도한 것 | 결과 |
| :--- | :--- |
| 레이어당 4 / 6 / 8 / 12 / 16개 추측 | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| 모든 커널 배리어에서 스핀 대신 슬립 | 속도 같음, 1.3 W 감소 |
| 다른 캐시 교체 규칙(LRU, 다른 감쇠) | SSD 읽기 차이 약 10 % 이내 |
| 전문가를 더 압축 | `--hz`가 이미 쓰는 것 이상의 구조는 찾지 못함 |

<a id="limitations"></a>

## ⚠️ 제한 사항

- 🔒 **CUDA, GPU 1개.** Vulkan, Metal, `--gpus`, `--expert-cache`와는 사용할 수 없습니다.
- 🚫 **추측 디코딩 없음:** 전문가가 SSD에 있으면 `--spec`과 `--dflash`가 동작하지 않습니다.
- 🔍 **정확성:** 스트리밍은 `qwen4-tiny`와 합성 모델에서 메모리 내 실행과 비트 단위로 비교했습니다. 35B 실행 자체의 logits는 기준값과 비교하지 않았습니다.
- 📝 **배치 처리한 프롬프트**는 스트리밍 여부와 관계없이 토큰별 처리와 logits가 약간 다릅니다. 두 실행을 비교하려면 같은 `AMAF_PREFILL_T` 또는 `AMAF_PREFILL=0`을 지정하세요.
- 🌡️ **SSD 속도가 중요합니다.** 뜨거워지면 느려지는 드라이브는 디코딩을 늦춥니다.

## 🎛️ 설정

| 변수 | 기본값 | 의미 |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | 꺼짐 | 전문가 파일. 처음 사용할 때 기록 |
| `AMAF_Q4_SSD_RAM` | 6144 | 전문가용 페이지 잠금 RAM(MiB) |
| `AMAF_Q4_SSD_VRAM` | 0 | 전문가용 VRAM(MiB) |
| `AMAF_Q4_EMBED_HOST` | 0 | 토큰 임베딩을 체크포인트에 둠 |
| `AMAF_Q4_HEAD_HOST` | 0 | `lm_head`를 RAM에 둠: VRAM 약 0.7 GB 절약, 더 느림 |
| `AMAF_Q4_SSD_GUESS` | 1 | 다음 레이어 전문가 미리 읽기 |
| `AMAF_Q4_SSD_GUESS_K` | 6 | 추측할 개수 |
| `AMAF_Q4_SSD_THREADS` | 4 | 읽기 스레드 수 |
| `AMAF_Q4_SSD_NAP` | 20 | CPU 폴링 간격(µs). 0은 스핀 |
| `AMAF_Q4_PROFILE` | 꺼짐 | 연산별 시간 출력 |

## 📐 측정 방법

- ⏱️ **디코딩 속도**는 프롬프트 이후 greedy 디코딩이며, 한 대의 머신, `--hz`, 컨텍스트 1024입니다. 처음 두 단계는 뒤의 세 단계보다 이전 빌드로 측정했습니다.
- 🔁 **실행 간 편차**는 몇 퍼센트이며, 그 정도 차이는 결과로 보지 않습니다.
- 🌡️ 실행 전에 노트북을 식혔습니다.

## 🔁 재현

```bash
AMAF_Q4_SSD_GUESS=0 ...            # 추측 없음(첫 단계, AMAF_Q4_SSD_VRAM=0과 함께)
AMAF_Q4_SSD_VRAM=0 ...             # 전문가를 PCIe로 읽음
AMAF_Q4_SSD_GUESS_K=8 ...          # 8개 모두 추측
```

이것들을 [실행하기](#run-it)의 명령 앞에 붙이고 `--max-tokens 128`을 추가하세요. 차트는 `python3 scripts/render_benchmarks.py`가 [`assets/benchmarks.json`](../../assets/benchmarks.json)에서 그립니다.
