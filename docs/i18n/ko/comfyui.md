🌐 [English](../../../comfyui/README.md) · [Русский](../ru/comfyui.md) · [简体中文](../zh-CN/comfyui.md) · [日本語](../ja/comfyui.md) · **한국어** · [Español](../es/comfyui.md) · [Português (Brasil)](../pt-BR/comfyui.md) · [Français](../fr/comfyui.md) · [Deutsch](../de/comfyui.md) · [Italiano](../it/comfyui.md) · [Türkçe](../tr/comfyui.md)

[개요](README.md) · [명령줄](cli.md) · [서버](serving.md) · [디퓨전](diffusion.md) · **ComfyUI** · [구형 GPU](older-gpus.md) · [숨은 양자화](hidden-quantization.md) · [임의 비트 폭과 8비트](varbit-and-8bit.md) · [모델 벤치마크](model-benchmarks.md) · [커뮤니티 벤치마크](community-benchmarks.md)

> 이 페이지는 번역본입니다. [영어 원문](../../../comfyui/README.md)과 내용이 다르면 원문이 우선합니다.

---

# 🧩 ComfyUI용 AmaFloat 노드

**같은 이미지를 더 적은 VRAM으로.** AmaFloat는 디퓨전 모델의 큰 레이어를 GPU에 압축해 두고 실행 직전에 하나씩 디코딩합니다. 압축은 무손실입니다. 아무것도 양자화하지 않으며 결과는 원본 모델과 **픽셀 단위로** 일치합니다.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/compress.webp" alt="Load Checkpoint와 KSampler 사이에 AmaFloat Compress Model 노드가 있는 ComfyUI 워크플로와 생성된 여우 그림" width="900">

**시작:** [설치](#-install) · [첫 워크플로](#-first-workflow) · [저장하고 다시 로드](#-save-once-load-compressed)

**조정:** [절약되는 양](#-what-you-save) · [설정](#-settings) · [LoRA](#-lora) · [한계](#-limitations) · [문제 해결](#-troubleshooting)

> [!TIP]
> **한 줄 요약:** 모델 로더와 샘플러 사이에 **AmaFloat Compress Model**을 넣으세요. **BF16** 모델이 가장 큰 이득을 봅니다. 가중치의 약 3분의 1입니다.

<a id="-install"></a>

## 📦 설치

**ComfyUI 폴더에서** 명령 하나만 실행하세요. Rust도, CUDA 툴킷도, 컴파일할 것도 없습니다.

**Linux**(수동 설치한 Windows도 활성화된 환경 안에서: `python3 -` 대신 `python -`)

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

**Windows 포터블**, `run_nvidia_gpu.bat`가 있는 폴더에서:

```bat
curl.exe -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | .\python_embeded\python.exe -
```

ComfyUI를 다시 시작하면 노드가 **AmaFloat** 카테고리에 있습니다. 업데이트하려면 같은 명령을 다시 실행하세요.

설치 프로그램은 ComfyUI와 그 Python(`.venv`, `venv`, `python_embeded` 또는 활성 환경)을 찾아 미리 빌드된 `amafloat-torch` wheel을 추가하고, 노드를 `custom_nodes/ComfyUI-AmaFloat`에 복사하고, 출력이 비트 단위로 동일한지 여러분의 GPU에서 확인합니다. ComfyUI의 PyTorch는 건드리지 않습니다.

> [!IMPORTANT]
> 드라이버 550 이상의 NVIDIA GPU, Windows 또는 Linux x86-64(glibc 2.28+)가 필요합니다. GTX 10xx: 아직 Pascal을 지원하는 PyTorch 빌드(CUDA 12.6)로 쓰세요. 해당 카드에서는 아직 테스트하지 않았습니다.
> AMD GPU: 실험적 지원. ROCm용 PyTorch와 `amafloat-torch` 0.4.0 이상이 필요합니다. 디코더는 처음 사용할 때 카드에 맞게 컴파일됩니다. RX 7900 XTX에서 테스트했고(비트 일치), [한 사용자가](https://github.com/AmaLS367/AmaFloat/blob/master/docs/community-benchmarks.md#comfyui-results) RX 9070 XT에서도 확인했습니다(동일한 이미지). 다른 카드는 [#45](https://github.com/AmaLS367/AmaFloat/issues/45)에 알려 주세요.
>

<details>
<summary><b>문제가 생겼을 때</b></summary>

| 메시지 | 해결 |
| :--- | :--- |
| *ComfyUI not found* | 마지막 `-` 뒤에 `--comfyui /path/to/ComfyUI`를 추가하세요. |
| *no Python with PyTorch found* | 먼저 ComfyUI의 환경을 활성화하거나 `--python /path/to/python`을 추가하세요. |
| Windows에서 *the package install failed* | ComfyUI를 닫고 명령을 다시 실행하세요. |
| *the GPU check failed* | NVIDIA 드라이버를 업데이트하세요. |
| ComfyUI 로그의 `IMPORT FAILED` | 그 위 로그 줄에 실행할 명령이 정확히 나와 있습니다. |

</details>

<details>
<summary><b>소스에서 빌드</b></summary>

Rust와 `nvcc`(CUDA 12 또는 13)가 필요합니다:

```bash
cd AmaFloat/crates/amafloat-torch
uvx "maturin>=1.7,<2" build --release --out dist
python3 ../../comfyui/install.py --comfyui /path/to/ComfyUI --wheel dist/amafloat_torch-*.whl
```

</details>

재현 가능한 설치나 벤치마크에는 선택한 태그나 커밋의 전체 체크아웃과, 같은 소스(또는 일치하는 릴리스)에서 명시적으로 골라 검증한 wheel을 쓰세요. 체크아웃 커밋과 wheel의 버전, SHA-256을 따로 기록하세요. 체크아웃의 설치 프로그램을 명시적 경로로 실행하세요. 예:

```bash
python3 /path/to/AmaFloat/comfyui/install.py --comfyui /path/to/ComfyUI --python /path/to/python --wheel /path/to/amafloat_torch-0.4.1-cp39-abi3-manylinux_2_28_x86_64.whl
```

그러면 설치 프로그램이 GitHub에서 받지 않고 옆에 있는 노드 파일을 복사합니다. 파이프로 실행하는 설치 프로그램의 URL만 고정해서는 노드가 고정되지 않습니다. 네트워크 폴백은 여전히 master에서 내려받습니다; `--wheel`을 쓰면 네트워크 폴백이 master에서, 그렇지 않으면 배포된 wheel용 노드를 내려받습니다. `--wheel`이 없으면 요구 사항은 정확한 wheel이 아니라 패키지의 최소 버전만 지정합니다. 벤치마크 결과를 비교하기 전에 설치된 패키지 버전과 노드 파일을 확인하세요.

<a id="-first-workflow"></a>

## 🚀 첫 워크플로

**1. 노드를 찾습니다.** 캔버스의 빈 곳을 두 번 클릭하고 `AmaFloat`를 입력하세요.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/search.webp" alt="AmaFloat 노드 세 개가 보이는 ComfyUI 노드 검색" width="800">

**2. 연결합니다.** *Load Checkpoint*나 *Load Diffusion Model*(`weight_dtype`은 `default`)의 `MODEL` 출력을 **AmaFloat Compress Model**을 거쳐 샘플러로 연결하세요. CLIP과 VAE는 맨 위 그림처럼 원래 연결 그대로 둡니다.

**3. Run을 누릅니다.** 첫 실행은 CPU에서 가중치를 부호화하며 GB당 몇 초 걸립니다. 그러면 ComfyUI 콘솔에 절약량이 나옵니다:

```text
AmaFloat: 280 layers, 1639 -> 1435 MiB
```

**정말 같은 이미지인가요?** 같은 시드와 설정, Stable Diffusion 1.5, AmaFloat 사용 여부 비교:

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/identical.webp" alt="원본 그림, AmaFloat 그림, 그리고 둘의 차이. 차이는 검은색으로 모든 픽셀이 0" width="900">

<a id="-save-once-load-compressed"></a>

## 💾 한 번 저장하고 압축된 채 로드

다음에는 부호화를 건너뛰고 디스크에도 더 작은 파일을 두세요. 이것을 한 번 실행합니다:

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/save.webp" alt="나란히 이어진 Load Checkpoint, AmaFloat Compress Model, AmaFloat Save Compressed Model" width="900">

`models/diffusion_models/<filename>.amaf.safetensors`가 만들어집니다. 그다음부터는 원래 로더 대신 **AmaFloat Load Compressed Model**을 쓰세요. 전체 크기 가중치가 RAM이나 VRAM에 통째로 풀리는 일은 없습니다.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/load.webp" alt="AmaFloat Load Compressed Model이 KSampler에 연결되고 CLIP과 VAE는 Load Checkpoint에서 오는 워크플로" width="900">

> [!NOTE]
> 이 파일에는 디퓨전 모델만 있습니다. CLIP과 VAE는 여전히 각자의 로더에서, 또는 위처럼 원본 체크포인트에서 가져옵니다. 새 파일이 목록에 없으면 `R`을 눌러 노드를 새로 고치세요.

<details>
<summary><b>ComfyUI나 GPU 없이 압축하기</b></summary>

[`amafloat` 명령줄](https://github.com/AmaLS367/AmaFloat/blob/master/docs/cli.md)은 같은 로더가 읽는 `.amaf` 파일을 만듭니다:

```bash
pip install amafloat
amafloat compress model.safetensors models/diffusion_models/model.amaf
```

로더가 이런 파일을 GPU용으로 다시 부호화하므로 `.amaf.safetensors`보다 로드가 오래 걸립니다. 체크포인트는 diffusers가 아니라 ComfyUI의 키 구조여야 합니다.

</details>

**텍스트 인코더**용 로더도 있습니다: **AmaFloat Load Compressed CLIP**(`amafloat-torch` 0.4.1 필요)은 `models/text_encoders`의 `.amaf.safetensors` 파일을 읽습니다. 지금까지 MiniMax H3의 인코더로 테스트했습니다.

> [!TIP]
> **4 GB 노트북에서 소리 있는 영상:** MiniMax H3와 32B 텍스트 인코더, [바로 쓰는 워크플로](https://github.com/AmaLS367/AmaFloat/blob/master/docs/big-models-laptop.md#minimax-h3).

> [!TIP]
> **준비된 파일 써 보기:** [Wan2.1 T2V 1.3B](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat), 2.84 GB 대신 1.95 GB. `models/diffusion_models/`에 넣으세요.

<a id="-what-you-save"></a>

## 📊 절약되는 양

모델 종류가 아니라 체크포인트 형식에 달려 있습니다:

| 파일 속 가중치 | 일반적인 절약 | |
| :--- | ---: | :--- |
| **BF16** | **약 31 %** | ✅ 가장 좋은 경우: Wan2.1, MOSS Image, BF16으로 나온 최근 모델 대부분 |
| **FP16** | 약 12 % | 🟡 작은 이득: Stable Diffusion 1.5와 다른 오래된 체크포인트 |
| BF16이나 FP16 값을 담은 **F32** | 약 45 %부터 | ✅ 자동 감지 |
| ComfyUI의 `int8_tensorwise` 형식 **int8** | 약 11 % | 🟡 양자화 위에 추가로 압축(`amafloat-torch` 0.3.0) |
| FP8, GGUF, NF4 | 없음 | ❌ 이미 양자화됨, 지원하지 않음 |

4 GB RTX 3050 Laptop GPU에서 측정:

| | Wan2.1 1.3B, **BF16** | Stable Diffusion 1.5, **FP16** |
| :--- | ---: | ---: |
| VRAM의 모델 가중치 | 2704 → **1922 MiB** | 1639 → **1435 MiB** ¹ |
| 최대 VRAM | 3370 → **2474 MiB** | 2934 → **2710 MiB** |
| 시간 | 스텝당 +2.4 % | 이미지당 6.0 → 6.9 s |
| 출력 | ✅ 잠재 표현 동일 | ✅ 픽셀 동일, 시드 6개 중 6개 |

<sub>¹ 디코딩 버퍼 제외(Wan2.1 수치에는 포함). Wan2.1: 480×320, 17프레임. SD 1.5: 512×512, 20스텝, 모델이 로드된 뒤의 실행.</sub>

**수치 읽는 법**

- 💾 **BF16에서 가장 효과가 큽니다:** 4 GB 카드에서 900 MiB 가까이 줄어 더 긴 클립이나 더 높은 해상도의 여유가 생깁니다.
- 🟡 **FP16은 짜낼 것이 적습니다.** 값이 비트를 더 많이 쓰므로 무손실 부호기가 없앨 것이 적습니다. SD 1.5에서는 약 220 MiB를 비우는 대신 이미지당 1초쯤 더 기다립니다. 모델이 이미 들어간다면 AmaFloat는 필요 없습니다.
- ⏱️ **작고 빠른 스텝일수록 디코딩이 더 드러납니다.** 스텝당 작업은 큰 스텝과 같은데 그것을 숨길 계산이 적기 때문입니다.

더 많은 벤치마크와 작동 원리: [디퓨전 가이드](https://github.com/AmaLS367/AmaFloat/blob/master/docs/diffusion.md).

<a id="-settings"></a>

## 🎛️ 설정

| 설정 | 기본값 | 하는 일 |
| :--- | :--- | :--- |
| `budget_mb` | `0` | 디코딩된 채 두는 레이어를 위한 추가 VRAM(MiB). 디코딩 시간이 들지 않습니다. |
| `reserve_mb` | `1024` | `budget_mb = -1`일 때: VAE와 다른 작업을 위해 비워 둘 VRAM. |
| `host_streaming` | `auto` | 압축된 가중치를 RAM에 두고 GPU로 스트리밍합니다. `auto`는 가중치 크기만 봅니다. 큰 영상에서 콘솔이 모델이 들어가지 않을 것 같다고 경고하면 `on`으로 설정하세요. |
| `min_numel` | `65536` | 값이 이보다 적은 가중치는 그대로 둡니다. 바꿀 필요 없습니다. |

**어떤 `budget_mb`?**

| 원하는 것 | 설정값 |
| :--- | :--- |
| 💾 가장 적은 VRAM | `0` |
| ⚖️ 조금 더 빠르게 | 예를 들어 `768`: Wan2.1이 스텝당 +2.4 %에서 +1.0 %로 줄어듦 |
| 🏎️ 남는 만큼 모두 쓰기 | `-1`: 첫 스텝 뒤에 측정하고 `reserve_mb`를 뺌 |

모델이 이미 들어갈 때만 예산을 올리세요. 최대 VRAM도 함께 늘어납니다. 어떤 값에서도 이미지는 동일합니다.

**모델이 VRAM보다 큰가요?** `host_streaming`을 `auto`로 두세요. 압축된 모델이 들어가지 않으면 매 스텝 레이어를 RAM에서 스트리밍합니다. 모든 것이 PCIe 버스를 지나므로 느리지만 실행됩니다. `on`은 이 모드를 강제하고 `off`는 가중치를 VRAM에 둡니다. Linux에서 여유 RAM에도 들어가지 않으면 매 단계 SSD에서 읽습니다(`amafloat-torch` 0.4.1). 이 모드는 ComfyUI를 `--disable-pinned-memory`로 실행하지 않는 한 압축된 가중치를 RAM에 고정합니다(그 옵션을 쓰면 RAM은 줄고 스트리밍은 느려짐).

메모리 관리는 여전히 ComfyUI가 합니다. 텍스트 인코더나 VAE 자리가 필요하면 압축된 가중치가 GPU에서 내려갑니다. 사용하지 않는 모델은 자리를 내줍니다. LoRA가 병합된 가중치는 여유 RAM이 충분하면 다음 실행까지 RAM에서 대기합니다.

<a id="-lora"></a>

## 🎨 LoRA

LoRA는 AmaFloat 노드 **뒤에서** 로드하세요. 여러 개를 이어 조합할 수 있습니다:

```text
AmaFloat Compress Model  →  AmaFloat LoRA  →  AmaFloat LoRA  →  KSampler
```

**AmaFloat LoRA**(`amafloat-torch` 0.3.0 필요)는 LoRA도 압축해 둡니다:

| 설정 | 기본값 | 하는 일 |
| :--- | :--- | :--- |
| `strength` | `1.0` | *Load LoRA*와 같음. |
| `keep` | `ram` | 쓰지 않는 동안 LoRA가 기다리는 곳. `vram`: 다시 켤 때 업로드가 필요 없음. |
| `precision` | `exact` | `bf16`은 메모리를 줄이려고 FP16과 F32 LoRA를 반올림합니다. |

- 쓰지 않는 LoRA는 VRAM을 차지하지 않습니다. 최근에 쓴 것은 모델당 최대 2 GiB까지 RAM에 압축된 채 남습니다.
- 일반 LoRA는 매 스텝 레이어에 병합되지 않고 레이어 옆에서 실행됩니다. Wan2.1 1.3B에 랭크 128 LoRA를 쓴 작은 테스트에서 1.29 s 대신 1.05 s가 걸렸습니다. 이때 LoRA는 VRAM에 있습니다: 313 MB, `bf16`이면 251 MB.
- 병합된 가중치를 반올림하는 *Load LoRA*와 그림이 조금 다를 수 있습니다. DoRA, LoHa, LoKr는 정확히 같은 그림이 나옵니다.
- 텍스트 인코더는 바꾸지 않습니다. LoRA에 그 부분이 있으면 *Load LoRA*를 쓰세요.

ComfyUI 자체의 **Load LoRA (Model Only)**도 작동하며 둘을 섞을 수 있습니다:

- 각 레이어를 디코딩할 때 병합됩니다. 처음 몇 단계 동안 병합된 가중치가 백그라운드에서 압축된 뒤 VRAM의 원본을 대체합니다. 그 단계들은 느리고 이후에는 디코딩만 합니다. 원본 가중치는 RAM에서 대기하므로 LoRA를 자유롭게 바꿀 수 있습니다. 여유 RAM이 부족하면 매 단계 병합합니다.
- 압축 모델은 LoRA를 추가하기 **전에** 저장하세요. *AmaFloat Save Compressed Model*은 기본 가중치만 저장하며 LoRA가 적용된 모델은 거부합니다.
- 실험적인 *Load LoRA (Bypass, Model Only)*는 가중치 행렬 전체를 대상으로 하는 어댑터에서 작동합니다. 합쳐진 QKV 가중치의 일부를 대상으로 하는 것은 표준 로더를 쓰세요.

> [!TIP]
> **어느 쪽이 빠를까요?** 영상 한두 개라면 **AmaFloat LoRA** 노드, 같은 LoRA로 오래 작업한다면 *Load LoRA*입니다. MiniMax H3 int8 + 8스텝 LoRA, RX 7900 XTX(864x480, 124프레임), [#45](https://github.com/AmaLS367/AmaFloat/issues/45) 측정: AmaFloat LoRA는 모든 실행에서 스텝당 12.1초, *Load LoRA*는 첫 실행 13.1초, 두 번째 11.5초(AmaFloat 없이 11.3초).

<a id="-limitations"></a>

## ⚠️ 한계

- Windows와 Linux의 NVIDIA GPU. ROCm을 통한 AMD GPU는 실험적 지원입니다.
- BF16, FP16, 그런 값을 담은 F32, 또는 ComfyUI의 `int8_tensorwise` 형식 int8 체크포인트. 다른 양자화 파일은 지원하지 않습니다.
- `--disable-dynamic-vram`을 쓰면 일부 GPU에서 ComfyUI가 BF16 체크포인트를 로드할 때 FP16으로 바꿔 절약 대부분이 사라집니다. 그때는 `--bf16-unet`으로 시작하세요.
- 가중치의 형태를 바꾸거나 공유 가중치를 따로 고치는 LoRA나 패치는 쓸 수 없습니다.
- 압축된 레이어에는 `torch.compile`을 쓸 수 없습니다.

<a id="-troubleshooting"></a>

## 🩹 문제 해결

| 증상 | 해결 |
| :--- | :--- |
| 검색에 AmaFloat 노드가 없음 | ComfyUI를 다시 시작하세요. 그래도 없으면 콘솔에서 `AmaFloat`를 찾으세요. 메시지에 실행할 명령이 있습니다. |
| *the model has no compressible weights* | 체크포인트가 양자화되었거나(FP8, GGUF 등) `weight_dtype`이 `default`가 아닙니다. |
| 저장할 때 *the model is not compressed* | 저장 노드 앞에 **AmaFloat Compress Model**을 넣으세요. |
| VRAM이 거의 줄지 않음 | 체크포인트가 BF16이고 `budget_mb`가 `0`인지 확인하세요. |
| 그래도 메모리 부족 | `host_streaming`을 `on`으로 하고 해상도나 프레임 수를 낮추세요. |

다른 문제인가요? ComfyUI 콘솔 출력을 첨부해 [이슈를 열어](https://github.com/AmaLS367/AmaFloat/issues/new/choose) 주세요.

---

⬅️ [디퓨전](diffusion.md) · [🌐 모든 언어](../README.md) · [구형 GPU](older-gpus.md) ➡️
