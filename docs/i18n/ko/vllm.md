🌐 [English](../../../docs/vllm.md) · [Русский](../ru/vllm.md) · [简体中文](../zh-CN/vllm.md) · [日本語](../ja/vllm.md) · **한국어** · [Español](../es/vllm.md) · [Português (Brasil)](../pt-BR/vllm.md) · [Français](../fr/vllm.md) · [Deutsch](../de/vllm.md) · [Italiano](../it/vllm.md) · [Türkçe](../tr/vllm.md)

[개요](README.md) · [명령줄](cli.md) · [서버](serving.md) · [디퓨전](diffusion.md) · [ComfyUI](comfyui.md) · [구형 GPU](older-gpus.md) · [숨은 양자화](hidden-quantization.md) · [임의 비트 폭과 8비트](varbit-and-8bit.md) · [모델 벤치마크](model-benchmarks.md) · [커뮤니티 벤치마크](community-benchmarks.md)

> 이 문서는 번역본입니다. [영어 원문](../../vllm.md)과 다르면 원문이 맞습니다.

---

# ⚡ vLLM에서 AmaFloat 모델 사용하기

`amafloat-torch`는 [vLLM](https://github.com/vllm-project/vllm) 플러그인입니다. vLLM이 `.amaf` 모델을 그대로 읽습니다.
출력은 BF16 모델과 비트 단위로 같습니다.

- 🚀 [시작](#start)
- 🎛️ [두 가지 모드](#modes)
- 📊 [수치 읽는 법](#numbers)
- ⚙️ [작동 방식](#how)
- ⚠️ [제한 사항](#limitations)

<a id="start"></a>

## 🚀 시작

```bash
pip install vllm amafloat-torch
vllm serve AmaLS367/Qwen3-0.6B-AmaFloat
```

vLLM이 플러그인을 스스로 찾으므로 플래그가 필요 없습니다. Python에서는 다음과 같습니다.

```python
from vllm import LLM

llm = LLM("AmaLS367/Qwen3-0.6B-AmaFloat")
print(llm.generate("The capital of France is")[0].outputs[0].text)
```

<a id="modes"></a>

## 🎛️ 두 가지 모드

| | 기본 | `--quantization amafloat` |
|---|---|---|
| VRAM의 가중치 | BF16, 로딩할 때 한 번 디코딩 | 압축 상태, 사용할 때마다 디코딩 |
| 출력 | BF16과 같음 | BF16과 같음 |
| 속도 | BF16과 같음 | 더 낮음. 정도는 GPU, 모델, 배치에 따라 다름 |
| VRAM | BF16과 같음 | 선형 레이어가 약 70% 차지 |
| 쓰는 때 | 모델이 들어갈 때 | BF16이 들어가지 않을 때 |

`--quantization amafloat`는 일반 BF16 / FP16 모델에도 작동합니다. `--load-format amafloat`는 옆에 `.safetensors`,
`.bin`, `.pt` 파일이 있어도 `.amaf` 파일을 읽습니다. 이 플래그가 없으면 그 파일들을 사용합니다.

<a id="numbers"></a>

## 📊 수치 읽는 법

RTX 3050 Laptop 4 GB, vLLM 0.36.0(`torch.compile`, CUDA graphs), greedy, 요청당 새 토큰 128개, 총 tok/s,
모드별 1회 실행. Qwen3-0.6B:

| | BF16 | `.amaf`, 기본 | | `--quantization amafloat` | |
|---|---:|---:|---:|---:|---:|
| VRAM의 모델, GiB | 1.12 | 1.12 | | **0.90** | −20% |
| 요청 1개 | 121.1 | 120.6 | ×1.00 | 50.1 | ×0.41 |
| 요청 4개 | 434.1 | 429.5 | ×0.99 | 188.9 | ×0.44 |
| 요청 16개 | 1510.2 | 1493.5 | ×0.99 | 706.8 | ×0.47 |
| 요청 32개 | 2368.4 | 2342.4 | ×0.99 | 1249.2 | ×0.53 |
| 첫 토큰, 851토큰 프롬프트, ms | 96.7 | 97.6 | | 112.2 | |

- **같은 출력:** 프롬프트 6개 × 토큰 64개의 토큰과 로그 확률이 두 모드 모두 BF16과 동일합니다.
- **속도:** 기본 모드는 로딩이 끝나면 BF16 모델 그대로입니다. 1%는 단일 실행의 편차 범위입니다. 압축 모드는 스텝마다
  모든 가중치를 한 번 디코딩합니다. 그 비용은 GPU에 따라 다르며, 이 비율은 작은 카드 한 장의 결과입니다.
- **메모리:** 압축된 레이어는 BF16의 70%를 차지합니다. 임베딩은 BF16으로 남는데, 이렇게 작은 모델에서는 전체에서
  큰 부분이라 합계는 덜 줄어듭니다.

**BF16이 들어가지 않을 때:** LFM3-1.7B는 같은 4 GB 카드에서 BF16으로는 시작할 때 메모리가 부족합니다. 압축하면 2.58 GiB이고
요청 1 / 2 / 4개에서 18.5 / 35.0 / 69.2 tok/s입니다. vLLM 0.36.0은 KV 캐시 크기를 정할 때 1 GiB를 비워 두는데, 여기서는
너무 많습니다. 이 실행의 설정은 다음과 같습니다.

```bash
vllm serve ./lfm3-1.7b-amaf --quantization amafloat --enforce-eager --no-enable-extensible-kv-cache \
  --gpu-memory-utilization 0.95 --max-model-len 1024 --max-num-seqs 4 --max-num-batched-tokens 1024
```

<a id="how"></a>

## ⚙️ 작동 방식

플러그인은 vLLM의 등록 함수만 사용하며, vLLM 자체는 패치하지 않습니다.

- **기본:** 모델 로더가 `.amaf` 파일을 디코딩해 원래 텐서를 vLLM에 넘기므로, vLLM은 평소처럼 융합하고 샤딩합니다.
  그 뒤로는 일반 모델입니다.
- **`--quantization amafloat`:** 레이어가 완성되는 즉시 GPU용으로 압축하고, 한 번 디코딩해 원본과 비교합니다. 압축되지 않은
  레이어는 한 번에 하나뿐이므로 BF16 모델 전체가 들어갈 필요가 없습니다. 사용할 때마다 레이어를 모든 레이어가 공유하는
  버퍼 하나에 디코딩하고, 그 위에서 vLLM 자체의 행렬 곱이 실행됩니다.

<a id="limitations"></a>

## ⚠️ 제한 사항

- vLLM 0.36.0, NVIDIA GPU 한 장에서 테스트했습니다. 텐서 병렬, LoRA, sleep mode, 가중치 다시 로드는 테스트하지 않았습니다.
- `--quantization amafloat`에서는 임베딩, 그와 묶인 출력 헤드, MoE 모델의 전문가가 BF16으로 남습니다. 따라서
  Qwen4-35B-A3B 같은 MoE 모델은 거의 절약되지 않습니다. 이런 모델에는 [`amafloat-serve`](serving.md)를 사용하세요.
- 이미 양자화된 모델(FP8, GPTQ, AWQ)의 `.amaf` 파일은 vLLM의 해당 방식으로 로딩하도록 되어 있으나 테스트하지 않았습니다.
