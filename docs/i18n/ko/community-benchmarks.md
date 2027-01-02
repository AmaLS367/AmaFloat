🌐 [English](../../../docs/community-benchmarks.md) · [Русский](../ru/community-benchmarks.md) · [简体中文](../zh-CN/community-benchmarks.md) · [日本語](../ja/community-benchmarks.md) · **한국어** · [Español](../es/community-benchmarks.md) · [Português (Brasil)](../pt-BR/community-benchmarks.md) · [Français](../fr/community-benchmarks.md) · [Deutsch](../de/community-benchmarks.md) · [Italiano](../it/community-benchmarks.md) · [Türkçe](../tr/community-benchmarks.md)

[개요](README.md) · [명령줄](cli.md) · [서버](serving.md) · [디퓨전](diffusion.md) · [ComfyUI](comfyui.md) · [구형 GPU](older-gpus.md) · [숨은 양자화](hidden-quantization.md) · [임의 비트 폭과 8비트](varbit-and-8bit.md) · [모델 벤치마크](model-benchmarks.md) · **커뮤니티 벤치마크**

> 이 페이지는 번역본입니다. [영어 원문](../../community-benchmarks.md)과 내용이 다르면 원문이 우선합니다.

---

# 🌍 커뮤니티 벤치마크

커뮤니티 측정과 메인테이너의 기준 실행입니다. [ComfyUI 보고](#comfyui-results)를 제외하고, 독립 결과는 모두 [`scripts/benchmark.py`](../../../scripts/benchmark.py)와 전체 JSON이 첨부된 [벤치마크 이슈](https://github.com/AmaLS367/AmaFloat/issues/new?template=benchmark.yml)에서 나옵니다. 메인테이너가 정리한 실행: [model-benchmarks.md](model-benchmarks.md).

[결과](#results) · [RTX 5080 차트](#rtx-5080-4b-9b) · [GPU 표](#gpu-results) · [CPU와 코덱](#cpu-results) · [ComfyUI](#comfyui-results) · [제출](#submissions) · [실행 방법](#run-it) · [옵션](#options) · [측정 방법](#what-is-measured)

> [!TIP]
> **내 컴퓨터 측정하기:** `python3 scripts/benchmark.py`를 실행하고(명령 하나, GPU 또는 CPU만으로도 가능) 출력된 링크로 제출하세요. [실행 방법](#run-it)을 참고하세요.

---

<a id="results"></a>

# 📊 결과

<a id="rtx-5080-4b-9b"></a>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="RTX 5080 16 GB 커뮤니티 벤치마크: Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B, Qwen3.5-9B의 총 VRAM과 디코딩 속도, BF16 대 AmaFloat --hz" width="900">
</picture>

- **VRAM에 들어가는 4B–7B 모델(RTX 5080 16 GB):** `--hz`는 디코딩을 **+16.8% ~ +27.2%** 높이고(`Qwen3-4B` +21.0%, `Gemma 4 E4B` +16.8%, `Mistral-7B-v0.2` +27.2%) VRAM을 **2.0–3.7 GiB** 절약합니다.
- **16 GB 카드의 8B–9B 모델:** Windows WDDM에서 BF16 가중치와 KV 캐시는 호스트 RAM으로 넘칩니다(`2.6–5.3 tok/s`). `--hz`는 모든 것을 VRAM에 두고 **70.6–79.4 tok/s**를 냅니다(**×15.0 ~ ×27.1** 빠름).
- **16 GB에서 19 GB 모델:** `SenseNova-Loop-9B`는 BF16으로 로드되지 않지만(메모리 부족) `--hz`로 **41.4 tok/s**로 실행됩니다([#11](#11-nvidia-geforce-rtx-5080)).
- **초소형 0.6B 모델과 CPU:** `Qwen3-0.6B`에서는 빠르거나 ALU가 약한 GPU에서 커널과 허프만의 고정 비용이 지배적입니다(기준 RTX 3050 `+15.9%`, RTX 4080 Laptop `+2.0%`, RTX 5080 `−8.3%`, RTX 2050 `−34.8%`). CPU GEMV에서 AmaFloat는 속도(`−69% to −84%`)를 내주고 RAM을 `~31%` 절약합니다. 모든 실행에서 비트 단위로 동일한 `.amaf` 압축을 확인했습니다(BF16 크기의 `66.9–67.7%`; 중복된 `lm_head`를 한 번만 저장하면 `53.6%`).
- **RX 9070 16 GB의 Vulkan:** `--hz`는 `Qwen3-4B`(+4.8%)와 `Qwen3-8B`(+6.0%)에서 BF16보다 약간 빠르면서 VRAM을 2.1–4.4 GiB 덜 쓰고, 초소형 `Qwen3.5-0.8B`에서는 13.5% 느립니다.
- **Apple M3 Max, Metal 엔진의 첫 실제 하드웨어 실행:** BF16과 `--hz`의 logits가 동일합니다. `--hz`는 가중치 메모리를 28–30% 줄이지만 디코딩 속도는 BF16의 35–42%입니다. Metal 커널은 아직 튜닝 전입니다.

<a id="gpu-results"></a>

## 💻 GPU 디코딩(BF16 대 `--hz`)

같은 모델과 GPU의 행끼리만 비교하세요. `×N`은 Windows WDDM에서 BF16이 호스트 RAM으로 넘치고 `--hz`는 VRAM에 남는 실행이고, `OOM`은 BF16이 아예 로드되지 않는 실행입니다.

| GPU | 모델 | BF16 tok/s | `--hz` tok/s | 가속 | VRAM Δ | 로짓 | 실행 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| RTX 5080 16G | Qwen3-0.6B | 520.6 | 477.6 | −8.3% | −149 MiB | 동일 | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| RTX 5080 16G | Qwen3-4B-Instruct-2507 | 108.5 | **131.2** | **+21.0%** | −2080 MiB | 동일 | [#6](#6-nvidia-geforce-rtx-5080) · [#17](https://github.com/AmaLS367/AmaFloat/issues/17) |
| RTX 5080 16G | gemma-4-E4B-it | 83.7 | **97.8** | **+16.8%** | −2142 MiB | 동일 | [#5](#5-nvidia-geforce-rtx-5080) · [#16](https://github.com/AmaLS367/AmaFloat/issues/16) |
| RTX 5080 16G | Mistral-7B-Instruct-v0.2 | 65.7 | **83.6** | **+27.2%** | −3808 MiB | `\|diff\|` ≤ 0.094 | [#7](#7-nvidia-geforce-rtx-5080) · [#18](https://github.com/AmaLS367/AmaFloat/issues/18) |
| RTX 5080 16G | Llama-3.1-8B-Instruct | 5.3 *(넘침)* | **79.4** | **×15.0** | −2838 MiB | `\|diff\|` ≤ 0.109 | [#9](#9-nvidia-geforce-rtx-5080) · [#20](https://github.com/AmaLS367/AmaFloat/issues/20) |
| RTX 5080 16G | Qwen3-8B | 2.6 *(넘침)* | **70.6** | **×27.1** | −2541 MiB | `\|diff\|` ≤ 0.188 | [#8](#8-nvidia-geforce-rtx-5080) · [#19](https://github.com/AmaLS367/AmaFloat/issues/19) |
| RTX 5080 16G | Qwen3.5-9B | 3.0 *(넘침)* | **71.1** | **×23.4** | −2160 MiB | `\|diff\|` ≤ 0.125 | [#4](#4-nvidia-geforce-rtx-5080) · [#15](https://github.com/AmaLS367/AmaFloat/issues/15) |
| RTX 5080 16G | SenseNova-Loop-9B | OOM | **41.4** | — | — | — | [#11](#11-nvidia-geforce-rtx-5080) · [#36](https://github.com/AmaLS367/AmaFloat/issues/36) |
| RTX 4080M 12G | Qwen3-0.6B | 267.1 | **272.4** | +2.0% | −256 MiB | 동일 | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| RX 9070 16G (Vulkan) | Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | −384 MiB | 동일 | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-4B-Instruct-2507 | 69.6 | **72.9** | **+4.8%** | −2190 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | gemma-4-E4B-it | 57.7 | **58.3** | **+1.1%** | −2564 MiB | 동일 | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Llama-3.1-8B-Instruct | 39.2 | **41.4** | **+5.7%** | −4525 MiB | 동일 | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-8B | 38.3 | **40.6** | **+6.0%** | −4517 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| M3 Max 40-core (Metal) | Qwen3-0.6B | 209.1 | 88.1 | −57.9% | −313 MiB *(가중치)* | 동일 | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| M3 Max 40-core (Metal) | Qwen3-8B | 22.8 | 8.1 | −64.7% | −4731 MiB *(가중치)* | 동일 | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |
| RTX 2050 4G | Qwen3-0.6B | 43.9 | 28.6 | −34.8% | −320 MiB | 동일 | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |

<a id="cpu-results"></a>

## 🧮 CPU GEMV와 🗜️ 코덱

제출 14건 모두 비트 단위로 동일한 `.amaf` 검증을 통과했습니다(BF16 크기의 `66.85–67.68%`. 모델별 코덱 속도는 각 제출 참고, Qwen3-0.6B는 중복된 `lm_head`를 한 번만 저장해 `53.57%`). `amafloat bench`는 AVX2+FMA / NEON으로 벡터화한 BF16 GEMV 커널(메모리 병목)과 비교하는 반면, 종단 간 `mistral.rs --cpu`는 BF16과 같은 디코딩 속도로 정상 상태 RAM을 ~46% 줄입니다([README](README.md#cpu-benchmarks)).

| CPU | 모델 | BF16 | AmaFloat | Δ | 코덱(압축 / 검증) | 실행 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| Intel Core i7-3770(8T, AVX2 없음) | Qwen3-0.6B | 79.2 ms (15.1 GB/s) | 448.7 ms (1.8 GB/s) | −82% | 1.11 / 2.15 GB/s | [#1](#1-intel-core-i7-3770) · *ref* |
| Intel Core i7-12650H (16T) | Qwen3-0.6B | 24.2 ms (49.2 GB/s) | 151.4 ms (5.4 GB/s) | −84% | 0.426 / 1.854 GB/s | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |
| AMD Ryzen 7 5700X3D (16T) | Qwen3-0.6B | 33.0 ms (36.1 GB/s) | 172.9 ms (4.8 GB/s) | −80.9% | 1.052 / 1.82 GB/s | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| Intel Core Ultra 9 185H (22T) | Qwen3-0.6B | 96.9 ms (12.3 GB/s) | 466.7 ms (1.76 GB/s) | −79.2% | 0.475 / 0.81 GB/s | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| Apple M3 Max (16T) | Qwen3-0.6B | 34.7 ms (34.4 GB/s) | 113.3 ms (7.27 GB/s) | −69.4% | 1.152 / 5.836 GB/s | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| Apple M3 Max (16T) | Qwen3-8B | 174.2 ms (86.9 GB/s) | 891.2 ms (11.68 GB/s) | −80.5% | 1.61 / 6.516 GB/s | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |

---

<a id="comfyui-results"></a>

## 🎨 ComfyUI 이미지

사용자가 자신의 게시물에 보고한 것으로, `scripts/benchmark.py`로 측정한 것이 아닙니다.

| GPU | 모델 | 파일 | 추정 최대 VRAM ¹ | 이미지당 시간 | 이미지 | 보고 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| RX 9070 XT 16G | MOSS-Image INT8 (OneObsession, `int8_tensorwise`) | 5414 → **4651 MB** (−14.1%) | 12,123 → **7772 MiB** | 32.6 → 31.4 s | 모든 픽셀 동일 | [@LOREbeginning](https://x.com/LOREbeginning/status/2138923196875239474), 2027-01-01 |

<sub>¹ ComfyUI의 `/system_stats`를 0.2초마다 읽은 작성자의 추정치. 880×1184, 25스텝, cfg 2.5, er_sde, 같은 시드, 모델을 내린 상태에서 각 2회.</sub>

- 🎯 **INT8 위에서 무손실:** 756개 텐서를 모두 검증했고, 풀어낸 파일의 SHA-256이 원본과 같습니다. 다른 사람도 파일 크기와
  픽셀 일치를 확인했습니다.
- 💾 **VRAM 차이가 모두 압축 덕분은 아닙니다.** 가중치는 약 730 MiB 줄어듭니다. 나머지는 아마 샘플러를 위해 텍스트 인코더 같은
  유휴 모델이 내려갔기 때문이며, 따로 측정하지 않았습니다.

---

<a id="submissions"></a>

## 📋 컴퓨터별 제출

### 🖥️ NVIDIA GeForce RTX 5080 (16 GB) · AMD Ryzen 7 5700X3D

**기여자:** @watchowski · **GPU:** NVIDIA GeForce RTX 5080(`16303 MiB`, `sm_120`, 드라이버 `621.47`, CUDA `13.5`, `360.00 W`) · **CPU:** AMD Ryzen 7 5700X3D 8-Core Processor(스레드 `16`개) · **RAM / OS:** `31.9 GiB`, Windows 11

<a id="3-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#3 · Qwen3-0.6B</b> — 520.6 → 477.6 tok/s (−8.3%), −149 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #12</summary>

**제출자:** @watchowski, [#12](https://github.com/AmaLS367/AmaFloat/issues/12) · **날짜:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **모델:** Qwen3-0.6B

#### 💻 GPU: 디코딩, BF16 대 `--hz`

400토큰 × 교차 3라운드.

| 방식 | 디코딩, tok/s | VRAM | GEMV 가중치 | 로드 | BF16 대비 로짓 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 520.6 (507.5–527.3) | 7316 MiB (GPU 전체) | 1136.8 MiB | 1.56 s | — |
| `.amaf` → `--hz` | 477.6 (466.6–483.4) | 7167 MiB (GPU 전체) | 840.4 MiB | 2.24 s | 동일 |
| **Δ** | **−8.3%** | **−149 MiB** | | | |

`-dirty` 접미사는 [#13](https://github.com/AmaLS367/AmaFloat/issues/13)에 기록되고 [#14](https://github.com/AmaLS367/AmaFloat/pull/14)에서 병합된 Windows용 `loader.rs` 이식성 수정입니다.

#### 🧮 CPU: GEMV 패스

Qwen3-0.6B, 파라미터 596 M, 가중치 1137 → 785 MiB, 스레드 16개, 10패스 중앙값.

| 방식 | 패스, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 33.022 | 36.1 |
| AmaFloat | 172.915 | 4.76 |
| **Δ** | **−80.9%** | |

#### 🗜️ 코덱

| `.safetensors` → `.amaf` | 비율 | 압축 | 검증(디코딩) | 비트 단위로 동일 |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.052 GB/s | 1.82 GB/s | 예 |

</details>

<a id="4-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#4 · Qwen3.5-9B</b> — 3.0 → <b>71.1 tok/s</b> (+2238.8% / ×23.4), −2160 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #15</summary>

**제출자:** @watchowski, [#15](https://github.com/AmaLS367/AmaFloat/issues/15) · **날짜:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **모델:** Qwen3.5-9B

#### 💻 GPU: 디코딩, BF16 대 `--hz`

400토큰 × 교차 3라운드.

| 방식 | 디코딩, tok/s | VRAM | GEMV 가중치 | 로드 | BF16 대비 로짓 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 3.0 (2.7–3.3) | 16280 MiB (GPU 전체) | 17076.0 MiB | 34.23 s | — |
| `.amaf` → `--hz` | 71.1 (70.9–71.2) | 14120 MiB (GPU 전체) | 11750.0 MiB | 30.36 s | max \|diff\| 0.125, argmax 동일 |
| **Δ** | **+2238.8%** | **−2160 MiB** | | | |

[#12](https://github.com/AmaLS367/AmaFloat/issues/12)와 같은 `-dirty` `loader.rs` 수정입니다([#13](https://github.com/AmaLS367/AmaFloat/issues/13) / [#14](https://github.com/AmaLS367/AmaFloat/pull/14)). BF16 GEMV 가중치(`17076.0 MiB`)는 GPU의 VRAM `16303 MiB`를 넘어 Windows WDDM에서 시스템 RAM으로 넘치지만, `--hz`(`11750.0 MiB`)는 VRAM에 남습니다.

#### 🗜️ 코덱

| `.safetensors` → `.amaf` | 비율 | 압축 | 검증(디코딩) | 비트 단위로 동일 |
| :--- | ---: | ---: | ---: | :--- |
| 19306.3 → 12938.2 MB | 67.02 % | 0.636 GB/s | 0.744 GB/s | 예 |

</details>

<a id="5-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#5 · gemma-4-E4B-it</b> — 83.7 → <b>97.8 tok/s</b> (+16.8%), −2142 MiB VRAM · <code>77b2beaf2bb8</code> · #16</summary>

**제출자:** @watchowski, [#16](https://github.com/AmaLS367/AmaFloat/issues/16) · **날짜:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **모델:** gemma-4-E4B-it

#### 💻 GPU: 디코딩, BF16 대 `--hz`

400토큰 × 교차 3라운드.

| 방식 | 디코딩, tok/s | VRAM | GEMV 가중치 | 로드 | BF16 대비 로짓 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 83.7 (82.9–84.6) | 11765 MiB (GPU 전체) | 8700.0 MiB | 17.36 s | — |
| `.amaf` → `--hz` | 97.8 (96.8–98.8) | 9623 MiB (GPU 전체) | 6102.0 MiB | 20.18 s | 동일 |
| **Δ** | **+16.8%** | **−2142 MiB** | | | |

`77b2beaf2bb8`은 PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) 커밋입니다(`4c0726c`로 `master`에 병합됨). 제출된 JSON의 `tok_s`는 완료된 2라운드를 합친 값입니다(`runs: 2`).

#### 🗜️ 코덱

| `.safetensors` → `.amaf` | 비율 | 압축 | 검증(디코딩) | 비트 단위로 동일 |
| :--- | ---: | ---: | ---: | :--- |
| 15992.6 → 10732.2 MB | 67.11 % | 0.644 GB/s | 1.0 GB/s | 예 |

</details>

<a id="6-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#6 · Qwen3-4B-Instruct-2507</b> — 108.5 → <b>131.2 tok/s</b> (+21.0%), −2080 MiB VRAM · <code>77b2beaf2bb8</code> · #17</summary>

**제출자:** @watchowski, [#17](https://github.com/AmaLS367/AmaFloat/issues/17) · **날짜:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **모델:** Qwen3-4B-Instruct-2507

#### 💻 GPU: 디코딩, BF16 대 `--hz`

400토큰 × 교차 3라운드.

| 방식 | 디코딩, tok/s | VRAM | GEMV 가중치 | 로드 | 프리필 | BF16 대비 로짓 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 108.5 (108.3–108.5) | 10041 MiB (GPU 전체) | 7671.9 MiB | 8.42 s | 255.8 tok/s | — |
| `.amaf` → `--hz` | 131.2 (130.9–131.4) | 7961 MiB (GPU 전체) | 5404.8 MiB | 10.07 s | 175.8 tok/s | 동일 |
| **Δ** | **+21.0%** | **−2080 MiB** | | | | |

`77b2beaf2bb8`은 PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) 커밋입니다(`4c0726c`로 `master`에 병합됨). 두 방식 모두 16 GB VRAM에 들어갑니다.

#### 🗜️ 코덱

| `.safetensors` → `.amaf` | 비율 | 압축 | 검증(디코딩) | 비트 단위로 동일 |
| :--- | ---: | ---: | ---: | :--- |
| 8045.0 → 5434.7 MB | 67.55 % | 1.302 GB/s | 2.036 GB/s | 예 |

</details>

<a id="7-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#7 · Mistral-7B-Instruct-v0.2</b> — 65.7 → <b>83.6 tok/s</b> (+27.2%), −3808 MiB VRAM · <code>77b2beaf2bb8</code> · #18</summary>

**제출자:** @watchowski, [#18](https://github.com/AmaLS367/AmaFloat/issues/18) · **날짜:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **모델:** Mistral-7B-Instruct-v0.2

#### 💻 GPU: 디코딩, BF16 대 `--hz`

400토큰 × 교차 3라운드.

| 방식 | 디코딩, tok/s | VRAM | GEMV 가중치 | 로드 | 프리필 | BF16 대비 로짓 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 65.7 (65.7–65.8) | 16043 MiB (GPU 전체) | 13812.0 MiB | 15.76 s | 190.9 tok/s | — |
| `.amaf` → `--hz` | 83.6 (83.5–83.6) | 12235 MiB (GPU 전체) | 9521.0 MiB | 18.13 s | 109.3 tok/s | max \|diff\| 0.0938, argmax 동일 |
| **Δ** | **+27.2%** | **−3808 MiB** | | | | |

`77b2beaf2bb8`은 PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) 커밋입니다(`4c0726c`로 `master`에 병합됨). 두 방식 모두 16 GB VRAM에 들어갑니다(BF16은 16043 MiB로 한도인 16303 MiB에 가깝습니다).

#### 🗜️ 코덱

| `.safetensors` → `.amaf` | 비율 | 압축 | 검증(디코딩) | 비트 단위로 동일 |
| :--- | ---: | ---: | ---: | :--- |
| 14483.5 → 9700.8 MB | 66.98 % | 1.043 GB/s | 0.9 GB/s | 예 |

</details>

<a id="8-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#8 · Qwen3-8B</b> — 2.6 → <b>70.6 tok/s</b> (+2610.6% / ×27.1), −2541 MiB VRAM · <code>77b2beaf2bb8</code> · #19</summary>

**제출자:** @watchowski, [#19](https://github.com/AmaLS367/AmaFloat/issues/19) · **날짜:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **모델:** Qwen3-8B

#### 💻 GPU: 디코딩, BF16 대 `--hz`

400토큰 × 교차 3라운드.

| 방식 | 디코딩, tok/s | VRAM | GEMV 가중치 | 로드 | 프리필 | BF16 대비 로짓 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 2.6 (2.6–2.7) | 16166 MiB (GPU 전체) | 15622.0 MiB | 22.0 s | 3.1 tok/s | — |
| `.amaf` → `--hz` | 70.6 (70.2–70.9) | 13625 MiB (GPU 전체) | 10910.3 MiB | 25.57 s | 87.5 tok/s | max \|diff\| 0.1875, argmax 동일 |
| **Δ** | **+2610.6%** | **−2541 MiB** | | | | |

`77b2beaf2bb8`은 PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) 커밋입니다(`4c0726c`로 `master`에 병합됨). BF16 GEMV 가중치(`15622.0 MiB`)에 KV 캐시와 런타임 버퍼를 더하면 VRAM `16303 MiB`를 넘어 Windows WDDM에서 호스트 RAM으로 넘치지만, `--hz`(가중치 `10910.3 MiB`, 총 `13625 MiB`)는 VRAM에 남습니다.

#### 🗜️ 코덱

| `.safetensors` → `.amaf` | 비율 | 압축 | 검증(디코딩) | 비트 단위로 동일 |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 0.643 GB/s | 0.913 GB/s | 예 |

</details>

<a id="9-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#9 · Llama-3.1-8B-Instruct</b> — 5.3 → <b>79.4 tok/s</b> (+1398.1% / ×15.0), −2838 MiB VRAM · <code>77b2beaf2bb8</code> · #20</summary>

**제출자:** @watchowski, [#20](https://github.com/AmaLS367/AmaFloat/issues/20) · **날짜:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **모델:** Llama-3.1-8B-Instruct

#### 💻 GPU: 디코딩, BF16 대 `--hz`

400토큰 × 교차 3라운드.

| 방식 | 디코딩, tok/s | VRAM | GEMV 가중치 | 로드 | 프리필 | BF16 대비 로짓 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 5.3 (5.2–5.4) | 16171 MiB (GPU 전체) | 15316.0 MiB | 23.7 s | 6.7 tok/s | — |
| `.amaf` → `--hz` | 79.4 (79.2–79.5) | 13333 MiB (GPU 전체) | 10569.0 MiB | 26.51 s | 108.4 tok/s | max \|diff\| 0.1094, argmax 동일 |
| **Δ** | **+1398.1%** | **−2838 MiB** | | | | |

`77b2beaf2bb8`은 PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) 커밋입니다(`4c0726c`로 `master`에 병합됨). BF16 GEMV 가중치(`15316.0 MiB`)에 KV 캐시와 런타임 버퍼를 더하면 Windows WDDM에서 호스트 RAM으로 넘치지만, `--hz`(가중치 `10569.0 MiB`, 총 `13333 MiB`)는 VRAM에 남습니다.

#### 🗜️ 코덱

| `.safetensors` → `.amaf` | 비율 | 압축 | 검증(디코딩) | 비트 단위로 동일 |
| :--- | ---: | ---: | ---: | :--- |
| 16060.6 → 10762.1 MB | 67.01 % | 0.83 GB/s | 0.866 GB/s | 예 |

</details>

<a id="11-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#11 · SenseNova-Loop-9B</b> — BF16 메모리 부족, <code>--hz</code> <b>41.4 tok/s</b> · <code>44d8fd8399bc</code> · #36</summary>

**제출자:** @watchowski, [#36](https://github.com/AmaLS367/AmaFloat/issues/36) · **날짜:** 2026-12-25 · **AmaFloat:** `44d8fd8399bc` · **모델:** SenseNova-Loop-9B

#### 💻 GPU: 디코딩, BF16 대 `--hz`

400토큰 × 교차 3라운드.

| 방식 | 디코딩, tok/s | VRAM | GEMV 가중치 | 로드 | 프리필 | BF16 대비 로짓 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | **실패**: 메모리 부족(들어가지 않음) | | | | | |
| `.amaf` → `--hz` | 41.4 (41.2–41.4) | 14332 MiB (GPU 전체) | 11577.5 MiB | 24.67 s | 49.3 tok/s | — |

#### 🗜️ 코덱

| `.safetensors` → `.amaf` | 비율 | 압축 | 검증(디코딩) | 비트 단위로 동일 |
| :--- | ---: | ---: | ---: | :--- |
| 19318.9 → 12915.1 MB | 66.85 % | 0.486 GB/s | 0.698 GB/s | 예 |

</details>

---

### 💻 NVIDIA GeForce RTX 4080 Laptop (12 GB) · Intel Core Ultra 9 185H

**기여자:** @compwiz21 · **GPU:** NVIDIA GeForce RTX 4080 Laptop GPU(`12282 MiB`, `sm_89`, 드라이버 `596.36`, CUDA 드라이버 `13.2` / 툴킷 `12.6`, 노트북 기본 전력 제한) · **CPU:** Intel Core Ultra 9 185H(논리 CPU `22`개) · **RAM / OS:** `31.4 GiB`, Windows 11(네이티브)

<a id="10-nvidia-geforce-rtx-4080-laptop-gpu"></a>
<details>
<summary><b>#10 · Qwen3-0.6B</b> — 267.1 → <b>272.4 tok/s</b> (+2.0%), −256 MiB VRAM · <code>9ca72d910d05</code> · #21</summary>

**제출자:** @compwiz21, [#21](https://github.com/AmaLS367/AmaFloat/issues/21) · **날짜:** 2026-12-13 · **AmaFloat:** `9ca72d910d05` · **모델:** Qwen3-0.6B

#### 💻 GPU: 디코딩, BF16 대 `--hz`

400토큰 × 교차 3라운드.

| 방식 | 디코딩, tok/s | VRAM | GEMV 가중치 | 로드 | 프리필 | BF16 대비 로짓 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 267.1 (262.2–271.1) | 3816 MiB (GPU 전체) | 1136.8 MiB | 9.75 s | 214.0 tok/s | — |
| `.amaf` → `--hz` | 272.4 (244.9–287.1) | 3560 MiB (GPU 전체) | 831.4 MiB | 17.71 s | 61.8 tok/s | 동일 |
| **Δ** | **+2.0%** | **−256 MiB** | | | | |

[제출](https://github.com/AmaLS367/AmaFloat/issues/21)의 메모: Windows 네이티브 빌드(MSVC + CUDA 12.6, `--no-build`). `--cool-to`를 쓰지 않아 `--hz` 라운드 사이에 노트북 온도에 따른 편차가 보입니다(`244.9–287.1 tok/s`). `--hz` 프리필은 ~3.5× 느렸고(`61.8` 대 `214.0 tok/s`) 로드는 ~1.8× 오래 걸렸습니다(`17.71` 대 `9.75 s`). 실행 중 컴퓨터가 유휴 상태였다는 보장은 없습니다(22스레드 하이브리드 CPU 스케줄링이 아래 CPU GEMV 처리량에도 영향을 줬을 수 있음).

#### 🧮 CPU: GEMV 패스

Qwen3-0.6B, 파라미터 596 M, 가중치 1136.8 → 785.6 MiB, 스레드 22개, 10패스 중앙값, 무손실(최대 상대 차이 `7.8e-4`).

| 방식 | 패스, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 96.928 | 12.3 |
| AmaFloat | 466.722 | 1.76 |
| **Δ** | **−79.2%** | |

#### 🗜️ 코덱

| `.safetensors` → `.amaf` | 비율 | 압축 | 검증(디코딩) | 비트 단위로 동일 |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.475 GB/s | 0.81 GB/s | 예 |

</details>

---

### 💻 NVIDIA GeForce RTX 2050 (4 GB) · Intel Core i7-12650H

**기여자:** @wizardpro417-design · **GPU:** NVIDIA GeForce RTX 2050(`4096 MiB`, `sm_86`, 드라이버 `617.14`, CUDA `13.4`) · **CPU:** Intel Core i7-12650H(스레드 `16`개) · **RAM / OS:** `31.7 GiB`, Windows 11

<a id="2-nvidia-geforce-rtx-2050"></a>
<details>
<summary><b>#2 · Qwen3-0.6B</b> — 43.9 → 28.6 tok/s (−34.8%), 여유 VRAM +320 MiB · <code>5114e0b010cf-dirty</code> · #4</summary>

**제출자:** @wizardpro417-design, [#4](https://github.com/AmaLS367/AmaFloat/issues/4) · **날짜:** 2026-12-10 · **AmaFloat:** `5114e0b010cf-dirty` · **모델:** Qwen3-0.6B

#### 💻 GPU: 디코딩, BF16 대 `--hz`

디코딩은 400토큰 × 3라운드를 교차로 측정했습니다. 여유 VRAM과 로드 시간은 비트 단위로 동일한 출력까지 확인한 별도의 `amafloat-run.exe --ctx 4096` 검사에서 나왔습니다.

| 방식 | 디코딩, tok/s | 여유 VRAM | GEMV 가중치 | 로드 시간 | BF16 대비 로짓 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 43.9 (43.4–45.0) | 2301 MiB | 1136.8 MiB | 3.45 s | 기준 |
| `.amaf` → `--hz` | 28.6 (28.0–29.7) | 2621 MiB | 802.3 MiB | 2.90 s | 동일 |
| **Δ** | **−34.8%** | **+320 MiB** | **−334.5 MiB** | **−0.55 s** | |

`-dirty` 접미사는 [제출 메모](https://github.com/AmaLS367/AmaFloat/issues/4)에 설명되어 있습니다. Windows 호환을 위해 기여자가 `loader.rs`의 Unix 전용 `read_exact_at`을 이식 가능한 seek와 read로 바꿨습니다.

#### 🧮 CPU: GEMV 패스

Qwen3-0.6B, 파라미터 596 M, 가중치 1137 → 785 MiB, 스레드 16개, 10패스 중앙값.

| 방식 | 패스, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 24.246 | 49.16 |
| AmaFloat | 151.419 | 5.44 |
| **Δ** | **−84%** | |

#### 🗜️ 코덱

| `.safetensors` → `.amaf` | 비율 | 압축 | 검증(디코딩) | 비트 단위로 동일 |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.426 GB/s | 1.854 GB/s | 예 |

</details>

---

### 🔴 AMD Radeon RX 9070 (16 GB) · AMD Ryzen 5 9600X

**기여자:** @juanda-097 · **GPU:** AMD Radeon RX 9070 (`16304 MiB`, `gfx1201`, Mesa 26.3.3 RADV) · **CPU:** AMD Ryzen 5 9600X · **RAM / OS:** `45.9 GiB`, PikaOS 4, Linux 7.4.0

<a id="14-amd-radeon-rx-9070"></a>
<details>
<summary><b>#14 · Qwen3.5-0.8B, Qwen3-4B, Qwen3-8B, Gemma-4-E4B, Llama-3.1-8B</b> — Vulkan, −13.5% / <b>+4.8%</b> / <b>+6.0%</b> · <code>24e9e5f178fb</code> · #48</summary>

**제출자:** @juanda-097 [#48](https://github.com/AmaLS367/AmaFloat/issues/48) · **날짜:** 2026-12-30 (`benchmark.py`), 2026-12-29 (4B와 8B)

#### 💻 GPU: `benchmark.py --suite vulkan,codec`로 측정한 Qwen3.5-0.8B

400토큰 × 3회 교차 실행, AmaFloat `29681d087419`.

| 방식 | 디코딩, tok/s | VRAM | GEMV 가중치 | 로딩 | Prefill | BF16 대비 logits |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 271.7 (270.9–272.3) | 1518 MiB | 1434.1 MiB | 0.57 s | 357.2 tok/s | — |
| `.amaf` → `--hz` | 215.0 (214.7–215.3) | 1134 MiB | 1032.6 MiB | 1.55 s | 342.6 tok/s | 동일 |
| **Δ** | **−20.9%** | **−384 MiB** | | | | |

#### 💻 GPU: `amafloat-run`으로 측정한 Qwen3-4B-Instruct-2507과 Qwen3-8B

PyPI 0.3.0, 400토큰 프롬프트와 255토큰 생성, `--ctx 4096`, 순서를 번갈아 새로 실행한 3회의 평균.

| 모델 | 방식 | 디코딩, tok/s | VRAM | 로딩 | Prefill |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | BF16 | 67.87 | 8310 MiB | 2.97 s | 985.7 tok/s |
| Qwen3-4B-Instruct-2507 | `--hz` | 70.21 | 6120 MiB | 6.93 s | 799.9 tok/s |
| Qwen3-8B | BF16 | 37.41 | 16212 MiB | 5.54 s | 41.8 tok/s |
| Qwen3-8B | `--hz` | 38.93 | 11751 MiB | 12.88 s | 430.7 tok/s |

BF16 Qwen3-8B는 배치 prefill에 쓸 VRAM이 남지 않아 프롬프트를 토큰 단위로 읽으며, 반올림이 달라집니다(최대 \|diff\| 0.4062). 둘 다 `AMAF_VK_PREFILL=0`이면 logits가 동일합니다.

#### 💻 GPU: 2027-01-01 재측정

`24e9e5f178fb`(v0.4.0)에서 `benchmark.py --suite vulkan`(Qwen3.5-0.8B는 `--suite vulkan,codec`), 400 토큰. Gemma와 Llama의 logits는 BF16과 동일합니다. Qwen3.5-0.8B의 `--hz` 디코딩은 215.0에서 236.0 tok/s로 올랐고 BF16은 그대로입니다.

| 모델 | BF16 tok/s | `--hz` tok/s | 속도 향상 | VRAM |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | 1518 → 1134 MiB |
| Qwen3-4B-Instruct-2507 | 69.6 | 72.9 | +4.8% | 8265 → 6075 MiB |
| gemma-4-E4B-it | 57.7 | 58.3 | +1.1% | 9107 → 6543 MiB |
| Llama-3.1-8B-Instruct | 39.2 | 41.4 | +5.7% | 15846 → 11321 MiB |
| Qwen3-8B | 38.3 | 40.6 | +6.0% | 16212 → 11695 MiB |

#### 🗜️ 코덱

| `.safetensors` → `.amaf` | 비율 | 압축 | 검증(디코딩) | 비트 일치 |
| :--- | ---: | ---: | ---: | :--- |
| 1746.9 → 1177.3 MB | 67.39 % | 1.925 GB/s | 4.653 GB/s | 예 |

</details>

---

### 🍎 Apple M3 Max (40-core GPU, 128 GB)

**기여자:** @MarchLiu · **GPU:** Apple M3 Max, 40 cores (내장, Metal 4) · **CPU:** Apple M3 Max (`16` 스레드) · **RAM / OS:** `128 GiB` 통합 메모리, macOS 26.6.2

<a id="12-apple-m3-max"></a>
<details>
<summary><b>#12 · Qwen3-0.6B</b> — 209.1 → 88.1 tok/s (−57.9%), −313 MiB 가중치 · <code>a9bfac396195</code> · #49</summary>

**제출자:** @MarchLiu [#49](https://github.com/AmaLS367/AmaFloat/issues/49) · **날짜:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **모델:** Qwen3-0.6B

#### 💻 GPU: 디코딩, BF16 대 `--hz` (`--backend metal`)

128토큰, 워밍업 후 3회의 중앙값, `--ctx 8192`. `amafloat-run`으로 측정: `benchmark.py`에는 아직 Metal 스위트가 없습니다.

| 방식 | 디코딩, tok/s | GEMV 가중치 | 최대 메모리 | Prefill (23 tok) | Prefill (361 tok) | BF16 대비 logits |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 209.1 | 1136.8 MiB | 3.07 GB | 804.9 tok/s | 2531.8 tok/s | — |
| `.amaf` → `--hz` | 88.1 | 823.5 MiB | 3.23 GB | 516.5 tok/s | 2069.3 tok/s | 동일 |
| **Δ** | **−57.9%** | **−313 MiB** | | | | |

제출물은 같은 BF16 가중치로 llama.cpp와도 비교합니다: 디코딩 179.4 tok/s, 텍스트 동일.

#### 🧮 CPU: GEMV 패스

Qwen3-0.6B, 596 M 파라미터, 가중치 1136.8 → 785.3 MiB, 16스레드, 10회 패스의 중앙값.

| 방식 | 패스, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 34.693 | 34.36 |
| AmaFloat | 113.341 | 7.27 |
| **Δ** | **−69.4%** | |

#### 🗜️ 코덱

| `.safetensors` → `.amaf` | 비율 | 압축 | 검증(디코딩) | 비트 일치 |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 805.3 MB | 53.57 % | 1.152 GB/s | 5.836 GB/s | 예 |

</details>

<a id="13-apple-m3-max"></a>
<details>
<summary><b>#13 · Qwen3-8B</b> — 22.8 → 8.1 tok/s (−64.7%), −4731 MiB 가중치 · <code>a9bfac396195</code> · #50</summary>

**제출자:** @MarchLiu [#50](https://github.com/AmaLS367/AmaFloat/issues/50) · **날짜:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **모델:** Qwen3-8B

#### 💻 GPU: 디코딩, BF16 대 `--hz` (`--backend metal`)

128토큰, 워밍업 후 3회의 중앙값, `--ctx 8192`. `amafloat-run`으로 측정: `benchmark.py`에는 아직 Metal 스위트가 없습니다.

| 방식 | 디코딩, tok/s | GEMV 가중치 | 최대 메모리 | Prefill (23 tok) | Prefill (361 tok) | BF16 대비 logits |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 22.8 | 15622.0 MiB | 21.91 GB | 119.1 tok/s | 241.4 tok/s | — |
| `.amaf` → `--hz` | 8.1 | 10891.2 MiB | 16.92 GB | 35.6 tok/s | 148.1 tok/s | 동일 |
| **Δ** | **−64.7%** | **−4731 MiB** | | | | |

제출물은 같은 BF16 가중치로 llama.cpp와도 비교합니다: 디코딩 21.3 tok/s, 텍스트 동일.

#### 🧮 CPU: GEMV 패스

Qwen3-8B, 7568 M 파라미터, 가중치 14435.0 → 9927.4 MiB, 16스레드, 10회 패스의 중앙값.

| 방식 | 패스, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 174.209 | 86.89 |
| AmaFloat | 891.209 | 11.68 |
| **Δ** | **−80.5%** | |

#### 🗜️ 코덱

| `.safetensors` → `.amaf` | 비율 | 압축 | 검증(디코딩) | 비트 일치 |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 1.61 GB/s | 6.516 GB/s | 예 |

</details>

---

### 🧮 CPU 전용 · Intel Core i7-3770(*ref*)

**기여자:** 메인테이너(*ref*, 개발용이 아닌 컴퓨터) · **CPU:** Intel Core i7-3770(스레드 `8`개, AVX2 없음) · **RAM / OS:** `16 GB`, Linux · **GPU:** 없음

<a id="1-intel-core-i7-3770"></a>
<details>
<summary><b>#1 · Qwen3-0.6B</b> — CPU GEMV −82%, Codec 1.11 / 2.15 GB/s · <code>878f45b</code> · <em>ref</em></summary>

**제출자:** 메인테이너(*ref*, 개발용이 아닌 컴퓨터) · **AmaFloat:** `878f45b` · **모델:** Qwen3-0.6B

#### 🧮 CPU: GEMV 패스

Qwen3-0.6B, 파라미터 596 M, 가중치 1137 → 785 MiB.

| 방식 | 패스, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 79.2 | 15.1 |
| AmaFloat | 448.7 | 1.8 |
| **Δ** | **−82%** | |

#### 🗜️ 코덱

| `.safetensors` → `.amaf` | 비율 | 압축 | 검증(디코딩) | 비트 단위로 동일 |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.11 GB/s | 2.15 GB/s | 예 |

</details>

---

# 📖 진행 방식

<a id="run-it"></a>

## 🏃 실행 방법

필요한 것: Python 3.8+(표준 라이브러리만), Rust(stable, `rustup update stable`), git. GPU 모음에는 CUDA 툴킷도 필요합니다(드라이버는 툴킷과 같거나 더 새로워야 함. [소스 빌드](cli.md#source-builds)와 [CUDA 빌드 안내](serving.md#2-build) 참고).

```bash
git clone https://github.com/AmaLS367/AmaFloat.git
cd AmaFloat
python3 scripts/benchmark.py
```

[Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)(1.75 GB)를 `models/`에 내려받고, 실행 파일을 빌드하고, 컴퓨터가 지원하는 모든 모음을 실행한 뒤(노트북에서 5–10분, 대부분 빌드) 다음을 출력합니다:

- 요약과, 내용이 채워진 이슈 양식을 여는 링크.
- `bench-results/<model>-<device>-<time>.json`: 측정한 모든 값과 CPU / GPU / OS / 드라이버 / 커밋. 호스트 이름, 사용자 이름, 경로는 들어가지 않습니다.

<a id="options"></a>

## 🎛️ 옵션

| 옵션 | 하는 일 |
| :--- | :--- |
| `--model DIR` | 로컬 모델 디렉터리 또는 쉼표로 구분한 여러 디렉터리 사용(`config.json`, `tokenizer.json`, `*.safetensors`). |
| `--hf REPO` | 다른 Hugging Face 모델 또는 쉼표로 구분한 저장소 다운로드(접근 제한 저장소는 `HF_TOKEN`, 미러는 `HF_ENDPOINT`). |
| `--group NAME` | 모델 그룹 실행: `auto`(GPU VRAM과 RAM에 맞는 등급 선택), `quick`, `4gb`, `8gb`, `12gb`, `16gb`, `all-fit`, 또는 쉼표로 구분한 카탈로그 키/저장소. |
| `--list-groups` | 감지한 하드웨어, 자동 선택된 그룹, 조정된 매개변수, 카탈로그 모델을 실행 없이 출력. |
| `--dry-run` | 계획된 모델과 매개변수를 다운로드, 빌드, 실행 없이 출력. |
| `--suite codec,cpu,gpu,vulkan` | 지정한 모음만 실행(기본값: `codec` + `cpu`. `nvidia-smi`가 GPU를 인식하면 `gpu`, 아니면 Vulkan 드라이버가 있을 때 `vulkan` 추가). |
| `--vk-device N` | Vulkan: 장치 번호(`gpu-bench list`와 같음. 기본값: 첫 번째 외장 GPU). |
| `--kvz` | GPU / Vulkan: `--kvz` 전달(무손실 압축 KV 캐시). |
| `--cool-to 55` | GPU: 매 실행 전에 GPU가 55 °C로 식을 때까지 대기. 노트북에서 권장. |
| `--ppl wikitext2 --ppl-tokens 1024` | GPU: 두 방식의 퍼플렉시티도 계산. `wikitext2`는 WikiText-2 테스트(`wiki.test.raw`, SHA-256 확인)를 내려받음. 텍스트 파일도 지정 가능. |
| `--tokens 400 --rounds 3` | GPU: 실행당 디코딩 토큰 수, 방식별 교차 라운드 수(지정하지 않으면 느린 iGPU에서 `128` × `2`로 자동 축소). |
| `--ctx N` | GPU: KV 캐시 길이(엔진 기본값 4096, VRAM 여유가 빠듯하면 2048로 자동 축소). |
| `--threads N`, `--cpu-iters 10` | CPU: 작업 스레드 수(기본값 전부), 시간을 재는 패스 수. |
| `--no-build` | `target/release`에 있는 실행 파일 재사용. |

결과는 같은 모델끼리만 비교할 수 있으니 기본 모델을 먼저 실행해 주세요. 다른 모델은 추가 실행으로 환영합니다. 지원 아키텍처: Qwen3.5, SenseNova-Loop, Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3, LFM3, Gemma 4, Nanbeige 4.3, Phi-3 / Phi-3.5 / Phi-4-mini(GPU 모음). 코덱과 CPU 모음은 모든 BF16 `.safetensors` 체크포인트를 받습니다.

<a id="what-is-measured"></a>

## 📏 측정 항목

| 모음 | 실행 파일 | 측정 내용 |
| :--- | :--- | :--- |
| 🗜️ **codec** | `amafloat compress`, `amafloat verify` | `.safetensors` → `.amaf` 크기, 압축 속도, `.amaf`가 원본 파일로 바이트 단위까지 디코딩되는지 확인. |
| 🧮 **cpu** | `amafloat bench` | 모델의 모든 선형 가중치로 GEMV 한 번(디코딩 토큰 하나의 가중치 읽기량), 일반 BF16 대 `mistral.rs --cpu --isq amaf`가 쓰는 AmaFloat 레이아웃. 10패스 중앙값이며 두 방식을 교차 실행합니다. AmaFloat 레이아웃은 먼저 다시 디코딩해 비트 단위로 확인합니다. BF16 기준은 단순한 벡터화 커널(AVX2+FMA / NEON)이라 메모리 대역폭에 가깝게 실행됩니다. |
| 💻 **gpu** | `amafloat-run` | CUDA 메가커널의 배치 1 탐욕 디코딩: BF16 원본 `.safetensors` 대 `--hz`로 실행한 `.amaf`(가중치는 VRAM에 허프만 부호화 상태 유지). 400토큰(`--ignore-eos`), 교차 3라운드, 평균(최소–최대). VRAM은 `nvidia-smi`가 알려 주는 프로세스 값입니다. `--hz` 실행의 마지막 위치 로짓을 BF16 실행과 비교하며, `identical`은 비트 단위로 같다는 뜻입니다. |

<a id="how-results-are-added"></a>

## 📜 결과가 추가되는 방식

- 제출 하나 = 이슈 하나 = [제출](#submissions)의 항목 하나, 그리고 [GPU](#gpu-results) 또는 [CPU](#cpu-results) 표의 행 하나. 항목은 이슈로 연결됩니다.
- 둘 다 이슈에 첨부된 JSON에서 생성하므로 수치를 손으로 고치지 않습니다:

  ```bash
  python3 scripts/benchmark.py --section results.json --number 2 --issue 42 --by @user   # or --section - to paste the JSON
  ```

  개요 행과 섹션이 출력되니 표와 해당 컴퓨터 그룹에 붙여 넣으세요.
- 수정된 체크아웃(`-dirty` 커밋)의 실행은 이슈에 변경 내용이 설명된 경우에만 싣습니다.
- 다른 결과와 어긋나는 결과도 버리지 않습니다. 재실행을 요청하고 메모를 답니다.
- *ref*로 표시된 제출은 메인테이너가 개발에 쓰지 않는 컴퓨터에서 실행한 것입니다.

---

⬅️ [모델 벤치마크](model-benchmarks.md) · [🌐 모든 언어](../README.md)
