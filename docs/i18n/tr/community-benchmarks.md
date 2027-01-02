🌐 [English](../../../docs/community-benchmarks.md) · [Русский](../ru/community-benchmarks.md) · [简体中文](../zh-CN/community-benchmarks.md) · [日本語](../ja/community-benchmarks.md) · [한국어](../ko/community-benchmarks.md) · [Español](../es/community-benchmarks.md) · [Português (Brasil)](../pt-BR/community-benchmarks.md) · [Français](../fr/community-benchmarks.md) · [Deutsch](../de/community-benchmarks.md) · [Italiano](../it/community-benchmarks.md) · **Türkçe**

[Genel bakış](README.md) · [Komut satırı](cli.md) · [Sunucu](serving.md) · [Difüzyon](diffusion.md) · [ComfyUI](comfyui.md) · [Eski GPU'lar](older-gpus.md) · [Gizli kuantizasyon](hidden-quantization.md) · [Her bit genişliği ve 8 bit](varbit-and-8bit.md) · [Model ölçümleri](model-benchmarks.md) · **Topluluk ölçümleri**

> Bu sayfa bir çeviridir. [İngilizce aslından](../../community-benchmarks.md) farklıysa aslı geçerlidir.

---

# 🌍 Topluluk ölçümleri

Topluluk ölçümleri ve geliştiricinin referans çalıştırmaları. [ComfyUI bildirimleri](#comfyui-results) dışında, Her bağımsız sonuç [`scripts/benchmark.py`](../../../scripts/benchmark.py)'den ve tam JSON'u ekli bir [ölçüm issue'sundan](https://github.com/AmaLS367/AmaFloat/issues/new?template=benchmark.yml) gelir. Geliştiricinin seçilmiş çalıştırmaları: [model-benchmarks.md](model-benchmarks.md).

[Sonuçlar](#results) · [RTX 5080 grafiği](#rtx-5080-4b-9b) · [GPU tablosu](#gpu-results) · [CPU ve codec](#cpu-results) · [ComfyUI](#comfyui-results) · [Gönderimler](#submissions) · [Çalıştır](#run-it) · [Seçenekler](#options) · [Yöntem](#what-is-measured)

> [!TIP]
> **Makineni ölç:** `python3 scripts/benchmark.py` çalıştır (tek komut, GPU ya da yalnızca CPU) ve yazdırdığı bağlantıyla gönder — bkz. [Çalıştır](#run-it).

---

<a id="results"></a>

# 📊 Sonuçlar

<a id="rtx-5080-4b-9b"></a>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="RTX 5080 16 GB topluluk ölçümleri: Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B ve Qwen3.5-9B için toplam VRAM ve kod çözme hızı, BF16 ve AmaFloat --hz" width="900">
</picture>

- **VRAM'e sığan 4B–7B modeller (RTX 5080 16 GB):** `--hz` kod çözmeyi **+16.8% ile +27.2%** arası hızlandırır (`Qwen3-4B` +21.0%, `Gemma 4 E4B` +16.8%, `Mistral-7B-v0.2` +27.2%) ve **2.0–3.7 GiB** VRAM kazandırır.
- **16 GB'lık kartlarda 8B–9B modeller:** BF16 ağırlıklar + KV önbelleği, Windows WDDM'de ana makine RAM'ine taşar (`2.6–5.3 tok/s`); `--hz` her şeyi VRAM'de tutar ve **70.6–79.4 tok/s** verir (**×15.0 ile ×27.1** arası daha hızlı).
- **16 GB'ta 19 GB'lık model:** `SenseNova-Loop-9B` BF16'da yüklenmez (bellek yetmiyor); `--hz` onu **41.4 tok/s** hızında çalıştırır ([#11](#11-nvidia-geforce-rtx-5080)).
- **Küçük 0.6B modeller ve CPU'lar:** `Qwen3-0.6B`'de hızlı ya da ALU gücü düşük GPU'larda sabit çekirdek / Huffman yükü baskındır (ref. RTX 3050'de `+15.9%`, RTX 4080 Laptop'ta `+2.0%`, RTX 5080'de `−8.3%`, RTX 2050'de `−34.8%`). CPU GEMV'de AmaFloat, `~31%` RAM tasarrufu karşılığında hızdan verir (`−69% to −84%`). Her çalıştırma, bit düzeyinde aynı `.amaf` sıkıştırmasını doğruladı (BF16 boyutunun `66.9–67.7%`'si; yinelenen `lm_head` bir kez saklandığında `53.6%`).
- **RX 9070 16 GB üzerinde Vulkan:** `--hz`, `Qwen3-4B` (+%4.8) ve `Qwen3-8B` (+%6.0) üzerinde 2.1–4.4 GiB daha az VRAM ile BF16'dan biraz hızlı, küçücük `Qwen3.5-0.8B` üzerinde ise %13.5 yavaş.
- **Apple M3 Max, Metal motorunun gerçek donanımdaki ilk çalışması:** BF16 ve `--hz` aynı logit'leri veriyor. `--hz` ağırlık belleğini %28–30 azaltıyor ama BF16 hızının %35–42'siyle çözüyor: Metal çekirdekleri henüz ayarlanmadı.

<a id="gpu-results"></a>

## 💻 GPU'da kod çözme (BF16 ve `--hz`)

Satırları yalnızca aynı model ve GPU içinde karşılaştır. `×N`, BF16'nın Windows WDDM'de ana makine RAM'ine taştığı, `--hz`'nin ise VRAM'de kaldığı çalıştırmaları; `OOM`, BF16'nın hiç yüklenmediği çalıştırmaları gösterir.

| GPU | Model | BF16 tok/s | `--hz` tok/s | Hızlanma | VRAM Δ | Logitler | Çalıştırma |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| RTX 5080 16G | Qwen3-0.6B | 520.6 | 477.6 | −8.3% | −149 MiB | aynı | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| RTX 5080 16G | Qwen3-4B-Instruct-2507 | 108.5 | **131.2** | **+21.0%** | −2080 MiB | aynı | [#6](#6-nvidia-geforce-rtx-5080) · [#17](https://github.com/AmaLS367/AmaFloat/issues/17) |
| RTX 5080 16G | gemma-4-E4B-it | 83.7 | **97.8** | **+16.8%** | −2142 MiB | aynı | [#5](#5-nvidia-geforce-rtx-5080) · [#16](https://github.com/AmaLS367/AmaFloat/issues/16) |
| RTX 5080 16G | Mistral-7B-Instruct-v0.2 | 65.7 | **83.6** | **+27.2%** | −3808 MiB | `\|diff\|` ≤ 0.094 | [#7](#7-nvidia-geforce-rtx-5080) · [#18](https://github.com/AmaLS367/AmaFloat/issues/18) |
| RTX 5080 16G | Llama-3.1-8B-Instruct | 5.3 *(taşıyor)* | **79.4** | **×15.0** | −2838 MiB | `\|diff\|` ≤ 0.109 | [#9](#9-nvidia-geforce-rtx-5080) · [#20](https://github.com/AmaLS367/AmaFloat/issues/20) |
| RTX 5080 16G | Qwen3-8B | 2.6 *(taşıyor)* | **70.6** | **×27.1** | −2541 MiB | `\|diff\|` ≤ 0.188 | [#8](#8-nvidia-geforce-rtx-5080) · [#19](https://github.com/AmaLS367/AmaFloat/issues/19) |
| RTX 5080 16G | Qwen3.5-9B | 3.0 *(taşıyor)* | **71.1** | **×23.4** | −2160 MiB | `\|diff\|` ≤ 0.125 | [#4](#4-nvidia-geforce-rtx-5080) · [#15](https://github.com/AmaLS367/AmaFloat/issues/15) |
| RTX 5080 16G | SenseNova-Loop-9B | OOM | **41.4** | — | — | — | [#11](#11-nvidia-geforce-rtx-5080) · [#36](https://github.com/AmaLS367/AmaFloat/issues/36) |
| RTX 4080M 12G | Qwen3-0.6B | 267.1 | **272.4** | +2.0% | −256 MiB | aynı | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| RX 9070 16G (Vulkan) | Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | −384 MiB | aynı | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-4B-Instruct-2507 | 69.6 | **72.9** | **+4.8%** | −2190 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | gemma-4-E4B-it | 57.7 | **58.3** | **+1.1%** | −2564 MiB | aynı | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Llama-3.1-8B-Instruct | 39.2 | **41.4** | **+5.7%** | −4525 MiB | aynı | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-8B | 38.3 | **40.6** | **+6.0%** | −4517 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| M3 Max 40-core (Metal) | Qwen3-0.6B | 209.1 | 88.1 | −57.9% | −313 MiB *(ağırlık)* | aynı | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| M3 Max 40-core (Metal) | Qwen3-8B | 22.8 | 8.1 | −64.7% | −4731 MiB *(ağırlık)* | aynı | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |
| RTX 2050 4G | Qwen3-0.6B | 43.9 | 28.6 | −34.8% | −320 MiB | aynı | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |

<a id="cpu-results"></a>

## 🧮 CPU GEMV ve 🗜️ codec

14 gönderimin hepsi bit düzeyinde aynı `.amaf` doğrulamasını geçti (BF16 boyutunun `66.85–67.68%`'i, yinelenen `lm_head` bir kez saklandığı için Qwen3-0.6B'de `53.57%`; model bazında codec hızları için tek tek gönderimlere bak). `amafloat bench`'in vektörleştirilmiş bir AVX2+FMA / NEON BF16 GEMV çekirdeğiyle (bellekle sınırlı) karşılaştırdığını unutma; uçtan uca `mistral.rs --cpu` ise BF16 kod çözme hızını yakalarken kararlı durum RAM'ini ~46% azaltır ([README](README.md#cpu-benchmarks)).

| CPU | Model | BF16 | AmaFloat | Δ | Codec (sıkıştırma / doğrulama) | Çalıştırma |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| Intel Core i7-3770 (8T, AVX2 yok) | Qwen3-0.6B | 79.2 ms (15.1 GB/s) | 448.7 ms (1.8 GB/s) | −82% | 1.11 / 2.15 GB/s | [#1](#1-intel-core-i7-3770) · *ref* |
| Intel Core i7-12650H (16T) | Qwen3-0.6B | 24.2 ms (49.2 GB/s) | 151.4 ms (5.4 GB/s) | −84% | 0.426 / 1.854 GB/s | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |
| AMD Ryzen 7 5700X3D (16T) | Qwen3-0.6B | 33.0 ms (36.1 GB/s) | 172.9 ms (4.8 GB/s) | −80.9% | 1.052 / 1.82 GB/s | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| Intel Core Ultra 9 185H (22T) | Qwen3-0.6B | 96.9 ms (12.3 GB/s) | 466.7 ms (1.76 GB/s) | −79.2% | 0.475 / 0.81 GB/s | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| Apple M3 Max (16T) | Qwen3-0.6B | 34.7 ms (34.4 GB/s) | 113.3 ms (7.27 GB/s) | −69.4% | 1.152 / 5.836 GB/s | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| Apple M3 Max (16T) | Qwen3-8B | 174.2 ms (86.9 GB/s) | 891.2 ms (11.68 GB/s) | −80.5% | 1.61 / 6.516 GB/s | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |

---

<a id="comfyui-results"></a>

## 🎨 ComfyUI'da görüntüler

Kullanıcıların kendi gönderilerinde bildirdikleri sonuçlar; `scripts/benchmark.py` ile ölçülmedi.

| GPU | Model | Dosya | Tahmini VRAM tepesi ¹ | Görüntü başına süre | Görüntü | Bildirim |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| RX 9070 XT 16G | MOSS-Image INT8 (OneObsession, `int8_tensorwise`) | 5414 → **4651 MB** (−14.1%) | 12,123 → **7772 MiB** | 32.6 → 31.4 s | piksel piksel aynı | [@LOREbeginning](https://x.com/LOREbeginning/status/2138923196875239474), 2027-01-01 |

<sub>¹ Yazarın ComfyUI `/system_stats` çıktısını 0.2 sn'de bir okuyarak yaptığı tahmin. 880×1184, 25 adım, cfg 2.5, er_sde, aynı tohum, her biri model bellekte değilken iki çalıştırma.</sub>

- 🎯 **INT8 üzerine kayıpsız:** 756 tensörün tümü doğrulandı ve açılan dosyanın SHA-256'sı özgün dosyayla aynı. İkinci bir kişi de
  dosya boyutunu ve piksellerin aynılığını onayladı.
- 💾 **VRAM farkının tamamı sıkıştırmadan gelmiyor.** Ağırlıklar yaklaşık 730 MiB küçülüyor. Gerisi büyük olasılıkla örnekleyici için
  metin kodlayıcı gibi boştaki modellerin boşaltılmasından; bu ayrıca ölçülmedi.

---

<a id="submissions"></a>

## 📋 Makineye göre gönderimler

### 🖥️ NVIDIA GeForce RTX 5080 (16 GB) · AMD Ryzen 7 5700X3D

**Katkıda bulunan:** @watchowski · **GPU:** NVIDIA GeForce RTX 5080 (`16303 MiB`, `sm_120`, sürücü `621.47`, CUDA `13.5`, `360.00 W`) · **CPU:** AMD Ryzen 7 5700X3D 8-Core Processor (`16` iş parçacığı) · **RAM / İS:** `31.9 GiB`, Windows 11

<a id="3-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#3 · Qwen3-0.6B</b> — 520.6 → 477.6 tok/s (−8.3%), −149 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #12</summary>

**Gönderen:** @watchowski, [#12](https://github.com/AmaLS367/AmaFloat/issues/12) · **Tarih:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Model:** Qwen3-0.6B

#### 💻 GPU: kod çözme, BF16 ve `--hz`

400 token × 3 dönüşümlü tur.

| Varyant | Kod çözme, tok/s | VRAM | GEMV ağırlıkları | Yükleme | BF16'ya göre logitler |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 520.6 (507.5–527.3) | 7316 MiB (tüm GPU) | 1136.8 MiB | 1.56 s | — |
| `.amaf` → `--hz` | 477.6 (466.6–483.4) | 7167 MiB (tüm GPU) | 840.4 MiB | 2.24 s | aynı |
| **Δ** | **−8.3%** | **−149 MiB** | | | |

`-dirty` eki, [#13](https://github.com/AmaLS367/AmaFloat/issues/13) içinde belgelenen ve [#14](https://github.com/AmaLS367/AmaFloat/pull/14) ile birleştirilen Windows `loader.rs` taşınabilirlik düzeltmesidir.

#### 🧮 CPU: GEMV geçişi

Qwen3-0.6B, 596 M parametre, ağırlıklar 1137 → 785 MiB, 16 iş parçacığı, 10 geçişin medyanı.

| Varyant | Geçiş, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 33.022 | 36.1 |
| AmaFloat | 172.915 | 4.76 |
| **Δ** | **−80.9%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Oran | Sıkıştırma | Doğrulama (kod çözme) | Bit düzeyinde aynı |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.052 GB/s | 1.82 GB/s | evet |

</details>

<a id="4-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#4 · Qwen3.5-9B</b> — 3.0 → <b>71.1 tok/s</b> (+2238.8% / ×23.4), −2160 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #15</summary>

**Gönderen:** @watchowski, [#15](https://github.com/AmaLS367/AmaFloat/issues/15) · **Tarih:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Model:** Qwen3.5-9B

#### 💻 GPU: kod çözme, BF16 ve `--hz`

400 token × 3 dönüşümlü tur.

| Varyant | Kod çözme, tok/s | VRAM | GEMV ağırlıkları | Yükleme | BF16'ya göre logitler |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 3.0 (2.7–3.3) | 16280 MiB (tüm GPU) | 17076.0 MiB | 34.23 s | — |
| `.amaf` → `--hz` | 71.1 (70.9–71.2) | 14120 MiB (tüm GPU) | 11750.0 MiB | 30.36 s | max \|diff\| 0.125, argmax aynı |
| **Δ** | **+2238.8%** | **−2160 MiB** | | | |

[#12](https://github.com/AmaLS367/AmaFloat/issues/12) ile aynı `-dirty` `loader.rs` düzeltmesi ([#13](https://github.com/AmaLS367/AmaFloat/issues/13) / [#14](https://github.com/AmaLS367/AmaFloat/pull/14)). BF16 GEMV ağırlıkları (`17076.0 MiB`) GPU'nun `16303 MiB` VRAM'ini aşar ve Windows WDDM'de sistem RAM'ine taşar; `--hz` (`11750.0 MiB`) ise VRAM'de kalır.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Oran | Sıkıştırma | Doğrulama (kod çözme) | Bit düzeyinde aynı |
| :--- | ---: | ---: | ---: | :--- |
| 19306.3 → 12938.2 MB | 67.02 % | 0.636 GB/s | 0.744 GB/s | evet |

</details>

<a id="5-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#5 · gemma-4-E4B-it</b> — 83.7 → <b>97.8 tok/s</b> (+16.8%), −2142 MiB VRAM · <code>77b2beaf2bb8</code> · #16</summary>

**Gönderen:** @watchowski, [#16](https://github.com/AmaLS367/AmaFloat/issues/16) · **Tarih:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Model:** gemma-4-E4B-it

#### 💻 GPU: kod çözme, BF16 ve `--hz`

400 token × 3 dönüşümlü tur.

| Varyant | Kod çözme, tok/s | VRAM | GEMV ağırlıkları | Yükleme | BF16'ya göre logitler |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 83.7 (82.9–84.6) | 11765 MiB (tüm GPU) | 8700.0 MiB | 17.36 s | — |
| `.amaf` → `--hz` | 97.8 (96.8–98.8) | 9623 MiB (tüm GPU) | 6102.0 MiB | 20.18 s | aynı |
| **Δ** | **+16.8%** | **−2142 MiB** | | | |

`77b2beaf2bb8`, [#14](https://github.com/AmaLS367/AmaFloat/pull/14) numaralı PR'ın commit'idir (`master` dalına `4c0726c` olarak alındı). Gönderilen JSON'da `tok_s`, tamamlanan 2 turu birleştirir (`runs: 2`).

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Oran | Sıkıştırma | Doğrulama (kod çözme) | Bit düzeyinde aynı |
| :--- | ---: | ---: | ---: | :--- |
| 15992.6 → 10732.2 MB | 67.11 % | 0.644 GB/s | 1.0 GB/s | evet |

</details>

<a id="6-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#6 · Qwen3-4B-Instruct-2507</b> — 108.5 → <b>131.2 tok/s</b> (+21.0%), −2080 MiB VRAM · <code>77b2beaf2bb8</code> · #17</summary>

**Gönderen:** @watchowski, [#17](https://github.com/AmaLS367/AmaFloat/issues/17) · **Tarih:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Model:** Qwen3-4B-Instruct-2507

#### 💻 GPU: kod çözme, BF16 ve `--hz`

400 token × 3 dönüşümlü tur.

| Varyant | Kod çözme, tok/s | VRAM | GEMV ağırlıkları | Yükleme | Prefill | BF16'ya göre logitler |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 108.5 (108.3–108.5) | 10041 MiB (tüm GPU) | 7671.9 MiB | 8.42 s | 255.8 tok/s | — |
| `.amaf` → `--hz` | 131.2 (130.9–131.4) | 7961 MiB (tüm GPU) | 5404.8 MiB | 10.07 s | 175.8 tok/s | aynı |
| **Δ** | **+21.0%** | **−2080 MiB** | | | | |

`77b2beaf2bb8`, [#14](https://github.com/AmaLS367/AmaFloat/pull/14) numaralı PR'ın commit'idir (`master` dalına `4c0726c` olarak alındı). İki varyant da 16 GB VRAM'e sığar.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Oran | Sıkıştırma | Doğrulama (kod çözme) | Bit düzeyinde aynı |
| :--- | ---: | ---: | ---: | :--- |
| 8045.0 → 5434.7 MB | 67.55 % | 1.302 GB/s | 2.036 GB/s | evet |

</details>

<a id="7-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#7 · Mistral-7B-Instruct-v0.2</b> — 65.7 → <b>83.6 tok/s</b> (+27.2%), −3808 MiB VRAM · <code>77b2beaf2bb8</code> · #18</summary>

**Gönderen:** @watchowski, [#18](https://github.com/AmaLS367/AmaFloat/issues/18) · **Tarih:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Model:** Mistral-7B-Instruct-v0.2

#### 💻 GPU: kod çözme, BF16 ve `--hz`

400 token × 3 dönüşümlü tur.

| Varyant | Kod çözme, tok/s | VRAM | GEMV ağırlıkları | Yükleme | Prefill | BF16'ya göre logitler |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 65.7 (65.7–65.8) | 16043 MiB (tüm GPU) | 13812.0 MiB | 15.76 s | 190.9 tok/s | — |
| `.amaf` → `--hz` | 83.6 (83.5–83.6) | 12235 MiB (tüm GPU) | 9521.0 MiB | 18.13 s | 109.3 tok/s | max \|diff\| 0.0938, argmax aynı |
| **Δ** | **+27.2%** | **−3808 MiB** | | | | |

`77b2beaf2bb8`, [#14](https://github.com/AmaLS367/AmaFloat/pull/14) numaralı PR'ın commit'idir (`master` dalına `4c0726c` olarak alındı). İki varyant da 16 GB VRAM'e sığar (BF16, 16043 MiB ile 16303 MiB tavanına yakındır).

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Oran | Sıkıştırma | Doğrulama (kod çözme) | Bit düzeyinde aynı |
| :--- | ---: | ---: | ---: | :--- |
| 14483.5 → 9700.8 MB | 66.98 % | 1.043 GB/s | 0.9 GB/s | evet |

</details>

<a id="8-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#8 · Qwen3-8B</b> — 2.6 → <b>70.6 tok/s</b> (+2610.6% / ×27.1), −2541 MiB VRAM · <code>77b2beaf2bb8</code> · #19</summary>

**Gönderen:** @watchowski, [#19](https://github.com/AmaLS367/AmaFloat/issues/19) · **Tarih:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Model:** Qwen3-8B

#### 💻 GPU: kod çözme, BF16 ve `--hz`

400 token × 3 dönüşümlü tur.

| Varyant | Kod çözme, tok/s | VRAM | GEMV ağırlıkları | Yükleme | Prefill | BF16'ya göre logitler |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 2.6 (2.6–2.7) | 16166 MiB (tüm GPU) | 15622.0 MiB | 22.0 s | 3.1 tok/s | — |
| `.amaf` → `--hz` | 70.6 (70.2–70.9) | 13625 MiB (tüm GPU) | 10910.3 MiB | 25.57 s | 87.5 tok/s | max \|diff\| 0.1875, argmax aynı |
| **Δ** | **+2610.6%** | **−2541 MiB** | | | | |

`77b2beaf2bb8`, [#14](https://github.com/AmaLS367/AmaFloat/pull/14) numaralı PR'ın commit'idir (`master` dalına `4c0726c` olarak alındı). BF16 GEMV ağırlıkları (`15622.0 MiB`), KV önbelleği ve çalışma arabellekleriyle birlikte `16303 MiB` VRAM'i aşar ve Windows WDDM'de ana makine RAM'ine taşar; `--hz` (`10910.3 MiB` ağırlık, toplam `13625 MiB`) ise VRAM'de kalır.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Oran | Sıkıştırma | Doğrulama (kod çözme) | Bit düzeyinde aynı |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 0.643 GB/s | 0.913 GB/s | evet |

</details>

<a id="9-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#9 · Llama-3.1-8B-Instruct</b> — 5.3 → <b>79.4 tok/s</b> (+1398.1% / ×15.0), −2838 MiB VRAM · <code>77b2beaf2bb8</code> · #20</summary>

**Gönderen:** @watchowski, [#20](https://github.com/AmaLS367/AmaFloat/issues/20) · **Tarih:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Model:** Llama-3.1-8B-Instruct

#### 💻 GPU: kod çözme, BF16 ve `--hz`

400 token × 3 dönüşümlü tur.

| Varyant | Kod çözme, tok/s | VRAM | GEMV ağırlıkları | Yükleme | Prefill | BF16'ya göre logitler |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 5.3 (5.2–5.4) | 16171 MiB (tüm GPU) | 15316.0 MiB | 23.7 s | 6.7 tok/s | — |
| `.amaf` → `--hz` | 79.4 (79.2–79.5) | 13333 MiB (tüm GPU) | 10569.0 MiB | 26.51 s | 108.4 tok/s | max \|diff\| 0.1094, argmax aynı |
| **Δ** | **+1398.1%** | **−2838 MiB** | | | | |

`77b2beaf2bb8`, [#14](https://github.com/AmaLS367/AmaFloat/pull/14) numaralı PR'ın commit'idir (`master` dalına `4c0726c` olarak alındı). BF16 GEMV ağırlıkları (`15316.0 MiB`), KV önbelleği ve çalışma arabellekleriyle birlikte Windows WDDM'de ana makine RAM'ine taşar; `--hz` (`10569.0 MiB` ağırlık, toplam `13333 MiB`) ise VRAM'de kalır.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Oran | Sıkıştırma | Doğrulama (kod çözme) | Bit düzeyinde aynı |
| :--- | ---: | ---: | ---: | :--- |
| 16060.6 → 10762.1 MB | 67.01 % | 0.83 GB/s | 0.866 GB/s | evet |

</details>

<a id="11-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#11 · SenseNova-Loop-9B</b> — BF16 için bellek yetmiyor, <code>--hz</code> <b>41.4 tok/s</b> · <code>44d8fd8399bc</code> · #36</summary>

**Gönderen:** @watchowski, [#36](https://github.com/AmaLS367/AmaFloat/issues/36) · **Tarih:** 2026-12-25 · **AmaFloat:** `44d8fd8399bc` · **Model:** SenseNova-Loop-9B

#### 💻 GPU: kod çözme, BF16 ve `--hz`

400 token × 3 dönüşümlü tur.

| Varyant | Kod çözme, tok/s | VRAM | GEMV ağırlıkları | Yükleme | Prefill | BF16'ya göre logitler |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | **başarısız**: bellek yetmiyor (sığmaz) | | | | | |
| `.amaf` → `--hz` | 41.4 (41.2–41.4) | 14332 MiB (tüm GPU) | 11577.5 MiB | 24.67 s | 49.3 tok/s | — |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Oran | Sıkıştırma | Doğrulama (kod çözme) | Bit düzeyinde aynı |
| :--- | ---: | ---: | ---: | :--- |
| 19318.9 → 12915.1 MB | 66.85 % | 0.486 GB/s | 0.698 GB/s | evet |

</details>

---

### 💻 NVIDIA GeForce RTX 4080 Laptop (12 GB) · Intel Core Ultra 9 185H

**Katkıda bulunan:** @compwiz21 · **GPU:** NVIDIA GeForce RTX 4080 Laptop GPU (`12282 MiB`, `sm_89`, sürücü `596.36`, CUDA `13.2` sürücü / `12.6` toolkit, dizüstünün fabrika güç sınırı) · **CPU:** Intel Core Ultra 9 185H (`22` mantıksal CPU) · **RAM / İS:** `31.4 GiB`, Windows 11 (yerel)

<a id="10-nvidia-geforce-rtx-4080-laptop-gpu"></a>
<details>
<summary><b>#10 · Qwen3-0.6B</b> — 267.1 → <b>272.4 tok/s</b> (+2.0%), −256 MiB VRAM · <code>9ca72d910d05</code> · #21</summary>

**Gönderen:** @compwiz21, [#21](https://github.com/AmaLS367/AmaFloat/issues/21) · **Tarih:** 2026-12-13 · **AmaFloat:** `9ca72d910d05` · **Model:** Qwen3-0.6B

#### 💻 GPU: kod çözme, BF16 ve `--hz`

400 token × 3 dönüşümlü tur.

| Varyant | Kod çözme, tok/s | VRAM | GEMV ağırlıkları | Yükleme | Prefill | BF16'ya göre logitler |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 267.1 (262.2–271.1) | 3816 MiB (tüm GPU) | 1136.8 MiB | 9.75 s | 214.0 tok/s | — |
| `.amaf` → `--hz` | 272.4 (244.9–287.1) | 3560 MiB (tüm GPU) | 831.4 MiB | 17.71 s | 61.8 tok/s | aynı |
| **Δ** | **+2.0%** | **−256 MiB** | | | | |

[Gönderimden](https://github.com/AmaLS367/AmaFloat/issues/21) notlar: yerel Windows derlemesi (MSVC + CUDA 12.6, `--no-build`); `--cool-to` yok, bu yüzden `--hz` turları arasında dizüstünün ısıl dalgalanması görülür (`244.9–287.1 tok/s`); `--hz` prefill'i ~3.5× daha yavaştı (`61.8` ve `214.0 tok/s`), yükleme ~1.8× daha uzundu (`17.71` ve `9.75 s`). Çalıştırma sırasında makinenin boşta olduğu garanti edilmedi (22 iş parçacıklı melez CPU'nun zamanlaması da aşağıdaki CPU GEMV hızını etkileyebilir).

#### 🧮 CPU: GEMV geçişi

Qwen3-0.6B, 596 M parametre, ağırlıklar 1136.8 → 785.6 MiB, 22 iş parçacığı, 10 geçişin medyanı, kayıpsız (maks bağıl fark `7.8e-4`).

| Varyant | Geçiş, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 96.928 | 12.3 |
| AmaFloat | 466.722 | 1.76 |
| **Δ** | **−79.2%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Oran | Sıkıştırma | Doğrulama (kod çözme) | Bit düzeyinde aynı |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.475 GB/s | 0.81 GB/s | evet |

</details>

---

### 💻 NVIDIA GeForce RTX 2050 (4 GB) · Intel Core i7-12650H

**Katkıda bulunan:** @wizardpro417-design · **GPU:** NVIDIA GeForce RTX 2050 (`4096 MiB`, `sm_86`, sürücü `617.14`, CUDA `13.4`) · **CPU:** Intel Core i7-12650H (`16` iş parçacığı) · **RAM / İS:** `31.7 GiB`, Windows 11

<a id="2-nvidia-geforce-rtx-2050"></a>
<details>
<summary><b>#2 · Qwen3-0.6B</b> — 43.9 → 28.6 tok/s (−34.8%), +320 MiB boş VRAM · <code>5114e0b010cf-dirty</code> · #4</summary>

**Gönderen:** @wizardpro417-design, [#4](https://github.com/AmaLS367/AmaFloat/issues/4) · **Tarih:** 2026-12-10 · **AmaFloat:** `5114e0b010cf-dirty` · **Model:** Qwen3-0.6B

#### 💻 GPU: kod çözme, BF16 ve `--hz`

Kod çözme, 400 token'lık 3 dönüşümlü turda ölçüldü. Boş VRAM ve yükleme süresi, çıktının bit düzeyinde aynı olduğunu da doğrulayan ayrı bir `amafloat-run.exe --ctx 4096` denetiminden gelir.

| Varyant | Kod çözme, tok/s | Boş VRAM | GEMV ağırlıkları | Yükleme süresi | BF16'ya göre logitler |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 43.9 (43.4–45.0) | 2301 MiB | 1136.8 MiB | 3.45 s | temel |
| `.amaf` → `--hz` | 28.6 (28.0–29.7) | 2621 MiB | 802.3 MiB | 2.90 s | aynı |
| **Δ** | **−34.8%** | **+320 MiB** | **−334.5 MiB** | **−0.55 s** | |

[Gönderim notları](https://github.com/AmaLS367/AmaFloat/issues/4) `-dirty` ekini açıklar: katkıda bulunan, Windows uyumluluğu için `loader.rs` içindeki yalnızca Unix'te bulunan `read_exact_at`'i taşınabilir konumlama ve okuma işlemleriyle değiştirdi.

#### 🧮 CPU: GEMV geçişi

Qwen3-0.6B, 596 M parametre, ağırlıklar 1137 → 785 MiB, 16 iş parçacığı, 10 geçişin medyanı.

| Varyant | Geçiş, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 24.246 | 49.16 |
| AmaFloat | 151.419 | 5.44 |
| **Δ** | **−84%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Oran | Sıkıştırma | Doğrulama (kod çözme) | Bit düzeyinde aynı |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.426 GB/s | 1.854 GB/s | evet |

</details>

---

### 🔴 AMD Radeon RX 9070 (16 GB) · AMD Ryzen 5 9600X

**Katkıda bulunan:** @juanda-097 · **GPU:** AMD Radeon RX 9070 (`16304 MiB`, `gfx1201`, Mesa 26.3.3 RADV) · **CPU:** AMD Ryzen 5 9600X · **RAM / OS:** `45.9 GiB`, PikaOS 4, Linux 7.4.0

<a id="14-amd-radeon-rx-9070"></a>
<details>
<summary><b>#14 · Qwen3.5-0.8B, Qwen3-4B, Qwen3-8B, Gemma-4-E4B, Llama-3.1-8B</b> — Vulkan, −13.5% / <b>+4.8%</b> / <b>+6.0%</b> · <code>24e9e5f178fb</code> · #48</summary>

**Gönderen:** @juanda-097 — [#48](https://github.com/AmaLS367/AmaFloat/issues/48) · **Tarih:** 2026-12-30 (`benchmark.py`), 2026-12-29 (4B ve 8B)

#### 💻 GPU: `benchmark.py --suite vulkan,codec` ile Qwen3.5-0.8B

400 token × 3 dönüşümlü tur, AmaFloat `29681d087419`.

| Biçim | Çözme, tok/s | VRAM | GEMV ağırlıkları | Yükleme | Prefill | BF16'ya göre logit |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 271.7 (270.9–272.3) | 1518 MiB | 1434.1 MiB | 0.57 s | 357.2 tok/s | — |
| `.amaf` → `--hz` | 215.0 (214.7–215.3) | 1134 MiB | 1032.6 MiB | 1.55 s | 342.6 tok/s | aynı |
| **Δ** | **−20.9%** | **−384 MiB** | | | | |

#### 💻 GPU: `amafloat-run` ile Qwen3-4B-Instruct-2507 ve Qwen3-8B

PyPI 0.3.0, 400 token'lık istem ve 255 üretilen token, `--ctx 4096`, sırayla değişen 3 yeni çalıştırmanın ortalaması.

| Model | Biçim | Çözme, tok/s | VRAM | Yükleme | Prefill |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | BF16 | 67.87 | 8310 MiB | 2.97 s | 985.7 tok/s |
| Qwen3-4B-Instruct-2507 | `--hz` | 70.21 | 6120 MiB | 6.93 s | 799.9 tok/s |
| Qwen3-8B | BF16 | 37.41 | 16212 MiB | 5.54 s | 41.8 tok/s |
| Qwen3-8B | `--hz` | 38.93 | 11751 MiB | 12.88 s | 430.7 tok/s |

BF16 Qwen3-8B toplu prefill için VRAM bırakmıyor ve istemi token token okuyor; bu da farklı yuvarlıyor (en fazla \|diff\| 0.4062). İkisinde de `AMAF_VK_PREFILL=0` ile logit'ler aynıdır.

#### 💻 GPU: 2027-01-01 tarihli yeni ölçüm

`24e9e5f178fb` (v0.4.0) üzerinde `benchmark.py --suite vulkan` (Qwen3.5-0.8B için `--suite vulkan,codec`), 400 token. Gemma ve Llama logit'leri BF16 ile aynı. Qwen3.5-0.8B'nin `--hz` çözmesi 215.0'dan 236.0 tok/s'ye çıktı, BF16 değişmedi.

| Model | BF16 tok/s | `--hz` tok/s | Hızlanma | VRAM |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | 1518 → 1134 MiB |
| Qwen3-4B-Instruct-2507 | 69.6 | 72.9 | +4.8% | 8265 → 6075 MiB |
| gemma-4-E4B-it | 57.7 | 58.3 | +1.1% | 9107 → 6543 MiB |
| Llama-3.1-8B-Instruct | 39.2 | 41.4 | +5.7% | 15846 → 11321 MiB |
| Qwen3-8B | 38.3 | 40.6 | +6.0% | 16212 → 11695 MiB |

#### 🗜️ Kodek

| `.safetensors` → `.amaf` | Oran | Sıkıştırma | Doğrulama (çözme) | Bit düzeyinde aynı |
| :--- | ---: | ---: | ---: | :--- |
| 1746.9 → 1177.3 MB | 67.39 % | 1.925 GB/s | 4.653 GB/s | evet |

</details>

---

### 🍎 Apple M3 Max (40-core GPU, 128 GB)

**Katkıda bulunan:** @MarchLiu · **GPU:** Apple M3 Max, 40 cores (tümleşik, Metal 4) · **CPU:** Apple M3 Max (`16` iş parçacığı) · **RAM / OS:** `128 GiB` birleşik, macOS 26.6.2

<a id="12-apple-m3-max"></a>
<details>
<summary><b>#12 · Qwen3-0.6B</b> — 209.1 → 88.1 tok/s (−57.9%), −313 MiB ağırlık · <code>a9bfac396195</code> · #49</summary>

**Gönderen:** @MarchLiu — [#49](https://github.com/AmaLS367/AmaFloat/issues/49) · **Tarih:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **Model:** Qwen3-0.6B

#### 💻 GPU: çözme, BF16 ile `--hz` karşılaştırması (`--backend metal`)

128 token, ısınmadan sonra 3 çalıştırmanın medyanı, `--ctx 8192`. `amafloat-run` ile ölçüldü: `benchmark.py` içinde henüz Metal paketi yok.

| Biçim | Çözme, tok/s | GEMV ağırlıkları | Bellek tepesi | Prefill (23 tok) | Prefill (361 tok) | BF16'ya göre logit |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 209.1 | 1136.8 MiB | 3.07 GB | 804.9 tok/s | 2531.8 tok/s | — |
| `.amaf` → `--hz` | 88.1 | 823.5 MiB | 3.23 GB | 516.5 tok/s | 2069.3 tok/s | aynı |
| **Δ** | **−57.9%** | **−313 MiB** | | | | |

Gönderi aynı BF16 ağırlıklarla llama.cpp ile de karşılaştırıyor: 179.4 tok/s çözme ve aynı metin.

#### 🧮 CPU: GEMV geçişi

Qwen3-0.6B, 596 M parametre, ağırlıklar 1136.8 → 785.3 MiB, 16 iş parçacığı, 10 geçişin medyanı.

| Biçim | Geçiş, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 34.693 | 34.36 |
| AmaFloat | 113.341 | 7.27 |
| **Δ** | **−69.4%** | |

#### 🗜️ Kodek

| `.safetensors` → `.amaf` | Oran | Sıkıştırma | Doğrulama (çözme) | Bit düzeyinde aynı |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 805.3 MB | 53.57 % | 1.152 GB/s | 5.836 GB/s | evet |

</details>

<a id="13-apple-m3-max"></a>
<details>
<summary><b>#13 · Qwen3-8B</b> — 22.8 → 8.1 tok/s (−64.7%), −4731 MiB ağırlık · <code>a9bfac396195</code> · #50</summary>

**Gönderen:** @MarchLiu — [#50](https://github.com/AmaLS367/AmaFloat/issues/50) · **Tarih:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **Model:** Qwen3-8B

#### 💻 GPU: çözme, BF16 ile `--hz` karşılaştırması (`--backend metal`)

128 token, ısınmadan sonra 3 çalıştırmanın medyanı, `--ctx 8192`. `amafloat-run` ile ölçüldü: `benchmark.py` içinde henüz Metal paketi yok.

| Biçim | Çözme, tok/s | GEMV ağırlıkları | Bellek tepesi | Prefill (23 tok) | Prefill (361 tok) | BF16'ya göre logit |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 22.8 | 15622.0 MiB | 21.91 GB | 119.1 tok/s | 241.4 tok/s | — |
| `.amaf` → `--hz` | 8.1 | 10891.2 MiB | 16.92 GB | 35.6 tok/s | 148.1 tok/s | aynı |
| **Δ** | **−64.7%** | **−4731 MiB** | | | | |

Gönderi aynı BF16 ağırlıklarla llama.cpp ile de karşılaştırıyor: 21.3 tok/s çözme ve aynı metin.

#### 🧮 CPU: GEMV geçişi

Qwen3-8B, 7568 M parametre, ağırlıklar 14435.0 → 9927.4 MiB, 16 iş parçacığı, 10 geçişin medyanı.

| Biçim | Geçiş, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 174.209 | 86.89 |
| AmaFloat | 891.209 | 11.68 |
| **Δ** | **−80.5%** | |

#### 🗜️ Kodek

| `.safetensors` → `.amaf` | Oran | Sıkıştırma | Doğrulama (çözme) | Bit düzeyinde aynı |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 1.61 GB/s | 6.516 GB/s | evet |

</details>

---

### 🧮 Yalnızca CPU · Intel Core i7-3770 (*ref*)

**Katkıda bulunan:** geliştirici (*ref*, geliştirme makinesi değil) · **CPU:** Intel Core i7-3770 (`8` iş parçacığı, AVX2 yok) · **RAM / İS:** `16 GB`, Linux · **GPU:** yok

<a id="1-intel-core-i7-3770"></a>
<details>
<summary><b>#1 · Qwen3-0.6B</b> — CPU GEMV −82%, Codec 1.11 / 2.15 GB/s · <code>878f45b</code> · <em>ref</em></summary>

**Gönderen:** geliştirici (*ref*, geliştirme makinesi değil) · **AmaFloat:** `878f45b` · **Model:** Qwen3-0.6B

#### 🧮 CPU: GEMV geçişi

Qwen3-0.6B, 596 M parametre, ağırlıklar 1137 → 785 MiB.

| Varyant | Geçiş, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 79.2 | 15.1 |
| AmaFloat | 448.7 | 1.8 |
| **Δ** | **−82%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Oran | Sıkıştırma | Doğrulama (kod çözme) | Bit düzeyinde aynı |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.11 GB/s | 2.15 GB/s | evet |

</details>

---

# 📖 Nasıl çalışır

<a id="run-it"></a>

## 🏃 Çalıştır

Gereksinimler: Python 3.8+ (yalnızca standart kütüphane), Rust (stable, `rustup update stable`), git. GPU paketi için ayrıca CUDA toolkit (sürücü en az toolkit kadar yeni; bkz. [Kaynaktan derleme](cli.md#source-builds) ve [CUDA derleme yönergeleri](serving.md#2-build)).

```bash
git clone https://github.com/AmaLS367/AmaFloat.git
cd AmaFloat
python3 scripts/benchmark.py
```

Bu, [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) modelini (1.75 GB) `models/` içine indirir, dosyaları derler, makinenin desteklediği her paketi çalıştırır (dizüstünde 5–10 dk, çoğu derleme) ve şunları yazdırır:

- bir özet bloğu ve issue formunu doldurulmuş olarak açan bir bağlantı;
- `bench-results/<model>-<device>-<time>.json`: ölçülen her şey, ayrıca CPU / GPU / İS / sürücü / commit. Makine adı, kullanıcı adı ya da yol yok.

<a id="options"></a>

## 🎛️ Seçenekler

| Seçenek | Ne yapar |
| :--- | :--- |
| `--model DIR` | Yerel bir model klasörü ya da virgülle ayrılmış klasörler kullan (`config.json`, `tokenizer.json`, `*.safetensors`). |
| `--hf REPO` | Başka bir Hugging Face modeli ya da virgülle ayrılmış depolar indir (kısıtlı depolar için `HF_TOKEN`, yansı için `HF_ENDPOINT`). |
| `--group NAME` | Bir model grubu çalıştır: `auto` (GPU VRAM'ine ve RAM'e göre bir düzey seçer), `quick`, `4gb`, `8gb`, `12gb`, `16gb`, `all-fit` ya da virgülle ayrılmış katalog anahtarları/depolar. |
| `--list-groups` | Çalıştırmadan algılanan donanımı, otomatik seçilen grubu, ayarlanan parametreleri ve katalog modellerini yazdır. |
| `--dry-run` | İndirmeden, derlemeden ve çalıştırmadan planlanan modelleri ve parametreleri yazdır. |
| `--suite codec,cpu,gpu,vulkan` | Yalnızca bu paketleri çalıştır (varsayılan: `codec` + `cpu`, ayrıca `nvidia-smi` bir GPU görüyorsa `gpu`, yoksa Vulkan sürücüsü varsa `vulkan`). |
| `--vk-device N` | Vulkan: aygıt indisi (`gpu-bench list`'teki gibi; varsayılan: ilk harici GPU). |
| `--kvz` | GPU / Vulkan: `--kvz` ilet (kayıpsız sıkıştırılmış KV önbelleği). |
| `--cool-to 55` | GPU: her çalıştırmadan önce GPU'nun 55 °C'ye soğumasını bekle. Dizüstülerde önerilir. |
| `--ppl wikitext2 --ppl-tokens 1024` | GPU: iki varyantla perplexity de hesapla: `wikitext2`, WikiText-2 testini indirir (`wiki.test.raw`, SHA-256 denetlenir); ya da bir metin dosyası ver. |
| `--tokens 400 --rounds 3` | GPU: çalıştırma başına çözülen token, varyant başına dönüşümlü tur (ayarlanmazsa yavaş iGPU'larda kendiliğinden `128` × `2`'ye iner). |
| `--ctx N` | GPU: KV önbelleği uzunluğu (motor varsayılanı 4096, VRAM payı darsa kendiliğinden 2048'e iner). |
| `--threads N`, `--cpu-iters 10` | CPU: iş parçacığı sayısı (varsayılan hepsi), süre tutulan geçişler. |
| `--no-build` | `target/release` içinde zaten bulunan dosyaları yeniden kullan. |

Sonuçlar yalnızca aynı modelde karşılaştırılabilir, bu yüzden lütfen önce varsayılan modeli çalıştır; diğer modeller ek çalıştırma olarak memnuniyetle karşılanır. Desteklenen mimariler: Qwen3.5, SenseNova-Loop, Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3, LFM3, Gemma 4, Nanbeige 4.3, Phi-3 / Phi-3.5 / Phi-4-mini (GPU paketi); codec ve CPU paketleri her BF16 `.safetensors` checkpoint'ini kabul eder.

<a id="what-is-measured"></a>

## 📏 Ne ölçülür

| Paket | Çalıştırılabilir dosya | Ölçüm |
| :--- | :--- | :--- |
| 🗜️ **codec** | `amafloat compress`, `amafloat verify` | `.safetensors` → `.amaf` boyutu, sıkıştırma hızı ve `.amaf`'ın özgün dosyaya geri çözüldüğünün bayt bayt denetimi. |
| 🧮 **cpu** | `amafloat bench` | Modelin her doğrusal ağırlığıyla bir GEMV (çözülen bir token'ın ağırlık trafiği), normal BF16 ve `mistral.rs --cpu --isq amaf`'ın kullandığı AmaFloat düzeni. 10 geçişin medyanı, iki varyant dönüşümlü; AmaFloat düzeni önce geri çözülüp bit bit denetlenir. BF16 temeli yalın bir vektörleştirilmiş çekirdektir (AVX2+FMA / NEON), bu yüzden bellek bant genişliğine yakın çalışır. |
| 💻 **gpu** | `amafloat-run` | CUDA megakernel'iyle batch 1 açgözlü kod çözme: BF16'da özgün `.safetensors` ve `--hz` ile `.amaf` (ağırlıklar VRAM'de Huffman kodlu kalır). 400 token (`--ignore-eos`), 3 dönüşümlü tur, ortalama (min–maks). VRAM, `nvidia-smi`'nin süreç için bildirdiğidir. `--hz` çalıştırmasının son konum logitleri BF16 çalıştırmasıyla karşılaştırılır: `identical`, bit bit aynı demektir. |

<a id="how-results-are-added"></a>

## 📜 Sonuçlar nasıl eklenir

- Bir gönderim = bir issue = [Gönderimler](#submissions) altında bir kayıt, ayrıca [GPU](#gpu-results) ya da [CPU](#cpu-results) tablosunda bir satır. Kayıt issue'ya bağlantı verir.
- İkisi de issue'ya ekli JSON'dan üretilir, yani sayılar elle düzenlenmez:

  ```bash
  python3 scripts/benchmark.py --section results.json --number 2 --issue 42 --by @user   # or --section - to paste the JSON
  ```

  Özet satırını ve bölümü yazdırır; bunları tabloya ve makine grubuna yapıştır.
- Değiştirilmiş bir checkout'tan (`-dirty` commit) gelen çalıştırmalar yalnızca değişiklik issue'da açıklanmışsa eklenir.
- Diğerleriyle uyuşmayan bir sonuç atılmaz: yeniden çalıştırılmasını ister ve bir not ekleriz.
- *ref* ile işaretli gönderimler, geliştirici tarafından geliştirme için kullanılmayan bir makinede çalıştırıldı.

---

⬅️ [Model ölçümleri](model-benchmarks.md) · [🌐 Tüm diller](../README.md)
