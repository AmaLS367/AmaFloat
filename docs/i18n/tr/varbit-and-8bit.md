🌐 [English](../../../docs/varbit-and-8bit.md) · [Русский](../ru/varbit-and-8bit.md) · [简体中文](../zh-CN/varbit-and-8bit.md) · [日本語](../ja/varbit-and-8bit.md) · [한국어](../ko/varbit-and-8bit.md) · [Español](../es/varbit-and-8bit.md) · [Português (Brasil)](../pt-BR/varbit-and-8bit.md) · [Français](../fr/varbit-and-8bit.md) · [Deutsch](../de/varbit-and-8bit.md) · [Italiano](../it/varbit-and-8bit.md) · **Türkçe**

[Genel bakış](README.md) · [Komut satırı](cli.md) · [Sunucu](serving.md) · [Difüzyon](diffusion.md) · [ComfyUI](comfyui.md) · [Eski GPU'lar](older-gpus.md) · [Gizli kuantizasyon](hidden-quantization.md) · **Her bit genişliği ve 8 bit** · [Model ölçümleri](model-benchmarks.md) · [Topluluk ölçümleri](community-benchmarks.md)

> Bu sayfa bir çeviridir. [İngilizce aslından](../../varbit-and-8bit.md) farklıysa aslı geçerlidir.

---

# 🔢 Her bit genişliği ve 8 bit çıkarım

AmaFloat'un kayıpsız entropi kodlaması 16 bitlik `BF16` ile sınırlı değildir: **1 ile 64 arası her bit genişliğini** işler (`4`, `8`, `12`, `16`, `24`, `32`, `64`, ...). `.amaf` kapsayıcısı hepsini sıkıştırır; CPU ve CUDA GEMV'leri 8 bit (`FP8 E4M3`, `FP8 E5M2`, `INT8`, `UINT8`), 16 bit (`BF16`, `F16`) ve 32 bit (`F32`) ağırlıkları anında çözer.

[Nasıl çalışır](#how-it-works) · [Sıkıştırma](#compression) · [GPU çıkarımı](#gpu-inference) · [Çekirdek mikro ölçümü](#kernel-microbenchmark) · [Çözümleme](#analysis)

<a id="how-it-works"></a>

## ⚙️ Nasıl çalışır

### 1. Evrensel bit genişliği codec'i (`amafloat-core::varbit`, `.amaf` v2 ve sonrası)

- **Önce MSB düzlemleri.** Her `W` bitlik değer (`1..=64`), MSB'den LSB'ye en çok 8 bitlik düzlemlere bölünür: `8 → [8]`, `12 → [8, 4]`, `16 → [8, 8]`, `32 → [8, 8, 8, 8]`, `64 → 8 × [8]`.
- **Düzlem başına bir kip.** Kodlayıcı her düzlem için sembol sıklıklarını sayar ve en küçük kayıpsız gösterimi seçer:

  | Kip | Ne zaman | Yük |
  | :--- | :--- | :--- |
  | `Constant` | tüm değerler aynı | 0 bayt; yükseltilmiş `F32` / `I32` / `I64`'ün sıfır olan düşük baytlarını kaldırır |
  | `Huffman` | çarpık dağılım | uzunluğu sınırlı kanonik Huffman (`MAX_LEN = 12`), paralel çözme için `u32` sözcük sınırlarında bağımsız `block_size` bloklarına bölünmüş |
  | `Raw` | entropi, kazanç için fazla yüksek | bit düzeyinde paketlenmiş tam değerler |

- **Kapsayıcı.** `amafloat analyze`, `compress`, `decompress` ve `verify`, her standart `.safetensors` dtype'ını işler (`BF16`, `F16`, `F32`, `F64`, `F8_E4M3`, `F8_E5M2`, `I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`, `BOOL`) ve `.amaf` v1 dosyalarını hâlâ okur.

### 2. `LB = 8 / 10 / 12`, GEMV için matris başına seçilir

Warp dönüşümlü `HgemvLayout` / `Hgemv8Layout` içinde Huffman kod uzunluğu sınırı `LB`, `hgemv::choose_lb(&hist)` ile **matris başına** seçilir:

| Ağırlıklar | `LB` | LUT | Doldurma denetimi başına sembol | Neden |
| :--- | ---: | ---: | ---: | :--- |
| 16 bit `BF16` | 8 | 256 girdi | 4 | en hızlısı |
| 8 bit `FP8` / `INT8` | 10 | 1024 girdi | 3 | 256 sembollü yoğun bir alfabe `LB = 8`'de Kraft sınırına çarpar ($2^8 = 256$) ve 8 bit/sembolde kalır (100 % boyut); `LB = 10` küçülmenin neredeyse tamamını korur (`LB = 12`'ye göre +0.6–1.3 yüzde puanı boyut) ve ~15 % daha hızlı çözer |
| 8 bit, çok çarpık | 12 | 4096 girdi | 2 | yalnızca `LB = 12`, `LB = 10`'a göre > 2 % daha kazandırıyorsa |

`hgemv8_lb8`, `hgemv8_lb10` ve `hgemv8_lb12`'nin hepsi aynı PTX'e derlenir (`kernels/hgemv.cu`) ve çalışma anında her matrisin `lb` değerine göre seçilir; böylece 16 bit ve 8 bit ağırlıklar yeniden derlemeden yan yana çalışır. `LB = 10` ile bir parçanın 8 ağırlığı 3, 3, 2'lik gruplar hâlinde çözülür; bit akışının kendisi gruplamaya bağlı değildir. Vulkan, Metal ve CPU çözücüleri üçünü de destekler.

## 📊 Ölçümler

Tüm ölçümler: **NVIDIA GeForce RTX 3050 Laptop GPU** (4 GB, `sm_86`, 40 W güç sınırı). 8 bitlik modeller, özgün BF16 ağırlıklardan satır başına simetrik absmax kuantizasyonuyla (`I8` ve OCP `F8_E4M3`) ve satır başına `F32` ölçeklerle (`*_scale`) yapıldı; 1D norm / bias tensörleri olduğu gibi bırakıldı.

<a id="compression"></a>

### 🗜️ 1. Kayıpsız `.safetensors` → `.amaf` (8 bitlik modeller)

| Model | 8 bitlik biçim | Kaynak | `.amaf` | Oran | Bit / ağırlık | Gidiş dönüş |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3.5-0.8B** | `INT8 (I8)` | 0.878 GB | 0.782 GB | **89.04 %** | 7.127 | bit düzeyinde aynı (734/734 tensör, 2.39 GB/s) |
| **Qwen3.5-0.8B** | `FP8 (F8_E4M3)` | 0.878 GB | 0.725 GB | **82.56 %** | 6.610 | bit düzeyinde aynı (734/734 tensör, 2.45 GB/s) |
| **LFM3-1.7B** | `INT8 (I8)` | 1.732 GB | 1.530 GB | **88.33 %** | 7.067 | bit düzeyinde aynı (440/440 tensör, 1.41 GB/s) |
| **LFM3-1.7B** | `FP8 (F8_E4M3)` | 1.732 GB | 1.434 GB | **82.82 %** | 6.628 | bit düzeyinde aynı (440/440 tensör, 1.59 GB/s) |

- **`FP8 (F8_E4M3)`**, 8 bit kuantizasyonun üstüne **17.2–17.4 %** daha küçülür (6.61–6.63 bit/ağırlık): 4 bitlik üssü güçlü biçimde çarpıktır.
- **`INT8 (I8)`** **11.0–11.7 %** daha küçülür (7.07–7.13 bit/ağırlık).
- Aynı checkpoint'lerdeki `F32` ölçek tensörleri **43–71 %** düzeyine sıkışır.

<a id="gpu-inference"></a>

### ⚡ 2. Uçtan uca GPU çıkarımı (`amafloat-run`, Qwen3.5-0.8B)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/8bit-benchmarks-dark.svg">
  <img src="../../assets/8bit-benchmarks-light.svg" alt="RTX 3050'de Qwen3.5-0.8B: BF16, FP8 E4M3 ve INT8 için GEMV ağırlık VRAM'i ve kod çözme hızı, düz ve AmaFloat --hz ile" width="900">
</picture>

İstem `"The capital of France is"`, açgözlü, 64 token, 3 dönüşümlü turun ortalaması (2026-12-18). 8 bit ağırlıklar işlem başına CUDA Graphs yolunda çalışır (`--no-mega`); BF16 `--hz` yalnızca kalıcı megakernel'de çalışır, bu yüzden BF16 satırları iki yolu da gösterir.

| Kip | GEMV ağırlıkları | Süreç VRAM'i | Boş VRAM | Kod çözme | Çıktı |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **BF16** (işlem başına) | 1434.1 MiB | 1638 MiB | 2139 / 4096 MiB | 94.47 tok/s (10.59 ms/tok) | `Paris.` (aynı) |
| **BF16** (megakernel) | 1434.1 MiB | 1640 MiB | 2137 / 4096 MiB | 103.02 tok/s (9.71 ms/tok) | `Paris.` (aynı) |
| **BF16 + `--hz`** (megakernel, `lb=8`) | 988.6 MiB (**−446 MiB**) | 1192 MiB (**−448 MiB**) | 2585 / 4096 MiB | **126.30 tok/s** (**+22.6 %**) | `Paris.` (aynı) |
| **FP8 E4M3** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 167.15 tok/s (5.98 ms/tok) | `Paris.` (aynı) |
| **FP8 E4M3 + `--hz`** (`lb=10`) | 634.9 MiB (**−84.7 MiB / −11.8 %**) | 838 MiB (**−96 MiB**) | 2939 / 4096 MiB | 125.21 tok/s (7.99 ms/tok) | `Paris.` (aynı) |
| **INT8** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 165.40 tok/s (6.05 ms/tok) | `Paris.` (aynı) |
| **INT8 + `--hz`** (`lb=10`) | 683.0 MiB (**−36.6 MiB / −5.1 %**) | 902 MiB (**−32 MiB**) | 2875 / 4096 MiB | 124.66 tok/s (8.02 ms/tok) | `Paris.` (aynı) |

<a id="kernel-microbenchmark"></a>

### 🔬 3. Matris başına CUDA çekirdek mikro ölçümü

`gemv-bench hg8`, Qwen3.5-0.8B `F8_E4M3`, `lb=10` (varsayılan):

| Matris | Şekil | Sıkıştırılmış | `pgemv8` (düz) | `hgemv8_lb10` (Huffman) | Uyuşmazlıklar |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `embed_tokens.weight` | 248320 × 1024 | 85.7 % | 1580.3 µs (160.9 GB/s) | 2362.1 µs (92.3 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_qkv` | 6144 × 1024 | 88.9 % | 43.2 µs (145.7 GB/s) | 56.6 µs (98.9 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_z` | 2048 × 1024 | 96.3 % | 17.6 µs (119.5 GB/s) | 25.0 µs (80.8 GB/s eff.) | 0 |
| `layers.0.linear_attn.out_proj` | 1024 × 2048 | 95.9 % | 16.6 µs (126.7 GB/s) | 20.9 µs (96.1 GB/s eff.) | 0 |
| `layers.0.mlp.down_proj` | 1024 × 3584 | 89.8 % | 26.5 µs (138.8 GB/s) | 32.7 µs (100.7 GB/s eff.) | 0 |

<a id="analysis"></a>

## 🧠 Çözümleme ve sonraki adım

- ✅ **Kesin.** 7 uçtan uca çalıştırmanın hepsi aynı açgözlü çıktıyı verir ve `hgemv8_lb10`, her matriste `pgemv8` ile **0 uyuşmazlıkla** eşleşir.
- 💾 **VRAM.** `FP8 E4M3`'te AmaFloat, 0.8B'lik bir modelde **96 MiB** canlı VRAM kazandırır (4B–7B FP8 modellerde ~0.5–0.9 GiB), FP8'in kendisinden öte bir kayıp olmadan.
- 🐢 **8 bit Huffman neden düz 8 bitten yavaş:**
  1. Düz 8 bit (`pgemv8`), BF16'nın bellek trafiğini zaten yarıya indirir (~167 tok/s).
  2. Daha uzun kodlar daha çok doldurma demektir: `LB = 12` her 2 sembolde, `LB = 10` her 3, `LB = 8` her 4 sembolde denetler.
  3. Çözme ALU / paylaşılan bellekle sınırlıdır: `LB = 8` bile (doldurma başına 4 sembol, boyut kazancı yok) `pgemv8`'in yalnızca x0.77–0.87'sine ulaşır.
- ⚡ **Birleşik LUT (yapıldı).** Her `u32` LUT girdisi artık çözülen değeri ve kod uzunluğunu tutar (`bf16_bits << 16 | len`, her 8 bitlik biçim için kesin); böylece bir ağırlık, birbirine bağlı iki okuma (`lut` → `val_lut`) yerine paylaşılan bellekten tek okumaya mal olur. `pgemv8`'e göre çekirdek hızı x0.50–0.60'tan **x0.59–0.67**'ye çıktı (0 uyuşmazlık); Qwen3.5-0.8B FP8 `--hz` 111 tok/s, düzü 163 tok/s hızında kod çözer.
- 🚀 **`LB = 10` (yapıldı).** Doldurma denetimi başına 2 yerine 3 sembol: çekirdek hızı `pgemv8`'in x0.67–0.79'u (CUDA, birleşik LUT dahil), Vulkan'da x0.58–0.62 (`LB = 12`'de x0.45'ti); Qwen3.5-0.8B `--hz`, aynı çıktıyla **125 tok/s** (FP8 ve INT8) hızında kod çözer, düz hâli 167 / 165 tok/s. `LB = 10` boyuttan biraz verir (GEMV ağırlıkları FP8'de `LB = 12`'ye göre `627.0 → 634.9 MiB`). Yukarıdaki tablolar iki değişikliği de içerir.

Grafikler, [`assets/benchmarks.json`](../../assets/benchmarks.json) dosyasından `python3 scripts/render_benchmarks.py` ile çizilir; CI onu `--check` ile çalıştırır ve yukarıdaki bir grafik ya da tablo artık JSON ile eşleşmiyorsa başarısız olur.

---

⬅️ [Gizli kuantizasyon](hidden-quantization.md) · [🌐 Tüm diller](../README.md) · [Model ölçümleri](model-benchmarks.md) ➡️
