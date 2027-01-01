🌐 [English](../../../docs/model-benchmarks.md) · [Русский](../ru/model-benchmarks.md) · [简体中文](../zh-CN/model-benchmarks.md) · [日本語](../ja/model-benchmarks.md) · [한국어](../ko/model-benchmarks.md) · [Español](../es/model-benchmarks.md) · [Português (Brasil)](../pt-BR/model-benchmarks.md) · [Français](../fr/model-benchmarks.md) · [Deutsch](../de/model-benchmarks.md) · [Italiano](../it/model-benchmarks.md) · **Türkçe**

[Genel bakış](README.md) · [Komut satırı](cli.md) · [Sunucu](serving.md) · [Difüzyon](diffusion.md) · [ComfyUI](comfyui.md) · [Eski GPU'lar](older-gpus.md) · [Gizli kuantizasyon](hidden-quantization.md) · [Her bit genişliği ve 8 bit](varbit-and-8bit.md) · **Model ölçümleri** · [Topluluk ölçümleri](community-benchmarks.md)

> Bu sayfa bir çeviridir. [İngilizce aslından](../../model-benchmarks.md) farklıysa aslı geçerlidir.

---

# 📊 Model ölçümleri

Bağımsız megakernel (`amafloat-run`), aşağıdaki her modeli aynı ağırlıklardan üç şekilde çalıştırır. Bunlar bu modeller ve GPU'lar için ölçülmüş sonuçlardır, genel bir hızlanma iddiası değildir.

[RTX 3050](#rtx-3050) · [Spekülatif ve MTP](#speculative-decoding) · [4 GB'ta Gemma 4](#gemma-4-e2b-in-4-gb) · [T4](#t4) · [Nanbeige4.3-3B](#nanbeige43-3b-looped-layers) · [Phi-4-mini / Phi-3.5-mini](#phi-4-mini-and-phi-35-mini) · [Qwen4-35B-A3B](#qwen4-35b-a3b-routed-experts-in-host-ram) · [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b-full-precision-in-48-gb) · [Dory 2.0 4B](#dory-20-4b-four-loops-on-a-t4) · [Diskteki boyut](#size-on-disk) · [Kalite](#quality) · [Yöntem](#methodology) · [Yeniden üretme](#reproduce)

## ⚙️ Aynı ağırlıkları çalıştırmanın üç yolu

| Varyant | Komut | Diskte | In VRAM |
| :--- | :--- | :--- | :--- |
| **safetensors → BF16** | `amafloat-run --model DIR` | özgün checkpoint | BF16 |
| **`.amaf` → BF16** | `--weights model.amaf` | ~67 % | BF16, yüklenirken çözülür |
| **`.amaf` → `--hz`** | `--weights model.amaf --hz` | ~67 % | Huffman kodlu, GEMV'lerin içinde çözülür |

<a id="rtx-3050"></a>

## 💻 RTX 3050 Laptop · 4 GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-3050-benchmarks-dark.svg">
  <img src="../../assets/rtx-3050-benchmarks-light.svg" alt="RTX 3050: SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B, LFM3-1.7B ve Gemma-4-E2B-it için toplam VRAM ve kod çözme hızı, BF16 ve AmaFloat --hz" width="900">
</picture>

| Model | Varyant | Yükleme | VRAM (toplam) | GEMV ağırlıkları | Kod çözme, tok/s | BF16'ya göre | PPL | BF16'ya göre logitler |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **SmolLM2-360M** | safetensors → BF16 | 0.54 s | 936 MiB | 690 MiB | 195.5 (195.2–195.6) | — | 9.1807 | — |
| | `.amaf` → BF16 | 0.73 s | 936 MiB | 690 MiB | 195.1 (194.7–195.6) | −0.2 % | — | aynı |
| | `.amaf` → `--hz` | 1.03 s | **744 MiB** | 510 MiB | **201.9** (201.2–202.6) | +3.3 % | 9.1807 | aynı |
| **Qwen2.5-0.5B** | safetensors → BF16 | 0.65 s | 1064 MiB | 942 MiB | 153.0 (152.9–153.0) | — | 8.6705 | — |
| | `.amaf` → BF16 | 0.92 s | 1064 MiB | 942 MiB | 152.9 (152.8–153.0) | −0.1 % | — | aynı |
| | `.amaf` → `--hz` | 1.26 s | **776 MiB** | 649 MiB | **174.3** (173.8–174.6) | +13.9 % | 8.6705 | aynı |
| **Qwen3-0.6B** | safetensors → BF16 | 0.86 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | — | 12.5496 | — |
| | `.amaf` → BF16 | 1.10 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | 0.0 % | — | aynı |
| | `.amaf` → `--hz` | 1.51 s | **1320 MiB** | 786 MiB | **147.1** (146.8–147.4) | +15.9 % | 12.5496 | aynı |
| **Qwen3.5-0.8B** | safetensors → BF16 | 1.00 s | 1640 MiB | 1434 MiB | 101.9 (101.8–101.9) | — | 10.8164 | — |
| | `.amaf` → BF16 | 1.38 s | 1640 MiB | 1434 MiB | 101.9 (101.9–102.0) | 0.0 % | — | aynı |
| | `.amaf` → `--hz` | 1.85 s | **1192 MiB** | 989 MiB | **121.3** (120.9–121.7) | +19.0 % | 10.8164 | aynı |
| **LFM3-1.7B** | safetensors → BF16 | 2.39 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | — | 9.6590 | — |
| | `.amaf` → BF16 | 3.12 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | 0.0 % | — | aynı |
| | `.amaf` → `--hz` | 3.89 s | **2440 MiB** | 2250 MiB | **58.2** (57.8–58.6) | +23.3 % | 9.6590 | aynı |
| **Gemma-4-E2B-it** | safetensors → BF16 | — | sığmaz | 4384 MiB | — | — | — | — |
| | `.amaf` → BF16 | — | sığmaz | 4384 MiB | — | — | — | — |
| | `.amaf` → `--hz` | 7.47 s | **3144 MiB** | 2925 MiB | **42.5** (42.4–42.6) | — | 62.23 | [bkz. Kalite](#quality) |

*GEMV ağırlıkları*, megakernel'in token başına okuduğu matrislerdir (katmanlar, ayrıca embedding / `lm_head`). *VRAM (toplam)* buna KV önbelleğini (Llama benzeri modellerde 4096 token), aktivasyonları ve CUDA bağlamını ekler. Kod çözme 3 turun ortalamasıdır, parantez içinde min–maks.

**Sayılar nasıl okunur**

- 💾 **`.amaf` → BF16 yalnızca diskten kazandırır**, yaklaşık 33 %. Yüklendikten sonra çalışma safetensors'takiyle aynıdır: aynı VRAM, aynı hız. Yükleme, önbellekteki bir safetensors dosyasından 0.2–0.7 s yavaştır: ağırlıklar CPU'da 1–4 GB/s hızında çözülür.
- ⚡ **`.amaf` → `--hz` VRAM'den de kazandırır**: 192–1056 MiB, GEMV ağırlıkları 26–32 % küçülür. Her token daha az bayt okuduğu için kod çözme hızlanır ve kazanç model boyutuyla büyür: SmolLM2-360M'de +3 %, Qwen2.5-0.5B'de +14 %, Qwen3-0.6B'de +16 %, Qwen3.5-0.8B'de +19 %, **LFM3-1.7B'de +23 %**. Yükleme 0.5–1.5 s daha yavaştır: matrisler GEMV düzenine yeniden kodlanır.
- 🐢 **En az SmolLM2-360M kazanır**: GEMV'leri kısadır, bu yüzden adımda sabit maliyetler (bariyerler, dikkat, normlar) baskındır.
- 🆕 **Şu anki motorda ölçüldü** (2026-12-18, `fad432e`): varsayılan HZ2 düzeni (eşli ileri/geri akışlar, çift başına yükseklikler, `L2::128B` önceden getirme ipuçları) ve paketin ilk çalıştırmasından bu yana yapılan çekirdek çalışmaları. O çalıştırmaya (HZ v1) göre `--hz` her modelde 3–7 % daha hızlıdır (Qwen3.5-0.8B `117.7 → 121.3`, LFM3-1.7B `56.4 → 58.2`, Qwen2.5-0.5B `163.2 → 174.3 tok/s`), BF16 0–2 % değişti, `--hz` GEMV ağırlıkları ~2 % daha küçük ve Gemma-4-E2B-it 11 s yerine 7.5 s içinde yüklenir.

<a id="speculative-decoding"></a>

### ⚡ RTX 3050'de spekülatif kod çözme (`--spec` / `--mtp`)

CUDA megakernel'i, normal kod çözmeyle **bayt düzeyinde aynı açgözlü çıktı** veren T token'lık doğrulamayı destekler (`SPEC_T = 4`, BF16, `--hz`, `--kvz` ve bölünmüş K): `--spec`, Dory 2.0 dışında desteklenen her modelde bağlamdan prompt lookup ile taslak çıkarır; `--mtp` (Qwen3.5 ve SenseNova-Loop, `--spec`'i içerir, `--kvz` ile değil) modelin yerleşik `mtp.*` başlığıyla taslak çıkarır.

| Model ve kip | İş yükü | Normal | Spekülatif | Hızlanma |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | Kod düzenleme | 127 tok/s | **226 tok/s** | ×1.78 |
| **Qwen3-0.6B** (`BF16 --spec`) | Yinelenen liste | 127 tok/s | **345 tok/s** | ×2.71 |
| **Qwen3-0.6B** (`--hz --spec`) | Kod düzenleme / Yinelenen liste | 147 / 149 tok/s | **194 / 304 tok/s** | ×1.33 / ×2.03 |
| **Qwen3.5-0.8B** (`BF16 --spec`) | Kod düzenleme | 102 tok/s | **277 tok/s** | ×2.72 |
| **Qwen3.5-0.8B** (`--hz --spec`) | Kod düzenleme | 121 tok/s | **246 tok/s** | ×2.04 |
| **Qwen3.5-0.8B** (`BF16 --mtp`, 400 tok) | Öykü / Özet / Kod / Kod düzenleme | 102 tok/s | **129 / 133 / 189 / 253 tok/s** | ×1.27 – ×2.49 |
| **Qwen3.5-0.8B** (`--hz --mtp`, 400 tok) | Öykü / Özet / Kod / Kod düzenleme | 121 tok/s | 116 / 121 / **171 / 229 tok/s** | ×1.90'a kadar |

Açgözlü, `--chat`, en çok 400 token, dönüşümlü 3 normal / spekülatif turun ortalaması; çıktı her turda bayt düzeyinde aynıdır. `--hz` ile doğrulama adımı ALU ile sınırlıdır, bu yüzden taslaklar düzyazıda daha az kazandırır. DFlash 2 taslak modeli (`--dflash`) T4'te ölçüldü: [DFlash 2 ile Nanbeige4.3-3B](#nanbeige-dflash2).

<a id="gemma-4-e2b-in-4-gb"></a>

### 💎 4 GB'ta Gemma 4 E2B

"E2B", *etkin* parametreleri sayar: token başına yaklaşık 2 B. Metin kod çözücüsünde yaklaşık 4.7 B vardır:

| Bölüm | Parametreler | BF16 | AmaFloat `--hz` |
| :--- | ---: | ---: | ---: |
| 35 kod çözücü katmanı | ~1.9 B | 3590 MiB | |
| Embedding (262144 × 1536, bağlı `lm_head`) | ~0.4 B | 768 MiB | |
| Katman başına girdi projeksiyonu | ~14 M | 26 MiB | |
| **Her token'da okunan GEMV ağırlıkları (VRAM)** | | **4384 MiB** | **2925 MiB** |
| Katman başına embedding tablosu (token başına bir satır) | ~2.35 B | 4.7 GB, sabitlenmiş ana makine RAM'i | aynı |
| **Toplam VRAM** | | **4 GB'a sığmaz** | **3144 MiB** (≈ 600 MiB boş) |

Katman başına embedding tablosu PCIe üzerinden token başına bir 17.5 KB'lık satır olarak okunur, bu yüzden iki durumda da ana makine RAM'inde kalır. O olmadan bile BF16, KV önbelleği ya da aktivasyonlar eklenmeden 4 GB'lık kartı aşar. `--hz` ile aynı ağırlıklar rahatça sığar ve **42.5 tok/s** hızında çözülür.

<a id="t4"></a>

## 🖥️ Tesla T4 · 16 GB: yalnızca AmaFloat ile sığan 7–9B modeller

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/t4-benchmarks-dark.svg">
  <img src="../../assets/t4-benchmarks-light.svg" alt="Tesla T4: Qwen2.5-7B, Qwen3-8B ve Qwen3.5-9B için AmaFloat --hz ile toplam VRAM ve kod çözme hızı; BF16'nın belleği yetmiyor" width="900">
</picture>

| Model | BF16 GEMV ağırlıkları | BF16 | `--hz` GEMV ağırlıkları | `--hz` VRAM (toplam) | `--hz` kod çözme, tok/s | PPL (`--hz`) |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| **Qwen2.5-7B-Instruct** | 14525 MiB | **sığmaz** | 9990 MiB | **10344 MiB** | **16.7** (16.5–16.9) | 5.6715 |
| **Qwen3-8B** | ~15620 MiB | **sığmaz** (bellek yetmiyor) | 10834 MiB | **11528 MiB** | **15.4** (15.35–15.36) | 6.9200 |
| **Qwen3.5-9B** | ~17076 MiB | **sığmaz** (bellek yetmiyor) | 11681 MiB | **12104 MiB** | **15.2** (tek çalıştırma) | 5.5244 |
| **SenseNova-Loop-9B** ³ | ~17076 MiB | **sığmaz** | 11549 MiB | **12754 MiB** | **8.3** (tek çalıştırma) | — |

~ ile işaretli BF16 GEMV boyutları şekillerden hesaplandı: BF16 çalıştırması bunları yazdırmadan durur.

³ [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat), 32 katmanının 24'ünü iki kez çalıştırır; bu yüzden bir token 56 katman geçişi gerektirir ve VRAM'i geçiş başına bir KV önbelleğini (448 MiB) içerir. 250 token; [değişiklik günlüğündeki](../../../CHANGELOG.md) `--kvz` bölme değişikliğinden hemen önceki derlemede ölçüldü. `--mtp` ile (13556 MiB) metin aynıdır. Modelin kendi `transformers` koduna (BF16) karşı motor, 64 adımın 64'ünde aynı açgözlü token'ı seçer. `--kvz`, 100 token boyunca bit düzeyinde aynı logitlerle 448 MiB yerine 347 MiB tutar.

- ⏱️ T4 sanal makinesinde **yükleme 130–150 s sürer**: ağırlıklar 2 CPU çekirdeğinde GEMV düzenine yeniden kodlanır. Ana makine RAM'i 7–8 GB tepe yapar: tensörler doğrudan eşlenmiş `.safetensors`'tan okunur ya da `.amaf`'tan birer birer çözülür; bu yüzden RAM'den büyük bir model de yüklenir.
- 🐢 **BF16'nın sığdığı yerde `--hz`, T4'te yaklaşık 10 % daha yavaştır** (Qwen3-0.6B: 171 → 153 tok/s; Qwen3.5-0.8B: 144 → 132). T4'ün bant genişliği baytı başına hesaplama gücü azdır; bu yüzden sınır belleği okumak değil, Huffman akışını çözmek olur. RTX 3050'de aynı çekirdekler BF16'dan 3–23 % daha hızlıdır. T4'te kazanç bellektir: başka türlü sığmayan 7–9B modeller.

<a id="nanbeige43-3b-looped-layers"></a>

### 🔁 Nanbeige4.3-3B: döngülü katmanlar

[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B), 22 Llama katmanını **token başına iki kez** çalıştırır (`num_loops: 2`): aynı ağırlıklar, geçiş başına bir KV önbelleği, geçişler arasında artığa uygulanan son norm. Her token katmanları iki kez okur, yani token başına yaklaşık 6–7B'lik bir model kadar okur.

| Varyant | Yükleme | VRAM (toplam) | GEMV ağırlıkları | Kod çözme, tok/s | BF16'ya göre | PPL | BF16'ya göre logitler |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16 | 43.1 s | 8914 MiB | 7953 MiB | 18.7 (18.70–18.73) | — | 21.5205 | — |
| `.amaf` → BF16 | 41.3 s | 8914 MiB | 7953 MiB | 18.7 (18.69–18.70) | −0.1 % | — | aynı |
| `.amaf` → `--hz` | 76.9 s | **6706 MiB** | 5487 MiB | 15.0 (15.00–15.04) | −19.8 % | 21.5205 | aynı |

- 💾 **`--hz` 2.2 GB VRAM kazandırır** (GEMV ağırlıkları −31 %). Kod çözme T4'te 20 % daha yavaştır: her ağırlık token başına iki kez çözülür ve T4, Huffman akışında hesaplamayla sınırlıdır (yukarıya bak). Bayt başına daha çok hesaplama gücü olan GPU'larda aynı çekirdekler başka modellerde BF16'yı geçer (RTX 3050: +3–23 %); bu 3B model `--hz` ile bile 4 GB'a sığmadığı için (6.7 GB) yalnızca T4'te ölçüldü.
- 🧾 **Aynı T4'te `transformers`** (BF16, eager dikkat): varsayılan istem için aynı en olası 5 sonraki token (4. ve 5. yer değiştirmiş), en yüksek logit 26.9 iken logitler 0.83 içinde (ortalama 0.19), aynı 1023 token üzerinde perplexity 21.5536 ve 21.5205 (NLL −0.05 %); farklı toplama sırasıyla 44 katman geçişinden sonra. Küçük rastgele bir Nanbeige'de (3 katman × 2 döngü) megakernel, `fp32` modeline `transformers` BF16'nın kendisi kadar yakındır (NLL 12.8998, fp32 12.8995, BF16 12.9024); kod çözme, toplu prefill, `--hz` ve `--kvz` için.
- 🧩 FP8 / INT8 / INT4 / GGUF varyantları zaten kuantizedir: AmaFloat yalnızca BF16'yı sıkıştırır.

<a id="nanbeige-dflash2"></a>

#### ⚡ DFlash 2 taslak modeliyle spekülatif kod çözme (T4)

[Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2), 5 katmanlı bir blok difüzyon taslak modelidir (1.745 GB → `.amaf` olarak **1.173 GB**, 67.2 %). `--dflash` ile hedefin gizli durumlarını megakernel'den okur ve 7 token'lık bir blok taslağı çıkarır; 4 token'lık doğrulama ilk 3'ünü denetler. `--spec` (prompt lookup) ve `--dflash` ayrı kiplerdir, her biri aynı hedefin normal kod çözmesiyle karşılaştırılır:

| Hedef | İş yükü | Normal | `--spec` (prompt lookup) | `--dflash` (DFlash 2) |
| :--- | :--- | ---: | ---: | ---: |
| `.amaf` → BF16 | Sohbet (gökyüzünün renkleri) | 18.7 tok/s | 19.0 tok/s · ×1.01 · 1.30 tok/verify | **24.7 tok/s · ×1.32** · 2.19 tok/verify |
| `.amaf` → BF16 | Kod (ISO 8601 ayrıştırıcı) | 18.7 tok/s | 24.3 tok/s · ×1.30 · 1.92 tok/verify | **33.4 tok/s · ×1.79** · 2.85 tok/verify |
| `.amaf` → BF16 | Matematik (iki tren) | 18.6 tok/s | 23.4 tok/s · ×1.26 · 1.79 tok/verify | **35.3 tok/s · ×1.90** · 3.05 tok/verify |
| `.amaf` → `--hz` | Sohbet | 16.2 tok/s | 15.5 tok/s · ×0.96 · 1.29 tok/verify | **20.1 tok/s · ×1.24** · 2.17 tok/verify |
| `.amaf` → `--hz` | Kod | 16.1 tok/s | 20.3 tok/s · ×1.26 · 1.93 tok/verify | **28.5 tok/s · ×1.77** · 2.85 tok/verify |
| `.amaf` → `--hz` | Matematik | 16.1 tok/s | 19.2 tok/s · ×1.19 · 1.80 tok/verify | **28.8 tok/s · ×1.79** · 3.05 tok/verify |

> [!NOTE]
> **Sayılar nasıl okunur.** "tok/verify", bir doğrulama adımının ürettiği token'lardır (kabul edilen taslaklar ve hedefin kendi sonraki token'ı, en çok 4). T4'te bir DFlash döngüsü, 53 ms'lik normal adıma karşı yaklaşık **18 ms taslak + 68 ms doğrulama** tutar (BF16; `--hz` ile 82–87 ms), yani doğrulama başına yaklaşık 1.6 token'dan sonra kazandırır. Prompt lookup taslağı bedavadır ve yaklaşık 1.3'te başa baş gelir; bunu yalnızca kod ve matematikte aşar. Çıktı, 6 çalıştırmanın hepsinde (ve önceki bir derlemenin 6 çalıştırmasında daha) normal kod çözmeyle **bayt düzeyinde aynıdır**; taslaklar, z-lab'ın PyTorch referans taslak modeliyle konumların 95 %'inde uyuşur.

- 📏 Açgözlü, `--chat`, 400 token, `--ctx 2048`, grafik saati 1590 MHz'e kilitli, hücre başına tek çalıştırma (normal ve `--spec`, önceki 2 turluk çalıştırmayla 1 % içinde eşleşir). VRAM: normal 8.4 GB, taslak modelle 12.1 GB (BF16). O zamandan beri taslak modeli gömme matrisini ve `lm_head`'i kopyalamıyor: BF16 ile 10.6 GB, `--hz` ile 7.9 GB.
- 🔩 **Bunu iki T4 düzeltmesi mümkün kıldı:** MLP down projeksiyonunun 4 token'lık doğrulaması (4 × 10752 BF16 girdi, 86 KB), T4'ün 64 KB'lık paylaşılan belleğini aşıyordu; sığmayan token'lar artık genel bellekte hazırlanıyor (`_xg` doğrulama derlemeleri, aynı toplama sırası). Ayrıca `sm_75`'te cuBLAS BF16 GEMM'leri (BF16 tensör çekirdeği yok) 30–55 GB/s hızında çalışıyordu; taslak modelin 8 satırlık GEMM'leri artık kendi GEMV çekirdeğini kullanıyor (bir taslak 78 ms → 18 ms).
- 🧪 **8 token'lık bir doğrulama** (7 taslağın hepsi) doğrulama başına daha çok token üretir (2.44 / 3.84 / 4.16) ama T4'te 108–111 ms sürer; bu yüzden üç istemin hepsinde daha yavaştır (18.8 / 29.7 / 32.4 tok/s): 4 token'lık doğrulama kalıyor.

<a id="phi-4-mini-and-phi-35-mini"></a>

### 🔷 Phi-4-mini ve Phi-3.5-mini

İkisi de 3.8 B'lik Phi-3 kod çözücüleridir (`model_type` `phi3`, birleşik `qkv_proj` / `gate_up_proj`, `longrope`). [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) gruplanmış sorgulu dikkat, 128 başlık boyutunun 96'sında RoPE ve bağlı embedding'li 200k'lık bir sözlük kullanır. [Phi-3.5-mini-instruct](https://huggingface.co/microsoft/Phi-3.5-mini-instruct) 96 boyutlu 32 KV başlığına sahiptir, bu yüzden KV önbelleği 4096 bağlamda 1.5 GB tutar.

| Model | Varyant | Yükleme | VRAM (toplam) | GEMV ağırlıkları | Kod çözme, tok/s | BF16'ya göre | PPL | BF16'ya göre logitler |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **Phi-4-mini-instruct** | safetensors → BF16 | 24–36 s | 8050 MiB | 7316 MiB | 33.7 (33.61–33.70) | — | 6.5479 | — |
| | `.amaf` → BF16 | 31–36 s | 8050 MiB | 7316 MiB | 33.6 (33.59–33.69) | 0.0 % | — | aynı |
| | `.amaf` → `--hz` | 50–62 s | **5938 MiB** | 5024 MiB | 29.1 (28.91–29.40) | −13.4 % | 6.5479 | aynı |
| | `.amaf` → `--hz --kvz` | 59 s | **5874 MiB** | 5024 MiB | 28.3 (tek çalıştırma) | | | argmax aynı ¹ |
| **Phi-3.5-mini-instruct** | safetensors → BF16 | 27–35 s | 9042 MiB | 7288 MiB | 34.5 (34.51–34.54) | — | 4.4566 | — |
| | `.amaf` → BF16 | 32–35 s | 9042 MiB | 7288 MiB | 34.5 (34.50–34.51) | 0.0 % | — | aynı |
| | `.amaf` → `--hz` | 48–53 s | **6930 MiB** | 4977 MiB | 29.8 (29.70–29.92) | −13.7 % | 4.4566 | aynı |
| | `.amaf` → `--hz --kvz` | 48 s | **6642 MiB** | 4977 MiB | 29.0 (tek çalıştırma) | | | aynı |

¹ `--kvz`'nin dikkat anahtarlarını farklı böldüğü 0.3.0 öncesinde ölçüldü (logitler 0.25 içinde). 0.3.0'dan beri ikisi aynı bölmeyi kullanır ve logitler bit düzeyinde aynıdır ([değişiklik günlüğü](../../../CHANGELOG.md)).

- 💾 **`--hz` ikisinde de 2.1 GB VRAM kazandırır** (GEMV ağırlıkları −31 %); `--kvz`, 4096 bağlamda KV önbelleğini `512 → 406 MiB` (Phi-4-mini) ve `1536 → 1222 MiB` (Phi-3.5-mini) küçültür. Kod çözme, oradaki diğer modellerdeki gibi T4'te 13–14 % daha yavaştır: sınır bellek değil Huffman akışıdır. İkisi de `--hz` ile bile 4 GB'a sığmaz, bu yüzden yalnızca T4'te ölçüldüler.
- 🧾 **Aynı T4'te `transformers` 5.27.1** (BF16, eager dikkat): varsayılan istem için aynı sonraki token (` Paris`), logitler 0.375 / 0.25 içinde (ortalama 0.045 / 0.058), aynı 1023 token üzerinde perplexity `6.5616` ve `6.5479` (Phi-4-mini, NLL −0.11 %), `4.4608` ve `4.4566` (Phi-3.5-mini, NLL −0.06 %). Motor, `transformers`'ın bu tür diziler için yaptığı gibi `--ctx 4096`'ya (varsayılan) kadar kısa longrope katsayılarını kullanır; daha büyük bir `--ctx`, tüm bağlam için uzun katsayıları kullanır.
- 📥 İndirmeye hazır: [AmaLS367/Phi-4-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-4-mini-instruct-AmaFloat), [AmaLS367/Phi-3.5-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-3.5-mini-instruct-AmaFloat).

<a id="kvz-t4"></a>

### 🗜️ T4'te kayıpsız KV önbelleği (`--kvz`)

BF16 önbellek ve `--kvz`, `--ctx 8192`, 3255 token'lık bir WikiText-2 istemi (toplu prefill), ardından 256 kod çözme token'ı. SM saati 1590 MHz'e kilitli (`nvidia-smi -lgc 1590`); kilit olmadan aynı çalıştırma turlar arasında 35 %'e kadar oynuyordu. Kod çözme: `95f6fc7` derlemesi; perplexity `cf90abe` ile `wiki.test.raw` üzerinde yeniden ölçüldü.

| Model | `--ctx 8192`'de KV önbelleği | ~3.3k bağlamda kod çözme, ms/token | PPL BF16 önbellek → `--kvz` | Taşma havuzu |
| :--- | ---: | :--- | :--- | ---: |
| Qwen3-0.6B | 896 → 704 MiB (0.79×) | 8.33 → 9.63 (+15.6 %) | 15.175 → 15.152 | 0.24 MiB |
| Llama-3.2-3B-Instruct | 896 → 705 MiB (0.79×) | 30.93 → 31.81 (+2.9 %) | 9.022 → 9.022 | 0 |
| Qwen2.5-7B-Instruct (`--hz`) | 448 → 356 MiB (0.80×) | 70.91 → 71.17 (+0.4 %) | 4.557 → 4.556 | 0.03 MiB |
| Qwen3-8B (`--hz`) | 1152 → 909 MiB (0.79×) | 76.79 → 77.51 (+0.9 %) | 7.271 → 7.271 | 0.67 MiB |
| Qwen3.5-9B (`--hz`) | 256 → 198 MiB (0.77×) | 75.25 → 76.42 (+1.6 %) | 6.640 → 6.631 | 0.01 MiB |

- 📉 **Model büyüdükçe `--kvz`'nin bedeli azalır**: dikkat, adımın daha küçük bir payıdır; önbellek satırlarını çözmek ağırlık okumalarının içinde kaybolur (7–9B'de +0.4–1.6 %, Qwen3-0.6B'de +15.6 %).
- 📦 **Taşma havuzu neredeyse boş kalır**, beş modelin hepsinde (en çok 0.67 MiB, önbelleğin < 0.1 %'i): K/V satırları sabit adımlı biçime sığar. Llama 3.2 ve Qwen2.5-7B (KV başlığı başına 7 q başlığı, yani her grubun bir başlığı eşsiz çalışır) KVZ için yeni ailelerdir.
- 🎯 **Perplexity 0.2 % içinde**: önbelleğin kendisi bit düzeyinde aynıdır; fark, bölünmüş kod çözme dikkatinin toplama sırasıydı. 0.3.0'dan beri `--kvz` normal önbellekle aynı bölmeyi kullanır, bu yüzden logitler bit düzeyinde aynıdır (bkz. [README](README.md#kvz)).

Kod çözme: 4 turun medyanı, BF16 ve `--kvz` dönüşümlü. Perplexity: WikiText-2 testi, ilk 1024 token prefill, sonraki 1024 puanlanır (`--ppl-tokens 2048 --ppl-prefill 1024`); bu yüzden yukarıdaki PPL sütunuyla karşılaştırılamaz.

<a id="qwen4-35b-a3b-routed-experts-in-host-ram"></a>

## 🧩 Qwen4-35B-A3B: yönlendirilen uzmanlar ana makine RAM'inde

Qwen4 MoE: 40 katman (Gated DeltaNet + QSA seyrek dikkat), 4 hyper-connection akışı, 256 uzman (en iyi 8) + paylaşılan bir uzman, n-gram embedding'leri. BF16'da 114 GB, bunun 64 GB'ı yönlendirilen uzmanlardır. Megakernel uzmanlar dışındaki her şeyi VRAM'de tutar ve uzmanları katman katman yerleştirir: `--expert-vram` (MiB) yettiği sürece VRAM'e, kalanını GPU'nun PCIe üzerinden okuduğu sayfa kilitli ana makine RAM'ine; katman ve token başına yalnızca seçilen 8 uzman okunur. N-gram tabloları (~40 GB) yüklenmez: bir token'a gereken 16 satır eşlenmiş checkpoint'ten okunur; `.amaf`'ta yalnızca bu satırları tutan kodlu bloklar çözülür.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="L40S üzerinde Qwen4-35B-A3B: BF16 ve --hz uzman yerleşimleri için yönlendirilen uzmanların kullandığı ana makine RAM'i ve kod çözme hızı" width="900">
</picture>

**"RTX 5090 bütçesi"** 32 GB'lık kartı taklit eder: `--expert-vram 24000` uzmanlara 24000 MiB verir; modelin kalanı, önbellek ve CUDA bağlamı toplamı ~28 GB'a getirir.

| Varyant | Uzmanlar: VRAM + ana makine RAM'i | VRAM (bizim) | Ana makine RAM'i (bizim) | Yükleme | Kod çözme, tok/s | BF16'ya göre | PPL | BF16'ya göre logitler |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16, 5090 bütçesi | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 34 s | 15.3 (14.3–15.9) | — | 3.9453 | — |
| `.amaf` → BF16, 5090 bütçesi | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 47 s | 15.4 (14.6–15.8) | +0.5 % | — | aynı |
| safetensors → `--hz`, 5090 bütçesi | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 60 s | **22.3** (22.31–22.35) | +46 % | — | aynı |
| `.amaf` → `--hz`, 5090 bütçesi | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 62 s | **22.3** (22.27–22.29) | +45 % | 3.9453 | aynı |
| `.amaf` → `--hz`, VRAM dolu (uzmanların 85 %'i) | 38179 + 6741 MiB | 42308 MiB | 6741 MiB | 61 s | **42.6** (42.52–42.62) | | | aynı |
| `.amaf` → `--hz`, tüm uzmanlar ana makine RAM'inde | 0 + 44920 MiB | **4129 MiB** | 44920 MiB | 67 s | 12.6 (12.57–12.59) | | | aynı |

- 🗜️ **Uzmanlar 73 %'e sıkışır**: 61440 MiB yerine 44920 MiB. Aynı VRAM bütçesinde bu, 17 GB daha az ana makine RAM'i demektir (64 GB'lık bir makinede: token başına ~20 KB ile ~800k token'lık fazladan KV önbelleği, çünkü QSA adım başına yalnızca seçilen ~2k token'ı okur) ve PCIe'den daha az bayt geçtiği için kod çözme 45 % hızlanır.
- 🔌 **Sınır PCIe okumalarıdır.** Ana makine RAM'indeki uzman GEMV'leri adımın çoğunu alır; kopyasız okumalar PCIe 4.0'ın 25'inden yaklaşık 10 GB/s'ye ulaşır (`AMAF_Q4_PROFILE=1` işlem başına süreyi yazdırır). Uzmanların 85 %'i VRAM'deyken aynı model 42.6 tok/s hızında kod çözer.
- 📄 **`.amaf` → `--hz`, safetensors → `--hz` kadar hızlı çalışır**: n-gram satırlarını kodlu dosyadan okumanın ölçülebilir bir bedeli yok. `.amaf` → BF16 13 s daha yavaş yüklenir (yüklerken çözme).
- 💬 **Sohbet** (`--chat`, düşünme kapalı) tutarlı yanıt verir; ör. "Explain in two sentences why the sky is blue." istemine iki cümlede Rayleigh saçılması açıklamasını verir.

### ⚡ Uzman önbelleği: `--expert-cache`

`--expert-cache` ile uzman VRAM'i, en son kullanılan uzmanların önbelleği olur. Her token'dan sonra ana makine, her uzmanın ne sıklıkla seçildiğini okur (sönümlenen sayaçlar), ardından yan bir akışta en çok 32 sık kullanılan uzmanı, en az kullanılanların yerine DMA ile VRAM'e kopyalar (kopyasız okumalardan ~2.5x hızlı). Kopyalar sonraki token sırasında yapılır ve ondan sonraki token'dan itibaren kullanılır. Bir konuşma hep aynı birkaç uzmanı seçer, bu yüzden önbellek kısa sürede çoğunu barındırır.

**CUDA'da her uzman bir kez tutulur**, VRAM'de ya da ana makine RAM'inde: VRAM'e giren, çıkanla yer değiştirir. Önceden ana makine RAM'i hepsinin bir kopyasını tutuyordu (Vulkan ve Metal'de, CUDA'da ise `AMAF_EC_COPIES=1` ile hâlâ öyle).

L40S, `.amaf` → `--hz`, tek derleme ve tek konteyner, aşağıdaki sohbet istemi, 400 token:

| Uzman VRAM'i | Ana makine RAM'i, tek kopya | Ana makine RAM'i, hepsinin kopyası | Kod çözme, tek kopya | Kod çözme, hepsinin kopyası |
| ---: | ---: | ---: | ---: | ---: |
| 24000 MiB | **22217 MiB** | 44920 MiB | 57.6 tok/s | 58.8, 59.0 tok/s |
| 24000 MiB, 2337 token'lık istem | **22217 MiB** | 44920 MiB | 49.1 tok/s | 48.8 tok/s |
| 10500 MiB | **35670 MiB** | 44920 MiB | 35.9 tok/s | 37.0 tok/s |

- 💾 Kod çözme hızının 0–3 %'ü karşılığında **24 GB bütçede ana makine RAM'inin yarısı**. 10500 MiB'de 400 token'ın hepsinin logitleri bit düzeyinde aynıdır. 2337 token'lık istem 2.8 s yerine 3.0 s sürer. N-gram satırları için disk önbelleği soğukken yapılan ilk çalıştırma 48.1 tok/s ile çözdü ve dışarıda bırakıldı.
- ↔️ Çıkarılan uzmanlar, yenileri girerken aynı anda PCIe'den ters yönde geçer. Her iki yanda 64 yedek yuva (uzmanların ~1 %'i) yoldaki kopyaları tutar.

Aşağıdaki ölçümler, tüm uzmanların kopyasını tutan sürümdendir.

L40S, 5090 bütçesi (`--expert-vram 24000`), `.amaf` → `--hz`, *"Write a detailed technical explanation of how a CPU cache hierarchy works, with code examples in C."* ile `--chat`, 400 token, 2 tur, varyantlar dönüşümlü:

| Yerleşim | Uzmanlar: VRAM + ana makine RAM'i | Ana makine RAM'i (bizim) | VRAM'den seçimler | Kod çözme, tok/s | statiğe göre | Metin |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| Statik: bütün katmanlar VRAM'de | 23583 + 21337 MiB | 21337 MiB | 52.5 % | 21.8 (21.0–22.7) | — | — |
| `--expert-cache` | 23998 (önbellek) + 44920 MiB | 44920 MiB | **89.8 %** | **57.1** (57.11–57.13) | **×2.6** | aynı |

Önbellek istemden de öğrenir: her 16 istem token'ında (`AMAF_EC_PREFILL`) sayaçları okur ve uzmanları kopyalar; böylece yanıt sıcak bir önbellekle başlar ve istemin kendisi de hızlanır (Qwen4 istemi token token verir). Aynı kurulum, 2146 token'lık bir istem (bu projenin README'sinin ilk 6000 karakteri, ardından *"Summarize the document above in detail, section by section."*), 400 token, 2 tur:

| Yerleşim | İstem, s | İstem, tok/s | Kod çözme, tok/s | VRAM'den seçimler | Metin |
| :--- | ---: | ---: | :--- | ---: | :--- |
| Statik: bütün katmanlar VRAM'de | 94.2 | 22.8 | 20.9 (20.4–21.4) | 52.5 % | — |
| `--expert-cache`, istemden öğrenmeden | 99.6 | 21.6 | 45.9 (45.7–46.1) | 57.5 % | aynı |
| `--expert-cache` | **42.2** | **50.9** | **51.6** (51.4–51.7) | **90.6 %** | aynı |

- 🎯 **Önbellek ~100 token içinde ısınır.** Yönlendirme izi yeniden oynatıldığında: ilk 100 token'da ~80 %, sonrasında ~95 % isabet. 400 token boyunca 5701 uzman kopyalandı (token başına ~14, ~60 MiB).
- 💾 **Bedeli ana makine RAM'iydi**: 44920 MiB, statik yerleşimden 23.6 GB fazla. CUDA'da artık 22217 MiB, statik yerleşimle yaklaşık aynı (yukarıdaki tablo).
- ✅ **Aynı çıktı**: yerleşim yalnızca baytların nereden okunduğunu değiştirir. 400 token'lık metin statik çalıştırmayla aynıdır.
- 🎛️ Ayarlar (ortam değişkenleri): `AMAF_EC_SWAPS` token başına kopya (32), `AMAF_EC_DECAY` sayaçların token başına sönümü (0.95), `AMAF_EC_MARGIN` yeni uzmanın çıkarılandan ne kadar daha sık kullanılması gerektiği (0.5). `AMAF_EC_COPIES=1` her uzmanın bir kopyasını ana makine RAM'inde tutar. `AMAF_Q4_ROUTES=file` her adımın yönlendirmesini yazar.


📥 İndirmeye hazır: [AmaLS367/Qwen4-35B-A3B-AmaFloat](https://huggingface.co/AmaLS367/Qwen4-35B-A3B-AmaFloat).

<a id="muse-glimmer-15-30b-full-precision-in-48-gb"></a>

## 🌟 Muse Glimmer 1.5 30B: 48 GB'ta tam hassasiyet

Muse Glimmer 1.5 (`muse_glimmer`, metin kod çözücüsü): yoğun, gizli boyutu 6656 olan 52 katman, 39 kayan pencereli (2048) RoPE katmanı ve 13 global NoPE katmanı, dikkat çıktısında kanal başına sigmoid kapılı GQA 32 / 2, ağırlıksız q / k normları (q çarpı 3.87), sandviç `(1 + w)` normları, embedding'lerde ağırlıksız bir norm, 20'lik bir softcap altında 0.196 ile çarpılan logitler. BF16'da 59.6 GB, bunun 53126 MiB'i metin kod çözücüsünün matrisleridir: KV önbelleği ve CUDA bağlamıyla BF16, 80 GB'lık bir kart ister. `--hz` ile matrisler 36343 MiB tutar ve model 48 GB'lık bir kartta çalışır. Aşağıdaki sayılar CUDA'dandır; `--backend vulkan` / `metal` aynı modeli çalıştırır (küçük rastgele Muse Glimmer modellerinde CUDA ve `transformers` ile karşılaştırıldı; 30B'nin kendisi henüz bir Vulkan GPU'da ya da Mac'te çalıştırılmadı).

NVIDIA A100-SXM4 80 GB ve L40S 48 GB (Modal), sürücü 620.70, CUDA 12.8; kod çözme: batch 1, açgözlü, varsayılan istem, 400 token, 3 tur, varyantlar dönüşümlü.

| GPU | Varyant | VRAM (kullanımda) | Yükleme | Kod çözme, tok/s | BF16'ya göre | PPL | BF16'ya göre logitler |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| A100 80 GB | safetensors → BF16 | 54747 MiB | 64–105 s | 25.82 (25.82–25.82) | — | 4.8861 | — |
| A100 80 GB | `.amaf` → BF16 | 54747 MiB | 73–94 s | 25.82 (25.81–25.82) | 0.0 % | — | aynı |
| A100 80 GB | safetensors → `--hz` | **38683 MiB** | 69–83 s | 24.69 (24.68–24.71) | −4.4 % | — | aynı |
| A100 80 GB | `.amaf` → `--hz` | **38683 MiB** | 80–98 s | 24.70 (24.70–24.71) | −4.3 % | 4.8861 | aynı |
| A100 80 GB | `.amaf` → `--hz --kvz` | 38683 MiB | | 22.53 (1 tur) | −12.7 % | — | aynı |
| **L40S 48 GB** | **`.amaf` → `--hz`** | **38551 MiB** | 46–79 s | **17.59** (17.59–17.59) | BF16 sığmaz | 4.8882 | |

- 💾 Aynı logitler için **16064 MiB daha az VRAM**: kuantize edilmemiş model için 80 GB'lık bir GPU'dan 48 GB'lık birine (L40S, RTX 6000 Ada, A6000) geçiş.
- 🧮 **A100'de `--hz` 4 % daha yavaştır.** 2 TB/s'lik HBM'si 53 GB BF16 ağırlığı öyle hızlı okur ki Huffman çözme, kazandırdığı baytlardan pahalıya gelir (25.8 tok/s, token başına 53 GB için A100 roofline'ının 70 %'idir). Daha yavaş belleklerde denge, yukarıdaki küçük modellerdeki gibi tersine döner.
- 🔁 **PPL A100'de 4.8861, L40S'de 4.8882**: tek bir GPU'da BF16 ve `--hz` aynı sırayla toplar; GPU'lar arasında işin SM'lere bölünüşü değişir.
- 🗜️ `--kvz`: varsayılan 4096 bağlamda KV önbelleği 208.0 → 175.5 MiB (0.84×), logitler aynı, taşan satır yok.
- ✅ Gerçek checkpoint üzerinde `transformers` 5.28.0.dev0 (BF16, A100) ile karşılaştırıldı: aynı 1023 token üzerinde perplexity 4.8935 ve 4.8861 (0.1 % NLL), varsayılan istemin aynı en olası 4 sonraki token'ı, son konum logitleri ortalama 0.020 içinde (maks 0.19). Küçük rastgele Muse Glimmer modellerinde (`scripts/make_tiny_muse.py`, gizli boyut 512 ve 6656) megakernel, `f32` `transformers` modeline `transformers` BF16'nın kendisi kadar yakındır.
- 💬 `--chat`, modelin kendi şablonunu işler (`transformers`'ın `apply_chat_template`'iyle aynı metin); varsayılan akıl yürütme düzeyinde (`xhigh`) model yanıt vermeden önce kendi içinde düşünür.
- `.amaf` parçaları, algı kodlayıcısı dahil checkpoint'in tamamını tutar; megakernel yalnızca metin kod çözücüsünü yükler.

📥 İndirmeye hazır: [AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat](https://huggingface.co/AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat).

<a id="dory-20-4b-four-loops-on-a-t4"></a>

## 🐟 Dory 2.0 4B: T4 üzerinde dört döngü

NVIDIA Nemotron-Labs-Dory2.0-4B (`dory2`): gizli boyutu 3072 olan 52 tek bloklu katman; ortadaki 24'ü paylaşılan ağırlıklarla token başına en çok dört kez çalışır. 4 döngüde bu 124 blok geçişi eder: 56 Gated DeltaProduct, 53 ReLU² MLP ve 15 dikkat. Her geçişin kendi yinelemeli durumu ya da KV önbelleği ve kendi modülasyonu vardır.

Tesla T4 16 GB (ücretsiz Colab), sürücü 580.82, saatler 1590 MHz'e ayarlı; batch 1, açgözlü, tek sohbet istemi, 177 token (model kendisi durur), varyant başına 5 dönüşümlü çalıştırma, özgün `.safetensors`'tan.

| Varyant | VRAM (kullanımda) | Matrisler | Yükleme | Kod çözme, tok/s (medyan, aralık) | BF16'ya göre | BF16'ya göre logitler |
| :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| BF16 | 8242 MiB | 7666 MiB | 15–16 s | **13.9** (13.86–14.28) | — | — |
| `--hz` | **6066 MiB** | 5267 MiB | 35–37 s | 10.7 (10.57–11.85) | −23 % | aynı |

| Döngüler (`AMAF_LOOPS`, `--hz`, tek çalıştırma) | 1 | 2 | 3 | 4 (varsayılan) |
| :--- | ---: | ---: | ---: | ---: |
| Kod çözme, tok/s | 24.7 | 16.5 | 13.3 | 10.7 |

### 📖 Sayılar nasıl okunur

- 💾 **`--hz` 2176 MiB kazandırır, zaman değil.** T4'te BF16'dan 23 % yavaştır; bu yüzden bellek darken kullan: daha küçük bir kartta ya da aynı GPU'da başka bir model varken. BF16, 16 GB'lık bir karta olduğu gibi sığar.
- 🔁 **Daha az döngü daha hızlıdır.** Model 1 ile 4 arası döngü için eğitildi ve NVIDIA başlangıç olarak iki döngü öneriyor: `AMAF_LOOPS=2`. [Model kartı](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) kaliteyi karşılaştırır; biz yalnızca hızı ölçtük.
- 📥 **Toplu prefill:** 1956 token'lık bir istem, token token 172 s yerine `--hz` ile 16.1 s (BF16'da 15.8 s) sürer, ×10.7.
- ✅ **llama.cpp ile karşılaştırıldı** (açık Dory pull request'i, BF16 GGUF, CPU), 4 döngülü 4B üzerinde: 41 konumun 39'unda aynı sonraki token, ortalama KL 8.8e-4. Motor aktivasyonları BF16'da tutar, llama.cpp ise başka değerleri yuvarlar; bu yüzden son basamaklar farklıdır.
- 🧱 Yalnızca tek GPU'da CUDA. Henüz yok: `--kvz`, spekülatif kod çözme, `--offload`, Vulkan, Metal.

📥 İndirmeye hazır: [AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat).

<a id="size-on-disk"></a>

## 📦 Diskteki boyut

`amafloat compress`, sonra `amafloat verify`: her dosya özgün `.safetensors`'a bayt bayt geri çözülür.

| Model | `.safetensors` | `.amaf` | Oran | `verify` kod çözme |
| :--- | ---: | ---: | ---: | ---: |
| SmolLM2-360M | 723.7 MB | 486.9 MB | 67.3 % | 0.25 s |
| Qwen2.5-0.5B | 988.1 MB | 664.6 MB | 67.3 % | 0.76 s |
| Qwen3-0.6B | 1503.3 MB | 1015.0 MB | 67.5 % | 1.39 s |
| Qwen3.5-0.8B | 1746.9 MB | 1177.3 MB | 67.4 % | 0.81 s |
| LFM3-1.7B | 3457.6 MB | 2324.7 MB | 67.2 % | 1.70 s |
| Gemma-4-E2B-it ³ | 10246.6 MB | 6869.1 MB | 67.0 % | 12.19 s |
| Qwen2.5-7B-Instruct | 15.231 GB | 10.257 GB | 67.3 % | |
| Qwen3-8B | 16.382 GB | 11.088 GB | 67.7 % | |
| Qwen3.5-9B | 19.306 GB | 12.938 GB | 67.0 % | |
| SenseNova-Loop-9B (12 dosya) | 19.319 GB | 12.915 GB | 66.9 % | |
| Dory2.0-4B (2 parça) | 8.232 GB | 5.548 GB | 67.4 % | |
| Nanbeige4.3-3B (2 parça) | 8.340 GB | 5.616 GB | 67.3 % | 54.0 s ¹ |
| Nanbeige4.3-3B-Dflash2 | 1.745 GB | 1.173 GB | 67.2 % | 10.9 s ¹ |
| Phi-4-mini-instruct (2 parça) | 7.672 GB | 5.193 GB | 67.7 % | 31.7 s ¹ |
| Phi-3.5-mini-instruct (2 parça) | 7.642 GB | 5.142 GB | 67.3 % | 52.1 s ¹ |
| Qwen4-35B-A3B (33 parça) | 113.647 GB | 76.309 GB | 67.1 % | 20.8 s |
| Muse-Glimmer-1.5-30B (12 parça) | 59.553 GB | 40.126 GB | 67.4 % | 9.9 s ² |

¹ Colab T4 sanal makinesinde (2 CPU çekirdeği); ² Modal'da (16 vCPU); diğer süreler dizüstündendir.

³ [Gizli kuantizasyon](hidden-quantization.md) algılanmadan önce: ses ve görüntü kuleleri kuantizedir ve `compress` artık 6.494 GB (63.4 %) yazar.

Gemma 4 dosyası görüntü ve ses kulelerini, Muse Glimmer parçaları algı kodlayıcısını içerir; megakernel bunlardan yalnızca metin kod çözücüsünü yükler.

<a id="quality"></a>

## 🔍 Kalite

- ✅ **RTX 3050, BF16'da sığan her model** (SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B, LFM3-1.7B): `--hz` ile ve `.amaf` → BF16 ile son konum logitleri BF16 çalıştırmasıyla bit bit eşleşir ve `--hz` perplexity'si BF16'nınkine eşittir.
- ✅ **Qwen4-35B-A3B**: her varyant BF16 logitlerini bit bit ve aynı perplexity'yi verir. CPU referans uygulaması (`qwen4.rs`, küçük rastgele bir Qwen4'te `transformers` ile karşılaştırıldı: logitlerin ortalama
  |diff| değeri fp32'ye göre 0.005, `transformers` BF16'nın kendisiyle aynı) megakernel'den
  farklı toplama sırasıyla 40 katmandan sonra ortalama 0.11 (maks 0.73) ayrılır, argmax aynıdır.
- 🔬 **Gemma-4-E2B-it** için 4 GB'lık bir kartta karşılaştırılacak BF16 çalıştırması yoktur. Megakernel, `transformers` modelinin bağımsız bir `f32` NumPy uygulamasıyla karşılaştırıldı: deneme istemlerinde aynı en olası 5 sonraki token, logitlerin BF16 yuvarlaması içinde log olasılıkları ve aynı 64 token üzerinde perplexity 93.6 ve 93.2 (önceki WikiText-2 dosyasından, bkz. [Yöntem](#methodology)). Yüksek WikiText perplexity'si (62.23) çekirdekten değil, yönergeye göre eğitilmiş checkpoint'in ham metni puanlamasından gelir.
- 🔬 **T4, 7–9B modeller**: her `.amaf` parçası bayt bayt doğrulandı ve `.amaf`'tan `--hz`, özgün `.safetensors`'tan `--hz` ile aynı logitleri verir. Qwen3.5-9B gruplanmış DeltaNet başlıkları kullanır (16 anahtar başlığında 32 değer başlığı); aynı çekirdek yolu, aynı gruplamaya sahip olan ve BF16'da sığan Qwen3.5-4B üzerinde T4'te `transformers` ile karşılaştırıldı: aynı en olası 5 sonraki token, logitler 0.16 içinde (~18'lik logitte BF16 yuvarlaması), aynı 1023 token üzerinde perplexity 6.4536 ve 6.4487 (`transformers` 5.27.1).

<a id="methodology"></a>

## 🧪 Yöntem

| | RTX 3050 Laptop | Tesla T4 | NVIDIA L40S | NVIDIA A100 |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** | 4 GB, `sm_86` | 15360 MiB, `sm_75`, ~320 GB/s | 48 GB, `sm_89`, PCIe 4.0 x16 | SXM4 80 GB, `sm_80`, ~2 TB/s |
| **Nerede** | yerel dizüstü | ücretsiz Colab | Modal | Modal |
| **Sürücü, CUDA** | 620.85, 13.5 | 580.82, 13.0 | 620.70, 12.8 | 620.70, 12.8 |
| **CPU, ana makine RAM'i** | | 2 çekirdek, 12 GB | 16 vCPU | 8 vCPU, 96 GB |
| **Turlar** | 3, varyantlar dönüşümlü | 3 (Qwen3.5-9B: 1), yayılım < 2.5 % | 3, varyantlar dönüşümlü | 3, varyantlar dönüşümlü |

- **Kod çözme**: batch 1, açgözlü, varsayılan istem, 400 token (`--ignore-eos`). Ortalama, parantez içinde min–maks. RTX 3050'de GPU her çalıştırmadan önce 55 °C'ye soğur (en çok 90 s, boştaki tabanı ~56 °C): dizüstü GPU'su sıcakken ~10 % yavaşlar. RTX 3050 paketi en son 2026-12-18'de çalıştırıldı (`fad432e`).
- **Perplexity**: yayımlandığı hâliyle WikiText-2 testi (wikitext-2-raw-v1'den `wiki.test.raw`, SHA-256 `173c87a5…7dd08`, llama.cpp'nin puanladığı dosya), ilk 1024 token, 1023'ü puanlanır (`--ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024`; `scripts/benchmark.py --ppl wikitext2` indirir ve denetler). 2026-12-19'a kadar paket, aynı test bölümünün makaleleri başka sırada olan bir kopyasını kullanıyordu (aynı metin, farklı ilk 1024 token); bu sayfadaki her perplexity `wiki.test.raw` üzerinde yeniden ölçüldü (T4: Colab, `cf90abe`; L40S: Modal), kod çözme ve VRAM sayıları değişmedi.
- **Logitler**: varsayılan istemin son konum logitleri, safetensors BF16 çalıştırmasıyla karşılaştırılır (`--dump-logits` / `--ref-logits`). Qwen4'te BF16 çalıştırması aynı uzman yerleşimini kullanır.

<a id="reproduce"></a>

## 🔁 Yeniden üretme

```bash
cargo build --release
amafloat compress models/qwen3-0.6b/model.safetensors out/bench/qwen3-0.6b.amaf
amafloat verify   models/qwen3-0.6b/model.safetensors out/bench/qwen3-0.6b.amaf
amafloat-run --model models/qwen3-0.6b --max-tokens 400 --ignore-eos                                            # safetensors -> BF16
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --max-tokens 400 --ignore-eos       # .amaf -> BF16
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --hz --max-tokens 400 --ignore-eos  # .amaf -> --hz
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --hz --ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024
```

Qwen4-35B-A3B:

```bash
amafloat compress Qwen4-35B-A3B/model-00001-of-00033.safetensors amaf/model-00001-of-00033.amaf     # each shard
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --max-tokens 400 --ignore-eos  # experts beyond 24000 MiB in host RAM
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --expert-cache --chat --prompt "..." --max-tokens 400 --ignore-eos  # expert cache
```

Kendi GPU ya da CPU'nu tek komutla ölçmek için [topluluk ölçümlerine](community-benchmarks.md) bak.

Grafikler, [`assets/benchmarks.json`](../../assets/benchmarks.json) dosyasından `python3 scripts/render_benchmarks.py` ile çizilir (yalnızca standart kütüphane). Oradaki ve yukarıdaki tablolardaki sayıları birlikte değiştir: CI betiği `--check` ile çalıştırır; bir grafik ya da tablo artık JSON ile eşleşmiyorsa başarısız olur.

---

⬅️ [Her bit genişliği ve 8 bit](varbit-and-8bit.md) · [🌐 Tüm diller](../README.md) · [Topluluk ölçümleri](community-benchmarks.md) ➡️
