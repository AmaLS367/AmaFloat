🌐 [English](../../../docs/hidden-quantization.md) · [Русский](../ru/hidden-quantization.md) · [简体中文](../zh-CN/hidden-quantization.md) · [日本語](../ja/hidden-quantization.md) · [한국어](../ko/hidden-quantization.md) · [Español](../es/hidden-quantization.md) · [Português (Brasil)](../pt-BR/hidden-quantization.md) · [Français](../fr/hidden-quantization.md) · [Deutsch](../de/hidden-quantization.md) · [Italiano](../it/hidden-quantization.md) · **Türkçe**

[Genel bakış](README.md) · [Komut satırı](cli.md) · [Sunucu](serving.md) · [Difüzyon](diffusion.md) · [ComfyUI](comfyui.md) · [Eski GPU'lar](older-gpus.md) · **Gizli kuantizasyon** · [Her bit genişliği ve 8 bit](varbit-and-8bit.md) · [Model ölçümleri](model-benchmarks.md) · [Topluluk ölçümleri](community-benchmarks.md)

> Bu sayfa bir çeviridir. [İngilizce aslından](../../hidden-quantization.md) farklıysa aslı geçerlidir.

---

# 🕵️ Gizli kuantizasyon: BF16 / F32 olarak dağıtılan kuantize ağırlıklar

Hub'daki birçok checkpoint düz `BF16` ya da `F32` gibi görünür ama değildir: kuantize edilmiş (GPTQ, QAT, FP8, MXFP4), sonra yüklenmeden önce **geniş bir dtype'a geri açılmıştır** ya da bir `BF16` model `F32` olarak kaydedilmiştir. Her değer hâlâ tam olarak `bf16(code × scale)` ya da 32 bite tamamlanmış bir `BF16` değeridir, yani saklanan bitlerin çoğu bilgi taşımaz.

AmaFloat bu ağırlıkları **kendiliğinden, hiçbir üst veri olmadan** bulur ve gerçekte oldukları gibi saklar: küçük kodlar ve paylaşılan ölçekler. Çözme her değeri hem diskte (`.amaf` v4) hem VRAM'de (`amafloat-torch`) bit bit geri oluşturur.

> [!NOTE]
> 4 GB'tan büyük checkpoint'ler için tam model GPU ölçümleri henüz yapılmadı; buradaki sayılar diskteki tam dosyalar, büyük checkpoint'lerden kesilmiş tek tensörler ve bir RTX 3050 Laptop GPU'da (4 GB) çalıştırılan küçük modellerdir.

[Ne bulur](#what-it-finds) · [Diskteki sonuçlar](#results-on-disk) · [VRAM'deki sonuçlar](#results-in-vram) · [Kaputun altında](#under-the-hood) · [Sınırlamalar](#limitations) · [Yeniden üretme](#reproduce)

<a id="what-it-finds"></a>

## 🔎 Ne bulur

| Durum | Nerede görüldü | Nasıl saklanır |
| :--- | :--- | :--- |
| Satır, sütun ya da 32 / 64 / 128'lik grup başına **tamsayı kodlar × ölçek** (simetrik ya da sıfır noktalı, int2 … int8) | Gemma 4 E2B ses / görüntü kuleleri, GPTQ difüzyon UNet'leri, QAT int4 checkpoint'leri | `row_int`, `col_int`, `group_int` |
| 128 × 128 blok başına ya da satır başına **FP8 E4M3 × ölçek** | BF16'ya geri açılmış FP8 checkpoint'leri (DeepSeek / Qwen FP8 tarzı) | `tile_e4m3`, `row_e4m3` |
| Bir satır boyunca ya da bir sütun aşağı 32 ağırlık başına **FP4 E2M1 × 2^e** | BF16'ya geri açılmış MXFP4 / NVFP4 checkpoint'leri (gpt-oss) | `group_e2m1`, `tile_e2m1` |
| **F32 olarak saklanan BF16 değerleri** (düşük 16 bit sıfırdır) | Z-Image-Turbo transformer'ı | `f32_wide+…` (yüksek yarılar her BF16 codec'inden geçer) |
| **F32 olarak saklanan FP16 değerleri** | Whisper, CLIP (VRAM'de) | `amafloat-torch`'ta doğrudan F32'ye çözülür |

Sıradan `BF16` ağırlıklar her zamanki Huffman codec'ine bırakılır (`bf16_hi_huff`). Algılayıcı yalnızca ızgara daha küçükse ve tam olarak geri çözülüyorsa geçiş yapar. Gerçek eğitilmiş ağırlıklarda hiç tetiklenmez: LFM3-1.7B ve Qwen3.5-0.8B değişmez, taesd'nin `F32` kod çözücüsüne de dokunulmaz.

<a id="results-on-disk"></a>

## 🗜️ Diskteki sonuçlar (`.safetensors` → `.amaf`)

**Kazanç**, özgün dosyanın yok olan payıdır (yüksek olan iyidir).

### Tam dosyalar

| Model | İçinde ne gizli | Özgün | Önce (Huffman) | **Algılama ile** | **Kazanç** | Gidiş dönüş |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Gemma 4 E2B-it** | ses kulesi satır başına int2 / int4, görüntü kulesi satır başına int8 (232 tensör) | 10.246 GB | 6.868 GB (33.0%) | **6.494 GB** | **36.6%** | bit düzeyinde aynı |
| **EdgeDiffusion UNet** (SD-Turbo, GPTQ) | 107 int8 + 45 int4 katman, sıfır noktalı 128'lik grup: 152'sinin hepsi bulundu | 1.284 GB | 0.867 GB (32.5%) | **0.805 GB** | **37.3%** | bit düzeyinde aynı |
| **Z-Image-Turbo** transformer'ı, parça 3/3 | `F32` olarak saklanan `BF16` (98 tensör, düşük yarılar 100% sıfır) | 4.672 GB | 1.585 GB (66.1%) | **1.585 GB** | **66.1%** | bit düzeyinde aynı, 98/98 |
| LFM3-1.7B | hiçbir şey (kontrol) | 3.458 GB | 2.325 GB | 2.325 GB | 32.8% | — |
| Qwen3.5-0.8B | hiçbir şey (kontrol) | 1.747 GB | 1.177 GB | 1.177 GB | 32.6% | — |

### Tamamen kuantize checkpoint'lerden tek tensörler

| Checkpoint | Tensör | Bulunan | BF16 | Huffman | **Izgara** | **Kazanç** | İstisnalar |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **gpt-oss-20b** (MXFP4 → BF16) | `layers.0.mlp.experts.down_proj` `[32, 2880, 2880]` | `tile_e2m1`, 32 × 1 | 530.8 MB | 367.1 MB · 11.07 b/w | **163.1 MB · 4.92 b/w** | **69.3%** | 0 |
| **Gemma 4 12B QAT** (int4 → BF16) | `layers.0.self_attn.k_proj` `[2048, 3840]` | `group_int`, 32 | 15.7 MB | 10.4 MB · 10.62 b/w | **4.6 MB · 4.69 b/w** | **71%** | 0.038% |
| **Qwen3-32B** (FP8 → BF16) | `layers.0.self_attn.k_proj` `[1024, 5120]` | `tile_e4m3`, 128 × 128 | 10.5 MB | 7.1 MB · 10.77 b/w | **4.5 MB · 6.79 b/w** | **57%** | 0.239% |
| gpt-oss-20b | `layers.0.self_attn.k_proj` (dikkat kuantize değil) | — | 2.9 MB | Huffman | — | — | — |

Gemma 4 E2B kulelerinin içinde: int2 satırlar **1.9–2.0 b/w** (Huffman: ~10.5), int4 satırlar **~3.6**, int8 satırlar **~6.35** (Huffman: 10.8) tutar; 0–0.08% istisna.

**Sayılar nasıl okunur**

- 🧩 **Kısmen kuantize modeller birkaç puan kazanır.** Gemma 4 E2B yalnızca ses ve görüntü kodlayıcılarını kuantize etti (10 GB'ın ~1'i); dil modeli, her zamanki ~33% ile sıradan `BF16`'dır. EdgeDiffusion'da katmanların çoğu int8'dir ve yaklaşık 8 bit ister.
- 🚀 **En çok tamamen kuantize modeller kazanır.** Her matris geri açılmış bir int4 / FP4 / FP8 checkpoint'inden geldiğinde kazanç ~33%'ten **57–71%** düzeyine sıçrar: dosya kabaca özgün kuantize modelin boyutuna iner ama yine de tam `BF16` baytlarını geri verir.
- 📦 **`F32` olarak saklanan `BF16`**, düzlem codec'iyle zaten ~66% daha küçüktü (sıfır olan düşük yarılar bedavadır). `f32_wide` yalnızca `var_bit`'i kesin olarak geçtiğinde etkinleşir (örneğin düşük yarıda istisnalar ya da yüksek yarılarda bir ızgara varsa); düz, 0 istisnalı BF16-in-F32 ise `.amaf` v3 kalır. VRAM kazancı aşağıda gösterilir.
- ✅ **Her dosya doğrulanır.** Her ızgara yazılmadan önce geri çözülüp karşılaştırılır; her okumada tensör başına bir CRC-32 denetlenir.

<a id="results-in-vram"></a>

## 🎮 VRAM'deki sonuçlar (`amafloat-torch`)

`amafloat.compress(module)` artık `F32` ve `FP16` ağırlıkları da alır ve ızgaraları kendisi bulur. `BF16` / `FP16` değerleri tutan `F32` ağırlıklar **doğrudan `F32`'ye** çözülür; böylece model kendi hassasiyetinde hesaplamayı sürdürür ve çıktıları **bit düzeyinde aynı** kalır. Izgara ağırlıklar VRAM'de paketlenmiş 2 / 4 / 8 bitlik kodlar ve ölçekler olarak durur ve bir geri açma çekirdeği her katmandan hemen önce tam ağırlığı yeniden oluşturur.

### Tam modeller (RTX 3050 Laptop GPU, 4 GB)

| Model | Ağırlıklar | Temel ağırlıklar → AmaFloat | Tepe VRAM | İleri geçiş süresi | Çıktı |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **CLIP ViT-L/14** | `F32` içinde `FP16` değerleri (219 katman) | 1631 → **881 MiB** (−46%) | 1707 → **955 MiB** | 311.9 → 340.8 ms (+9%) | **bit düzeyinde aynı** |
| **whisper-tiny** | `F32` içinde `FP16` değerleri (69 katman, bağlı embedding) | 144 → **123 MiB** | 214 → **191 MiB** | 26.8 → 28.6 ms (+7%) | **bit düzeyinde aynı** |
| **Qwen3-0.6B** | `BF16` (197 katman, bağlı embedding) | 1137 → **957 MiB** | 1396 → **1216 MiB** | 48.9 → 58.5 ms | **bit düzeyinde aynı** |
| taesd (kontrol) | gerçek `F32` | dokunulmadı | 273 = 273 MiB | 47.6 ≈ 47.3 ms | aynı |

### Tek katman, gerçek tensörler: çözme + GEMM, düz bir `BF16` GEMM'e karşı

| Tensör | Saklanma biçimi | VRAM (BF16 → Huffman → **ızgara**) | Kod çözme | 4096 token (GEMM) | 1 token (GEMV) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-32B FP8 `k_proj` | `tile_e4m3` | 10.0 → 6.9 → **5.1 MiB** | 0.12 ms | **1.01×** | 2.6× |
| Gemma 12B QAT `k_proj` | `group_int` / 32 | 15.0 → 10.1 → **4.7 MiB** | 0.13 ms | **1.01×** | 2.4× |
| gpt-oss-20b uzman `down_proj`'u | `tile_e2m1` 32 × 1 | 15.8 → 11.1 → **4.9 MiB** | 0.19 ms | **1.03×** | 2.5× |

İki tablonun her satırında çıktılar `BF16` katmanıyla bit düzeyinde aynıdır.

**Sayılar nasıl okunur**

- 🎯 **Difüzyon GEMM çalıştırır ve orada çözme gizlenir.** 4096 token'da bir çözme, 4–5 ms'lik GEMM'e karşı 0.12–0.19 ms tutar: düz katmanın **1.01–1.03×** katı (Huffman: 0.98–1.04×); ızgara ağırlık ise **`BF16`'dan 3× daha az VRAM** ve Huffman'dan en çok 2.3× daha az yer kullanır.
- 🧮 **En büyük VRAM kesintisini `F32` modeller alır.** CLIP-L, 46% daha az ağırlık belleğiyle `F32`'de hesaplamayı sürdürür. Z-Image-Turbo için (24.6 GB `F32` ağırlık) bu, VRAM'de kabaca 8.4 GB demektir (henüz uçtan uca çalıştırılmadı).
- 🐢 **Token token çalışma henüz hedef değil.** Tek token'lık bir GEMV'den önce ağırlığın tamamını çözmek 2.4–2.6× tutar. LLM kod çözmesi, kodların GEMV'nin içinde okunmasını gerektirir (motorun megakernel'i bunu Huffman ağırlıklar için yapar); sıradaki adım birleşik bir ızgara GEMV'sidir.

<a id="under-the-hood"></a>

## 🔧 Kaputun altında

### Izgara codec'i (`amafloat-core::rowint`)

Her değer şöyle yeniden oluşturulur:

```
bf16_rne( value(code) × scale[unit] )         then the exceptions are written over it
```

IEEE `f32` çarpımı ve en yakın çifte yuvarlamayla; kural CPU'da ve CUDA çekirdeğinde aynıdır. `value(code)`, `code + base` tamsayısıdır (base = `code_min` ya da asimetrik GPTQ grupları için birim başına bir `i16` kayması) ya da bir kayan nokta kod kitabının girdisidir (FP8 E4M3: 256 örüntü; FP4 E2M1: 16).

- **Birimler matrisin döşemeleridir.** Satır (`1 × cols`), sütun (`rows × 1`), grup (`1 × g`, g = 32 / 64 / 128, g satırı tam bölmüyorsa daha kısa bir son grup) ve döşeme (`h × w`: 128 × 128 FP8 blokları, 32 × 1 MXFP4 grupları). 3D tensörler hem `[d0, d1·d2]` (evrişim) hem `[d0·d1, d2]` (üst üste uzmanlar) olarak denenir.
- **Ölçeği uydurma.** Her değer, koduyla birlikte bir ölçek aralığına izin verir (BF16 yuvarlama aralığının koda bölümü); ölçek, en çok aralığın örtüştüğü yere konur. Böylece aykırı değerler uydurmayı bozmak yerine istisna olur. Uydurmalar bit cinsinden maliyetlerine göre sıralanır (daha ince bir ızgara hiçbir zaman daha çok ıskalamaz; ıskalara göre sıralamak `s/2`'yi seçer ve kodları iki katına çıkarırdı).
- **Ucuz eleme.** Her düzen / kod kitabı önce örneklenen 16 birimde denenir (hızlı bir farklı değer sayımıyla). Sıradan ağırlıklar orada elenir, bu yüzden bulunacak bir şeyi olmayan bütün bir model saniyeler alır (LFM3-1.7B: 2 s).
- **`-0.0`.** Tamsayı kodlarda kendi sembolünü alır (sahte kuantize tensörler bununla doludur); kayan nokta kod kitaplarında zaten vardır.
- **İstisnalar.** Bir tensörün en çok 1%'i (indis `u32` + özgün bitler); yukarıdaki checkpoint'lerde 0–0.24%.
- **İki ölçüt.** Diskte kodlar entropi kodludur (`Metric::Coded`); VRAM'de sabit 2 / 4 / 8 bitle paketlenir (`Metric::Packed`) ve bu farklı bir düzen seçebilir (gpt-oss uzmanları: diskteki `col_int` VRAM'de 8 bitlik kodlar isterdi, `tile_e2m1` 4 ister).

### `.amaf` v4

Yeni yükler: `row_int` / `col_int` / `group_int` / `tile_int`, `row_e4m3` / `tile_e4m3`, `group_e2m1` / `tile_e2m1` ve `f32_wide` (yüksek yarıları içte bir `BF16` yükü olan bir `F32` tensörü, ayrıca düşük yarı istisnaları). Bir dosya yalnızca bunlardan birini kullanıyorsa v4 olarak yazılır; yoksa eski derlemelerin okuyabildiği v3 kalır. (v5 ve v6, temel modele göre deltaları ve paketlenmiş kuantize ağırlıklar için grup başına tabloları ekler.)

### `amafloat-torch`

| Kaynak ağırlık | In VRAM | Çözüldüğü biçim |
| :--- | :--- | :--- |
| `BF16` | Huffman bloğu ya da ağırlık bir ızgaraysa ızgara kodları | `BF16` (ya da `set_dtype` ile `FP16`) |
| `FP16` | 16 bitlik değerlerin Huffman bloğu | `FP16` |
| `BF16` değerleri tutan `F32` (≤ 1% istisna) | Yüksek yarıların Huffman bloğu + istisnalar | `F32` (tam) |
| `FP16` değerleri tutan `F32` (≤ 1% istisna) | `FP16` değerlerinin Huffman bloğu + istisnalar | `F32` (tam) |
| gerçek `F32` | dokunulmadı | — |

Bağlı ağırlıklar (embedding + LM başlığı) tüm modülleri için tek bir kayıttır. Çalışma yuvaları modele göre boyutlandırılır ve akıtılması kazandırdığından çok VRAM isteyecek en büyük ağırlıklar çözülmüş kalır (`pin_large=True`).

<a id="limitations"></a>

## ⚠️ Sınırlamalar

- **Tamamen kuantize checkpoint'ler tek tensörlerde ölçüldü**, tam dosyalarda değil (gpt-oss-20b, Gemma 4 12B QAT, Qwen3-32B FP8). Z-Image-Turbo, 3 parçanın 3.'sünde denetlendi.
- Büyük durumlar (Z-Image-Turbo `F32`, gpt-oss-20b) için **henüz tam model GPU ölçümü yok**: temel sürümler 4 GB'lık GPU'ya sığmaz.
- **LLM motoru ızgaraları VRAM'de henüz kullanmıyor.** `amafloat-run`, `.amaf` v4 dosyalarını tam olarak çözer ama ızgara tensörler yüklenirken `BF16` / Huffman'a açılır; birleşik bir ızgara GEMV'si planlanıyor.
- **`amafloat-torch` ızgaraları satır öncelikli bitişik ağırlıklar gerektirir**; diğer düzenler Huffman'a düşer.
- `f32` olmayan bir ölçek kuralıyla geri açılmış FP8 ağırlıklar ya da `f32`'de tam olmayan `E4M3` grup ölçekli FP4 (NVFP4) daha çok istisna gösterebilir ya da algılanmayabilir.

<a id="reproduce"></a>

## 🔁 Yeniden üretme

```bash
# On disk: compress, verify bit for bit, inspect the encodings
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat info model.amaf

# What the detector finds in a file (no file written)
cargo run --release -p amafloat-core --example rowint_scan -- model.safetensors

# In VRAM: baseline vs amafloat (bit-identical outputs, peak VRAM, time)
python scripts/bench_torch_wide.py clip models/clip-vit-large-patch14
python scripts/bench_torch_wide.py whisper models/whisper-tiny
python scripts/bench_torch_wide.py taesd models/taesd
python scripts/bench_torch_wide.py lm models/qwen3-0.6b

# One layer: decode + GEMM / GEMV vs BF16, grid vs Huffman (one tensor per file)
python scripts/bench_grid_layers.py tensor.safetensors --tokens 4096,1
```

NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, `sm_86`), CUDA 13, PyTorch 2.14 ile ölçüldü. Katman süreleri ısınmadan sonra 50 çalıştırmanın ortalamasıdır; bir süreçte ilk ölçülen yapılandırma yüzde birkaç yavaş okunabilir (soğuk saatler), bu yüzden çalıştırmalar iki sırayla da yinelendi.

---

⬅️ [Eski GPU'lar](older-gpus.md) · [🌐 Tüm diller](../README.md) · [Her bit genişliği ve 8 bit](varbit-and-8bit.md) ➡️
