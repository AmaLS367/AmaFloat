🌐 [English](../../../docs/diffusion.md) · [Русский](../ru/diffusion.md) · [简体中文](../zh-CN/diffusion.md) · [日本語](../ja/diffusion.md) · [한국어](../ko/diffusion.md) · [Español](../es/diffusion.md) · [Português (Brasil)](../pt-BR/diffusion.md) · [Français](../fr/diffusion.md) · [Deutsch](../de/diffusion.md) · [Italiano](../it/diffusion.md) · **Türkçe**

[Genel bakış](README.md) · [Komut satırı](cli.md) · [Sunucu](serving.md) · **Difüzyon** · [ComfyUI](comfyui.md) · [Eski GPU'lar](older-gpus.md) · [Gizli kuantizasyon](hidden-quantization.md) · [Her bit genişliği ve 8 bit](varbit-and-8bit.md) · [Model ölçümleri](model-benchmarks.md) · [Topluluk ölçümleri](community-benchmarks.md)

> Bu sayfa bir çeviridir. [İngilizce aslından](../../diffusion.md) farklıysa aslı geçerlidir.

---

# 🎨 Difüzyon modelleri: diffusers ve ComfyUI

AmaFloat, bir görüntü ya da video difüzyon modelinin ağırlıklarını **VRAM'de Huffman kodlu, BF16 boyutlarının yaklaşık 2/3'ünde** tutar ve her katman grubunu çalışmasından hemen önce çözer. Çözme kesindir, bu yüzden üretilen latentler ve görüntüler **BF16 ile bit bit aynıdır**. Her PyTorch modeliyle çalışır: DiT'ler, UNet'ler ve video modelleri mimariye özel kod gerektirmez.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB: diffusers'ta SANA 600M ve ComfyUI'de Wan2.1 1.3B için VRAM'deki denoiser ağırlıkları ve üretim sırasındaki tepe VRAM, BF16 ve AmaFloat" width="900">
</picture>

**Bölüm 1 · Kullanım:** [diffusers](#diffusers) · [ComfyUI](#comfyui) · [VRAM bütçesi](#vram-budget) · [LoRA](#lora)

**Bölüm 2 · Sonuçlar:** [SANA 600M](#sana-600m) · [ComfyUI'de Wan2.1 1.3B](#wan21-13b-in-comfyui) · [Hız ve VRAM bütçesi](#speed-vs-vram-budget)

**Bölüm 3 · Kaputun altında:** [Nasıl çalışır](#how-it-works) · [ComfyUI entegrasyonu](#comfyui-integration) · [Zaman nereye gidiyor](#where-the-time-goes) · [Sınırlamalar](#limitations) · [Yeniden üretme](#reproduce)

> [!TIP]
> **Tek satırda:** diffusers'ta `amafloat.compress(pipe.transformer)` ya da ComfyUI'de *Load Diffusion Model*'den sonra tek bir **AmaFloat Compress Model** düğümü. Aynı görüntüler, 4 GB'lık kartta **−280 ile −896 MiB arası VRAM** ve bellek boşken BF16 hızını geri alan bir VRAM bütçesi.

---

# 🚀 Bölüm 1 · Kullanım

<a id="diffusers"></a>

## 🧨 diffusers

Windows ve Linux x86-64 (glibc 2.28+) için hazır wheel'ler, NVIDIA sürücüsü 550 ya da daha yeni, derlenecek bir şey yok. PyTorch bir CUDA derlemesi ya da AMD GPU'lar için ROCm derlemesi olmalıdır (deneysel; RX 7900 XTX üzerinde ve [bir kullanıcı tarafından](community-benchmarks.md#comfyui-results) RX 9070 XT üzerinde denendi, bkz. [#45](https://github.com/AmaLS367/AmaFloat/issues/45)):

```bash
pip install amafloat-torch torch diffusers transformers accelerate
```

<details>
<summary><b>Kaynaktan derleme</b></summary>

Paket [`crates/amafloat-torch`](../../../crates/amafloat-torch) içindedir ve maturin ile derlenir (Rust ve `nvcc`, CUDA 12 ya da 13 gerekir):

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin torch diffusers transformers accelerate
cd crates/amafloat-torch && maturin develop --release
```

</details>

```python
import torch, amafloat
from diffusers import SanaPipeline

pipe = SanaPipeline.from_pretrained("Efficient-Large-Model/Sana_600M_1024px_diffusers",
                                    variant="fp16", torch_dtype=torch.bfloat16)
amafloat.compress(pipe.transformer)   # encodes on the CPU, compressed weights go to the GPU
pipe.to("cuda")                       # the rest of the model (norms, biases, VAE, ...)
image = pipe("a cat").images[0]       # bit-identical to the BF16 pipeline
```

Bir kez kaydet, sonra BF16 ağırlıkları hiç oluşturmadan yükle:

```python
amafloat.save(pipe.transformer, "transformer.amaf.safetensors")   # compressed + every other tensor
# later: build the model on the meta device, then
amafloat.load(model, "transformer.amaf.safetensors")
```

| Çağrı | Ne yapar |
| :--- | :--- |
| `compress(module, min_numel=65536, exclude=(), offloaded=False, dtypes=(bf16, f16, f32), grid=True, pin_large=True, budget=None)` | En az `min_numel` değeri olan her alt modülün `weight`'ini sıkıştırır (`Linear`, `Conv1d/2d/3d`, `Embedding`, ...): BF16, FP16 ve BF16/FP16 değerleri tutan F32 ağırlıklar (≤1% istisna, doğrudan F32'ye çözülür). Bağlı ağırlıklar tek bir kaydı paylaşır, `grid` önceden kuantize ağırlıkları paketler (`int`/`FP8`/`FP4` kodları + ölçekler, bkz. [hidden-quantization.md](hidden-quantization.md)), `pin_large` ise akıtılması kazandırdığından çok VRAM isteyecek en büyük ağırlıkları çözülmüş tutar. |
| `set_budget(module, nbytes=None, reserve=1 << 30)` | Katmanları bir VRAM bütçesi içinde çözülmüş tutar, [aşağıya](#vram-budget) bak. |
| `save(module, path)` / `load(module, path)` | Sıkıştırılmış ağırlıkları ve geri kalan her şeyi içeren tek bir `.safetensors` dosyası. |
| `cm.offload()` / `cm.onload()` | Sıkıştırılmış ağırlıkları ana makine RAM'ine ve geri taşır; `offload()` tüm VRAM'lerini boşaltır. `offloaded=True` ile dosyadan yüklenen ağırlıklar, İS'nin geri alabileceği dosya eşlemesine döner. |
| `cm.set_dtype(torch.float16)` | FP16'da hesaplayan boru hatları için, tam `weight.to(torch.float16)`'nın yuvarlayacağı gibi doğrudan FP16'ya çözer. Katman başına dtype için modülün bir fonksiyonunu da kabul eder. |

`cm`, `compress` / `load`'un döndürdüğü `CompressedModel`'dir (ayrıca `module._amafloat`). Yalnızca çıkarım: `torch.no_grad()` altında çalıştır.

<a id="comfyui"></a>

## 🧩 ComfyUI

Düğümler [`comfyui/`](../../../comfyui) içinde, **AmaFloat** kategorisindedir. **[Resimli kılavuz](comfyui.md)** kurulumu, iş akışlarını, ayarları ve LoRA'yı anlatır.

<img src="../../assets/comfyui/compress.webp" alt="Load Checkpoint ile KSampler arasında AmaFloat Compress Model düğümü bulunan bir ComfyUI iş akışı" width="900">

| Düğüm | |
| :--- | :--- |
| 🗜️ **AmaFloat Compress Model** | `MODEL` → `MODEL`. *Load Diffusion Model*'den hemen sonra koy (BF16 checkpoint, `weight_dtype` default). CPU'da birkaç saniyede kodlar. |
| 💾 **AmaFloat Save Compressed Model** | `models/diffusion_models/<name>.amaf.safetensors` dosyasını yazar. |
| 📂 **AmaFloat Load Compressed Model** | O dosyayı yükler: BF16 ağırlıklar ne RAM'de ne VRAM'de hiç var olmaz. |
| 🎨 **AmaFloat LoRA** | Kendisi de sıkıştırılmış kalan bir LoRA uygular. Birleştirmek için birkaçını zincirle, bkz. [LoRA](#lora). |

ComfyUI klasöründe tek komutla kur (NVIDIA sürücüsü 550+, derlenecek bir şey yok):

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

Windows portable, güncellemeler ve sorun giderme: [comfyui/README.md](comfyui.md#-install).

Sıkıştırılmış ağırlıklar ComfyUI'nin model yönetimini izler: ComfyUI modeli yüklediğinde GPU'ya, boşalttığında (örneğin metin kodlayıcısına ya da VAE'ye yer açmak için) ana makine RAM'ine geçerler.

<a id="vram-budget"></a>

## 🎚️ VRAM bütçesi

Sıkıştırma modeli sığdırır; boş VRAM hızı geri alır. Bütçeye giren katmanlar bir kez çözülür ve çözülmüş kalır (*yerleşik*), yani hiç çözme işi gerektirmez:

```python
amafloat.set_budget(pipe.transformer)              # all free VRAM, minus 1 GiB for activations
amafloat.set_budget(pipe.transformer, 256 << 20)   # at most 256 MiB more than fully compressed
amafloat.set_budget(pipe.transformer, 0)           # fully compressed again
```

ComfyUI'de aynı ayar düğümlerin `budget_mb` girdisidir: `0` = tamamen sıkıştırılmış, `-1` = ilk örnekleme adımından sonra boş olan eksi `reserve_mb`.

- 🎯 Ağırlık baytı başına en az hesaplaması olan katmanlar önce gelir (ilk ileri geçişte ölçülür, ör. istem üzerindeki çapraz dikkat K/V'si): onların çözülmesini gizlemek en zorudur.
- 🔁 Bütçe her an değiştirilebilir, çıktılar bit düzeyinde aynı kalır.
- ⚡ Bütçenin tamamıyla model, BF16 belleğiyle BF16 hızında çalışır. 4 GB'lık kartta SANA'nın tüm boru hattı `set_budget()` ile 285 katmanın hepsini yerleşik yapar: görüntü başına 7.28 s, BF16 için 7.24 s; çalıştırmalar arası gürültü içinde.

<a id="lora"></a>

## 🎨 LoRA

Tek bir sıkıştırılmış modele istediğin kadar LoRA yükle ve her görüntü için etkin olanları seç:

```python
amafloat.load_lora(pipe.transformer, "style.safetensors", "style", pipeline=pipe)
amafloat.load_lora(pipe.transformer, "lcm.safetensors", "lcm", pipeline=pipe)
amafloat.set_loras(pipe.transformer, {"style": 0.8, "lcm": 1.0})   # both at once
amafloat.set_loras(pipe.transformer, {"style": 0.5})               # one of them, weaker
amafloat.set_loras(pipe.transformer, {})                           # the base model, bit for bit
amafloat.loras(pipe.transformer)                                   # strength, layers, RAM and VRAM of each
amafloat.unload_lora(pipe.transformer, "lcm")
```

- 💾 **LoRA'lar da sıkıştırılır**, kayıpsız olarak. Etkin olmayan RAM'de bekler ve VRAM kullanmaz. Etkin olan VRAM'dedir, yine sıkıştırılmıştır ve katmanlarıyla birlikte çözülür. `keep="vram"` etkin olmayanı GPU'da tutar.
- ➕ **Sıradan bir LoRA katmanının yanında çalışır** (`Wx + s·B(Ax)`): temel ağırlıklara dokunulmaz.
- 🔀 **DoRA, LoHa, LoKr ve ağırlık farkları**, her ağırlık çözüldükten sonra ona birleştirilir.
- 🔑 `pipeline=`, diffusers'ın diğer eğitim araçlarının anahtar adlarını çevirmesini sağlar. PEFT gerekmez. Hiçbir şeyle eşleşmeyen anahtarlar sessizce atlanmaz, bildirilir.
- ✂️ `dtype=torch.bfloat16` önce FP16 ya da F32 LoRA'yı yuvarlar. Bu kayıplıdır ama daha az bellek kullanır.

| Herkese açık altı LoRA | Biçim | Sıkıştırılmış boyut |
| :--- | :--- | ---: |
| Z-Image (iki stil), FLUX.1 gerçekçilik | BF16 | 71 % |
| Wan2.1 14B damıtması, rank 4 | BF16 | 78 % |
| LCM SD 1.5, SDXL mısır gevreği kutusu | FP16 | 86-87 % |

Her dosyanın ilk 40 MB'ında ölçüldü (FLUX.1: tamamında).

SANA 600M, 1024 px, RTX 3050, 224 dikkat projeksiyonunun hepsinde rank 32 bir LoRA (dosyada 31.5 MiB, RAM'de 22.8 MiB):

| Etkin LoRA'lar | Adım | VRAM |
| :--- | ---: | ---: |
| 0 | 365 ms | |
| 1 | 393 ms (+7 %) | +23 MiB |
| 3 | 407 ms (+10 %) | +69 MiB |

- En pahalısı ilk LoRA'dır: etkin olanların hepsi katmanın çıktısı üzerinde tek geçişte eklenir.
- Etkin kümeyi değiştirmek yaklaşık 20 ms sürer, yalnızca güçleri değiştirmek hiçbir şeyi yeniden oluşturmaz.
- Bir LoRA kümesi tüm batch'e uygulanır.

Bir LoRA, DoRA ya da başka değişiklikleri bir `.amaf` dosyasına kalıcı olarak yazmak için [değişiklikler](../../modifications.md) sayfasına bakın.

---

# 📊 Bölüm 2 · Sonuçlar

Hepsi **RTX 3050 Laptop GPU** (4 GB, sm_86, 40 W), PyTorch 2.14.1 + CUDA 13.0 ile.

<a id="sana-600m"></a>

## 🖼️ SANA 600M · diffusers

[SANA 600M 1024px](https://hf.co/Efficient-Large-Model/Sana_600M_1024px_diffusers), diffusers 0.43.0, 1024×1024, 20 adım, CFG, seed 42.

📦 **İndirmeye hazır:** [Sana-600M-1024px-AmaFloat](https://huggingface.co/AmaLS367/Sana-600M-1024px-AmaFloat), 0.81 GB.

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| Son latentler | `f38b0fb58a80e1a3…` | `f38b0fb58a80e1a3…` | ✅ **aynı** (maks mutlak fark 0.0) |
| Çözülen PNG | | | ✅ **bayt düzeyinde aynı** |
| VRAM'deki transformer ağırlıkları (285 katman) | 1124 MiB | **835 MiB** | 68.6 % sıkıştırılmış + 63 MiB çalışma alanı |
| Yüklemeden sonra ayrılan (transformer + VAE) | 1735 MiB | **1453 MiB** | −282 MiB |
| Gürültü giderme sırasında tepe | 1815 MiB | **1535 MiB** | −280 MiB |
| VAE çözmesiyle tepe, döşemesiz | 3416 MiB | **3136 MiB** | −280 MiB |
| Görüntü başına gürültü giderme süresi | 7.19 s | 7.50 s | +4.3 % |
| Yükleme (`from_pretrained` + sıkıştırma + `.to`) | 0.75 s | 1.41 s | +0.66 s, CPU'da kodlama |

Yalnızca transformer adımı (CFG batch 2), ms, 3 dönüşümlü turun ortalaması:

| Çözünürlük | BF16 | AmaFloat | BF16'ya göre |
| :--- | ---: | ---: | ---: |
| 512² | 101.2 | 112.9 | +11.6 % |
| 1024² | 348.8 | 356.4 | +2.2 % |
| 2048² | 1352.2 | 1361.5 | **+0.7 %** |

**Sayılar nasıl okunur**

- ✅ **Aynı görüntü.** Çözücü her ağırlığı tam olarak geri oluşturur, bu yüzden tüm boru hattı BF16 boru hattının kendisidir: aynı latentler, aynı PNG baytları.
- 💾 **1.1 GB'lık gürültü gidericide −280 MiB.** Sıkıştırılmış katmanlar BF16 boyutlarının 68.6 %'sını tutar.
- 📈 **Görüntü büyüdükçe çözme ucuzlar.** Tüm transformer'ı çözmek her çözünürlükte adım başına yaklaşık 13 ms tutarken hesaplama piksel sayısıyla büyür: 512²'de +11.6 %, 2048²'de +0.7 %. Adım başına binlerce token'ı olan video modelleri ucuz uçtadır.

<a id="wan21-13b-in-comfyui"></a>

## 🎬 ComfyUI'de Wan2.1 1.3B

Varsayılan dinamik VRAM'iyle ComfyUI 0.48.0, [`wan2.1_t2v_1.3B_bf16.safetensors`](https://hf.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged), metinden videoya, 480×320, 17 kare, 10 adım, CFG 5, euler.

📦 **İndirmeye hazır:** [Wan2.1-T2V-1.3B-AmaFloat](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat), 1.95 GB.

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| Latentler | `361fad6c…` | `361fad6c…` | ✅ **aynı** |
| VRAM'deki gürültü giderici ağırlıkları (307 katman) | 2704 MiB | **1922 MiB** | 68.8 % sıkıştırılmış + çalışma alanı |
| **Örnekleme sırasında tepe VRAM** (`nvidia-smi`) | 3370 MiB | **2474 MiB** | **−896 MiB** |
| Transformer adımı, ms (12 adımın ortalaması) | 1829.6 | 1873.2 | +2.4 % |
| … `budget_mb = 768` ile | | 1847.6 | +1.0 % |

Şunlar da bit düzeyinde aynıdır: *Save* → *Load Compressed Model*, `budget_mb = -1` ve eski model yamalayıcısı (`--disable-dynamic-vram --bf16-unet`, ikisinde de latentler `4755b2fb…`).

**Sayılar nasıl okunur**

- 💾 **4 GB'lık kartta neredeyse 900 MiB boşaldı**, yani kartın dörtte biri: daha uzun bir klip, daha yüksek çözünürlük ya da modelin yanında VAE için yer.
- ⚖️ Tamamen sıkıştırılmışken **adım başına +2.4 %**, 768 MiB bütçeyle +1.0 %.
- 🏎️ **BF16 sığmadığında BF16'dan hızlı.** Eski yamalayıcıyla BF16 model aktivasyonlarının yanına sığmaz, bu yüzden ComfyUI bir bölümünü ana makine RAM'inde tutar: orada AmaFloat **adım başına 1.77 s, diğeri ise 1.91 s** ile çalışır ve tepe 508 MiB daha düşüktür (2474 ve 2982 MiB).
- 🧠 **ComfyUI bu modeli FP16'da hesaplar**, bunun gibi GPU'larda. AmaFloat, tam ComfyUI'nin kendi dönüşümü gibi yuvarlayarak doğrudan FP16'ya çözer; böylece adım başına fazladan dönüşüm olmaz ve sonuç yine bit düzeyinde aynıdır.

<a id="speed-vs-vram-budget"></a>

## 🎚️ Hız ve VRAM bütçesi

SANA 600M, transformer adımı, ms, 3 dönüşümlü turun ortalaması. *Ağırlıklar* = sıkıştırılmış katmanların VRAM'i: sıkıştırılmış + yerleşik + çalışma alanı. Buradaki BF16 referansında `requires_grad` kapalıdır (AmaFloat ile aynı matmul yolu), bu yüzden farklar yukarıdaki tablodakilerden biraz büyüktür.

| Bütçe | Yerleşik katmanlar (512² / 1024²) | Ağırlıklar | 512² | 1024² |
| :--- | :--- | ---: | ---: | ---: |
| BF16 | — | 1124 MiB | 102.2 | 359.3 |
| 0 (tamamen sıkıştırılmış) | 0 / 0 | **835 MiB** | 114.1 (+11.7 %) | 371.9 (+3.5 %) |
| 64 MiB | 18 / 66 | 899 MiB | 112.6 (+10.2 %) | 370.6 (+3.1 %) |
| 128 MiB | 37 / 82 | 963 MiB | 109.9 (+7.5 %) | 369.1 (+2.7 %) |
| 256 MiB | 163 / 162 | 1088 MiB | 105.2 (+3.0 %) | 364.2 (+1.4 %) |
| hepsi | 285 / 285 | 1124 MiB | **102.2 (+0.0 %)** | **361.5 (+0.6 %)** |

Adım süresi, yerleşik tutulan baytlarla yaklaşık doğrusal olarak düşer: bellekle sınırlı bir GPU'da çözme, nereye yerleştirilirse yerleştirilsin bellek trafiği olarak ödenir. Doğru üzerinde kartına uyan noktayı seç.

---

# 🔧 Bölüm 3 · Kaputun altında

<a id="how-it-works"></a>

## ⚙️ Nasıl çalışır

1. **Bir kez, CPU'da kodla.** Her büyük BF16 ağırlık 256 değerlik satırlara tamamlanır ve AmaFloat'un GEMV yoluyla aynı düzende saklanır: yüksek bayt (işaret ve üssün üstteki 7 biti) tensör başına Huffman kodludur, düşük bayt olduğu gibi kalır. Küçük ağırlıklar (< 65536 değer) BF16 kalır.
2. **Katman grubu başına çöz.** Ardışık katmanlar en çok 16 M değerlik *birimler* hâlinde gruplanır. İleri geçiş öncesi bir kanca, bir birimi tek bir çekirdek başlatmasıyla iki çalışma yuvasından birine çözer ([`kernels/flat.cu`](../../../crates/amafloat-torch/kernels/flat.cu)): Huffman akışı başına bir iş parçacığı, bir warp satır grubu başına 512 bitişik bayt yazar. RTX 3050'de BF16'yı **~93 GB/s** hızında yazar; aynı tensörün düz `copy_`'sinden hızlı.
3. **Yan akışta önceden çöz.** *i* birimi bir yuvadan hesaplarken *i + 1* birimi diğerine çözülür. Birimlerin sırası ilk ileri geçişte öğrenilir. 64 iş parçacıklı çözme blokları, aynı SM'de cuBLAS GEMM bloklarının yanına sığar.
4. **Aslıyla aynı düzen.** Çözülen görünümler özgün adımları (stride) korur (cuBLAS ve cuDNN çekirdekleri buna göre seçer), bu yüzden her GEMM ve evrişim tam olarak BF16 modeldeki gibi çalışır.

<a id="comfyui-integration"></a>

## 🧩 ComfyUI entegrasyonu

- 🔌 **ComfyUI'nin ağırlık yükleyicisinin dışında.** Sıkıştırılmış katmanlar, `comfy.ops`'un yaptığı gibi ileri geçişinde ağırlık ve bias'ı girdinin dtype'ına dönüştüren sıradan `torch.nn` modüllerine dönüşür. Böylece ComfyUI'nin dinamik VRAM yükleyicisi onların ağırlıklarını ne hazırlar ne dönüştürür; bias'lar ve diğer tüm parametreler onun denetiminde kalır.
- 🎯 **ComfyUI'nin dtype'ına çözülür.** Her katman doğrudan ComfyUI'nin onu dönüştüreceği dtype'a çözülür (`weight_comfy_model_dtype`): ComfyUI FP16'da hesaplıyorsa çoğu katman için FP16, kalanı için BF16. Çekirdeğin FP16 çıktısı en yakın çifte yuvarlar; NaN olmayan 65 280 BF16 değerinin hepsinde `weight.to(torch.float16)` ile karşılaştırıldı.
- 🔄 **Modelle birlikte yüklenir ve boşalır.** `ModelPatcher`'ın `ON_LOAD` / `ON_DETACH` geri çağrıları sıkıştırılmış ağırlıkları GPU'ya ve geri taşır. Boşaltma tüm VRAM'lerini serbest bırakır (Wan2.1 1.3B'de 2.2 GB → 17 MB).
- 📏 **Ölçülen otomatik bütçe.** `budget_mb = -1` ilk örnekleme adımından sonra belirlenir: boş VRAM, eksi o adımda ölçülen çalışma belleği, eksi `reserve_mb`.

<a id="where-the-time-goes"></a>

## ⏱️ Zaman nereye gidiyor

Bir gürültü giderici hesaplamayla sınırlıdır (ağırlık başına binlerce token), bu yüzden sıkıştırılmış ağırlıklar GEMM'lerini hızlandıramaz. BF16 her ağırlığı adım başına bir kez okur; AmaFloat ayrıca sıkıştırılmış kopyayı okur ve çözülmüş olanı yazar, yaklaşık 1.7× ağırlık baytı. Yan akış bunun tamamını değil, bir bölümünü gizler:

- Wan2.1 1.3B'de çözme çekirdekleri 1.9 s'lik adımın 31 ms'sini alır; GEMM'ler bellek bant genişliğini çözücüyle paylaşırken ~3 % daha uzun sürer ve hesaplama akışı adım başına ~30 ms çözme bekler.
- SANA'da tüm transformer'ın çözülmesi adım başına 13.2 ms sürer; payının çözünürlükle düşmesi bundandır.

3050'de denenenler:

| Varyant | 1024² adımı, BF16'ya göre |
| :--- | ---: |
| Hesaplama akışında çözme, 256 iş parçacıklı bloklar | +2.6 % |
| Yan akışta önceden çözme, 256 iş parçacıklı bloklar | +1.9 ile +2.3 % arası |
| **Yan akışta önceden çözme, 64 iş parçacıklı bloklar (varsayılan)** | **+1.6 ile +2.5 % arası** |
| SM başına 1 / 2 / 4 blokla sınırlı yan akış çözmesi | +8.4 / +5.1 / +3.4 % |

- Arka plandaki çözmeyi SM başına birkaç blokla sınırlamak onu çok geç bitirir: hesaplama akışı onu bekler.
- Yan akışa daha yüksek öncelik vermek bir şey değiştirmedi.
- diffusers parametrelerinde `requires_grad=True` vardır, bu yüzden BF16 ile `torch.matmul` 3-D girdileri fazladan bir kopyayla katlar; AmaFloat'un çözülmüş görünümleri grad istemez ve bunu atlar (SANA'da adım başına ~4 ms). Yukarıdaki diffusers tabloları bu etkiyi içerir.

<a id="limitations"></a>

## ⚠️ Sınırlamalar

- 🔤 **Ağırlık biçimleri.** Yerel `BF16` ve `FP16` ağırlıklar her zaman sıkıştırılır; `BF16` ya da `FP16` değerleri tutan `F32` ağırlıklar (≤1% istisna) doğrudan `F32`'ye geri çözülür, gerçek `F32` ağırlıklara ise dokunulmaz. ComfyUI'de `int8_tensorwise` katmanlar da sıkıştırılır; diğer kuantize dosyalar sıkıştırılmaz. Önceden kuantize ızgaralar satır öncelikli bitişik tensörler gerektirir.
- 🧩 **ComfyUI'nin eski yamalayıcısı** (`--disable-dynamic-vram`), FP16'da hesapladığı GPU'larda BF16 checkpoint'leri yüklerken FP16'ya dönüştürür: o durumda `--bf16-unet` ile başlat. Varsayılan dinamik VRAM kipi bir şey gerektirmez.
- 🩹 **ComfyUI'nin kendi LoRA yükleyicileri:** onları sıkıştırma ya da sıkıştırılmış model yükleme düğümünden sonra uygula. ComfyUI'nin yama hesaplayıcısı, birleşik QKV dilimleri dahil tek tek çözülmüş ağırlıklar üzerinde çalışır. Deneysel bypass yükleyicisi, ağırlık matrisinin tamamını hedefleyen adaptörleri destekler. Şekil değiştiren ve bağlı ağırlık yamaları ek destek gerektirir; sıkıştırılmış checkpoint kaydetmek temel ağırlıkları saklar.
- 🐍 **`torch.compile` / CUDA graph'ları yok**: çözme çizelgesi Python ileri geçiş kancalarında çalışır.
- 🧪 **Yalnızca çıkarım** (`torch.no_grad()`).

Sırada: daha büyük GPU'larda FLUX.1, Wan2.1 14B ve SD3.5, gerçek metin kodlayıcısıyla Wan2.1 1.3B.

### Yükleyici ve bağdaştırıcı API'si

Özel entegrasyonlar `_model`'i ya da checkpoint'in kodlama sabitlerini içe aktarmak yerine `amafloat.integration` kullanır. `cm.weights()` değiştirilemez `WeightInfo` açıklamaları döndürür: adlar, modüller, şekiller, özgün ve çıkış dtype'ları ve bağlı ağırlıklar. `CompressedCheckpoint(path).empty_state()` model tespiti için meta tensörler sağlar; `.state()` sıradan tensörleri okur, sıkıştırılmış ağırlıkların sahibi ise `amafloat.load`'dur.

Zamanlayıcı girdileri yerine `WeightInfo` almak için çözülmüş ağırlık geri çağrısını `weight_transform` ile sarın. `LoraFactor`, `LoraBranch` ve `add_lora_branches`, `cm.set_factors` üzerinden katmanıyla birlikte çözülen çarpanları destekler. Bir geçişi ölçüp bellek bütçesini uygulamak için `cm.profile_budget(callback)`, yeniden sıkıştırmayı incelemek için `cm.baking`, model yükleyicisinden sonra boşaltılmış yer tutucuyu geri getirmek için `cm.reset_weight(name)` kullanın. Entegrasyona özgü kancaları ve klon durumunu entegrasyonda tutun. Hem ComfyUI düğümleri hem de AmaFloat wheel'i bu API'yi içermelidir; yalnızca düğümleri kurmak eski bir wheel'i güncellemez.

Geçişten önce bir başlangıç değeri alan bellek ölçer için `cm.profile_budget(budget_factory=make_meter)` kullanın: AmaFloat, `make_meter`'ı çağırmadan önce yerleşik ağırlıkları bırakır, sonra döndürülen bütçe geri çağrısını geçişin ardından değerlendirir.

<a id="reproduce"></a>

## 🔁 Yeniden üretme

SANA, tüm boru hattı ([`scripts/diffusion_bench.py`](../../../scripts/diffusion_bench.py)):

```bash
python scripts/diffusion_bench.py embed   --model models/sana-600m-1024 --out out/diff  # text encoder once, on the CPU
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode bf16
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode amaf  # --budget auto | MiB
python scripts/diffusion_bench.py compare --out out/diff                                     # latents identical?
```

Yöntem:

- İstem embedding'leri bir kez hesaplanır, bu yüzden GPU'da yalnızca gürültü giderici ve VAE bulunur: SANA'nın 2.6B'lik Gemma 2 metin kodlayıcısı 4 GB'ta onların yanına sığmaz. Wan çalıştırmalarında koşullandırma rastgeledir (11 GB'lık UMT5-XXL kodlayıcısı test makinesinin diskine sığmadı); bu, bir gürültü giderme adımının maliyetini değiştirmez.
- GPU her çalıştırmadan önce ≤ 55 °C'ye soğutulur, BF16 ve AmaFloat çalıştırmaları dönüşümlüdür. Dizüstü GPU'su ısındıkça 12 adımda ~5 % yavaşlar, bu yüzden Wan'ın adım süreleri soğutulmuş bir GPU'dan başlayan 12 ardışık adımdan gelir ve ikisi için de sıra aynıdır.
- SANA'nın checkpoint'i, BF16 olarak yüklenen fp16 varyantıdır: referans BF16 boru hattıdır.

LoRAs ([`scripts/bench_lora.py`](../../../scripts/bench_lora.py)):

```bash
python scripts/bench_lora.py models/sana-600m-1024/transformer
```

---

⬅️ [Sunucu](serving.md) · [🌐 Tüm diller](../README.md) · [ComfyUI](comfyui.md) ➡️
