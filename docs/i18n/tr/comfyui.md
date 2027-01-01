🌐 [English](../../../comfyui/README.md) · [Русский](../ru/comfyui.md) · [简体中文](../zh-CN/comfyui.md) · [日本語](../ja/comfyui.md) · [한국어](../ko/comfyui.md) · [Español](../es/comfyui.md) · [Português (Brasil)](../pt-BR/comfyui.md) · [Français](../fr/comfyui.md) · [Deutsch](../de/comfyui.md) · [Italiano](../it/comfyui.md) · **Türkçe**

[Genel bakış](README.md) · [Komut satırı](cli.md) · [Sunucu](serving.md) · [Difüzyon](diffusion.md) · **ComfyUI** · [Eski GPU'lar](older-gpus.md) · [Gizli kuantizasyon](hidden-quantization.md) · [Her bit genişliği ve 8 bit](varbit-and-8bit.md) · [Model ölçümleri](model-benchmarks.md) · [Topluluk ölçümleri](community-benchmarks.md)

> Bu sayfa bir çeviridir. [İngilizce aslından](../../../comfyui/README.md) farklıysa aslı geçerlidir.

---

# 🧩 ComfyUI için AmaFloat düğümleri

**Aynı görüntüler, daha az VRAM.** AmaFloat, bir difüzyon modelinin büyük katmanlarını GPU'da sıkıştırılmış tutar ve her birini çalışmasından hemen önce çözer. Sıkıştırma kayıpsızdır: hiçbir şey kuantize edilmez ve sonuç özgün modelle **piksel piksel** eşleşir.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/compress.webp" alt="Load Checkpoint ile KSampler arasında AmaFloat Compress Model düğümü bulunan bir ComfyUI iş akışı ve üretilen tilki resmi" width="900">

**Başla:** [Kurulum](#-install) · [İlk iş akışı](#-first-workflow) · [Kaydet ve yeniden yükle](#-save-once-load-compressed)

**Ayarla:** [Ne kazanırsın](#-what-you-save) · [Ayarlar](#-settings) · [LoRA](#-lora) · [Sınırlamalar](#-limitations) · [Sorun giderme](#-troubleshooting)

> [!TIP]
> **Tek satırda:** **AmaFloat Compress Model**'i model yükleyicin ile örnekleyici arasına koy. En çok **BF16** modeller kazanır, ağırlıklarının yaklaşık üçte birini.

<a id="-install"></a>

## 📦 Kurulum

**ComfyUI klasöründe** çalıştırılan tek komut. Rust yok, CUDA toolkit yok, derlenecek bir şey yok.

**Linux** (ve elle kurulumlu Windows, etkinleştirilmiş ortamının içinde: `python3 -` yerine `python -`)

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

**Windows portable**, `run_nvidia_gpu.bat` dosyasının bulunduğu klasörde:

```bat
curl.exe -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | .\python_embeded\python.exe -
```

ComfyUI'yi yeniden başlat: düğümler **AmaFloat** kategorisindedir. Güncellemek için aynı komutu yeniden çalıştır.

Kurucu, ComfyUI'yi ve Python'unu bulur (`.venv`, `venv`, `python_embeded` ya da etkin ortam), hazır `amafloat-torch` wheel'ini ekler, düğümleri `custom_nodes/ComfyUI-AmaFloat` içine kopyalar ve çıktıların bit düzeyinde aynı olduğunu GPU'nda denetler. ComfyUI'nin PyTorch'una dokunmaz.

> [!IMPORTANT]
> Windows ya da Linux x86-64 (glibc 2.28+) üzerinde, sürücüsü 550 ya da daha yeni bir NVIDIA GPU gerekir. GTX 10xx: Pascal'ı hâlâ destekleyen bir PyTorch derlemesiyle (CUDA 12.6); henüz böyle bir kartta denenmedi.
> AMD GPU'lar: deneysel; ROCm için PyTorch ve `amafloat-torch` 0.4.0 ya da üstü gerekir. Çözücü ilk kullanımda kartınız için derlenir. RX 7900 XTX üzerinde (bit düzeyinde aynı) ve [bir kullanıcı tarafından](https://github.com/AmaLS367/AmaFloat/blob/master/docs/community-benchmarks.md#comfyui-results) RX 9070 XT üzerinde (aynı görüntü) denendi; diğer kartları [#45](https://github.com/AmaLS367/AmaFloat/issues/45) üzerinden bildirin.
>

<details>
<summary><b>Bir şey ters giderse</b></summary>

| Mesaj | Çözüm |
| :--- | :--- |
| *ComfyUI not found* | Sondaki `-`'den sonra `--comfyui /path/to/ComfyUI` ekle. |
| *no Python with PyTorch found* | Önce ComfyUI'nin ortamını etkinleştir ya da `--python /path/to/python` ekle. |
| Windows'ta *the package install failed* | ComfyUI'yi kapat ve komutu yeniden çalıştır. |
| *the GPU check failed* | NVIDIA sürücüsünü güncelle. |
| ComfyUI'nin günlüğünde `IMPORT FAILED` | Üstündeki günlük satırında çalıştırılacak tam komut yazar. |

</details>

<details>
<summary><b>Kaynaktan derleme</b></summary>

Rust ve `nvcc` gerekir (CUDA 12 ya da 13):

```bash
cd AmaFloat/crates/amafloat-torch
uvx "maturin>=1.7,<2" build --release --out dist
python3 ../../comfyui/install.py --comfyui /path/to/ComfyUI --wheel dist/amafloat_torch-*.whl
```

</details>

Yeniden üretilebilir kurulumlar ya da ölçümler için, seçilen etiket ya da commit'te tam bir checkout ve aynı kaynaktan (ya da eşleşen bir sürümden) açıkça seçilmiş, doğrulanmış bir wheel kullan. Checkout commit'ini ve wheel'in sürümü ile SHA-256'sını ayrı ayrı kaydet. Checkout'un kurucusunu açık yollarla çalıştır, örneğin:

```bash
python3 /path/to/AmaFloat/comfyui/install.py --comfyui /path/to/ComfyUI --python /path/to/python --wheel /path/to/amafloat_torch-0.4.1-cp39-abi3-manylinux_2_28_x86_64.whl
```

Kurucu o zaman düğüm dosyalarını GitHub'dan almak yerine yanındakileri kopyalar. Yalnızca boruyla aktarılan kurucunun URL'sini sabitlemek düğümleri sabitlemez: `--wheel` ile ağ yedeği onları master'dan, aksi halde yayımlanan wheel için yapılanları indirir. `--wheel` olmadan gereksinimler tam bir wheel değil, en düşük paket sürümünü belirtir. Ölçüm sonuçlarını karşılaştırmadan önce kurulu paket sürümünü ve düğüm dosyalarını denetle.

<a id="-first-workflow"></a>

## 🚀 İlk iş akışı

**1. Düğümü bul.** Tuvalin boş bir yerine çift tıkla ve `AmaFloat` yaz.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/search.webp" alt="Üç AmaFloat düğümünü gösteren ComfyUI düğüm araması" width="800">

**2. Bağla.** *Load Checkpoint* ya da *Load Diffusion Model*'in (`weight_dtype` `default` iken) `MODEL` çıktısını al, **AmaFloat Compress Model**'den geçir ve örnekleyiciye ver. CLIP ve VAE, en üstteki resimde olduğu gibi eskisi gibi bağlı kalır.

**3. Run'a bas.** İlk çalıştırma ağırlıkları CPU'da kodlar, GB başına birkaç saniye. ComfyUI'nin konsolu ardından ne kazandırdığını gösterir:

```text
AmaFloat: 280 layers, 1639 -> 1435 MiB
```

**Gerçekten aynı görüntü mü?** Aynı seed ve ayarlar, Stable Diffusion 1.5, AmaFloat ile ve onsuz:

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/identical.webp" alt="Özgün resim, AmaFloat resmi ve farkları; fark siyahtır: her pikselde sıfır" width="900">

<a id="-save-once-load-compressed"></a>

## 💾 Bir kez kaydet, sıkıştırılmış yükle

Bir dahaki sefere kodlamayı atla ve diskte daha küçük bir dosya tut. Bunu bir kez çalıştır:

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/save.webp" alt="Art arda Load Checkpoint, AmaFloat Compress Model ve AmaFloat Save Compressed Model" width="900">

`models/diffusion_models/<filename>.amaf.safetensors` dosyasını yazar. Bundan sonra özgün yükleyicinin yerine **AmaFloat Load Compressed Model** kullan. Tam boyutlu ağırlıklar ne RAM'de ne VRAM'de hiçbir zaman bütün olarak açılmaz.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/load.webp" alt="KSampler'ı besleyen AmaFloat Load Compressed Model'li bir iş akışı; CLIP ve VAE, Load Checkpoint'ten gelir" width="900">

> [!NOTE]
> Dosya yalnızca difüzyon modelini tutar. CLIP ve VAE yine kendi yükleyicilerinden ya da yukarıdaki gibi özgün checkpoint'ten gelir. Yeni bir dosya listede yoksa düğümleri yenilemek için `R`'ye bas.

<details>
<summary><b>ComfyUI ya da GPU olmadan sıkıştırma</b></summary>

[`amafloat` komut satırı](https://github.com/AmaLS367/AmaFloat/blob/master/docs/cli.md), aynı yükleyicinin okuduğu `.amaf` dosyaları üretir:

```bash
pip install amafloat
amafloat compress model.safetensors models/diffusion_models/model.amaf
```

Yükleyici böyle bir dosyayı GPU için yeniden kodlar, bu yüzden yüklenmesi bir `.amaf.safetensors`'tan uzun sürer. Checkpoint diffusers'ın değil, ComfyUI'nin anahtar düzenini kullanmalıdır.

</details>

**Metin kodlayıcıların** da bir yükleyicisi var: **AmaFloat Load Compressed CLIP** (`amafloat-torch` 0.4.1 gerekir) `models/text_encoders` içinden bir `.amaf.safetensors` dosyası okur. Şimdiye kadar MiniMax H3 kodlayıcısıyla denendi.

> [!TIP]
> **4 GB'lık dizüstünde sesli video:** 32B metin kodlayıcısıyla MiniMax H3, [hazır iş akışı](https://github.com/AmaLS367/AmaFloat/blob/master/docs/big-models-laptop.md#minimax-h3) olarak.

> [!TIP]
> **Hazır bir dosya dene:** [Wan2.1 T2V 1.3B](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat), 2.84 GB yerine 1.95 GB. `models/diffusion_models/` içine koy.

<a id="-what-you-save"></a>

## 📊 Ne kazanırsın

Bu, modelin türüne değil checkpoint'in biçimine bağlıdır:

| Dosyadaki ağırlıklar | Tipik kazanç | |
| :--- | ---: | :--- |
| **BF16** | **yaklaşık 31 %** | ✅ En iyi durum: Wan2.1, MOSS Image ve BF16 olarak yayımlanan yeni modellerin çoğu |
| **FP16** | yaklaşık 12 % | 🟡 Küçük bir kazanç: Stable Diffusion 1.5 ve diğer eski checkpoint'ler |
| BF16 ya da FP16 değerleri tutan **F32** | yaklaşık 45 %'ten başlar | ✅ Kendiliğinden algılanır |
| ComfyUI'nin `int8_tensorwise` biçiminde **int8** | yaklaşık 11 % | 🟡 Kuantizasyonun üstüne sıkıştırılır (`amafloat-torch` 0.3.0) |
| FP8, GGUF, NF4 | yok | ❌ Zaten kuantize, desteklenmiyor |

4 GB'lık bir RTX 3050 Laptop GPU'da ölçüldü:

| | Wan2.1 1.3B, **BF16** | Stable Diffusion 1.5, **FP16** |
| :--- | ---: | ---: |
| VRAM'deki model ağırlıkları | 2704 → **1922 MiB** | 1639 → **1435 MiB** ¹ |
| Tepe VRAM | 3370 → **2474 MiB** | 2934 → **2710 MiB** |
| Süre | adım başına +2.4 % | 6.0 → 6.9 s per image |
| Çıktı | ✅ latentler aynı | ✅ pikseller aynı, 6 seed'in 6'sında |

<sub>¹ Wan2.1 sayısının içerdiği çözme arabellekleri olmadan. Wan2.1: 480×320, 17 kare. SD 1.5: 512×512, 20 adım, model yüklüyken sonraki çalıştırmalar.</sub>

**Sayılar nasıl okunur**

- 💾 **Asıl kazanç BF16'dadır:** 4 GB'lık kartta neredeyse 900 MiB daha az; daha uzun bir klibe ya da daha yüksek çözünürlüğe yer açılır.
- 🟡 **FP16'da sıkılacak daha az şey var.** Değerleri bitlerinin daha çoğunu kullanır, bu yüzden kayıpsız bir kodlayıcı atacak daha az şey bulur. SD 1.5 ile yaklaşık 220 MiB boşaltırsın ve görüntü başına yaklaşık bir saniye daha beklersin. Model zaten sığıyorsa bunun için AmaFloat'a ihtiyacın yok.
- ⏱️ **Küçük ve hızlı adımlar çözmeyi daha çok belli eder**, büyüklerden fazla: adım başına iş aynıdır ve onu arkasına gizleyecek hesaplama daha azdır.

Daha çok ölçüm ve nasıl çalıştığı: [difüzyon kılavuzu](https://github.com/AmaLS367/AmaFloat/blob/master/docs/diffusion.md).

<a id="-settings"></a>

## 🎛️ Ayarlar

| Ayar | Varsayılan | Ne yapar |
| :--- | :--- | :--- |
| `budget_mb` | `0` | Çözülmüş kalan katmanlar için MiB cinsinden ek VRAM. Çözme süresi gerektirmezler. |
| `reserve_mb` | `1024` | `budget_mb = -1` ile: VAE ve diğer işler için ne kadar VRAM boş bırakılacağı. |
| `host_streaming` | `auto` | Sıkıştırılmış ağırlıkları RAM'de tut ve GPU'ya akıt. `auto` yalnızca ağırlıkların boyutuna bakar: büyük videolarda konsol modelin büyük olasılıkla sığmayacağı uyarısını verirse `on` yapın. |
| `min_numel` | `65536` | Daha az değeri olan ağırlıklar olduğu gibi kalır. Değiştirmen gerekmez. |

**Hangi `budget_mb`?**

| İstediğin | Ayar |
| :--- | :--- |
| 💾 En az VRAM | `0` |
| ⚖️ Biraz daha hız | örneğin `768`: Wan2.1, adım başına +2.4 %'ten +1.0 %'a iner |
| 🏎️ Boş olan ne varsa kullanmak | `-1`: ilk adımdan sonra ölçülür, eksi `reserve_mb` |

Bütçeyi yalnızca model zaten sığıyorsa artır: tepe VRAM onunla birlikte büyür. Görüntüler her değerde aynı kalır.

**Model VRAM'inden büyük mü?** `host_streaming`'i `auto`'da bırak. Sıkıştırılmış model sığmadığında katmanları her adımda RAM'den akıtılır. Her şey PCIe veri yolundan geçtiği için daha yavaştır ama çalışır. `on` bu kipi zorlar, `off` ağırlıkları VRAM'de tutar. Linux'ta boş RAM'e de sığmazlarsa her adımda SSD'den okunurlar (`amafloat-torch` 0.4.1). ComfyUI `--disable-pinned-memory` ile çalışmıyorsa (daha az RAM, daha yavaş akıtma) bu kip sıkıştırılmış ağırlıkları RAM'de sabitler.

Belleği yine ComfyUI yönetir: metin kodlayıcısı ya da VAE için yer gerektiğinde sıkıştırılmış ağırlıklar GPU'dan ayrılır. Kullanılmayan modeller onlara yer açar. LoRA birleştirilmiş ağırlıklar, yeterince boş RAM varsa bir sonraki çalıştırmayı RAM'de bekler.

<a id="-lora"></a>

## 🎨 LoRA

LoRA'ları AmaFloat düğümünden **sonra** yükle. Birleştirmek için birkaçını zincirle:

```text
AmaFloat Compress Model  →  AmaFloat LoRA  →  AmaFloat LoRA  →  KSampler
```

**AmaFloat LoRA** (`amafloat-torch` 0.3.0 gerekir) LoRA'yı da sıkıştırılmış tutar:

| Ayar | Varsayılan | Ne yapar |
| :--- | :--- | :--- |
| `strength` | `1.0` | *Load LoRA*'daki gibi. |
| `keep` | `ram` | LoRA'nın kullanılmadığında beklediği yer. `vram`: geri dönmek yükleme gerektirmez. |
| `precision` | `exact` | `bf16`, daha az bellek kullanmak için FP16 ve F32 LoRA'ları yuvarlar. |

- Kullanılmayan bir LoRA VRAM kullanmaz. Yakınlarda kullanılanlar RAM'de sıkıştırılmış kalır, model başına en çok 2 GiB.
- Sıradan bir LoRA, her adımda katmanına birleştirilmek yerine onun yanında çalışır. Wan2.1 1.3B'de rank 128 bir LoRA ile küçük bir deneme 1.29 s yerine 1.05 s sürdü. LoRA o zaman VRAM'dedir: 313 MB ya da `bf16` ile 251 MB.
- Resim, birleştirilen ağırlıkları yuvarlayan *Load LoRA*'dakinden biraz farklı olabilir. DoRA, LoHa ve LoKr tam olarak aynı resmi verir.
- Metin kodlayıcısını değiştirmez. LoRA'nın onun için bir bölümü varsa bunun için *Load LoRA* kullan.

ComfyUI'nin kendi **Load LoRA (Model Only)** düğümü de çalışır ve ikisi karıştırılabilir:

- Her katman çözülürken ona birleştirilir. İlk adımlarda birleştirilmiş ağırlıklar arka planda sıkıştırılır ve ardından VRAM'deki özgünlerin yerini alır: o adımlar daha yavaştır, sonrakiler yalnızca çözer. Özgün ağırlıklar RAM'de bekler, böylece LoRA'ları serbestçe değiştirebilirsiniz. Yeterli boş RAM yoksa katmanlar her adımda birleştirilir.
- Sıkıştırılmış modeli LoRA eklemeden **önce** kaydet: *AmaFloat Save Compressed Model* yalnızca temel ağırlıkları saklar ve üzerinde LoRA olan bir modeli reddeder.
- Deneysel *Load LoRA (Bypass, Model Only)*, ağırlık matrisinin tamamını hedefleyen adaptörlerle çalışır. Birleşik QKV ağırlıklarının dilimlerini hedefleyenler için standart yükleyiciyi kullan.

> [!TIP]
> **Hangisi daha hızlı?** Bir iki video için **AmaFloat LoRA** düğümü, aynı LoRA ile uzun bir oturum için *Load LoRA*. RX 7900 XTX'te 8 adımlık LoRA ile MiniMax H3 int8 (864x480, 124 kare), [#45](https://github.com/AmaLS367/AmaFloat/issues/45) içindeki ölçüm: AmaFloat LoRA ile her çalıştırmada adım başına 12.1 sn; *Load LoRA* ile ilkinde 13.1 sn, ikincisinde 11.5 sn (AmaFloat'sız 11.3 sn).

<a id="-limitations"></a>

## ⚠️ Sınırlamalar

- Windows ve Linux'ta NVIDIA GPU'lar. ROCm üzerinden AMD GPU'lar deneyseldir.
- BF16, FP16, bu tür değerler tutan F32 ya da ComfyUI'nin `int8_tensorwise` biçiminde int8 checkpoint'ler. Diğer kuantize dosyalar desteklenmez.
- `--disable-dynamic-vram` ile ComfyUI bazı GPU'larda BF16 checkpoint'leri yüklerken FP16'ya dönüştürür ve kazancın çoğu kaybolur. O durumda `--bf16-unet` ile başlat.
- Bir ağırlığın şeklini değiştiren ya da bağlı ağırlıkları ayrı ayrı yamalayan LoRA veya yama yok.
- Sıkıştırılmış katmanlarda `torch.compile` yok.

<a id="-troubleshooting"></a>

## 🩹 Sorun giderme

| Gördüğün | Yapılacak |
| :--- | :--- |
| Aramada AmaFloat düğümü yok | ComfyUI'yi yeniden başlat. Hâlâ yoksa konsolda `AmaFloat` ara: mesajda çalıştırılacak komut yazar. |
| *the model has no compressible weights* | Checkpoint kuantizedir (FP8, GGUF, …) ya da `weight_dtype` `default` değildir. |
| Kaydederken *the model is not compressed* | **AmaFloat Compress Model**'i kaydetme düğümünden önce koy. |
| VRAM kazancı az ya da hiç yok | Checkpoint'in BF16 ve `budget_mb`'nin `0` olduğunu denetle. |
| Yine de bellek yetmiyor | `host_streaming`'i `on` yap, sonra çözünürlüğü ya da kare sayısını düşür. |

Başka bir şey mi? ComfyUI'nin konsol çıktısıyla birlikte [bir issue aç](https://github.com/AmaLS367/AmaFloat/issues/new/choose).

---

⬅️ [Difüzyon](diffusion.md) · [🌐 Tüm diller](../README.md) · [Eski GPU'lar](older-gpus.md) ➡️
