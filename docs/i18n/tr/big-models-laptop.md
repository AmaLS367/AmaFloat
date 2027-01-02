🌐 [English](../../../docs/big-models-laptop.md) · [Русский](../ru/big-models-laptop.md) · [简体中文](../zh-CN/big-models-laptop.md) · [日本語](../ja/big-models-laptop.md) · [한국어](../ko/big-models-laptop.md) · [Español](../es/big-models-laptop.md) · [Português (Brasil)](../pt-BR/big-models-laptop.md) · [Français](../fr/big-models-laptop.md) · [Deutsch](../de/big-models-laptop.md) · [Italiano](../it/big-models-laptop.md) · **Türkçe**

[Genel bakış](README.md) · [Komut satırı](cli.md) · [Sunucu](serving.md) · [Difüzyon](diffusion.md) · [ComfyUI](comfyui.md) · [Eski GPU'lar](older-gpus.md) · [Gizli kuantizasyon](hidden-quantization.md) · [Her bit genişliği ve 8 bit](varbit-and-8bit.md) · [Model ölçümleri](model-benchmarks.md) · [Topluluk ölçümleri](community-benchmarks.md)

> Bu bir çeviridir. [İngilizce asıl metinden](../../big-models-laptop.md) farklıysa asıl metin geçerlidir.

---

# 💻 4 GB'lık dizüstünde büyük modeller

Ekran kartından kat kat büyük modeller, **kuantize edilmeden**, sıradan tek bir dizüstünde:
**4 GB VRAM'li RTX 3050, 16 GB RAM, bir NVMe SSD**. AmaFloat ağırlıkları kayıpsız sıkıştırılmış tutar
ve sığmayanı model çalışırken SSD'den okur.

| Model | Özgün BF16 ağırlıklar | AmaFloat ile diskte | Dizüstündeki sonuç |
| :--- | ---: | ---: | :--- |
| 🎬 [**MiniMax H3 pruned**](#minimax-h3): sesli video | 91.7 GB ¹ | 63.5 GB | **5 saniyelik bir klip yaklaşık 11 dakikada** |
| 💬 [**Qwen4-35B-A3B**](#qwen4): metin | 114 GB | 76.3 GB ² | **saniyede yaklaşık 7 token** |

<sub>¹ Video modeli 40.2 GB ve metin kodlayıcı 51.5 GB. ² Ayrıca ilk çalıştırmada yazılan 44.8 GB'lık uzman dosyası.</sub>

> [!TIP]
> İkisi de Linux ve NVMe SSD ister; dizüstü sert bir zemine konup prize takılınca daha rahat eder.

<a id="minimax-h3"></a>

## 🎬 MiniMax H3: sesli video

[Sonuçlar](#h3-results) · [Çalıştır](#h3-run) · [Nasıl sığıyor](#h3-how) · [Sınırlamalar](#h3-limitations)

[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) videoyu ses kaydıyla birlikte üretir. Burada
[Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3)'un **budanmış** sürümü ve 4 adımlık bir **turbo LoRA**, ComfyUI'da kullanılıyor.
İstem, video modeli ve VAE'nin tümü dizüstünde, tek tıkla çalışır.

<img src="../../assets/h3-laptop-fox.webp" alt="Klipten altı kare: gece karlı bir ormanda kızıl bir tilki yılbaşı havai fişeklerini izliyor" width="900">

<a id="h3-results"></a>

### 📊 Sonuçlar

960×544, 24 fps'de 124 kare, sesli; *Run*'a basıştan bitmiş MP4'e:

| Aşama | Süre |
| :--- | ---: |
| Modelleri yükle, istemi oku (32B metin kodlayıcı) | 21 s |
| Üret, yaklaşık 130 s'lik 4 adım | 8 min 38 s |
| Videoyu ve sesi çöz, MP4'ü yaz | 2 min 3 s |
| **Tüm klip** | **11 min 2 s** |

En yüksek VRAM: **3554 MiB**, karttaki her şey dahil. RAM: sistemin dosya önbelleği sayılmadan 8.4 GiB'a kadar.

**Sayıları okumak**

- 🎯 **Hiçbir şey kuantize değil.** Video modelinin ve metin kodlayıcının her katmanı çalışmadan önce tam BF16 değerlerine döner.
- ⚡ **Turbo LoRA bunu kullanılır kılıyor.** Onsuz yalnızca 20 adım 50 dakika sürüyordu. 8 adımla klip 21 dakika sürdü ve aynı
  istem ve seed'de 4 adımdan bir fark görmedik.
- 🔁 **Yineleniyor.** İkinci bir sahne 10 min 51 s sürdü.

<a id="h3-run"></a>

### 🚀 Çalıştır

Yaklaşık 75 GB boş disk, güncel bir ComfyUI ve `amafloat-torch` **0.4.1 ya da daha yenisiyle**
[AmaFloat düğümleri](comfyui.md#-install) gerekir.

**1. Dosyaları** ComfyUI'ın `models` klasörüne **indir**:

| Dosya | Klasör | Boyut |
| :--- | :--- | ---: |
| [minimax_h3_fl2va_pruned_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Pruned-AmaFloat) | `diffusion_models` | 27.9 GB |
| [qwen3vl_32b_minimax_h3_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Text-Encoder-AmaFloat) | `text_encoders` | 35.6 GB |
| [minimax_h3_video_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 5.2 GB |
| [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 0.6 GB |
| [minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/loras) | `loras` | 2.0 GB |

LoRA'nın adında *8step* geçiyor, ama yazarları onu 4 adım için de öneriyor.

**2. İş akışını aç.** [`minimax-h3-4gb-laptop.json`](../../../comfyui/workflows/minimax-h3-4gb-laptop.json) dosyasını ComfyUI tuvaline
sürükle. Yukarıdaki sonuçlar bu dosyayla alındı.

**3. İstemini yaz** (*Prompt, size and length* düğümüne) ve **Run**'a bas. Sesi de anlat.

> [!IMPORTANT]
> **Önce lisansa bak.** MiniMax H3 lisansı, Avrupa Birliği, Birleşik Krallık, Güney Kore ve Amerika Birleşik Devletleri'nde
> kullanımı kapsamaz; bu, hem ağırlıklar hem de onlarla yapılan videolar için geçerlidir.

<a id="h3-how"></a>

### ⚙️ Nasıl sığıyor

- 💾 **Ağırlıklar SSD'de kalır.** Her adımda katmanlar sistemin dosya önbelleğine uğramadan, birkaçı önden okunur,
  sıkıştırılmış olarak GPU'ya gönderilir ve çalışmadan hemen önce orada çözülür.
- 🧠 **Boş RAM önbellek olur.** Sığdığı kadar katman adımlar arasında RAM'de kalır. Önbellek VAE başlamadan geri verilir.
- 📖 **Metin kodlayıcı istem başına bir kez okunur.** Token tablosu RAM'de kalır; yalnızca isteminin satırlarına bakılır.
- 🎨 **LoRA katmanların yanında** RAM'den çalışır, bu yüzden SSD'deki ağırlıklar hiç değişmez.

Bunların tümü kendiliğinden olur: ağırlıklar boş RAM'e sığmadığında düğümler SSD'ye geçer.

<a id="h3-limitations"></a>

### ⚠️ Sınırlamalar

- 🐧 **Yalnızca Linux.** Diğer sistemlerde ağırlıkların RAM'e sığması gerekir.
- 🏃 **4 adımda hızlı hareket** grenlenme gösterebilir; örneğin yürüyen bir tilkinin pençelerinde.
- 🔈 **Ses kısık olabilir.** Modelin kendi ses kaydıdır, yükseltilmemiştir.
- 🔍 **Doğruluk:** ağırlıklar bit düzeyinde aynıdır. Bitmiş video, buraya sığmayan bir BF16 çalıştırmasıyla karşılaştırılmadı.
- 🌡️ **GPU 87 °C'ye çıkar** ve 35 W güç sınırıyla frenlenir. Bu çalıştırmalarda adımlar sırasında CPU yarım çekirdekle
  sınırlandı; bu, onu aynı GPU saatinde yaklaşık 15 °C daha serin tuttu.

<a id="qwen4"></a>

## 💬 Qwen4-35B-A3B: metin

[Sonuçlar](#results) · [Çalıştır](#run-it) · [Perde arkası](#under-the-hood) · [Neyi hızlandırdı](#what-made-it-faster) · [Sınırlamalar](#limitations)

**BF16'da 114 GB** olan 35B'lik bir mixture-of-experts modeli, **RTX 3050 4 GB** ve **16 GB RAM**'li bir dizüstünde
**saniyede yaklaşık 7 token** hızında çözülüyor. Kuantizasyon yok: her ağırlık BF16 değerini korur. VRAM ve RAM'e sığmayan,
model çalışırken SSD'den okunur.

> [!NOTE]
> Bu mod, yönlendirilen uzmanları bir NVMe SSD'den akıtır. Kaynaktan CUDA derlemesi ve tek bir NVIDIA GPU ister. Tüm uzmanlara
> yetecek host RAM varsa bunun yerine [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram) kullan: çok daha hızlıdır.

<a id="results"></a>

### 📊 Sonuçlar

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="RTX 3050 4 GB dizüstünde Qwen4-35B-A3B'nin her iyileştirmeden sonraki çözme hızı: saniyede 3.85'ten 7.07 tokena" width="900">
</picture>

RTX 3050 Laptop 4 GB (PCIe 4.0 x8), Intel Core i5-11400H, 16 GB RAM, Kingston NV3 1 TB NVMe, Linux.
`--hz` ile `.amaf` ağırlıkları, bağlam 1024, uzmanlar için 8000 MiB RAM ve 400 MiB VRAM.

| Aşama | Çözme, tok/s |
| :--- | ---: |
| Uzmanlar SSD'den RAM'e okunur, GPU onları PCIe üzerinden okur | 3.85 |
| + sonraki katmanın uzmanları tahmin edilip önden okunur | 4.32 |
| + sıcak uzmanlar DMA ile VRAM'e kopyalanır | 6.1–6.3 |
| + kuyrukta aynı anda tek bir tahmin kopyası | 6.6 |
| + katman başına 8 yerine 6 uzman tahmini | **7.07** |

**Sayıları okumak**

- 🎯 **Her aşamada aynı metin.** Yerleşim, tahmin ve kopya sırası yalnızca baytların *ne zaman* geldiğini değiştirir.
- 🏆 **7.07 en iyi çalıştırmadır** (27 tokenlık istemden sonra 127 token). Dizüstünü serinleten boşta uyuklamalarla yaklaşık 6.7 bekle.
- ⏳ **Açılış:** yükleme 34 s. İlk sürümde 27 tokenlık istem 6.1 s sürüyordu.
- 📚 **Uzun istemler:** 3730 token 12.6 s'de okunur (296 tok/s), 10,480 token 28.6 s'de (366 tok/s, bağlam 11264, uzmanlar için
  6000 MiB RAM ve 104 MiB VRAM).
- 🧠 **32K bağlam:** `--ctx 32768` ile başlatıcı KV önbelleğini RAM'de tutar (`--kv-host`): 13,207 token 43 s'de,
  31,677 token 112 s'de okunur, üretim yaklaşık 6.6 tok/s hızındadır (birer çalıştırma, `--kvz`, uzmanlar için 8500 MiB
  RAM ve 320 MiB VRAM).
- 📦 **Disk:** 72 GiB `.amaf` checkpoint'i ve yaklaşık 100 s'de bir kez yazılan 44.8 GB'lık uzman dosyası.

<a id="run-it"></a>

### 🚀 Çalıştır

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # shows the chosen settings and the command
python3 scripts/run_qwen4.py               # interactive chat
```

[`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py) boş VRAM ve RAM'e bakar, uzmanlar sığmayınca SSD modunu seçer, iki önbelleği
boyutlandırır ve ikili dosya yoksa derler. Bu dizüstünde `--kvz` ile 4096 tokenlık bağlam, uzmanlar için 8448 MiB RAM ve
320 MiB VRAM seçer. Yukarıdaki hızlar başlatıcının değil, aşağıdaki elle ayarların sonuçlarıdır:

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> Önce tarayıcıları ve diğer GPU programlarını kapat. Motor, uzman önbelleğinden önce yaklaşık 3.3 GB VRAM ister; boşalttığın
> her gigabayt RAM yaklaşık 230 uzman daha tutar.

<a id="under-the-hood"></a>

### ⚙️ Perde arkası

#### Neden sığabiliyor

Modelde 40 katman var: 30'u Gated DeltaNet (sabit boyutlu bir yinelemeli durum), 10'u QSA seyrek dikkat kullanır. Her katmanda
256 uzman vardır ve bir token **katman başına yalnızca 8'ini** kullanır: 10240 uzmandan 320'si, yaklaşık 1.4 GB. Böylece her
tokena gereken parçalar GPU'nun yanında durur, uzmanlar ise istek üzerine taşınır.

| Veri | Boyut | Nerede durur |
| :--- | ---: | :--- |
| Ortak ağırlıklar, yinelemeli durum, arabellekler, CUDA bağlamı | ~2.6 GB | VRAM |
| Çıkış katmanı (`lm_head`) | ~0.7 GB | VRAM |
| 10 dikkat katmanının KV önbelleği | < 0.1 GB | VRAM |
| En sıcak ~90 uzman | 400 MiB | VRAM |
| Sonraki ~1800 uzman (18 %) | 8000 MiB | sayfa kilitli RAM |
| 10240 uzmanın tümü | 44.8 GB | SSD (uzman dosyası) |
| Token embedding'i, n-gram tabloları (~40 GB) | yalnızca satırlar | checkpoint'ten okunur |

#### Daha küçük uzmanlar: `--hz`

Her uzman matrisi, her BF16 ağırlığının üst kısmı (işaret, üs, mantisin üst bitleri) Huffman ile kodlanmış, alt bitleri ise
olduğu gibi saklanmış biçimde ikiye ayrılır. GPU bunu matris-vektör çarpımının içinde çözer. Kayıpsızdır ve uzmanları BF16
boyutlarının **73 %**'üne indirir: SSD'den daha az okunur, PCIe üzerinden daha az gönderilir.

#### Uzman dosyası

İlk kullanımda uzmanlar, GPU'nun okuduğu düzende, her biri 4096 baytlık bir ofsette olacak şekilde ayrı bir dosyaya bir kez
yazılır. Birini yüklemek, işletim sisteminin sayfa önbelleği olmadan, doğrudan sayfa kilitli bir yuvaya tek bir `O_DIRECT`
okumasıdır. Dosya kendi checkpoint'ine ve düzenine bağlıdır; her uzman ilk okunduğunda CRC-32 ile denetlenir.

#### Durup soran tek bir çekirdek

Tokenın tamamı kalıcı tek bir CUDA çekirdeğinde işlenir. Bir katmanın yönlendiricisi çalışmadan o katmana hangi uzmanların
gerektiğini bilemez; bu yüzden eşlenmiş host belleğindeki bir posta kutusu üzerinden CPU ile konuşur:

```mermaid
sequenceDiagram
    participant G as GPU kernel
    participant C as CPU
    participant S as SSD
    G->>G: run the layer's router, pick 8 experts
    G->>C: mailbox: these 8, and my guess for the next layer
    C->>S: read the ones missing from RAM
    C->>G: DMA into VRAM, then answer with 8 addresses
    C-->>S: meanwhile read the guessed ones
    G->>G: compute the experts, go to the next layer
```

Çekirdek hâlâ çalışırken bir yuva yeniden doldurulabildiğinden, çekirdek uzman ağırlıklarını L1 önbelleğini atlayarak okur ve
bir yuva, onu okuyan adım içinde asla yeniden kullanılmaz.

#### İki önbellek, tek kural

Hem RAM hem VRAM yuvaları **en çok kullanılan, yakın kullanımların daha ağır sayıldığı** uzmanları tutar (token başına 0.98
sönümleme). Bir sohbet hep aynı uzmanları seçtiği için önbellekler çabuk ısınır.

#### Sonraki katmanı tahmin etmek

Bir katman uzmanlarını seçer seçmez çekirdek, bu katmanın uzmanları eklenmeden önceki gizli durum üzerinde **sonraki katmanın
yönlendiricisini** çalıştırır (MIT lisanslı moepath projesinden alınan bir fikir). GPU hâlâ hesap yaparken CPU o uzmanları
okumaya başlar.

Tahmin yalnızca zamanlamayı etkiler. Neyin hesaplanacağına gerçek yönlendirici karar verir; yanlış tahmin boşa bir okumadır.
Gerekli okumalar her zaman tahminlerden önce gelir ve henüz başlamamış bir tahmin iptal edilir. 8 uzmandan yalnızca 6'sının
tahmin edilmesi de bundandır: en az olası olanlar çoğu zaman yanlış çıkar ve doğruların SSD ve PCIe zamanını alır.

#### N-gram embedding'leri ve token embedding'i

Qwen4, 2. katmana karmalanmış 2-gram ve 3-gram araması ekler: yaklaşık 40 GB'lık tablolardan token başına 16 satır. Tablolar
hiçbir zaman yüklenmez. CPU bu 16 satırı eşlenmiş checkpoint'ten okur ve yalnızca onları içeren `.amaf` bloklarını çözer. Token
embedding'i de aynı şekilde, token başına bir satırla çalışır (`AMAF_Q4_EMBED_HOST=1`); bu, neredeyse 1 GB VRAM boşaltır.

#### Uzun istemler

64 token ve üzeri bir istem katman katman işlenir: binlerce token (bir geçiş), sonraki katman başlamadan önce bir katmandan
geçer; böylece her uzman token başına değil geçiş başına bir kez okunur. Bu sürede uzman önbelleğinin VRAM'i, daha uzun
istemlerde `lm_head`'inki de, arabelleklere ödünç verilir ve sonra geri alınır.

#### Dizüstünü serin tutmak

Beklerken iki taraf da tam güçte dönmez: çekirdek posta kutusunu 10 µs'de bir, CPU iş parçacığı 20 µs'de bir yoklar
(`AMAF_Q4_SSD_NAP`). Bir karşılaştırmada bu, hızın 0–3 %'ü karşılığında CPU'yu 19'dan 16–17.5 W'a ve 72'den 63–68 °C'ye,
GPU'yu 36'dan 33–35 W'a indirdi.

<a id="what-made-it-faster"></a>

### 🔬 Neyi hızlandırdı

4.3 tok/s'de sınır SSD değil, GPU'nun uzmanları RAM'den PCIe üzerinden okumasıydı; yaklaşık 8 GB/s. DMA kopyaları 12.4 GB/s'ye
ulaşır ve onlara gerek duyan katmanın önünden gidebilir; küçük VRAM önbelleğinin bu kadar işe yaraması bundandır. 7 tok/s'de bir
token yaklaşık 141 ms sürer: **67 ms SSD beklemesi, 36 ms kopya beklemesi**, gerisi hesaplamadır.

| Denenen | Sonuç |
| :--- | :--- |
| Katman başına 4 / 6 / 8 / 12 / 16 uzman tahmini | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| Her çekirdek bariyerinde dönmek yerine uyumak | aynı hız, 1.3 W daha az |
| Başka önbellek çıkarma kuralları (LRU, başka sönümlemeler) | aynı SSD okumalarının yaklaşık 10 %'u içinde |
| Uzmanları daha fazla sıkıştırmak | `--hz`'nin zaten kullandığının ötesinde yapı bulunmadı |

<a id="limitations"></a>

### ⚠️ Sınırlamalar

- 🔒 **CUDA, tek GPU.** Vulkan, Metal, `--gpus` ya da `--expert-cache` ile kullanılamaz.
- 🚫 **Spekülatif çözme yok:** uzmanlar SSD'deyken `--spec` ve `--dflash` çalışmaz.
- 🔍 **Doğruluk:** akıtma, `qwen4-tiny` ve sentetik bir modelde bellek içi çalıştırmalarla bit bit karşılaştırıldı. 35B
  çalıştırmasının kendi logitleri bir referansla karşılaştırılmadı.
- 📝 **Toplu işlenen istemler**, akıtma olsun olmasın, token token işlemeden biraz farklı logitler verir. İki çalıştırmayı
  karşılaştırmak için aynı `AMAF_PREFILL_T`'yi ya da `AMAF_PREFILL=0`'ı ver.
- 🌡️ **SSD hızı önemlidir.** Isınınca yavaşlayan bir sürücü çözmeyi de yavaşlatır.

### 🎛️ Ayarlar

| Değişken | Varsayılan | Anlamı |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | kapalı | Uzman dosyası; ilk kullanımda yazılır |
| `AMAF_Q4_SSD_RAM` | 6144 | Uzmanlar için sayfa kilitli RAM (MiB) |
| `AMAF_Q4_SSD_VRAM` | 0 | Uzmanlar için VRAM (MiB) |
| `AMAF_Q4_CPU` | 0 | GPU ile birlikte uzmanları hesaplayan CPU iş parçacıkları, örneğin 6. `--hz` ve `AMAF_Q4_SSD_VRAM` gerekir; AVX2 destekli x86-64, AVX-512 VBMI ile çok daha hızlı |
| `AMAF_Q4_EMBED_HOST` | 0 | Token embedding'ini checkpoint'te bırak |
| `AMAF_Q4_HEAD_HOST` | 0 | `lm_head`'i RAM'de tut: ~0.7 GB VRAM boşaltır, daha yavaş |
| `AMAF_Q4_SSD_GUESS` | 1 | Sonraki katmanın uzmanlarını önden oku |
| `AMAF_Q4_SSD_GUESS_K` | 6 | Kaç tanesi tahmin edilsin |
| `AMAF_Q4_SSD_THREADS` | 8 | Okuyucu iş parçacıkları; her biri bir uzmanın tek bir parçasını okur |
| `AMAF_Q4_SSD_PIECE` | 256 | Okuma başına uzmanın KiB miktarı |
| `AMAF_Q4_SSD_PEEK` | 1 | 1: `AMAF_Q4_CPU` ile, SSD hâlâ okurken sonraki katmanın uzmanlarını eksik uzmanlar olmadan hesaplanan durumdan yeniden tahmin eder (daha isabetli). `--kvz` ile çalışmaz. 0: kapalı |
| `AMAF_Q4_SSD_REUSE_ROUTE` | 1 | SSD isteğindeki uzman kimliklerini ve ağırlıklarını yeniden kullan. 0 ise MoE up içinde yeniden hesaplanır |
| `AMAF_Q4_SSD_NAP` | 20 | CPU yoklamaları arasındaki µs; 0 sürekli döner |
| `AMAF_Q4_PROFILE` | kapalı | İşlem başına süreyi yazdır |

İki yönlendirme yolunu bir CUDA GPU'da karşılaştırmak için
`cargo test --release -p amafloat-engine --test ssd_experts_cuda -- --nocapture` çalıştır.
Test, logitleri bellek içi modelle bit bit karşılaştırır. `guess 1` ve aynı önbellek boyutlarıyla `reuse 0` ve `reuse 1`
çalıştırmalarını karşılaştır. Dizüstü modelinde çözme süresi için yukarıdaki komutta iki ayarı `--ignore-eos --max-tokens 128`
ile dönüşümlü kullan. `moe.ssd` ve `moe.up`'ı birlikte incelemek için ayrı bir çalıştırmada `AMAF_Q4_PROFILE=1` kullan.

### 📐 Yöntem

- ⏱️ **Çözme hızı**, istemden sonraki greedy çözmedir; tek makine, `--hz`, bağlam 1024. İlk iki aşama son üçünden daha eski bir
  derlemeyle ölçüldü.
- 🔁 **Çalıştırmalar arası gürültü** birkaç yüzdedir; bu boyuttaki farklar sonuç sayılmaz.
- 🌡️ Çalıştırmalardan önce dizüstü soğumaya bırakıldı.

### 🔁 Yeniden üretme

```bash
AMAF_Q4_SSD_GUESS=0 ...            # no guessing (first stage, with AMAF_Q4_SSD_VRAM=0)
AMAF_Q4_SSD_VRAM=0 ...             # experts read over PCIe
AMAF_Q4_SSD_GUESS_K=8 ...          # guess all 8
```

Bunları [Çalıştır](#run-it) bölümündeki komutun önüne ekle ve `--max-tokens 128` ver. Grafiği
`python3 scripts/render_benchmarks.py`, [`assets/benchmarks.json`](../../assets/benchmarks.json) dosyasından çizer.
