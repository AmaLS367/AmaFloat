🌐 [English](../../../docs/big-models-laptop.md#qwen4) · [Русский](../ru/qwen4-laptop.md) · [简体中文](../zh-CN/qwen4-laptop.md) · [日本語](../ja/qwen4-laptop.md) · [한국어](../ko/qwen4-laptop.md) · [Español](../es/qwen4-laptop.md) · [Português (Brasil)](../pt-BR/qwen4-laptop.md) · [Français](../fr/qwen4-laptop.md) · [Deutsch](../de/qwen4-laptop.md) · [Italiano](../it/qwen4-laptop.md) · **Türkçe**

[Genel bakış](README.md) · [Komut satırı](cli.md) · [Sunucu](serving.md) · [Difüzyon](diffusion.md) · [ComfyUI](comfyui.md) · [Eski GPU'lar](older-gpus.md) · [Gizli kuantizasyon](hidden-quantization.md) · [Her bit genişliği ve 8 bit](varbit-and-8bit.md) · [Model ölçümleri](model-benchmarks.md) · [Topluluk ölçümleri](community-benchmarks.md)

> Bu bir çeviridir. [İngilizce asıl metinden](../../big-models-laptop.md#qwen4) farklıysa asıl metin geçerlidir.

---

# 💻 4 GB'lık dizüstünde Qwen4-35B-A3B

[Sonuçlar](#results) · [Çalıştırma](#run-it) · [İçeride neler oluyor](#under-the-hood) · [Hızı ne artırdı](#what-made-it-faster) · [Sınırlamalar](#limitations)

35B'lik bir mixture-of-experts modeli (**BF16'da 114 GB**), **RTX 3050 4 GB** ve **16 GB RAM**'li bir dizüstünde **saniyede yaklaşık 7 token** çözer. Kuantalama yok: her ağırlık BF16 değerini korur. VRAM ve RAM'e sığmayan kısım model çalışırken SSD'den okunur.

> [!NOTE]
> Bu mod, yönlendirilen uzmanları bir NVMe SSD'den akıtır. Kaynaktan CUDA derlemesi ve tek bir NVIDIA GPU gerektirir. Tüm uzmanlar için yeterli RAM varsa bunun yerine [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram) kullanın: çok daha hızlıdır.

<a id="results"></a>

## 📊 Sonuçlar

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="RTX 3050 4 GB dizüstünde her iyileştirmeden sonra Qwen4-35B-A3B çözme hızı: saniyede 3.85'ten 7.07 tokene" width="900">
</picture>

RTX 3050 Laptop 4 GB (PCIe 4.0 x8), Intel Core i5-11400H, 16 GB RAM, Kingston NV3 1 TB NVMe, Linux. `--hz` ile `.amaf` ağırlıkları, bağlam 1024, uzmanlar için 8000 MiB RAM ve 400 MiB VRAM.

| Aşama | Çözme, tok/s |
| :--- | ---: |
| Uzmanlar SSD'den RAM'e okunur, GPU onları PCIe üzerinden okur | 3.85 |
| + sonraki katmanın uzmanları tahmin edilip önceden okunur | 4.32 |
| + sık kullanılan uzmanlar DMA ile VRAM'e kopyalanır | 6.1–6.3 |
| + kuyrukta aynı anda tek tahmini kopya | 6.6 |
| + katman başına 8 yerine 6 uzman tahmini | **7.07** |

**Sayıları okumak**

- 🎯 **Her aşamada aynı metin.** Yerleştirme, tahmin ve kopya sırası yalnızca baytların *ne zaman* geldiğini değiştirir.
- 🏆 **7.07 en iyi çalıştırmadır** (27 tokenlik istemden sonra 127 token). Dizüstünü serin tutan bekleme uykularıyla yaklaşık 6.7 bekleyin.
- ⏳ **Açılış:** yükleme 34 s. 27 tokenlik istem ilk sürümde 6.1 s sürüyordu.
- 📚 **Uzun istemler:** 3878 token 17.6 s'de (220 tok/s), 10477 token 55 s'de (190 tok/s, bağlam 10752, uzmanlar için 6000 MiB RAM ve 104 MiB VRAM) okunur.
- 📦 **Disk:** 72 GiB `.amaf` kontrol noktası ve yaklaşık 100 s'de bir kez yazılan 44.8 GB'lık uzman dosyası.

<a id="run-it"></a>

## 🚀 Çalıştırma

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # seçilen ayarları ve komutu gösterir
python3 scripts/run_qwen4.py               # etkileşimli sohbet
```

[`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py) boş VRAM ve RAM'e bakar, uzmanlar sığmadığında SSD modunu seçer, iki önbelleği boyutlandırır ve ikili dosya yoksa derler. Bu dizüstünde `--kvz` ile 4096 tokenlik bağlam, uzmanlar için 8448 MiB RAM ve 320 MiB VRAM seçer. Yukarıdaki hızlar başlatıcının değil, aşağıdaki elle verilen ayarlarla ölçüldü:

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> Önce tarayıcıları ve GPU kullanan diğer programları kapatın. Motor, uzman önbelleği dışında yaklaşık 3.3 GB VRAM ister; boşalttığınız her gigabayt RAM yaklaşık 230 uzman daha tutar.

<a id="under-the-hood"></a>

## ⚙️ İçeride neler oluyor

### Neden sığabiliyor

Modelde 40 katman var: 30'u Gated DeltaNet (sabit boyutlu yinelemeli durum), 10'u QSA seyrek dikkat kullanır. Her katmanda 256 uzman vardır ve bir token **katman başına yalnızca 8 tanesini** kullanır: 10240 uzmandan 320'si, yaklaşık 1.4 GB. Böylece her tokenin ihtiyaç duyduğu kısım GPU'nun yanında kalır, uzmanlar gerektikçe taşınır.

| Veri | Boyut | Nerede durur |
| :--- | ---: | :--- |
| Paylaşılan ağırlıklar, yinelemeli durum, arabellekler, CUDA bağlamı | ~2.6 GB | VRAM |
| Çıkış başlığı (`lm_head`) | ~0.7 GB | VRAM |
| 10 dikkat katmanının KV önbelleği | < 0.1 GB | VRAM |
| En sık kullanılan ~90 uzman | 400 MiB | VRAM |
| Sonraki ~1800 uzman (%18) | 8000 MiB | sayfa kilitli RAM |
| 10240 uzmanın tümü | 44.8 GB | SSD (uzman dosyası) |
| Token gömmesi, n-gram tabloları (~40 GB) | yalnızca satırlar | kontrol noktasından okunur |

### Daha küçük uzmanlar: `--hz`

Her uzman matrisi, BF16 ağırlıklarının Huffman ile kodlanan üst kısmı (işaret, üs, mantisin üst bitleri) ve olduğu gibi saklanan alt bitler olarak ayrılır. GPU bunu matris-vektör çarpımının içinde çözer. Kayıpsızdır ve uzmanları BF16 boyutunun **%73**'üne indirir: SSD'den daha az okunur, PCIe üzerinden daha az gönderilir.

### Uzman dosyası

İlk kullanımda uzmanlar, GPU'nun okuduğu düzende, her biri 4096 baytın katında olacak şekilde ayrı bir dosyaya bir kez yazılır. Birini yüklemek, işletim sisteminin sayfa önbelleğine uğramadan doğrudan sayfa kilitli bir yuvaya yapılan tek bir `O_DIRECT` okumasıdır. Dosya kendi kontrol noktasına ve düzenine bağlıdır; her uzman ilk okunuşunda CRC-32 ile denetlenir.

### Durup soran tek bir çekirdek

Tokenin tamamı tek bir kalıcı CUDA çekirdeğinde çalışır. Katmanın yönlendiricisi çalışmadan hangi uzmanların gerektiğini bilemez; bu yüzden eşlenmiş ana bellekteki bir posta kutusuyla CPU ile konuşur:

```mermaid
sequenceDiagram
    participant G as GPU çekirdeği
    participant C as CPU
    participant S as SSD
    G->>G: katmanın yönlendiricisini çalıştır, 8 uzman seç
    G->>C: posta kutusu: bu 8'i ve sonraki katman tahminim
    C->>S: RAM'de olmayanları oku
    C->>G: VRAM'e DMA, sonra 8 adresle yanıtla
    C-->>S: bu arada tahmin edilenleri oku
    G->>G: uzmanları hesapla, sonraki katmana geç
```

Çekirdek hâlâ çalışırken bir yuva yeniden doldurulabildiğinden, çekirdek uzman ağırlıklarını L1 önbelleğini atlayarak okur ve bir yuva onu okuyan adım içinde asla yeniden kullanılmaz.

### İki önbellek, tek kural

Hem RAM hem VRAM yuvaları **en çok kullanılan, yakın zamandaki kullanımların daha ağır bastığı** uzmanları tutar (token başına 0.98 sönüm). Bir sohbet hep aynı uzmanları seçer, bu yüzden önbellekler hızla ısınır.

### Sonraki katmanı tahmin etmek

Bir katman uzmanlarını seçer seçmez çekirdek, **sonraki katmanın yönlendiricisini** gizli durumun o anki hâli üzerinde, bu katmanın uzmanları eklenmeden çalıştırır (fikir MIT lisanslı moepath projesinden). GPU hâlâ hesaplarken CPU o uzmanları okumaya başlar.

Tahmin yalnızca zamanlamayı etkiler. Neyin hesaplanacağına gerçek yönlendirici karar verir; yanlış tahmin boşa bir okumadır. Gerekli okumalar her zaman tahminlerden önce gelir, henüz başlamamış bir tahmin iptal edilir. 8'in yalnızca 6'sının tahmin edilmesinin nedeni de budur: en az olası olanlar sık yanılır ve doğruların SSD ile PCIe zamanını alır.

### N-gram gömmeleri ve token gömmesi

Qwen4, 2. katmana karma 2-gram ve 3-gram araması ekler: yaklaşık 40 GB'lık tablolardan token başına 16 satır. Tablolar hiç yüklenmez. CPU bu 16 satırı eşlenmiş kontrol noktasından okur ve yalnızca onları içeren `.amaf` bloklarını çözer. Token gömmesi de aynı şekilde çalışır, token başına bir satır (`AMAF_Q4_EMBED_HOST=1`); bu da yaklaşık 1 GB VRAM boşaltır.

### Uzun istemler

64 token ve üzeri bir istem katman katman işlenir: binlerce token (bir geçiş) bir katmandan geçtikten sonra sıradaki katman başlar; böylece her uzman token başına değil, geçiş başına bir kez okunur. Bu sırada uzman önbelleğinin VRAM'i, daha uzun istemlerde `lm_head`'inki de, arabelleklere ödünç verilir ve sonra geri alınır.

### Dizüstünü serin tutmak

Beklerken iki taraf da tam güçte dönmez: çekirdek posta kutusuna 10 µs'de bir, CPU iş parçacığı 20 µs'de bir bakar (`AMAF_Q4_SSD_NAP`). Bir karşılaştırmada bu, CPU'yu 19'dan 16–17.5 W'a ve 72'den 63–68 °C'ye, GPU'yu 36'dan 33–35 W'a indirdi; bedeli hızın %0–3'ü oldu.

<a id="what-made-it-faster"></a>

## 🔬 Hızı ne artırdı

4.3 tok/s'de sınır SSD değil, GPU'nun uzmanları RAM'den PCIe üzerinden okumasıydı (yaklaşık 8 GB/s). DMA kopyaları 12.4 GB/s'ye ulaşır ve onlara ihtiyaç duyan katmanın önünden gidebilir; küçük VRAM önbelleği bu yüzden bu kadar yardımcı olur. 7 tok/s'de bir token yaklaşık 141 ms sürer: **67 ms SSD bekleme, 36 ms kopya bekleme**, gerisi hesaplama.

| Denenen | Sonuç |
| :--- | :--- |
| Katman başına 4 / 6 / 8 / 12 / 16 uzman tahmini | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| Her çekirdek bariyerinde dönmek yerine uyumak | aynı hız, 1.3 W daha az |
| Başka çıkarma kuralları (LRU, başka sönümler) | aynı SSD okumalarının yaklaşık %10'u içinde |
| Uzmanları daha fazla sıkıştırmak | `--hz`'nin zaten kullandığının ötesinde bir yapı bulunamadı |

<a id="limitations"></a>

## ⚠️ Sınırlamalar

- 🔒 **CUDA, tek GPU.** Vulkan, Metal, `--gpus` veya `--expert-cache` ile kullanılamaz.
- 🚫 **Spekülatif çözme yok:** uzmanlar SSD'deyken `--spec` ve `--dflash` çalışmaz.
- 🔍 **Kesinlik:** akış, `qwen4-tiny` ve sentetik bir modelde bellekten çalıştırmalarla bit bit karşılaştırıldı. 35B çalıştırmasının logit'leri bir referansla karşılaştırılmadı.
- 📝 **Toplu istemler**, akış olsun olmasın, token token işlemeden biraz farklı logit verir. İki çalıştırmayı karşılaştırmak için aynı `AMAF_PREFILL_T` değerini veya `AMAF_PREFILL=0` kullanın.
- 🌡️ **SSD hızı önemlidir.** Isınınca yavaşlayan bir sürücü çözmeyi de yavaşlatır.

## 🎛️ Ayarlar

| Değişken | Varsayılan | Anlamı |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | kapalı | Uzman dosyası; ilk kullanımda yazılır |
| `AMAF_Q4_SSD_RAM` | 6144 | Uzmanlar için sayfa kilitli RAM (MiB) |
| `AMAF_Q4_SSD_VRAM` | 0 | Uzmanlar için VRAM (MiB) |
| `AMAF_Q4_EMBED_HOST` | 0 | Token gömmesini kontrol noktasında bırak |
| `AMAF_Q4_HEAD_HOST` | 0 | `lm_head`'i RAM'de tut: ~0.7 GB VRAM boşaltır, daha yavaş |
| `AMAF_Q4_SSD_GUESS` | 1 | Sonraki katmanın uzmanlarını önceden oku |
| `AMAF_Q4_SSD_GUESS_K` | 6 | Kaç tanesi tahmin edilsin |
| `AMAF_Q4_SSD_THREADS` | 4 | Okuyucu iş parçacıkları |
| `AMAF_Q4_SSD_NAP` | 20 | CPU yoklamaları arası µs; 0 döner |
| `AMAF_Q4_PROFILE` | kapalı | İşlem başına süreyi yazdır |

## 📐 Ölçüm yöntemi

- ⏱️ **Çözme hızı**, istemden sonra açgözlü çözme ile, tek makinede, `--hz`, bağlam 1024. İlk iki aşama, son üçünden daha eski bir derlemeyle ölçüldü.
- 🔁 **Çalıştırmalar arası oynama** yüzde birkaçtır; bu büyüklükteki farklar sonuç sayılmaz.
- 🌡️ Çalıştırmalardan önce dizüstünün soğuması beklendi.

## 🔁 Yeniden üretme

```bash
AMAF_Q4_SSD_GUESS=0 ...            # tahmin yok (ilk aşama, AMAF_Q4_SSD_VRAM=0 ile)
AMAF_Q4_SSD_VRAM=0 ...             # uzmanlar PCIe üzerinden okunur
AMAF_Q4_SSD_GUESS_K=8 ...          # 8'inin tümünü tahmin et
```

Bunları [Çalıştırma](#run-it) bölümündeki komutun önüne ekleyin ve `--max-tokens 128` verin. Grafik, `python3 scripts/render_benchmarks.py` ile [`assets/benchmarks.json`](../../assets/benchmarks.json) dosyasından çizilir.
