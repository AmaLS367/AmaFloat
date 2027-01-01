🌐 [English](../../../docs/cli.md) · [Русский](../ru/cli.md) · [简体中文](../zh-CN/cli.md) · [日本語](../ja/cli.md) · [한국어](../ko/cli.md) · [Español](../es/cli.md) · [Português (Brasil)](../pt-BR/cli.md) · [Français](../fr/cli.md) · [Deutsch](../de/cli.md) · [Italiano](../it/cli.md) · **Türkçe**

[Genel bakış](README.md) · **Komut satırı** · [Sunucu](serving.md) · [Difüzyon](diffusion.md) · [ComfyUI](comfyui.md) · [Eski GPU'lar](older-gpus.md) · [Gizli kuantizasyon](hidden-quantization.md) · [Her bit genişliği ve 8 bit](varbit-and-8bit.md) · [Model ölçümleri](model-benchmarks.md) · [Topluluk ölçümleri](community-benchmarks.md)

> Bu sayfa bir çeviridir. [İngilizce aslından](../../cli.md) farklıysa aslı geçerlidir.

---

# 💻 AmaFloat komut satırı: sohbet, sunucu ve sıkıştırma

**Bir `pip install`, bir komut, ve tam hassasiyetli bir model terminalinde yanıt verir.** `amafloat` model indirir, sohbet eder, API sunar ve ağırlıkları sıkıştırır. Hiçbir şey kuantize edilmez: ağırlıklar GPU'da kayıpsız sıkıştırılmış kalır ve özgün BF16 bitlerine çözülür.

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

**Bölüm 1 · Kullanım:** [Kur ve sohbet et](#install-and-chat) · [Model seç](#choose-a-model) · [İndirmeler](#downloads-and-offline-use) · [API sunucusu](#start-a-local-api-server) · [Tüm komutlar](#commands)

**Bölüm 2 · Daha büyük bir modeli sığdırma:** [Hangi seçenek?](#fit-a-bigger-model) · [`--offload`](#models-larger-than-vram) · [`--bit-split`](#half-the-vram-for-the-weights---bit-split) · [`--bit-split grid`](#smaller-still---bit-split-grid) · [Birden çok GPU](#several-gpus)

**Bölüm 3 · Dosyalarla çalışma:** [Codec](#codec-commands) · [Örüntü taraması](#pattern-scan)

**Bölüm 4 · Derleme ve onarma:** [Kaynaktan derleme](#source-builds) · [Sorun giderme](#troubleshooting)

> [!TIP]
> **Tek satırda:** `amafloat run owner/model` uyumlu herhangi bir Hugging Face modeliyle sohbet eder, `amafloat serve owner/model` aynı modeli OpenAI, Ollama ve Anthropic API'lerinin arkasına koyar.

---

# 🚀 Bölüm 1 · Kullanım

<a id="install-and-chat"></a>

## 📦 Kur ve sohbet et

Wheel'ler **Windows x64** ve **glibc 2.39 ya da daha yeni Linux x86-64** destekler ve **Vulkan** üzerinde çalışır. Vulkan 1.2'li bir GPU sürücüsü ve indirmeler için PATH'te `curl` gerekir. Rust derleyicisi yok, CUDA toolkit yok.

Bir mesaj yazıp Enter'a bas. Yanıt; başlıkları, listeleri, tabloları ve kodu biçimlendirilmiş olarak akar, ardından token sayısı ve hızı gösterilir. Model turlar arasında yüklü kalır, sohbet geçmişi oturum boyunca sürer.

| Tuş ya da komut | Eylem |
| :--- | :--- |
| `Alt+Enter`, `Ctrl+J` ya da `\` ardından `Enter` | Yeni satır |
| `Up` / `Down` | Önceki mesajlar |
| `Esc` | Yanıtı durdur ve yazılanı koru |
| `Ctrl+C` | Yanıtı durdur ya da girdiyi temizle, çıkmak için iki kez |
| `/clear` | Yeni bir konuşma başlat |
| `/help`, `/exit` | Tüm tuşları göster, modeli bellekten boşalt ve çık |

Girdi ya da çıktı boruyla bağlıysa `run`, arayüz olmadan düz metin yazdırır. Renkleri kapatmak için `NO_COLOR=1` ayarla.

<details>
<summary><b>Python olmadan: bağımsız ZIP</b></summary>

Platformuna uygun ZIP'i [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) sayfasından indir ve üç çalıştırılabilir dosyayı da aynı klasöre çıkar. O klasörde, aşağıdaki `amafloat` yerine Linux'ta `./amafloat`, Windows PowerShell'de `.\amafloat.exe` kullan.

</details>

| Çalıştırılabilir dosya | Amaç |
| :--- | :--- |
| `amafloat` | Sohbet, indirme, sunucu ve sıkıştırma |
| `amafloat-run` | Tek bir istem ya da ölçüm, tüm çıkarım ayarlarıyla |
| `amafloat-serve` | API sunucusu, tüm sunucu ayarlarıyla ([kılavuz](serving.md)) |

> [!NOTE]
> PyTorch / diffusers / ComfyUI eklentisi ayrı bir pakettir, `amafloat-torch`: bkz. [difüzyon kılavuzu](diffusion.md).

<a id="choose-a-model"></a>

## 🤗 Model seç

`amafloat models`'in yazdırdığı kısayollar isteğe bağlıdır. [AmaFloat koleksiyonu](https://hf.co/collections/AmaLS367/amafloat) dışındaki uyumlu bir depoyu önceden kaydetmeden kullanabilirsin.

| Girdi | Örnek |
| :--- | :--- |
| Hugging Face deposu | `amafloat run HuggingFaceTB/SmolLM2-135M-Instruct` |
| Hugging Face URL'si | `amafloat run https://huggingface.co/AmaLS367/LFM3-1.7B-AmaFloat` |
| Kısayol | `amafloat run lfm3:1.7b` |
| Yerel klasör | `amafloat run ./models/my-model` |
| Tek ağırlık dosyası | `amafloat run ./models/my-model/model.amaf` |

Parçalı checkpoint'ler için klasör kullan. Yerel bir klasörde `config.json`, `tokenizer.json` ve ağırlıklar bulunmalıdır. Tek bir `.amaf` ya da `.safetensors` dosyasının yanında da aynı yapılandırma ve tokenizer gerekir. Model sağlıyorsa `tokenizer_config.json`, `chat_template.jinja` ve `generation_config.json` dosyalarını da sakla.

Motor; Llama, Mistral, Qwen2/2.5, Qwen3, Qwen3.5, SenseNova-Loop, Dory 2.0 (yalnızca CUDA), Qwen4 MoE, LFM3, Gemma 4, Muse Glimmer 1.5, Nanbeige, Phi-3 ve K2 Horizon ailelerinin yapılandırmalarını destekler. Bkz. [mimari seçimi](../../../crates/amafloat-engine/src/lib.rs) ve [model türleri](../../../crates/amafloat-engine/src/llama.rs). Sohbet için yönergeye göre eğitilmiş (instruct) bir model seç.

> [!IMPORTANT]
> Sohbet ve sunucu, tam BF16 ya da AmaFloat ağırlıkları gerektirir. GGUF dosyaları, önceden kuantize checkpoint'ler ve yalnızca adaptör içeren depolar doğrudan kullanılamaz.

<a id="downloads-and-offline-use"></a>

## 📥 İndirmeler ve çevrimdışı kullanım

```bash
amafloat pull HuggingFaceTB/SmolLM2-135M-Instruct
amafloat list
```

`pull`, çıkarımı başlatmadan bir modeli hazırlar ve klasörünü son satırda yazdırır. Çevrimdışı yeniden kullanmak için aynı model kimliğini `run`, `serve` ya da `benchmark` ile kullan.

1. AmaFloat, Hub revizyonunu sabitler ve ağırlıkları indirmeden önce model yapılandırmasını denetler. Yapılandırma, tokenizer ve ağırlıklar deponun kökünde olmalıdır.
2. Depoda `.amaf` dosyaları varsa AmaFloat bunları doğrudan indirir. Yoksa her BF16 `.safetensors` parçasını indirir, kayıpsız sıkıştırılmış bir `.amaf` dosyası yazar ve sıkıştırma başarılı olunca geçici kaynak parçayı siler.
3. AmaFloat indirme boyutlarını denetler ve Hub bir özet değeri sağladığında SHA-256'yı doğrular. Aktarım kesilirse büyük dosyaları sürdürmek için komutu yinele.

💾 **Disk alanı:** dönüştürme sırasında sıkıştırılmış model ile en büyük özgün parça kadar yer ayır. Bir BF16 checkpoint'in ilk indirmesi yine özgün ağırlıkları aktarır. Hazır bir `.amaf` deposu indirme bant genişliğinden de tasarruf ettirir.

📁 **Önbellek:** ev dizininde `~/.amafloat/models`. Başka bir klasör seçmek için CLI'yi çalıştırmadan önce `AMAFLOAT_MODELS` ayarla.

🔑 **Özel ya da erişimi kısıtlı depolar:** Hugging Face'te erişim al ve ortamında `HF_TOKEN` ayarla.

> [!NOTE]
> **Yerel girdiler değişmez.** Yerel bir BF16 checkpoint'i çalıştırmak, sıkıştırılmış ağırlıkları GPU belleğinde tutar ve özgün dosyanın yanına yeni bir `.amaf` yazmaz. Sıkıştırılmış bir kopya kaydetmek için [codec komutlarını](#codec-commands) kullan.

<a id="start-a-local-api-server"></a>

## 🛰️ Yerel API sunucusu başlat

GPU belleğini boşaltmak için önce terminal sohbetinden çık. Sunucuyu başlat ve terminali açık bırak.

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

OpenAI temel URL'si olarak `http://127.0.0.1:8080/v1` kullan. Hub modelinde sunucu, verdiğin model argümanını kullanır; kısayol kullandıysan o da buna dahildir. Tam kimliği `http://127.0.0.1:8080/v1/models` adresinde gör.

İkinci bir terminalden, Bash ya da PowerShell 7.3+ içinde şu isteği dene.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"HuggingFaceTB/SmolLM2-135M-Instruct","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64}'
```

Aynı süreç `/api/chat` üzerinden Ollama'ya ve `/v1/messages` üzerinden Anthropic'e hizmet verir. Durdurmak için Ctrl+C'ye bas. Farklı bir port için, `amafloat pull`'un yazdırdığı klasörle birlikte gelen sunucuyu doğrudan kullan. Aşağıdaki iki yolu da o klasörle değiştir.

```bash
amafloat-serve --model ./models/my-model --weights ./models/my-model --hz --port 9000
```

Yalnızca özgün safetensors içeren yerel bir klasör için `--weights`'i yazma. İstemci kurulumu, kimlik doğrulama, akış ve ileri seçenekler için [sunucu kılavuzuna](serving.md) bak. Sunucu dosyası wheel'in ve ZIP'in içinde zaten vardır.

<a id="commands"></a>

## 📋 Tüm komutlar

| Komut | Amaç |
| :--- | :--- |
| `amafloat run owner/model` | Terminalde bir konuşma başlatır |
| `amafloat serve owner/model` | Modeli yerel API'de sunar |
| `amafloat benchmark owner/model` | 128 çıktı token'ı üzerinden sıkıştırılmış GPU üretim hızını ölçer |
| `amafloat pull owner/model` | Sohbeti başlatmadan bir modeli indirip hazırlar |
| `amafloat list` | Şu anki önbellekteki eksiksiz modelleri listeler |
| `amafloat models` | Kısayolları ve Hub depolarını listeler |
| `amafloat doctor` | Çalıştırılabilir dosya yollarını, curl'ü ve GPU'yu denetler; önbelleğin yerini ve sürücü bildiriyorsa kullanılabilir GPU belleğini gösterir |
| `amafloat compress`, `decompress`, `verify`, `check`, `info`, `analyze`, `bench` | Ağırlık dosyalarıyla çalışır ([codec komutları](#codec-commands)) |
| `amafloat mod info`, `merge`, `overlay`, `set`, `list` | `.amaf` modellerine LoRA, DoRA, IA³, Heretic ve diğer değişiklikleri uygulamak ([rehber](../../modifications.md)) |
| `amafloat scan` | Bir modelde sıkıştırılabilir örüntüler bulur ([örüntü taraması](#pattern-scan)) |

`run`, `serve` ve `benchmark`, modeli yazmadığında `qwen3:0.6b` kullanır ve şu seçenekleri paylaşır:

| Seçenek | Anlamı |
| :--- | :--- |
| `--ctx N` | Bağlam uzunluğu; varsayılan olarak kullanılabilir bellekten tahmin edilir |
| `--backend NAME` | `cuda`, `vulkan`, `metal` ya da `opengl`, kurulu motorda derlenmişse |
| `--offload [N]`, `--offload-mode MODE` | Son katmanlar ana makine RAM'inde ([ayrıntılar](#models-larger-than-vram)), CUDA derlemeleri |
| `--bit-split [MODE]` | Her ağırlığın bir bölümü ana makine RAM'inde ([ayrıntılar](#half-the-vram-for-the-weights---bit-split)), CUDA derlemeleri |
| `--gpus 0,1`, `--gpu-layers 10,18` | Katmanlar GPU'lara bölünür ([ayrıntılar](#several-gpus)), CUDA derlemeleri |
| `--overlay DIR` | Model yüklenirken uygulanan LoRA ve diğer değişiklikler ([rehber](../../modifications.md)) |

Kullanım bilgisi için `amafloat help` ya da `amafloat run --help` çalıştır.

---

# 🎒 Bölüm 2 · Daha büyük bir modeli sığdırma

<a id="fit-a-bigger-model"></a>

## 🧭 Hangi seçenek?

`amafloat run`, `serve` ve `benchmark` ağırlıkları zaten VRAM'de sıkıştırılmış tutar (motor dosyalarında `--hz`). Bu yetmediğinde:

| Durumun | Kullan | Çıktı |
| :--- | :--- | :--- |
| Birkaç katman sığmıyor | [`--offload`](#models-larger-than-vram) | PCIe üzerinden bit düzeyinde aynı |
| Çok daha fazlası eksik, yoğun model | [`--bit-split`](#half-the-vram-for-the-weights---bit-split), sonra [`grid`](#smaller-still---bit-split-grid) | BF16 ile aynı açgözlü çıktı |
| İkinci bir NVIDIA GPU'n var | [`--gpus`](#several-gpus) | Aynı ağırlıklar, bölünmüş katmanlar |
| Qwen4 MoE | `amafloat-run` ve `amafloat-serve`'ün `--expert-vram`, `--expert-cache` seçenekleri ([seçenekler](serving.md#options)); Vulkan'da da | Aynı |

> [!IMPORTANT]
> `--offload`, `--bit-split` ve `--gpus` kaynaktan bir **CUDA derlemesi** gerektirir: bkz. [Kaynaktan derleme](#source-builds). PyPI wheel'leri ve sürüm ZIP'leri Vulkan kullanır ve bunları içermez.

<a id="models-larger-than-vram"></a>

## 🧳 VRAM'den büyük modeller: `--offload`

`--offload`, yoğun bir modelin son katmanlarını ana makine RAM'inde tutar.

```bash
target/release/amafloat run ./models/my-model --offload
target/release/amafloat run ./models/my-model --offload 12 --offload-mode cpu
```

Sayı verilmezse motor yükleme sırasında boş VRAM'i ölçer ve sığmayan katmanları taşır. Sayı verilirse o kadarını taşır. KV önbellekleri, normlar, embedding ve çıktı başlığı VRAM'de kalır. Bayraklar `serve`, `benchmark`, `amafloat-run` ve `amafloat-serve` ile de çalışır.

| `--offload-mode` | Taşınan katmanlarla kim hesaplar | Ana makine RAM'i | Çıktı |
| :--- | :--- | :--- | :--- |
| `pcie` (varsayılan) | GPU, ağırlıkları PCIe üzerinden okuyarak | `--hz` ile sıkıştırılmış | VRAM'deki modelle bit düzeyinde aynı |
| `cpu` | CPU, BF16 ağırlıklarla | Tam BF16 boyutu | Aynı ağırlıklar, toplamlar başka sırada |
| `cpu-hz` | CPU, Huffman kodlu ağırlıklarla | BF16'nın yaklaşık 70 %'i | Aynı ağırlıklar, toplamlar başka sırada |

RTX 3050 Laptop (PCIe 4.0 x8), i5-11400H ve çift kanallı DDR4-3200 ile ölçüldü:

| Model | In VRAM | `pcie` | `cpu` | `cpu-hz` |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B `--hz`, 28 katmanın tamamı taşınmış | 142 tok/s | 17.2 tok/s | 29–32 tok/s | 9.0 tok/s |
| LFM3-1.7B BF16, `--ctx 4096`, katmanları `--offload` seçti | ölçülmedi | 20.0 tok/s | 32.6 tok/s | ölçülmedi |

**Sayılar nasıl okunur**

- 🔌 **Hız, token başına okunan bayta bağlıdır.** `pcie`, PCIe bağlantısıyla; `cpu`, RAM bant genişliğiyle sınırlıdır.
- 🐢 **`cpu-hz` niş bir seçenektir.** `pcie --hz` kadar RAM kullanır ve burada daha yavaştı; bu yüzden yalnızca yavaş bir PCIe bağlantısı ve hızlı bir CPU ile denemeye değer.
- 🧹 `cpu` ve `cpu-hz` için CPU'yu yoran diğer programları kapat.

**Bilmekte yarar var**

- 📥 Toplu istemler her zaman GPU'da çalışır. Taşınan her matris, parça başına bir kez VRAM'e kopyalanır.
- 🎯 İstem parçasının uzunluğu ağırlık biçimine ve boş VRAM'e göre belirlenir ve logitlerin son bitlerini değiştirebilir. Bit bit karşılaştırma için iki çalıştırmada da `AMAF_PREFILL_T`'yi aynı değere ayarla.
- ⚡ `--spec`, `--mtp`, `--dflash` ve `--parallel` için `pcie` gerekir. Taşınan ağırlıkları birkaç token için bir kez okurlar.
- 💾 Taşınan katmanlar 1 GiB'den az boş ana makine RAM'i bırakacaksa yükleme hatayla durur (Linux).
- 🧱 `--gpus`, `--variant`, 8 bit ağırlıklar, SenseNova-Loop ya da Dory 2.0 ile kullanılamaz. Qwen4 MoE bunun yerine uzmanlarını taşır (`--expert-vram`, `--expert-cache`).

<a id="half-the-vram-for-the-weights---bit-split"></a>

## ✂️ Ağırlıklar için yarı VRAM: `--bit-split`

`--bit-split` her BF16 ağırlığını ikiye böler. İşaret, üs ve üstteki 3 mantis biti, `--hz`'de olduğu gibi entropi kodlu olarak VRAM'de kalır. Diğer 4 bit, sayfa kilitli ana makine RAM'ine geçer.

> [!IMPORTANT]
> Bu bir VRAM kipidir, daha iyi bir sıkıştırma oranı değildir. Bitler GPU'dan ayrılır, yok olmaz: VRAM ve ana makine RAM'i birlikte, `--hz`'nin yalnızca VRAM'de tuttuğu kadarını tutar. Model `--hz` ile sığıyorsa `--hz` kullan: daha hızlıdır.

```bash
target/release/amafloat run ./models/my-model --bit-split
target/release/amafloat run ./models/my-model --bit-split grid   # a third of the BF16 size
target/release/amafloat-run --model ./models/my-model --bit-split 3 --split-draft 11 --prompt "Hello"
```

**Nasıl çalışır**

1. VRAM'deki ağırlıklar tek başına kırpılmış bir model oluşturur. Sonraki token'ların taslağını çıkarır (varsayılan 11).
2. Ardından GPU, tam modeli hepsinin üzerinde birden çalıştırır. Alt bitleri ana makine RAM'inden en çok 64 MiB BF16'lık parçalarla kopyalar (tek bir matris daha büyükse daha çok), VRAM'deki bitlerle birleştirir ve her parçayı kullandıktan sonra atar.
3. Token'lar, tam modelin ilk uyuşmadığı yere kadar korunur; o token, tam modelin seçimiyle değiştirilir.

Her token tam ağırlıklardan gelir, bu yüzden açgözlü çıktı normal bir BF16 çalıştırmasınınkidir. Yanlış taslak yalnızca zaman kaybettirir.

| Seçenek | Varsayılan | Anlamı |
| :--- | :--- | :--- |
| `--bit-split [MODE]` | kapalı, değer verilmezse `3` | VRAM'de ne kalır: üstteki `3` ya da `4` mantis biti (`4`, BF16 boyutunun yarısından fazlasını tutar ve burada daha yavaştı) ya da bir [ızgara](#smaller-still---bit-split-grid): `grid`, `grid-small` |
| `--split-draft N` | `11` | Denetim başına taslak token: 3, 7, 11, … 31 (yalnızca `amafloat-run`) |

RTX 3050 Laptop 4 GB (PCIe 4.0 x8) ve i5-11400H ile ölçüldü. 3 istemin ortalaması, çalıştırmalar dönüşümlü. Tepe VRAM tüm GPU'yu kapsar: ağırlıklar, KV önbelleği, arabellekler ve CUDA bağlamı.

**Qwen3-0.6B**, 160 token, BF16'da 1136.8 MiB ağırlık:

| Kip | VRAM'deki ağırlıklar | Tepe VRAM | Kod çözme | Tam ağırlıklar ve toplamlar |
| :--- | ---: | ---: | ---: | :--- |
| BF16 | 1136.8 MiB | 1750 MiB | 122.1 tok/s | evet |
| `--hz` | 785.8 MiB | 1430 MiB | 142.4 tok/s | evet |
| **`--bit-split`** | **501.6 MiB (44.1 %)** | **1206 MiB** | **80.7 tok/s** | **evet** |
| `--bit-split 4` | 572.7 MiB (50.4 %) | 1270 MiB | 74.8 tok/s | evet |
| `--hz --offload 11` | 557.6 MiB | 1206 MiB | 36.3 tok/s | evet |
| `--hz --offload 11 --offload-mode cpu` | 557.6 MiB | 1206 MiB | 53.4 tok/s | hayır, toplamlar başka sırada |

**Gemma 4 E2B**, 96 token, `--ctx 1024`, BF16'da 4384 MiB ağırlık (4 GB'a sığmaz):

| Kip | VRAM'deki ağırlıklar | Tepe VRAM | Kod çözme | Tam ağırlıklar ve toplamlar |
| :--- | ---: | ---: | ---: | :--- |
| `--hz` | 2924.7 MiB | 3350 MiB | 42.4 tok/s | evet |
| **`--bit-split`** | **1895.4 MiB (43.2 %)** | **2328 MiB** | **24.5 tok/s** | **evet** |
| `--hz --offload 3` | 2670.1 MiB | 3094 MiB | 21.0 tok/s | evet |
| `--hz --offload 3 --offload-mode cpu` | 2670.1 MiB | 3094 MiB | 29.4 tok/s | hayır, toplamlar başka sırada |
| `--hz --offload 6` | 2415.9 MiB | 2998 MiB | 13.7 tok/s | evet |
| `--hz --offload 6 --offload-mode cpu` | 2415.9 MiB | 2998 MiB | 21.6 tok/s | hayır, toplamlar başka sırada |

**Sayılar nasıl okunur**

- 🚀 **`--offload`'a göre ×2.2.** Aynı tepe VRAM'de `--bit-split`, Qwen3-0.6B'yi PCIe üzerinden `--offload`'ın 2.2 katı hızda çözer, çünkü veri yolundaki tek bir gidiş geliş en çok 12 token'a yeter.
- 🎯 **Hız, kabul edilen taslakların payını izler**, yani metne bağlıdır: üç Qwen3 isteminde 77–89 % ve 74–89 tok/s, Gemma 4'te 80–97 % ve 23–25 tok/s.
- ⚖️ ***Dürüst sınır:*** sığdırmaya yetiyorsa, `--offload-mode cpu` ile yalnızca iki üç katmanı taşımak daha hızlı olabilir.
- 💾 **Ana makine RAM'i:** ağırlık başına yarım bayt, tüm çalıştırma boyunca sayfa kilitli: Qwen3-0.6B için 284 MiB, Gemma 4 E2B için 1.1 GiB. Tüm süreç kod çözerken yaklaşık 0.6–0.9 GiB ve 1.5–1.6 GiB, yüklerken en çok 1.2 GiB ve 3.1 GiB RAM kullandı. 1 GiB'den az boş yer kalacaksa hatayla durur (Linux).
- 🧮 **Denetim arabellekleri:** Qwen3-0.6B için 103 MiB, Gemma 4 E2B için 122 MiB VRAM; ağırlıklara ek ve tepeye dahil. En büyük matrisle birlikte büyürler: Qwen2.5-7B'nin matrisleriyle 397 MiB.
- 📄 **Gemma 4:** katman başına embedding (E2B'de 4.4 GiB) `.safetensors` dosyasında kalır ve token başına bir satır okunur; bu yüzden `.amaf` ağırlıkları reddedilir ve yavaş bir disk kod çözmeyi yavaşlatır.
- 🎲 **API sunucusu:** `amafloat serve ./models/my-model --bit-split`; örnekleme, cezalar, yapılandırılmış çıktı, araç çağrıları, logprob'lar ve konuşma önbelleğiyle çalışır. Yanıtlar aynı seed için BF16 sunucusununkilerdir. Taslak, token'larını isteğin örnekleyicisinin ve rastgele sayılarının bir kopyasıyla seçer, bu yüzden tahminlerin çoğu yine tutar: Qwen3-0.6B açgözlü modda 80 tok/s, 0.6 sıcaklıkta 59–69 tok/s ve 1.0'da 45 tok/s verdi (BF16: 116–123).
- ⏱️ Token'lar en çok 12'lik öbekler hâlinde gelir, istemler ise BF16'ya göre yaklaşık 1.4 kat sürer.
- 🧱 **Kapsam:** CUDA megakernel'li tek GPU, yoğun modeller, sunucuda `--parallel` ile de. Geri kalan her şey hatayla durur: `--hz`, `--kvz`, `--offload`, `--gpus`, `--variant`, `--spec`, `--mtp`, `--dflash`, `--profile` ve Qwen4 MoE (orada `--expert-cache` PCIe üzerinden daha az okur).

<a id="smaller-still---bit-split-grid"></a>

### 🔬 Daha da küçük: `--bit-split grid`

`--bit-split grid`, VRAM'de 44 % yerine **BF16 boyutunun yaklaşık 34 %'ünü**, `grid-small` ise 30–31 %'ini tutar. İkisi de `--bit-split 3`'ten yavaş kod çözer ve daha çok ana makine RAM'i kullanır; bu yüzden varsayılan sığmadığında kullan.

- **VRAM'de:** satır başına tek adımlı bir ızgaraya aşağı yuvarlanan her ağırlık; adım, satırın RMS'inin 0.12'sine (`grid`) ya da 0.18'ine (`grid-small`) yakın bir ikinin kuvvetidir. Izgara konumunun yüksek bitleri Huffman kodludur, en düşük 2 bit olduğu gibi saklanır.
- **Ana makine RAM'inde:** ızgaranın dışarıda bıraktığı. Büyük ağırlıklar için az bit, sıfıra yakın olanlar için en çok 10, ortalama olarak ağırlık başına 5.7 (`grid`) ya da 6.1 (`grid-small`) bit. İkisi birlikte her BF16 örüntüsünü geri verir; sıfırlar, subnormal'ler, Inf ve NaN dahil.
- **Denetim aynıdır:** GPU tam BF16 ağırlıklarını parça parça geri oluşturur ve her token'a onlar karar verir.

> [!IMPORTANT]
> Bu daha iyi sıkıştırmaz, ana makine RAM'ine daha çok bit taşır. VRAM ve RAM birlikte BF16 boyutunun yaklaşık 70 %'ini tutar; `--hz`'nin yalnızca VRAM'de tuttuğundan biraz fazla.

Aynı dizüstünde ölçüldü, tüm kipler dönüşümlü, 3 istemin ortalaması. Ana makine RAM'i tüm çalıştırma boyunca sayfa kilitlidir.

**Qwen3-0.6B**, 160 token:

| Kip | VRAM'deki ağırlıklar | Tepe VRAM | Ana makine RAM'i | Kod çözme | Kabul edilen taslaklar | Yükleme |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1136.8 MiB | 1766 MiB | – | 121.0 tok/s | – | 1.2 s |
| `--bit-split 3` | 501.6 MiB (44.1 %) | 1222 MiB | 284 MiB | 76.2 tok/s | 79 % | 1.7 s |
| **`--bit-split grid`** | **386.5 MiB (34.0 %)** | **1126 MiB** | **403 MiB** | **64.8 tok/s** | 79 % | 3.0 s |
| `--bit-split grid-small` | 353.8 MiB (31.1 %) | 1094 MiB | 435 MiB | 58.1 tok/s | 68 % | 3.4 s |
| `--hz --offload 14` | 495.3 MiB | 1158 MiB | 291 MiB | 30.5 tok/s | – | 1.5 s |
| `--hz --offload 17` | 433.1 MiB | 1094 MiB | 353 MiB | 25.7 tok/s | – | 1.6 s |

**Gemma 4 E2B**, 96 token, `--ctx 1024`:

| Kip | VRAM'deki ağırlıklar | Tepe VRAM | Ana makine RAM'i | Kod çözme | Kabul edilen taslaklar | Yükleme |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--hz` | 2982.4 MiB | 3374 MiB | – | 41.1 tok/s | – | 11.7 s |
| `--bit-split 3` | 1895.4 MiB (43.2 %) | 2346 MiB | 1087 MiB | 25.6 tok/s | 96 % | 8.3 s |
| **`--bit-split grid`** | **1471.0 MiB (33.6 %)** | **1930 MiB** | **1527 MiB** | **21.1 tok/s** | 92 % | 13.4 s |
| `--bit-split grid-small` | 1316.0 MiB (30.0 %) | 1770 MiB | 1690 MiB | 19.9 tok/s | 86 % | 13.8 s |
| `--hz --offload 10` | 2145.3 MiB | 2704 MiB | 837 MiB | 9.4 tok/s | – | 11.8 s |

**Gemma 4 E4B**, 96 token, `--ctx 1024`, BF16'da 8859 MiB ağırlık, kartın belleğinin iki katından fazla:

| Kip | VRAM'deki ağırlıklar | Tepe VRAM | Ana makine RAM'i | Kod çözme | Kabul edilen taslaklar | Yükleme |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--bit-split 3` | sığmaz | – | – | – | – | – |
| **`--bit-split grid`** | **3001.5 MiB (33.9 %)** | **3439 MiB** | **3100 MiB** | **10.4 tok/s** | 83 % | 23.9 s |
| `--bit-split grid-small` | 2671.3 MiB (30.2 %) | 3215 MiB | 3397 MiB | 9.4 tok/s | 72 % | 23.7 s |

**Sayılar nasıl okunur**

- 💾 `--bit-split 3`'e göre `grid`, hızın 15–18 %'i karşılığında Qwen3-0.6B'de 96 MiB, Gemma 4 E2B'de 416 MiB tepe VRAM kazandırır.
- 💎 **4 GB'lık kartta 8.7 GiB BF16 ağırlık.** Gemma 4 E4B, `grid` ile 10.0–11.1 tok/s hızında kod çözer. `grid-small` 224 MiB tepe VRAM kazandırır ama taslaklarının daha çoğu yanlıştır: 8.4–11.3 tok/s. İkisi de üç istemin hepsinde aynı metni verdi; sığmadığı için karşılaştırılacak bir BF16 çalıştırması yoktu.
- 🚀 PCIe üzerinden `--offload`'a göre daha az VRAM ile iki kattan fazla hızlıdır.
- 📏 Gemma 4'ün ağırlık boyutları, yukarıdaki eski tablonun `--hz` ve `--offload` satırlarının saymadığı küçük katman başına matrisleri de içerir (`--hz` ile 58 MiB).
- ⏱️ **Zaman nereye gidiyor:** Qwen3-0.6B'nin bir denetimi, PCIe üzerinden `--bit-split 3`'e göre 40 % daha çok veri kopyalar ve ağırlıkları geri oluşturması iki kat sürer: 14 yerine 29 ms, saniyede yaklaşık 40 GB BF16. Gemma 4 E2B'de 58 yerine 99 ms.
- 📈 **Yükleme sırasında RAM:** eşlenen model dosyası hariç süreç Qwen3-0.6B'de 1.2 GiB, Gemma 4 E2B'de 3.2 GiB ve Gemma 4 E4B'de 5.6 GiB tepe yaptı (`grid`).
- 🧮 **Denetim arabellekleri:** Qwen3-0.6B için 117 MiB, Gemma 4 E2B için 136 MiB, Gemma 4 E4B için 187 MiB VRAM, tepeye dahil.

<a id="kv-rings"></a>

### 🛟 Daha uzun bağlamlar: KV halkaları

Kayan pencereli dikkat katmanları yalnızca son token'ları okur (Gemma 4 E4B'de 512). CUDA'da bunların KV önbelleği bir halkadır: `--ctx` ne olursa olsun pencereyi ve bir istem parçasını tutar. Gemma 4, Muse Glimmer, LFM3 ve pencereli Mistral modellerinde, her ağırlık biçimiyle varsayılan olarak açıktır.

**Gemma 4 E4B**, `--bit-split`, RTX 3050 4 GB:

| `--ctx` | KV önbelleği, tam | KV önbelleği, halkalar | Halkalarla tepe VRAM |
| ---: | ---: | ---: | ---: |
| 4096 | 224 MiB | **96.5 MiB** | 3439 MiB (`grid`) |
| 8192 | 448 MiB, sığmaz | **170.5 MiB** | 3503 MiB (`grid`) |
| 20480 | 1120 MiB, sığmaz | **362.5 MiB** | 3681 MiB (`grid`) |
| 36864 | 2016 MiB, sığmaz | **618.5 MiB** | 3631 MiB (`grid-small`) |

**Sayılar nasıl okunur**

- 🎯 **Aynı çıktı.** Aynı istem parçası uzunluğunda (`AMAF_PREFILL_T`) token'lar ve logitler tam önbellekle bit düzeyinde aynıdır; E4B'de halkanın sonunun ötesinde ve dört ailenin hepsinin yapay modellerinde denetlendi.
- 🚀 **Aynı hız:** Gemma 4 E2B `--hz`, halkalarla 37.1 tok/s, halkasız 37.0 hızında kod çözer.
- 🐢 **VRAM neredeyse doluyken uzun istemler yavaştır.** İstem parçası boş VRAM ile birlikte küçülür ve `--bit-split` ağırlıkları parça başına bir kez kopyalar: `grid` ile E4B, `--ctx 4096` ve en çok 64'lük parçalarla istemi 124 tok/s, 16'lık parçalarla 33 tok/s hızında okur. 20480 ve 36864 satırları kısa bir istemle çalıştırıldı: bağlamın sığdığını gösterirler, doldurma hızını değil.
- 🗜️ **`--kvz` halkaları kapatır.** Tüm bağlamı sıkıştırılmış tutar; bağlam pencereden çok daha uzun olduğunda bu modellerde halkalardan daha çok VRAM kullanır.
- 🔧 `AMAF_KV_RING=0` tam önbellekleri geri getirir. Halkalar `--gpus`, Vulkan ya da Metal ile kullanılmaz.

<a id="bit-split-recurrent"></a>

### 🔁 Yinelemeli ve döngülü modeller

`--bit-split`; LFM3, Qwen3.5, Nanbeige, SenseNova-Loop ve Dory 2.0'ı da çalıştırır. Taslak; LFM3, Qwen3.5, SenseNova-Loop ve Dory 2.0'ın yinelemeli durumlarını değiştirir, bu yüzden AmaFloat taslaktan önceki bir kopyayı saklar ve denetim karar verince yalnızca kabul edilen token'ları yeniden oynatır. Döngülü modeller her geçişte aynı matrisi okur ve denetim her seferinde alt bitlerini PCIe üzerinden kopyalar.

3 istemin ortalaması, 160 token, `--ctx 1024`. **RTX 3050 Laptop 4 GB:**

| Model | Kip | VRAM'deki ağırlıklar | Tepe VRAM | Ana makine RAM'i | Kod çözme | Kabul edilen taslaklar |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **LFM3-1.7B** | BF16 | 3296.7 MiB | 3527 MiB | – | 46.9 tok/s | – |
| | `--hz` | 2250.0 MiB | 2631 MiB | – | 57.6 tok/s | – |
| | **`--bit-split 3`** | **1425.8 MiB (43 %)** | **1769 MiB** | **824 MiB** | **31.9 tok/s** | 81 % |
| | `--bit-split grid` | 1163.7 MiB (35 %) | 1515 MiB | 1097 MiB | 28.3 tok/s | 86 % |
| **Qwen3.5-0.8B** | BF16 | 1434.1 MiB | 1735 MiB | – | 99.8 tok/s | – |
| | `--hz` | 988.6 MiB | 1351 MiB | – | 117.4 tok/s | – |
| | **`--bit-split 3`** | **630.0 MiB (44 %)** | **1063 MiB** | **359 MiB** | **68.2 tok/s** | 82 % |
| | `--bit-split grid` | 499.5 MiB (35 %) | 935 MiB | 492 MiB | 52.8 tok/s | 73 % |

**Tesla T4 16 GB** (Colab):

| Model | Kip | VRAM'deki ağırlıklar | Tepe VRAM | Ana makine RAM'i | Kod çözme | Kabul edilen taslaklar |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Dory 2.0 4B** | BF16 | 7665.8 MiB | 8053 MiB | – | 14.1 tok/s | – |
| | `--hz` | 5267.4 MiB | 5909 MiB | – | 10.7 tok/s | – |
| | **`--bit-split 3`** | **3350.9 MiB (44 %)** | **3993 MiB** | **1916 MiB** | **6.9 tok/s** | 80 % |
| | `--bit-split grid` | 2665.1 MiB (35 %) | 3321 MiB | 2631 MiB | 6.2 tok/s | 77 % |
| **Nanbeige4.3-3B** | BF16 | 7953.0 MiB | 8405 MiB | – | 18.6 tok/s | – |
| | `--hz` | 5435.6 MiB | 6133 MiB | – | 13.6 tok/s | – |
| | **`--bit-split 3`** | **3447.4 MiB (43 %)** | **4091 MiB** | **1988 MiB** | **7.1 tok/s** | 65 % |
| | `--bit-split grid` | 2619.5 MiB (33 %) | 3293 MiB | 2828 MiB | 6.9 tok/s | 60 % |
| **SenseNova-Loop 9B** | `--hz` | 11549.3 MiB | 12757 MiB | – | 9.1 tok/s | – |
| | **`--bit-split 3`** | **7280.3 MiB (43 %)** | **8575 MiB** | **4269 MiB** | **5.5 tok/s** | 88 % |
| | `--bit-split grid` | 5763.1 MiB (34 %) | 7107 MiB | 5942 MiB | 4.2 tok/s | 86 % |

**Sayılar nasıl okunur**

- 🎯 **Bit düzeyinde aynı:** ilk istemin 96 açgözlü token'ı ve bunların tüm logitleri her modelde ve iki kipte de BF16 çalıştırmasıyla eşleşir. SenseNova-Loop, BF16 ağırlıkları T4'e sığmadığı için `--hz` ile karşılaştırıldı.
- 💾 **Satın aldığın VRAM, ödediğin hızdır.** Kod çözme BF16 hızının 37–68 %'iyle çalışır. Sürenin çoğu PCIe'ye değil taslaklara gider: RTX 3050'de LFM3-1.7B için bir turun 57 %'si, T4'te Dory 2.0 ve Nanbeige için yaklaşık 65 %'i.
- 🧮 Durum kopyalarıyla birlikte **denetim arabellekleri** 3050 modellerinde 106–151 MiB, Dory 2.0 ve Nanbeige'de 198–225 MiB, SenseNova-Loop'ta 424–466 MiB tutar. Tepeye dahildirler.

<a id="several-gpus"></a>

## 🔗 Modeli CUDA GPU'lara bölme: `--gpus`

`--gpus`, her birinden büyük modeller için tek bir modeli birkaç NVIDIA kartında çalıştırır.

```bash
target/release/amafloat run Qwen/Qwen3-0.6B --gpus 0,1
target/release/amafloat benchmark Qwen/Qwen3-0.6B --gpus 0,1 --gpu-layers 10,18
```

Aynı bayraklar `serve`, `amafloat-run` ve `amafloat-serve` ile de çalışır. `CUDA_VISIBLE_DEVICES`'a göre, çalışma sırasıyla en az iki farklı CUDA sıra numarası yaz. Motor varsayılan olarak ardışık katmanları eşit böler. Eşit olmayan kartlar için GPU başına, toplamı modelin katman sayısını veren birer pozitif katman sayısı yaz. İlk GPU embedding'i ve bağlı çıktı ağırlıklarını tutar. Bağlı olmayan çıktı başlığı, MTP onu ilk GPU'da istemedikçe son GPU'dadır. Her kartın kendi önbelleği ve çalışma alanı için de yeri olmalıdır.

Aşamalar her token için sırayla çalışır. Bu, model kapasitesini artırır ve aktarım gecikmesi ekleyebilir. Aktarımları ana makine RAM'inden geçirmek için `AMAF_GPU_HOST_COPY=1` kullan. Tek GPU ile bit bit karşılaştırma için iki çalıştırmada da `AMAF_PREFILL=0` ayarla ve aynı GPU'ları kullan. İz karşılaştırması için [Kaggle not defterine](../../../notebooks/amafloat_kaggle.ipynb) bak.

CUDA hattı; Llama benzeri modeller, Qwen3.5, SenseNova-Loop, LFM3, Muse Glimmer, Gemma 4 ve Qwen4 MoE için BF16 ve `--hz` ağırlıkları, isteğe bağlı `--kvz` ile destekler.

- 💎 **Gemma 4:** paylaşılan KV satırları gerektiğinde GPU sınırlarını geçer. `--kvz` ile otomatik bölme, paylaşılan katmanları ve KV kaynaklarını son GPU'da tutar. Elle bölme de aynısını yapmalıdır.
- 🔁 Nanbeige ve SenseNova-Loop gibi **döngülü modeller**: `--gpu-layers`'ta her fiziksel katmanı bir kez say. Her geçiş ağırlıkları yeniden kullanır ve kendi KV durumuna sahiptir. Dory 2.0 yalnızca tek GPU'da çalışır.
- 🧩 **Qwen4 MoE:** `--expert-vram` ve `--reserve` GPU başına geçerlidir. Her aşama kendi uzmanlarını ve önbelleğini yönetir.

**Spekülatif kod çözme.** Prompt lookup ile spekülatif kod çözme için motor dosyalarında `--spec` kullan. Örneğin:

```bash
target/release/amafloat-run --model /path/to/model --gpus 0,1 --hz --spec
```

MTP ağırlıklı Qwen3.5 ve SenseNova-Loop modelleri `--mtp` kullanabilir. Uyumlu pre-norm Llama benzeri modeller ile Muse Glimmer ve Qwen4 (tek GPU) `--dflash /path/to/draft` kullanabilir (CUDA ya da `--backend vulkan`; Metal değil). İki taslak yöntemi de ilk GPU'yu kullanır ve `--kvz`'nin kapalı olmasını gerektirir. Gemma 4'ün kendine ait bir taslak modeli vardır: `--assistant /path/to/gemma-4-E2B-it-assistant` (CUDA, tek GPU; BF16 ya da `--hz`). Birden çok GPU'da döngülü modeller ve MTP istemleri token token işler.

Çoklu GPU çalıştırması 8 bit ağırlıkları, işlem başına profillemeyi ve `--no-mega`'yı kapsamaz.

<details>
<summary><b>Katkıda bulunanlar için testler</b></summary>

Bir CUDA checkout'unda spekülatif doğrulamayı ve geri almayı denetlemek için yapay Gemma 4 ve döngülü model testlerini çalıştır. Varsa CUDA aygıtları 0 ve 1'i kullanırlar. Tek GPU'da iki aşamayı da aynı aygıtta denerler, bu yüzden yazdırılan sıra numaralarına bak.

```bash
AMAF_PREFILL=0 cargo test --release -p amafloat-engine --lib split_ -- \
  --ignored --nocapture --test-threads=1 --skip split_logits --skip split_qwen4
```

Qwen4 MoE için `AMAF_TEST_MODEL`'i küçük bir BF16 checkpoint'in mutlak yoluna ayarla ve `AMAF_PREFILL=0` ile `cargo test --release -p amafloat-engine --lib split_qwen4 -- --ignored --nocapture` çalıştır. Referans model, uzmanlar taşınmış olarak tek GPU'ya sığmalıdır.

</details>

---

# 🗜️ Bölüm 3 · Dosyalarla çalışma

<a id="codec-commands"></a>

## 📦 Codec komutları

Bu komutlar doğrudan yerel dosyalarla çalışır ve GPU gerektirmez. `compress`, `decompress`, `check` ve `info` parça klasörü de kabul eder.

```bash
amafloat analyze model.safetensors
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat info model.amaf
amafloat check model.amaf
amafloat decompress model.amaf restored.safetensors
```

> [!TIP]
> `verify` başarılı olana kadar özgün dosyayı sakla.

`verify` özgün dosyayla karşılaştırır. `check` dosyayı çözer ve varsa tensör sağlama toplamlarını denetler. CPU GEMV karşılaştırması için `amafloat bench model.safetensors` kullan.

Başka bir modelin küçük bir düzenlemesi olan bir model için `--base` yalnızca farkı saklar (tek dosyalar; çözmek için temel model gerekir):

```bash
amafloat compress --base base.safetensors derived.safetensors derived.amaf
amafloat verify derived.safetensors derived.amaf --base base.safetensors
amafloat decompress derived.amaf restored.safetensors --base base.safetensors
```

<a id="pattern-scan"></a>

## 🔎 Örüntü taraması

`amafloat scan`; `.gguf`, `.safetensors` ve `.amaf` modellerinde kayıpsız kodlamanın kullanabileceği yapıyı arar ve net VRAM tasarrufunu bayt olarak sayar. Modeli asla değiştirmez.

```bash
amafloat scan model.gguf                  # or .amaf, .safetensors, or a directory of shards
amafloat scan a.gguf b/ --json scan.json  # several models, JSON report
amafloat scan model.gguf --codecs-only    # just the implemented lossless codecs
cargo run --release -p amafloat-cli --features cuda -- scan model.gguf --gpu   # also check on the GPU
```

`--codecs-only`, istatistiksel arama yapmadan ağırlıkları kodlar, çözer ve tasarrufu sayar. Düz `scan` aynısını yapar, ayrıca gelecekteki codec'lere yarayabilecek örüntüleri de arar.

VRAM karşılaştırma tabanı, yandaki `config.json` dosyasındaki geçerli `tie_word_embeddings` ayarını motorla aynı varsayılanlarla izler. Bu üst veri yoksa saklanan her tensör ayrı sayılır. Gömme ile çıkış başlığının baytlarının aynı olması ayrı bir disk tekilleştirme fırsatıdır; eşitlik tek başına ortak VRAM anlamına gelmez. JSON raporu bu varsayımı `detectorConfig.allocationPolicy` içinde kaydeder.

| Durum | Ne anlama gelir |
| :--- | :--- |
| `encoded` | Her tensör CPU'da bit bit kodlanıp çözüldü |
| `measured` | `--gpu` ile: GPU'da da çözülüp karşılaştırıldı ve sürücünün boş bellek sayacı, en çok 1 GiB'lik bir örnekte hesaplanan tasarrufun en az 90 %'ını gösterir |
| `potential` | Tahmini tasarrufu olan ama henüz codec'i olmayan yapı: ayrı listelenir, VRAM toplamına asla eklenmez |
| `disk` | Yalnızca dosya boyutundan tasarruf sağlar; örneğin aynı gömme ve `lm_head` baytlarını bir kez saklamak. Çalışma anında paylaşım ayrıca belirlenir |

> [!NOTE]
> Bu bir araştırma aracıdır: henüz hiçbir çalışma zamanı bu codec'leri çıkarımda kullanmıyor ve daha küçük bir gösterimin çözülmesi daha uzun sürebilir.

### 🧩 VRAM toplamına sayılan codec'ler

| Codec | Ne yapar |
| :--- | :--- |
| `shared_dict` | Katmanlar boyunca aynı roldeki F32 tensörleri için ortak bir sözlük |
| `block_huffman` | Aynı türdeki tensörler arasında paylaşılan Huffman tabloları |
| `block_rans` | Her ağırlık grubu için bir bağlamla aralık tabanlı asimetrik sayı sistemleri (rANS) |
| `lo_given_hi` | Bir `.amaf` BF16 tensöründeki her ham düşük baytın üstteki beş biti, yüksek baytın seçtiği bir tabloyla |

### 🔭 Potansiyel olarak bildirilen örüntüler

| Örüntü | Ne arar |
| :--- | :--- |
| `row_formula` | Diğerlerinin kısa bir ağırlıklı toplamı olan satırlar ya da sütunlar; örneğin bir GQA grubunun iki sorgu başlığındaki aynı boyut. Formülün uydurulmadığı konumlarda, katsayıları düşülerek ölçülür. 0.6B'lik bir modelin taranması bu yüzden yaklaşık üç dakika sürer |
| `head_pair` | Doğrudan denetlenen aynı yapı: gruplanmış sorgulu dikkatte `2i` ve `2i+1` başlıkları benzer `q_proj` satırları ve `o_proj` sütunları tutar; bu yüzden yalnızca satır başına bir ölçek saklanır, indis saklanmaz |
| `prev_layer` | Her tensör, bir alt katmandaki aynı tensörden (`a · previous + b`); yalnızca ortalamayla tahminin ötesinde kazandırdığı sayılır: LayerNorm ağırlıkları birbirini izler |
| `neuron_link` | Nöron nöron eşleştirilen MLP matrisleri (`gate_proj` ve `up_proj`'un `i` satırı, `down_proj`'un `i` sütunu); her vektör kendinden önce çözülenlerden tahmin edilir |

Tarama; kayan noktalı tensörlerde (safetensors ve GGUF), kuantize GGUF tensörlerinde ve `.amaf` tensörlerinin saklanan bölümlerinde AmaBits'in algılayıcılarını da çalıştırır ve tensörleri birbiriyle karşılaştırır (kopyalar, ilişkili çiftler, benzer satır bantları). Kimlikler ve bayt sayıları AmaBits'in derin taramasıyla eşleşir. `row_formula` AmaBits'ten değildir.

<details>
<summary><b>Kaputun altında: codec ayrıntıları ve sayıların neleri içerdiği</b></summary>

- **`block_huffman`**, her alan için farklı boyutlarda uzunluğu sınırlı Huffman tablolarını sabit genişlikli saklamayla karşılaştırır. Q2_K, süper blok minimumunu ölçeğinden ayrı kodlar. Q4_K ve Q5_K, her grubun ölçek ve minimumlarından türetilen sıfır noktasını kullanarak komşu çiftleri kodlar. Q3_K alt ölçekleri ve Q6_K ağırlıkları ayrık bit düzlemlerinden yeniden birleştirilip çiftler hâlinde kodlanır. Paketlenmemiş BF16 ve F16 için yüksek baytın dört biti, düşük bayt için bir tablo seçer.
- **TQ1_0'da `block_huffman`:** sıfır sayısı sabit olan kanonik bloklarda, sıfır konumlarını 256 trit'in tamamı üzerinde birlikte sıralar. 84 sıfırla iki blok, işaretler dahil 803 bit kullanır, ayrıca ölçekler. Her akış bağımsız kodlanmış bir FP16 ölçekle yeniden başlar ve sonraki ölçekleri bit örüntülerinin farkları olarak saklar.
- **`block_rans`:** Q4_0, Q5_0, Q8_0, Q4_K ve Q5_K için 32 ağırlıklık her gruptaki ilk uç kodun konumunu kaydeder; uç kodu olmayan gruplar için ayrı bir durum vardır. Öncesindeki ve sonrasındaki konumlar farklı dağılımlar kullanır. Q6_K alt bloğunun ölçeğini kullanır. BF16, F16, I8 ve FP8 için kodlayıcı, 256 değerlik grupları ortalama büyüklüğe göre sınıflandırır ve sınıfı akışta saklar.
- **Tür başına tek sonuç.** İki blok codec'inin de çalıştığı yerde tarayıcı ikisini de doğrular ve yalnızca küçük olanı sayar. GPU her tür için seçilen codec'i çözer.
- **Her şey sayılır.** JSON ölçütleri `huffmanBytes` ve `ransBytes`; tabloları, konumları, hizalamayı ve dolguyu içerir. Akış uzunluğu Q2_K ve Q3_K için 16, Q4_K'den Q6_K'ye 32, desteklenen diğer kuantizasyonlar için 128 blok, skalerler için 2048 değerdir. Parçalar en çok 32 MiB'dir. Tüm blok türleri, `summary.vramNetBytes` ve `summary.vramNetPct` içine katılan, en çok 8 MiB'lik tek bir çözme penceresini paylaşır. GPU örneği saklanan arabellekleri pencereden ayrı ölçer.
- **İki kez sayılmaz.** Yalnızca BF16 ya da FP16 değerleri tutan F32 tensörleri `shared_dict`'e alınmaz: AmaFloat onları zaten 16 bit ağırlık olarak saklar. Aynı tensörler `compress` tarafından bir kez saklanır. Diğer dtype'lar atlanır.

</details>

---

# 🛠️ Bölüm 4 · Derleme ve onarma

<a id="source-builds"></a>

## 🔨 Kaynaktan derleme

### 🌋 Vulkan

Rust ve `glslc` kur, sonra bu komutları deponun kökünden çalıştır.

```bash
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan --bin amafloat --bin amafloat-run --bin amafloat-serve
target/release/amafloat doctor
```

### ⚡ CUDA megakernel'i

CUDA toolkit'i ve sürümünü destekleyen bir sürücü kur. Windows kurulumu ve [GTX 10xx / P100](older-gpus.md) için ayrı derleme dahil [CUDA derleme yönergelerine](serving.md#2-build) bak. CLI'yi ve motoru varsayılan özellikleriyle derle.

```bash
cargo build --release -p amafloat-cli -p amafloat-engine
target/release/amafloat run ./models/my-model
```

### 🦀 mistral.rs

Ayrı olan [mistral.rs entegrasyonu](README.md#mistralrs) kendi çalıştırılabilir dosyasını kullanır. `mistral.rs-amafloat` entegrasyon çalışma alanında CUDA ile ve Flash Attention olmadan derle.

```bash
cargo build --release -p mistralrs-cli --bin mistralrs --features cuda
./target/release/mistralrs run --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
./target/release/mistralrs run --cpu --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
```

<a id="troubleshooting"></a>

## 🩹 Sorun giderme

| Belirti | Çözüm |
| :--- | :--- |
| **No matching distribution** | İşletim sistemini ve CPU mimarisini denetle. Linux'ta `ldd --version` glibc sürümünü gösterir. Diğer ortamlar için [kaynaktan derle](#source-builds) |
| **GPU check failed** | `amafloat doctor` çalıştır ve Vulkan sürücünü denetle. PyPI wheel'leri NVIDIA GPU'larda bile Vulkan kullanır. `--backend` yalnızca kurulu motora derlenmiş bir arka ucu seçebilir |
| **Bellek yetmiyor** | `amafloat run owner/model --ctx 1024` ya da daha küçük bir model dene. CUDA derlemesiyle [Bölüm 2](#fit-a-bigger-model)'ye bak |
| **Bağlam dolu** | `/clear` kullan ya da bellek elveriyorsa `--ctx`'i artır. Aynı bayrak `serve` ve `benchmark` ile de çalışır |
| **Çalıştırılabilir dosya eksik** | Üç çalıştırılabilir dosyayı bir arada tut. pip kurulumunda, paketi kurduğun ortamı etkinleştir |

Başka bir şey mi? Tam çıktıyla birlikte [bir issue aç](https://github.com/AmaLS367/AmaFloat/issues/new/choose).

---

⬅️ [Genel bakış](README.md) · [🌐 Tüm diller](../README.md) · [Sunucu](serving.md) ➡️
