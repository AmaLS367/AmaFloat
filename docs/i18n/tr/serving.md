🌐 [English](../../../docs/serving.md) · [Русский](../ru/serving.md) · [简体中文](../zh-CN/serving.md) · [日本語](../ja/serving.md) · [한국어](../ko/serving.md) · [Español](../es/serving.md) · [Português (Brasil)](../pt-BR/serving.md) · [Français](../fr/serving.md) · [Deutsch](../de/serving.md) · [Italiano](../it/serving.md) · **Türkçe**

[Genel bakış](README.md) · [Komut satırı](cli.md) · **Sunucu** · [Difüzyon](diffusion.md) · [ComfyUI](comfyui.md) · [Eski GPU'lar](older-gpus.md) · [Gizli kuantizasyon](hidden-quantization.md) · [Her bit genişliği ve 8 bit](varbit-and-8bit.md) · [Model ölçümleri](model-benchmarks.md) · [Topluluk ölçümleri](community-benchmarks.md)

> Bu sayfa bir çeviridir. [İngilizce aslından](../../serving.md) farklıysa aslı geçerlidir.

---

# 🛰️ AmaFloat modellerini OpenAI, Ollama ve Anthropic API'leriyle sunma

`amafloat-serve`, bir modeli AmaFloat motorunda (CUDA megakernel'i, Vulkan ya da Metal) çalıştırır ve HTTP üzerinden aynı anda üç API ile sunar: OpenAI (`/v1/chat/completions`), Ollama (`/api/chat`) ve Anthropic (`/v1/messages`). Bunlardan birini konuşan her istemci kullanabilir: Unsloth Studio, Open WebUI, `openai`, `ollama` ve `anthropic` Python paketleri, `curl` ve başkaları.

> [!NOTE]
> Ağırlıklar VRAM'de kayıpsız sıkıştırılmış kalır (`--hz`). Çıktılar BF16 ile bit bit aynıdır ve belleğin yaklaşık 2/3'ünü kullanır.

- 📋 [1. Gereksinimler](#1-requirements)
- 🔨 [2. Derleme](#2-build)
- 📥 [3. Model edinme](#3-get-a-model)
- 🚀 [4. Sunucuyu başlatma](#4-start-the-server)
- ✅ [5. Çalıştığını denetleme](#5-check-that-it-works)
- 🦥 [6. Unsloth Studio'yu bağlama](#6-connect-unsloth-studio)
- 🔌 [7. Diğer istemciler](#7-other-clients)
- 🌐 [8. Başka bir makineden erişim](#8-access-from-another-machine)
- 📖 [9. API başvurusu](#9-api-reference)
- ⚠️ [10. Sınırlamalar](#10-limitations)
- 🛠️ [11. Sorun giderme](#11-troubleshooting)

<a id="1-requirements"></a>

## 📋 1. Gereksinimler

**En hızlı yol (CUDA toolkit ya da Rust gerekmez):** PyPI paketini kur (`pip install amafloat`) ya da [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) sayfasından bir ZIP indir (Windows x64 ve Linux x86-64 glibc 2.39+, AMD / Intel / NVIDIA üzerinde Vulkan 1.2 sürücüsü ve `curl`), sonra `amafloat serve owner/model` çalıştır — bkz. [CLI kılavuzu](cli.md).

**Kaynaktan derlemek için** (CUDA megakernel'i, `--mtp` ya da macOS'ta Metal için gerekir):

- **CUDA (NVIDIA):** Turing ya da daha yeni (`sm_75+`: T4, RTX 20xx–50xx, A10, A100, L4, H100, ...), uygun sürücüyle (`nvidia-smi`) CUDA toolkit (12.x ya da 13.x), Linux ya da Windows. GTX 10xx ve P100: bkz. [Eski NVIDIA GPU'lar](older-gpus.md).
- **Vulkan (AMD / Intel / NVIDIA):** Vulkan 1.2 sürücüsü ve `glslc` (shaderc / Vulkan SDK).
- **Metal (Apple Silicon):** Metal 3'lü macOS, `glslc` ve `spirv-cross` (`brew install shaderc spirv-cross`; henüz Apple donanımında çalıştırılmadı).
- **Yalnızca CPU / mock:** GPU toolkit'i gerekmez (`--no-default-features`).
- **Rust:** [rustup](https://rustup.rs) ile kur.

<a id="2-build"></a>

## 🔨 2. Derleme

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
cargo build --release -p amafloat-cli -p amafloat-engine                                              # CUDA (default)
# Or without CUDA:
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan  # Vulkan
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/metal   # Metal (macOS)
```

Bu, `target/release/` içinde üç çalıştırılabilir dosya oluşturur:

| Çalıştırılabilir dosya | Amaç |
| :--- | :--- |
| `amafloat` | Sohbet et, model indir, sunucuyu başlat, `.safetensors`'ı `.amaf`'a sıkıştır ([kılavuz](cli.md)) |
| `amafloat-run` | Komut satırından tek bir istem çalıştır (hız, VRAM, perplexity) |
| `amafloat-serve` | Sunucu (OpenAI, Ollama ve Anthropic API'leri) |

CUDA toolkit; `CUDA_ROOT`, `CUDA_PATH`, `CUDA_HOME`, `PATH` ya da standart yollardan kendiliğinden bulunur (`.cargo/config.toml` yalnızca `CUDA_COMPUTE_CAP` ve `CUDARC_CUDA_VERSION` ayarlar). Windows'ta CUDA 13+ ile, Visual Studio x64 Native Tools isteminden (`vcvars64.bat`) `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` ile derle (`candle-kernels` bunu gerektirir); derlenmiş `.exe`'yi `cargo run` dışında doğrudan çalıştıracaksan `<CUDA>\bin\x64` klasörünü `PATH`'e ekle.

**GTX 10xx ya da P100 mü?** CUDA 12 ile kendi derlemelerini gerektirirler: bkz. [Eski NVIDIA GPU'lar](older-gpus.md).

İlk derleme, çoğunlukla candle'ın CUDA çekirdekleri yüzünden biraz sürer. 2 çekirdekli bir makinede yaklaşık 25 dakika.

<a id="3-get-a-model"></a>

## 📥 3. Model edinme

**Seçenek A: hazır bir model.** Hugging Face'teki [AmaFloat koleksiyonunda](https://hf.co/collections/AmaLS367/amafloat), yapılandırması ve tokenizer'ıyla birlikte önceden `.amaf`'a sıkıştırılmış modeller vardır:

```bash
pip install -U "huggingface_hub[hf_xet]"
hf download AmaLS367/Qwen3.5-0.8B-AmaFloat --local-dir models/Qwen3.5-0.8B-AmaFloat
```

- `AmaLS367/SmolLM2-360M-Instruct-AmaFloat`
- `AmaLS367/Qwen2.5-0.5B-Instruct-AmaFloat`
- `AmaLS367/Qwen3-0.6B-AmaFloat`
- `AmaLS367/Qwen3.5-0.8B-AmaFloat`
- `AmaLS367/LFM3-1.7B-AmaFloat`
- `AmaLS367/gemma-4-E2B-it-AmaFloat`
- `AmaLS367/Nanbeige4.3-3B-AmaFloat`
- `AmaLS367/Phi-4-mini-instruct-AmaFloat`
- `AmaLS367/Phi-3.5-mini-instruct-AmaFloat`
- `AmaLS367/Qwen2.5-7B-Instruct-AmaFloat`
- `AmaLS367/Qwen3-8B-AmaFloat`
- `AmaLS367/Qwen3.5-9B-AmaFloat`
- `AmaLS367/SenseNova-Loop-9B-AmaFloat` (AmaFloat 0.3.0 gerekir)
- `AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat` (CUDA ile kaynaktan derlenmiş AmaFloat 0.3.0 gerekir)
- `AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat` (yaklaşık 38 GB VRAM)
- `AmaLS367/Qwen4-35B-A3B-AmaFloat` (MoE, 76 GB: VRAM'e sığmayan uzmanlar ana makine RAM'inden çalışır)

`--hz` ile ağırlıklar BF16 boyutlarının yaklaşık 2/3'ünü, yani milyar parametre başına kabaca 1.35 GB VRAM tutar. KV önbelleği ve arabellekler için yaklaşık 1 GB daha bırak. Qwen4-35B-A3B istisnadır: tüm uzmanlar ana makine RAM'indeyken 4129 MiB VRAM ve CUDA bağlamı kadar yer tutar, sığmayan uzmanlar ana makine RAM'inde durur (en çok 44920 MiB, bkz. [model-benchmarks.md](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram)).

**Seçenek B: modeli kendin sıkıştır.** Özgün BF16 modeli indir, sonra ağırlıklarını sıkıştır:

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir models/qwen3.5-0.8B
./target/release/amafloat compress models/qwen3.5-0.8B models/qwen3.5-0.8B-amaf
# Optional bit-exact check, one shard at a time:
./target/release/amafloat verify models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors \
    models/qwen3.5-0.8B-amaf/model.safetensors-00001-of-00001.amaf
```

Bir klasör, her `.safetensors` dosyası için bir tane olmak üzere `.amaf` parçalarından oluşan bir klasöre sıkıştırılır. Özgün klasörü sakla: sunucu `config.json`, `tokenizer.json` ve sohbet şablonunu oradan okur.

**Desteklenen mimariler:** Qwen3.5, SenseNova-Loop, Qwen4 MoE, Dory 2.0 (yalnızca CUDA), Muse Glimmer 1.5 ve Llama benzeri modeller (Llama, Mistral, Qwen2/2.5, Qwen3, K2 Horizon, Phi-3 / Phi-3.5 / Phi-4-mini, LFM3, Gemma 4, Nanbeige 4.3). Ağırlıklar BF16 olmalıdır.

<a id="4-start-the-server"></a>

## 🚀 4. Sunucuyu başlatma

```bash
# Option A (the downloaded directory has both the .amaf files and the config)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat \
    --weights models/Qwen3.5-0.8B-AmaFloat --hz

# Option B (config from the original directory, weights from the compressed one)
./target/release/amafloat-serve --model models/qwen3.5-0.8B \
    --weights models/qwen3.5-0.8B-amaf --hz
```

Hazır olduğunda şunu yazdırır:

```
megakernel: 32 blocks, 121 ops, context 8192
load: 4.73s
chat template: tokenizer_config.json
listening on http://127.0.0.1:8080/v1
```

Sunucu artık `http://127.0.0.1:8080/v1` adresinde. Her istek için prefill ve kod çözme hızını içeren bir satır yazdırır.

<a id="options"></a>

### Seçenekler

| Seçenek | Varsayılan | Anlamı |
| :--- | :--- | :--- |
| `--model <dir>` | zorunlu | `config.json`, `tokenizer.json` ve tokenizer yapılandırmasını içeren klasör |
| `--weights <path>...` | modelin `*.safetensors` dosyaları | `.amaf` dosyaları ya da `.amaf` parçalarından oluşan bir klasör |
| `--hz` | kapalı | Ağırlıkları VRAM'de sıkıştırılmış tut (önerilir). Bu olmadan ağırlıklar VRAM'de BF16'dır |
| `--kvz` | kapalı | Llama benzeri modeller, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer ve Qwen4'te kayıpsız sıkıştırılmış KV önbelleği (`~0.77–0.81×` KV VRAM'i); Dory 2.0'da değil |
| `--spec` | kapalı | İstemden arama taslaklarıyla spekülatif çözme; açgözlü ve örneklemeli istekler, yapılandırılmış çıktı ve logprobs için (CUDA megakernel; yalnızca attention'lı Llama benzeri modeller ve `--kvz`'siz Qwen4 için Vulkan; aynı seed ile onsuz çıktının aynısı) |
| `--mtp` | kapalı | Yalnızca Qwen3.5 ve SenseNova-Loop (CUDA megakernel'i, `--spec`'i içerir, `--kvz` ile değil): `mtp.*` başlığıyla taslak |
| `--dflash <dir>` | kapalı | Nanbeige 4.3 gibi Llama benzeri hedefler ve tek GPU'da Muse Glimmer / Qwen4 için DFlash 2 taslak modeli (`config.json` + `.amaf` ya da `.safetensors`) (CUDA megakernel'i ya da Vulkan, `--spec`'i içerir, `--kvz` / `--mtp` ile değil) |
| `--assistant <dir>` | kapalı | İlgili Gemma 4 için taslak modeli olarak Google'ın Gemma 4 asistanı (`google/gemma-4-E2B-it-assistant` / `-E4B-`) (tek GPU'da CUDA megakernel, `--spec` içerir, `--kvz` / `--bit-split` / `--parallel` ile olmaz) |
| `--backend <api>` | `cuda` (derlendiyse), yoksa `metal` / `vulkan` | GPU arka ucu: `cuda`, `vulkan`, `metal` ya da [`opengl`](older-gpus.md#opengl) (Linux, çok eski GPU'lar) |
| `--device <n>` | ilk harici GPU | Vulkan aygıt indisi (`gpu-bench list` sırasıyla ya da `AMAF_VK_DEVICE`) |
| `--engine <name>` | `fast` | `fast`, `candle` (`--cpu` ile CPU referansı) ya da `mock` ([GPU'suz istemci denemesi](#mock-engine)) |
| `--ctx <n>` | 4096 | Llama benzeri ve Qwen4 modelleri için bağlam uzunluğu (KV önbelleği). Qwen3.5 her zaman 8192 kullanır |
| `--host <addr>` | `127.0.0.1` | Dinlenecek adres; tüm arayüzler için `0.0.0.0` |
| `--port <n>` | `8080` | Port |
| `--alias <name>` | klasör adı | `/v1/models`'in bildirdiği model kimliği |
| `--api-key <key>` | yok | `Authorization: Bearer <key>` (ya da `x-api-key: <key>`) iste. Birden çok anahtar kabul etmek için yinele ya da virgülle ayır; `AMAFLOAT_API_KEY` de çalışır |
| `--cors-origin <url>` | her kaynak | CORS'un izin verdiği tarayıcı kaynakları, ör. `http://localhost:3000`; birden çoğu için yinele |
| `--parallel <n>` | 1 | Aynı anda üretilen istekler (1–4), bkz. [İstekler nasıl işlenir](#conversation-cache). Her birinin VRAM'de `--ctx` token'lık kendi KV önbelleği vardır |
| `--max-queue <n>` | 64 | Modeli bekleyen istekler bu sayıyı aşarsa fazlası `Retry-After` ile `503` alır (0: sınırsız) |
| `--rate-limit <n>` | kapalı | İstemci IP'si başına dakikadaki istek; fazlası `Retry-After` ile `429` alır. `/health` ve `/metrics` muaftır |
| `--no-access-log` | kapalı | Her HTTP isteği için bir satır (istemci, yöntem, yol, durum, süre) yazdırmayı bırak |
| `--config <file>` | yok | Seçenekleri bir TOML ya da JSON dosyasından oku ([aşağıda](#config-file)) |
| `--chat-template-kwargs <json>` | `{}` | Sohbet şablonunun varsayılan değişkenleri, ör. `'{"enable_thinking": true}'` |
| `--reasoning-format <fmt>` | `deepseek` | `deepseek`: düşünme `reasoning_content`'e gider; `none`: `content` içinde kalır |
| `--cache-slots <n>` | 8 | Ana makine RAM'inde tutulan önceki konuşmalar ([Konuşma önbelleği](#conversation-cache)); 0 kapatır |
| `--cache-ram <MiB>` | 4096 | Bu konuşmalar için ana makine RAM'i |
| `--cachez` | kapalı | Onları kayıpsız olarak RAM'in yaklaşık ⅔'üne sıkıştır ([Konuşma önbelleği](#conversation-cache)) |
| `--gpus <ids>` | tek GPU | CUDA: katmanları birkaç GPU'ya böl, ör. `0,1`; `--gpu-layers 10,18` GPU başına katmanları belirler ([ayrıntılar](cli.md#several-gpus)) |
| `--variant <name=path>` | yok | LFM3, CUDA: modelin düzenlenmiş kopyalarını yanında sun ([Model varyantları](#model-variants)) |
| `--offload [N]` | kapalı | Yoğun modeller, CUDA: son N katman ana makine RAM'inde; sayı verilmezse VRAM'e sığmayanların hepsi ([ayrıntılar](cli.md#models-larger-than-vram)) |
| `--offload-mode <mode>` | `pcie` | `pcie`: GPU onları PCIe üzerinden okur; `cpu` / `cpu-hz`: CPU, BF16 / sıkıştırılmış ağırlıklarla hesaplar |
| `--bit-split [MODE]` | kapalı | Yoğun modeller (Qwen4 MoE değil), CUDA: BF16 ağırlıkların yaklaşık 44 %'ü VRAM'de (`grid` ile 34 %), diğer bitler ana makine RAM'inde, BF16 ile aynı yanıtlar. `--hz` ya da `--spec` ile değil ([ayrıntılar](cli.md#half-the-vram-for-the-weights---bit-split)) |
| `--expert-vram <MiB>` | boş VRAM | Yalnızca Qwen4: yönlendirilen uzmanlar için VRAM; gerisi ana makine RAM'inde kalır |
| `--expert-cache` | kapalı | Yalnızca Qwen4: en çok kullanılan uzmanlar uzman VRAM'ine geçer (24 GB bütçede ×2.6 kod çözme). CUDA'da her uzman bir kez, VRAM'de ya da ana makine RAM'inde tutulur; Vulkan / Metal'de ana makine RAM'i hepsini tutar |
| `--reserve <MiB>` | 1024 | Yalnızca Qwen4: uzmanlar yerleştirilirken boş bırakılacak VRAM |
| `--kv-host` | kapalı | Yalnızca Qwen4: KV önbelleği ana makine RAM'inde (uzun bağlamlar) |

<a id="model-variants"></a>

### Model varyantları

`--variant NAME=PATH` (yinelenebilir) modelin düzenlenmiş kopyalarını yanında sunar. `PATH`; bir delta `.amaf` (`amafloat compress --base`), sıradan ağırlıklar (`.amaf` / `.safetensors`) ya da bunları içeren bir klasördür. Temel modeldekilerle aynı tensörler VRAM'de paylaşılır.

```bash
amafloat-serve --model models/lfm3-1.7b --hz --variant heretic=heretic.amaf
```

`model` alanı `heretic` olan istek o ağırlıkları çalıştırır; başka her ad temel modeli çalıştırır. `/v1/models` ve `/api/tags` ikisini de listeler. Geçiş onlarca milisaniye sürer ve her modelin konuşma önbelleğinde kendi kayıtları vardır. Yalnızca CUDA megakernel'inde LFM3; `--parallel`, `--spec`, `--kvz`, `--mtp`, `--dflash` ya da `--gpus` ile değil.

<a id="config-file"></a>

### Yapılandırma dosyası

Her seçenek bir TOML (ya da `.json`) dosyasından da gelebilir: anahtarlar seçeneklerin uzun adlarıdır, listeler seçeneği yineler. Komut satırındaki seçenekler dosyaya üstün gelir.

```toml
# serve.toml
model = "models/qwen3.5-0.8B"
weights = ["qwen.amaf"]
hz = true
host = "0.0.0.0"
port = 8080
api_key = ["key-for-studio", "key-for-webui"]
rate_limit = 120
chat_template_kwargs = { enable_thinking = true }
```

```bash
./target/release/amafloat-serve --config serve.toml
./target/release/amafloat-serve --config serve.toml --port 8081   # same, another port
```

### Durdurma

`Ctrl-C` ya da `SIGTERM` (`systemctl stop`, `docker stop`) yeni bağlantı kabulünü durdurur ve akışlar dahil süren isteklerin bitmesine izin verir; ikinci bir `Ctrl-C` hemen çıkar.

### Örnekler

```bash
# Qwen3 8B with a 16k context
./target/release/amafloat-serve --model models/Qwen3-8B-AmaFloat --weights models/Qwen3-8B-AmaFloat \
    --hz --ctx 16384

# Thinking on by default (Qwen3, Qwen3.5)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat --weights models/Qwen3.5-0.8B-AmaFloat \
    --hz --chat-template-kwargs '{"enable_thinking": true}'

# Qwen4 MoE larger than VRAM: the experts that do not fit stay in host RAM
./target/release/amafloat-serve --model models/Qwen4-35B-A3B-AmaFloat --weights models/Qwen4-35B-A3B-AmaFloat \
    --hz --ctx 32768
```

<a id="5-check-that-it-works"></a>

## ✅ 5. Çalıştığını denetleme

```bash
curl http://127.0.0.1:8080/health
# {"status":"ok"}

curl http://127.0.0.1:8080/v1/models

curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "temperature": 0
}'
```

Yanıtı token token almak için `"stream": true` ekle (Server-Sent Events).

<a id="6-connect-unsloth-studio"></a>

## 🦥 6. Unsloth Studio'yu bağlama

Linux'ta Unsloth Studio 2026.12.5 ile denendi.

**1. Studio'yu kur ve başlat.** Ayrıntılar için [Unsloth belgelerine](https://unsloth.ai/docs/get-started/install/linux) bak.

```bash
curl -fsSL https://unsloth.ai/install.sh | sh
unsloth studio -p 8888
```

Studio'yu yalnızca AmaFloat ile sohbet için kullanacaksan birkaç GB'lık PyTorch'u atlayabilirsin: `curl -fsSL https://unsloth.ai/install.sh | UNSLOTH_NO_TORCH=1 sh`. O zaman Studio'da eğitim kullanılamaz.

`http://127.0.0.1:8888` adresini aç ve ilk açılışta bir parola oluştur.

**2. `amafloat-serve`'ü başlat**, [4. bölümdeki](#4-start-the-server) gibi, 8080 portunda (ya da Studio'nunki dışında herhangi bir portta).

**3. Bağlantıyı ekle.**

1. Studio'da **Settings** (sol alttaki dişli simgesi) → **Connections** bölümünü aç.
2. **Add a connection** altında **Custom**'ı seç.
3. Doldur:
   - **Connection name**: `AmaFloat` (herhangi bir ad).
   - **API type**: `OpenAI Chat Completions` (varsayılan).
   - **Base URL**: `http://127.0.0.1:8080/v1`.
   - **API key**: sunucuyu `--api-key` ile başlatmadıysan boş bırak.
4. **Load available models**'a tıkla. Studio `/v1/models`'i okur ve modeli işaretler.
5. **Add connection**'a tıkla. Bağlantı **Connected** olarak görünür.

**4. Sohbet et.** Settings'i kapat, mesaj kutusundaki model seçiciye (**Select model**) tıkla, **AmaFloat** sekmesini aç ve modeli seç. Studio'nun örnekleme ayarları (temperature, top-p, top-k, min-p, cezalar, en çok token) sunucuya iletilir.

Studio'nun **Search** ve **Tools** düğmeleri araç çağrılarını kullanır; sunucu bunu Qwen, Gemma 4 ve Muse Glimmer modellerinde destekler (bkz. [Araç çağrıları](#tool-calls)).

<a id="7-other-clients"></a>

## 🔌 7. Diğer istemciler

OpenAI uyumlu her istemci için şu ayarları kullan:

| Ayar | Değer |
| :--- | :--- |
| Temel URL | `http://127.0.0.1:8080/v1` |
| API anahtarı | `--api-key`'deki anahtar; `--api-key` yoksa herhangi bir metin (yok sayılır) |
| Model | `/v1/models`'teki kimlik (klasör adı ya da `--alias`) |

**Denenen istemciler.** Aşağıdaki her istemciyi 2026-12-09 tarihinde Qwen3.5-0.8B ve burada verilen adımlarla `amafloat-serve` üzerinde denedik:

| İstemci | Sürüm | Ne denetlendi |
| :--- | :--- | :--- |
| Unsloth Studio | 2026.12.5 | Bağlantı testi, model listesi, geçmişli sohbet, akış |
| Open WebUI | 0.14.0 (Docker) | API anahtarıyla bağlantı denetimi, sohbet, akış, sohbet başlıkları ve devam soruları |
| SillyTavern | 1.19.1 | Bağlantı, model listesi, sohbet, akış |
| LibreChat | 0.8.9 (Docker) | Özel uç nokta, model listesi, sohbet, sohbet başlıkları |
| Continue | CLI 1.5.47 | Arayüzsüz (headless) kipte yanıt (`cn -p`) |
| `openai` (Python) | 3.66.0 | `models.list`, sohbet, akış |
| LangChain (`langchain-openai`) | 1.8.8 | `invoke`, `stream` |

OpenAI uyumlu diğer istemciler de aynı ayarlarla çalışmalı, ama onları denemedik.

### Python (`openai` paketi)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
model = client.models.list().data[0].id

stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Write a haiku about rivers."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### LangChain

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none", model="qwen3.5-0.8B")
print(llm.invoke("What is the capital of Italy?").content)
for chunk in llm.stream("Count from 1 to 5."):
    print(chunk.content, end="", flush=True)
```

<a id="open-webui"></a>

### Open WebUI

Open WebUI genellikle Docker'da çalışır. Konteynerin içinde `127.0.0.1` konteynerin kendisidir, bu yüzden konteynerin ana makinedeki sunucuya ulaşacak bir yola ihtiyacı vardır.

**Linux (denendi):** konteyneri ana makinenin ağında çalıştır. O zaman `127.0.0.1` ana makinedir ve sunucu yalnızca `127.0.0.1` üzerinde dinlemeyi sürdürebilir. 8080'i `amafloat-serve` kullandığı için Open WebUI'nin kendi portu 3000'e taşınır:

```bash
docker run -d --name open-webui --network host -e PORT=3000 \
    -v open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main
```

`http://127.0.0.1:3000` adresini aç, sonra:

1. **Settings** → **Connections** bölümünü aç (yönetici bölümünde).
2. **+** (**Add Connection**) → **OpenAI-Compatible (Chat Completions)** seçeneğine tıkla.
3. **URL**'yi `http://127.0.0.1:8080/v1` yap. **Auth**'u **Bearer**'da bırak ve API anahtarını gir (sunucu `--api-key` olmadan çalışıyorsa herhangi bir metin).
4. **Verify Connection**'a tıkla. Open WebUI "Server connection verified" gösterir.
5. **Save**'e tıkla. Model, yeni bir sohbetin model seçicisinde görünür.

**macOS ve Windows (Docker Desktop):** Open WebUI'nin alışılmış `-p 3000:8080` ayarını koru ve URL olarak `http://host.docker.internal:8080/v1` kullan. Linux'ta bu, `--add-host=host.docker.internal:host-gateway` ve `--host 0.0.0.0` ile çalışan sunucuyla da olur; yeter ki bir güvenlik duvarı Docker köprüsünü engellemesin. `ufw` bunu varsayılan olarak engeller. O durumda bağlantı denetimi zaman aşımına uğrar, bu yüzden yukarıdaki gibi `--network host` kullan.

### SillyTavern

1. Fiş simgesine (**API Connections**) tıkla.
2. **API**: **Chat Completion**.
3. **Chat Completion Source**: **Custom (OpenAI-compatible)**.
4. **Custom Endpoint (Base URL)**: `http://127.0.0.1:8080/v1`. Sunucu API anahtarı kullanıyorsa **Custom API Key** altına ekle.
5. **Connect**'e tıkla. Durum **Valid** olur ve model **Available Models** altında görünür.

SillyTavern, konuşmanın ortasında sistem mesajları gönderir. Qwen3.5'inki dahil bazı sohbet şablonları sistem mesajını yalnızca başta kabul eder. Şablon mesajları reddederse sunucu onları şablonun kabul ettiği yerlere taşır ve istemi yeniden oluşturur (bkz. [9. bölüm](#9-api-reference)).

### LibreChat

`librechat.yaml`'a özel bir uç nokta ekle:

```yaml
endpoints:
  custom:
    - name: 'AmaFloat'
      apiKey: 'none'          # or the key from --api-key
      baseURL: 'http://127.0.0.1:8080/v1'
      models:
        default: ['qwen3.5-0.8B']
        fetch: true           # read the model list from /v1/models
      titleConvo: true
      titleModel: 'current_model'
```

LibreChat'i yeniden başlat, sonra model menüsünde **AmaFloat** → modeli seç.

LibreChat'in Docker kurulumu API'yi bir konteynerde çalıştırır, bu yüzden `127.0.0.1` için Open WebUI'dekiyle aynı sorun vardır. Linux'ta, `api` hizmeti ana makine ağındayken şu `docker-compose.override.yml` ile denedik:

```yaml
services:
  api:
    network_mode: host
    ports: !reset []
    extra_hosts: !reset []
    environment:
      - MONGO_URI=mongodb://127.0.0.1:27017/LibreChat
      - MEILI_HOST=http://127.0.0.1:7700
    volumes:
      - type: bind
        source: ./librechat.yaml
        target: /app/librechat.yaml
  mongodb:
    ports: ["127.0.0.1:27017:27017"]
  meilisearch:
    ports: ["127.0.0.1:7700:7700"]
```

Docker Desktop'ta bunun yerine `baseURL: 'http://host.docker.internal:8080/v1'` kullan.

### Continue

Modeli Continue'nun `config.yaml` dosyasına (`~/.continue/config.yaml`) yaz:

```yaml
name: amafloat
version: 0.0.1
schema: v1
models:
  - name: AmaFloat
    provider: openai
    model: qwen3.5-0.8B
    apiBase: http://127.0.0.1:8080/v1
    apiKey: none
    roles: [chat, edit, apply]
```

Continue CLI (`cn -p "..." --config config.yaml`) ile denendi. VS Code ve JetBrains eklentileri aynı `config.yaml`'ı okur, ama onları denemedik. Ajan kipinde model, [Araç çağrıları](#tool-calls) bölümünde listelenenlerden biriyse araç çağırabilir.

<a id="8-access-from-another-machine"></a>

## 🌐 8. Başka bir makineden erişim

Sunucu varsayılan olarak yalnızca aynı makineden gelen bağlantıları kabul eder. İki seçeneğin var:

- **SSH tüneli** (önerilir): istemci makinede `ssh -N -L 8080:127.0.0.1:8080 user@gpu-host` çalıştır ve orada `http://127.0.0.1:8080/v1` kullan.
- **Ağda dinleme:** `--host 0.0.0.0 --api-key <secret>`, sonra o anahtarla `http://<gpu-host>:8080/v1`. Sunucu düz HTTP konuşur. Yalnızca güvenilir bir ağda kullan ya da önüne bir TLS ters vekil sunucu koy.

<a id="9-api-reference"></a>

## 📖 9. API başvurusu

| Yöntem | Yol | Açıklama |
| :--- | :--- | :--- |
| `GET` | `/health` | Model yüklenince `{"status":"ok"}` |
| `GET` | `/v1/models` | Model ve `--variant` kopyaları; `meta.n_ctx` bağlam uzunluğudur |
| `POST` | `/v1/chat/completions` | Sohbet; SSE için `stream` |
| `POST` | `/v1/completions` | Ham metin tamamlama; SSE için `stream` |
| `POST` | `/v1/audio/speech` | Model bir konuşma modeliyse metinden sese ([belgeler](speech.md)) |
| `POST` | `/apply-template` | `{"prompt": ...}` döndürür: modelin göreceği sohbet istemi |
| `POST` | `/tokenize` | `{"content": ..., "with_pieces": bool}` → `{"tokens": [...]}` |
| `POST` | `/detokenize` | `{"tokens": [...]}` → `{"content": ...}` |
| `GET` | `/metrics` | Prometheus sayaçları: istekler, token'lar, süre, kuyruk, önbellek |
| `POST` | `/v1/messages` | Anthropic Messages API'si ([aşağıda](#anthropic-api)) |
| `POST` | `/v1/messages/count_tokens` | Anthropic: istem uzunluğu |
| `GET` / `POST` | `/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `/api/chat`, `/api/generate` | Ollama API'si ([aşağıda](#ollama-api)) |

**Desteklenen istek alanları (OpenAI):** `messages`, `prompt`, `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `stop` (bir dize ya da liste), `stream`, `stream_options.include_usage`, `chat_template_kwargs`, `tools`, `tool_choice`, `response_format`, `n` (en çok 16), `logprobs`, `top_logprobs` (en çok 20), `logit_bias`, `echo` (`/v1/completions`) ve OpenAI dışı iki alan: `json_schema` (llama.cpp'deki gibi bir şema) ve `grammar` (llguidance lehçesinde bir [Lark grameri](https://github.com/guidance-ai/llguidance/blob/main/docs/syntax.md)). Diğer alanlar yok sayılır.

- **`n`:** seçenekler `seed`, `seed + 1`, ... seed'leriyle art arda üretilir. İstem bir kez işlenir.
- **`logprobs`:** modelin kendi dağılımının log olasılıkları (örnekleme ayarları, `logit_bias` ve kısıtlardan önce). `/v1/completions`, eski API'deki gibi `logprobs: <k>` alır.
- **`echo`** (`/v1/completions`): metin istemle başlar. `logprobs` ile istemin token'ları da log olasılıkları alır (ilki `null`), `max_tokens: 0` ise yalnızca bunları döndürür: bir perplexity puanlayıcı. İstem o zaman `amafloat-run --ppl` gibi boş bir önbellekten token token verilir, bu yüzden ikisi aynı perplexity'yi verir (Qwen3-0.6B `--hz`, WikiText-2 `wiki.test.raw`, 1023 token: iki yolla da `12.5496`).
- **`logit_bias`:** `{"<token id>": bias}`, logitlere eklenir; `-100` bir token'ı yasaklar. Kimlikleri `/tokenize` verir.

- **Örnekleme varsayılanları** modelin `generation_config.json` dosyasından gelir. `temperature: 0` açgözlü kod çözmedir.
- **`max_tokens`** varsayılan olarak sohbette bağlamın kalanı, `/v1/completions`'ta ise 16'dır (OpenAI API'sindeki gibi).
- **Sohbet şablonu:** modelin kendi Jinja şablonu (`chat_template.jinja` ya da `tokenizer_config.json` içindeki `chat_template`), `transformers`'ın işlediği gibi işlenir. Şablonu olmayan modeller, özel token'larına göre ChatML ya da Llama 3 alır.
- **Düşünen modeller** (Qwen3, Qwen3.5, Qwen4) şablonlarının varsayılanını izler: düşünme Qwen3.5'te kapalı, Qwen3'te açıktır. İstek başına `"chat_template_kwargs": {"enable_thinking": true}` ile aç ya da kapat. Sunucu `--reasoning-format none` ile çalışmıyorsa düşünme metni `content`'ten ayrı olarak `reasoning_content` içinde döner.
- **Mesaj içeriği** bir dize ya da `{"type": "text"}` parçalarından oluşan bir liste olabilir. `developer` rolü `system` sayılır.
- **Katı şablonlar:** sohbet şablonu mesajları reddederse sunucu onları yeniden düzenler ve istemi yeniden oluşturur. Baştaki sistem mesajları tek mesaj olur, sonraki sistem mesajları kullanıcı mesajına dönüşür ve aynı rolün art arda gelen mesajları birleştirilir. Hiç kullanıcı mesajı kalmazsa sistem mesajı kullanıcı mesajı olur. İstek, ancak bu da başarısız olursa şablonun hatasını (400) alır.
- **`finish_reason`**; `stop` (dizinin sonu, bir durdurma dizesi ya da gramerin sonu), `length` (`max_tokens` ya da bağlam doldu) ya da `tool_calls` olur.
- **Hatalar** OpenAI biçimini kullanır: `{"error": {"message": ..., "type": "invalid_request_error", "code": 400}}`.

<a id="tool-calls"></a>

### 🧰 Araç çağrıları

`tools` içeren bir istekte araçlar, modelin sohbet şablonuyla isteme yazılır. Model bir araç çağırdığında yanıtta OpenAI biçiminde `tool_calls` ve `finish_reason: "tool_calls"` bulunur. Sonucu, OpenAI API'sinde olduğu gibi bir `tool` mesajı olarak geri gönder.

| Çağrı biçimi | Modeller |
| :--- | :--- |
| `<tool_call>{"name": ..., "arguments": ...}</tool_call>` | Qwen2.5, Qwen3 |
| `<tool_call><function=...><parameter=...>` | Qwen3.5, Qwen4 |
| `<\|tool_call>call:name{...}<tool_call\|>` | Gemma 4 |
| `<atem:function_calls><atem:invoke name="...">` | Muse Glimmer 1.5 |

- **Akış:** çağrıdan önceki metin her zamanki gibi akar. Çağrının kendisi, model onu bitirince `arguments` dizesinin tamamıyla tek parça hâlinde gelir.
- **`tool_choice`:** `"auto"` (varsayılan) kararı modele bırakır; bozuk bir çağrı o zaman düz `content` olarak döner. `"required"` ya da `{"type": "function", "function": {"name": ...}}` bir gramerle yanıtın çağrı olmasını sağlar: JSON biçiminde argümanlar aracın şemasına uyar; diğer biçimlerde gramer işlev adını ve çağrının yapısını sabitler, argüman türlerini değil. `"none"` araçları istemin dışında bırakır.
- Diğer modeller (SmolLM2, sohbet şablonu olmayan LFM3, ...) araçları yalnızca şablonları destekliyorsa istemde alır ve çağrıları metin olarak döner.

> [!TIP]
> Qwen3-0.6B, Qwen3.5-0.8B ve Gemma 4 E2B ile denendi: bir çağrı, araç sonucu, ardından son yanıt; akışlı ve akışsız.

<a id="structured-output"></a>

### 🧩 Yapılandırılmış çıktı

`response_format`, yanıtı geçerli JSON yapar:

```json
{"response_format": {"type": "json_object"}}
{"response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {
  "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
  "required": ["name", "age"]}}}}
```

Sunucu, şemanın izin vermediği her token'ı maskeler ([llguidance](https://github.com/guidance-ai/llguidance)). Düşünen bir model önce düşünür; kısıt `</think>`'ten sonra başlar. Aynısı `/v1/completions`, Ollama'nın `format` alanı ve `grammar` alanıyla da çalışır.

> [!TIP]
> Alanları modele istemde de söyle. Maske yalnızca token eler: şemanın yasakladığı bir alanı eklemek isteyen model, kalanlar arasından seçmeyi sürdürür (örneğin bir sayıya daha çok basamak).

<a id="ollama-api"></a>

### 🦙 Ollama API'si

Yalnızca Ollama konuşan istemciler `http://127.0.0.1:8080` adresine bağlanır (`/v1` olmadan). `/api/chat` ve `/api/generate`, Ollama'daki gibi varsayılan olarak NDJSON akıtır; `"stream": false` tek bir nesne döndürür. Desteklenenler: `messages` (`tool_calls`, `tool_name`, `thinking` ile), `tools`, `format` (`"json"` ya da bir şema), `think`, `system`, `raw` ve `options` içinde: `temperature`, `top_p`, `top_k`, `min_p`, `num_predict`, `stop`, `seed`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`. `/api/tags`, `/api/ps` ve `/api/show` yüklü modeli anlatır. İsteğin `model` alanı yalnızca [`--variant`](#model-variants) ile önemlidir; başka her ad yüklü modeli çalıştırır.

```bash
curl http://127.0.0.1:8080/api/chat -d '{"model": "x", "stream": false,
  "messages": [{"role": "user", "content": "Hi!"}]}'
```

<a id="anthropic-api"></a>

### 🅰️ Anthropic API'si

`POST /v1/messages`, Anthropic Messages isteklerini alır: `system`, metin, `tool_use`, `tool_result` ve `thinking` bloklu `messages`, `tools` (`input_schema`), `tool_choice` (`auto`, `any`, `tool`, `none`), `thinking` (`enabled` / `disabled`: şablonun `enable_thinking`'i), `max_tokens`, `stop_sequences`, `temperature`, `top_p`, `top_k`, `stream`. Akış, alışılmış olayları gönderir (`message_start`, `content_block_*`, `message_delta`, `message_stop`). API anahtarı `x-api-key` içinde gider. Düşünme blokları boş bir `signature` taşır.

```python
import anthropic
client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="none")
msg = client.messages.create(model="x", max_tokens=512,
                             messages=[{"role": "user", "content": "Hi!"}])
```

<a id="conversation-cache"></a>

### İstekler nasıl işlenir

- **Birer birer ya da en çok dördü birlikte (`--parallel <n>`).** Varsayılan olarak tek bir model örneği istekleri sırayla karşılar, diğerleri kuyrukta bekler. `--parallel 4` ile en çok dördü birlikte üretilir: bir adım ağırlıkları bir kez okur (`--hz` ile çözer) ve her isteğe sonraki token'ını verir. Bir adımın logitleri, isteğin tek başına alacaklarıyla bit düzeyinde aynıdır, bu yüzden açgözlü yanıtlar komşulara bağlı değildir. (İstemin kendi sonuçları son bitlerde farklı olabilir, aşağıdaki *İstem hızı* bölümüne bak.) İstemler adımlar arasında parça parça işlenir: uzun bir istem diğer istekleri yavaşlatır ama durdurmaz. Tek başına olan istek, `--spec` ile de tam hızda çalışır. Bedeli VRAM'dir: her biri `--ctx` token'lık `n` KV önbelleği (ayrıca Qwen3.5, Qwen4, Dory 2.0 ve LFM3'ün DeltaNet ve konvolüsyon durumları). Tek GPU'da CUDA megakernel: her model; ya da `--backend vulkan`: o motorun çalıştırdığı her model. `--mtp`, `--dflash`, `--assistant` ya da `--gpus` ile olmaz. Metal'de de çalışır ama henüz kazanç yok: çekirdekleri ağırlıkları istek başına bir kez okuyor. Qwen4 ve `--parallel` ile `--kvz` Metal'de doğrulanmadı.
  - 🗜️ **`--kvz`:** tüm isteklerin önbellekleri tek bir taşma havuzunu paylaşır; biten bir isteğin orada bıraktıkları, yuvası yeniden kullanıldığında atılır.
  - 🪓 **`--bit-split`** (CUDA): isteklerin taslakları birlikte denetlenir, böylece kesin ağırlıklar hepsi için PCIe'den bir kez geçer. Açgözlü yanıtlar tek başına `--bit-split` ile aynıdır. Tek isteğin taslakları zaten bir denetimi paylaştığından kazanç küçüktür: Qwen3-0.6B'de `grid` ile altı kısa istek 6.7 yerine 6.4 sn sürdü (RTX 3050).
  - 🧩 **Qwen4 MoE:** yoğun matrisler adım başına bir kez, yönlendirilen uzmanlar istek başına bir kez okunur. `--expert-cache` tüm isteklere hizmet eder; `--kv-host` ile hepsinin KV önbellekleri host RAM'dedir. Otomatik uzman yerleşimi ek önbellekler için yer bırakır.

  RTX 3050 Laptop, tek istek için bir adım ile iki ve dört istek için bir adım (medyan ms; CUDA'da 600, Vulkan'da 200 token'lık istemler) ve toplam hızlanma:

  | CUDA | 1 istek | 2 istek | 4 istek | Toplam tok/s, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 8.24 | 9.36 | 11.55 | ×1.8 / ×2.9 |
  | Qwen3-0.6B `--hz` | 7.05 | 8.80 | 13.64 | ×1.6 / ×2.1 |
  | Qwen3.5-0.8B BF16 | 10.05 | 11.00 | 13.76 | ×1.8 / ×2.9 |
  | Qwen3.5-0.8B `--hz` | 8.37 | 10.15 | 14.53 | ×1.6 / ×2.3 |
  | LFM3-1.7B BF16 | 21.31 | 22.00 | 24.88 | ×1.9 / ×3.4 |
  | LFM3-1.7B `--hz` | 17.19 | 20.45 | 27.43 | ×1.7 / ×2.5 |
  | SmolLM2-360M `--hz` | 5.15 | 6.52 | 9.64 | ×1.6 / ×2.1 |
  | Gemma 4 E2B `--hz` | 24.83 | 36.60 | 47.51 | ×1.4 / ×2.1 |

  | Vulkan | 1 istek | 2 istek | 4 istek | Toplam tok/s, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 9.75 | 12.87 | 15.00 | ×1.5 / ×2.6 |
  | Qwen3-0.6B `--hz` | 9.00 | 12.40 | 14.92 | ×1.5 / ×2.4 |
  | Qwen3.5-0.8B BF16 | 11.63 | 14.71 | 16.84 | ×1.6 / ×2.8 |
  | Qwen3.5-0.8B `--hz` | 10.55 | 14.26 | 17.33 | ×1.5 / ×2.4 |
  | LFM3-1.7B `--hz` | 20.80 | 25.50 | 37.31 | ×1.6 / ×2.2 |
  | Gemma 4 E2B `--hz` | 29.01 | 37.87 | 53.89 | ×1.5 / ×2.2 |

  **Sayılar nasıl okunur.** Bir ya da iki istek iki token'lık, üç ya da dört istek dört token'lık bir adım kullanır; yani üçüncü istek adımı uzatır, dördüncü neredeyse bedavadır. `--hz`, BF16'dan daha az kazanır: tek adımı zaten daha hızlıdır ve çözülen ağırlıkları her isteğin girdisiyle çarpmak, isteklerle birlikte büyüyen bir iştir.
- **Önek yeniden kullanımı.** Sunucu, işlediği token'ları saklar. Yeni bir istem yalnızca onlarla ortak olmayan bölümünü işler. Yalnızca dikkat kullanan modellerde (Llama benzeri, Qwen2/3, Gemma 4) her ortak önek sayılır; bu yüzden yeniden üretilen bir yanıt ya da `n`'in başka bir seçeneği tek token'lık prefill'e mal olur.
- **Konuşma önbelleği.** Sunucu başka bir konuşmaya geçerken model durumunu (kullanılan KV satırları, ayrıca DeltaNet ve evrişim durumları) ana makine RAM'ine kopyalar; en çok `--cache-slots` konuşma ve `--cache-ram` MiB, en uzun süredir kullanılmayan önce atılır. Bir konuşmaya dönmek, onu yeniden işlemek yerine durumunu geri kopyalar. Durumu geri gidemeyen Qwen3.5, Qwen4, LFM3 ve Dory 2.0 için, CUDA'da ise yaklaşık bir istem parçası geri gidebilen kayan pencereli dikkat modelleri (Gemma 4, Muse Glimmer) için ([KV halkaları](cli.md#kv-rings)) sunucu, durumu her konuşmanın sonunda, asistanın sırasından önce de kaydeder: sonraki tur, yeniden üretilen yanıt ve `n` hep oradan başlar, üstelik Qwen3.5'in şablonu önceki asistan turlarını yeniden yazsa bile. `--kvz` ile ve Qwen4'te `--expert-cache`, `--kv-host` ve `--gpus` ile çalışır.
- **Sıkıştırılmış konuşma önbelleği (`--cachez`).** Kaydedilen durumlar RAM'in yaklaşık ⅔'ünü tutar; aynı `--cache-ram` 1.5 kat konuşma barındırır ve geri yüklenen konuşma bit bit aynı sürer. Onları bir arka plan iş parçacığı sıkıştırır, bu yüzden kaydetmek isteğe `--cachez` olmadan olduğundan fazlasına mal olmaz; açma işlemi, 6 çekirdekli bir dizüstünde 1k–3k token'lık sohbetlerde geçişi 0.02–0.12 s uzatır. Sıkıştırma sürerken kod çözme 3 %'e kadar yavaşlar. Henüz sıkıştırılmamış en çok iki durum `--cache-ram`'e eklenir. `/metrics`, kullanılan RAM'i `amafloat_cache_bytes`, `--cachez` olmasaydı ne olacağını `amafloat_cache_raw_bytes` olarak gösterir. Sayılar: [README](README.md#cachez).
- **İstem hızı.** İstem, en çok 512 token'lık (`--hz` ile 1024) gruplar hâlinde GEMM olarak, kod çözmeden kat kat hızlı işlenir. Bir istemin sonuçlarının son bitleri, nasıl gruplara bölündüğüne bağlıdır: boyutlarını belirleyen boş VRAM'e ve istemin ne kadarının önbellekte olduğuna. Bu yüzden uzun bir açgözlü yanıt, farklı bir istek geçmişinden sonra `--parallel` olsun olmasın başka bir yola sapabilir.
- **İptal.** İstemci bağlantıyı keserse üretim durur.

<a id="mock-engine"></a>

### 🧪 GPU olmadan istemci denemek (`--engine mock`)

`--engine mock` ağırlık yüklemez ve GPU gerektirmez: model klasöründen yalnızca `config.json` ve `tokenizer.json` yeter. "Model", konuşmadaki son `<<reply>>...<</reply>>` metniyle (ya da `Hello from the mock model.`) token token yanıt verir; böylece bir istemci, ajan döngüsü ya da araç çağrısı gidiş dönüşü bilinen çıktılarla denenebilir. Geri kalan her şey gerçek sunucudur: sohbet şablonu, akış, düşünmenin ayrılması, araç çağrılarının ayrıştırılması, gramerler, konuşma önbelleği. `AMAF_MOCK_TOKEN_MS=50` her token'ı yavaşlatır.

```bash
./target/release/amafloat-serve --engine mock --model models/qwen3-0.6b --port 8080
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"<<reply>><think>2+2</think>It is 4.<</reply>>"}]}'
# "content": "It is 4.", "reasoning_content": "2+2"
```

[`scripts/test_serve.py`](../../../scripts/test_serve.py), sunucuyu bu şekilde resmî `openai`, `anthropic` ve `ollama` Python istemcilerine karşı çalıştırır (sohbet, akış, düşünme, araçlar, zorunlu araç seçimi, JSON şeması, logprob'lar, logit bias, `n`, durdurma, hatalar, önbellek, hız sınırı, kuyruk sınırı, düzgün kapanış, yapılandırma dosyası, CORS), yaklaşık 10 saniyede:

```bash
cargo build --release -p amafloat-engine --bin amafloat-serve
uv run scripts/test_serve.py            # -k <name> for one test, --model <dir> for another tokenizer
```

> [!TIP]
> Makinede CUDA toolkit yok mu? Sunucu onsuz da derlenir, yalnızca mock motoruyla (ve `--cpu` ile candle). CI, testleri her push'ta bu şekilde çalıştırır:
>
> ```bash
> cargo build --release -p amafloat-engine --no-default-features --bin amafloat-serve
> ```
>
> `AMAFLOAT_SERVE_BIN=<path>`, `test_serve.py`'yi başka bir derlemeye yönlendirir.

<a id="10-limitations"></a>

## ⚠️ 10. Sınırlamalar

- Araç çağrıları yalnızca [Araç çağrıları](#tool-calls) bölümünde listelenen biçimlerde.
- Yapılandırılmış çıktı, bayt düzeyinde ya da bayta geri düşen bir BPE tokenizer gerektirir (desteklenen her modelde vardır).
- Yalnızca metin: görüntü ya da ses yok.
- Aynı anda en fazla dört istek üretilir (`--parallel`); `--mtp`, `--dflash`, `--assistant`, `--gpus` ya da Qwen4 uzmanları SSD'den akıtılırken (`AMAF_Q4_SSD`) olmaz: o durumda istekler tek tek çalışır. Bir isteğin `n` seçeneği arka arkaya üretilir.
- İstem puanlama (`logprobs` ile `echo`), istem puanlanana kadar diğer istekleri bekletir.
- Spekülatif çözme, aynı anda tek istek üretildiği sürece açgözlü ve örneklemeli istekleri kapsar (temperature, cezalar, gramerler, logit bias, logprobs). Her token kesin logit'lerden örneklenir ve taslak yalnızca örneklenen token ise sayılır; böylece bir seed onunla da onsuz da aynı yanıtı verir. Temperature yükseldikçe daha az taslak tutar. CUDA megakernel'de `--spec` / `--mtp` / `--dflash`; Vulkan'da da `--spec` / `--dflash` (yalnızca attention'lı Llama benzeri modeller, `--dflash` için Muse Glimmer ve Qwen4; `--kvz` olmadan; RTX 3050'de 4 token'lık doğrulama yaklaşık 1.4–1.5 adıma mal olur). `--dflash` ile, RAM önbelleğinden geri yüklenen bir konuşma (geri saramayan motorlarda) bir sonraki yeni konuşmaya kadar taslaksız çözülür.
- Metal (`--backend metal`), CPU emülasyonunda ve `aarch64-apple-darwin` derlemelerinde doğrulandı, Apple Silicon donanımında henüz ayarlanmadı. `--engine candle --cpu` CPU'da çalışır ama yavaş bir referans uygulamadır.

<a id="11-troubleshooting"></a>

## 🛠️ 11. Sorun giderme

| Belirti | Neden ve çözüm |
| :--- | :--- |
| `bind 127.0.0.1:8080` hatası | Port kullanımda (başka bir llama-server, Jupyter, ...). `--port 8081` kullan |
| Yükleme sırasında `out of memory` | Ağırlıklar VRAM'e sığmıyor. `--hz`, daha küçük bir `--ctx` ya da daha küçük bir model kullan. Qwen4 için `--expert-vram`'i düşür |
| `prompt has N tokens; the context is M` | Konuşma bağlamdan uzun. `--ctx`'i artır (Llama benzeri ve Qwen4) ya da yeni bir sohbet başlat |
| Studio: "No /models endpoint at this URL" | Temel URL `/v1` ile bitmelidir, ör. `http://127.0.0.1:8080/v1` |
| Docker'daki bir istemci bağlanamıyor ya da bağlantı denetimi zaman aşımına uğruyor | Konteynerin içinde `127.0.0.1` konteynerdir. Linux'ta `--network host` ile çalıştır; Docker Desktop'ta `host.docker.internal` kullan. Bkz. [Open WebUI](#open-webui) |
| `401 invalid API key` | Sunucu `--api-key` ile başlatılmış. Aynı anahtarı istemciye yaz |
| `429 rate limit ... exceeded` | Bu IP'den dakikada `--rate-limit`'in izin verdiğinden çok istek geliyor. `Retry-After` saniye bekle ya da sınırı yükselt |
| `503 server busy` | Zaten `--max-queue` istek bekliyor (istekler varsayılan olarak birer birer çalışır). Daha sonra dene ya da `--parallel` veya `--max-queue`'yu artır |
| Yanıtın tamamı düşünme, `content` boş | Model düşünürken `max_tokens`'ı tüketti. `max_tokens`'ı artır ya da `chat_template_kwargs` ile düşünmeyi kapat |
| `no chat template ... /v1/chat/completions disabled` | Modelin sohbet şablonu ve bilinen özel token'ları yok (temel model). `/v1/completions` kullan |
| İlk derleme candle'ın çekirdeklerinde başarısız oluyor | `nvcc --version`'ın çalıştığını, gerekiyorsa `CUDA_PATH` / `CUDA_ROOT`'un ayarlı olduğunu, Windows/CUDA 13+ üzerinde ise `vcvars64.bat` ve `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"`'ın etkin olduğunu denetle |

---

⬅️ [Komut satırı](cli.md) · [🌐 Tüm diller](../README.md) · [Difüzyon](diffusion.md) ➡️
