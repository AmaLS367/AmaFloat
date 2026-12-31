🌐 [English](../../../docs/speech.md) · [Русский](../ru/speech.md) · [简体中文](../zh-CN/speech.md) · [日本語](../ja/speech.md) · [한국어](../ko/speech.md) · [Español](../es/speech.md) · [Português (Brasil)](../pt-BR/speech.md) · [Français](../fr/speech.md) · [Deutsch](../de/speech.md) · [Italiano](../it/speech.md) · **Türkçe**

[Genel bakış](README.md) · [Komut satırı](cli.md) · [Sunucu](serving.md) · [Difüzyon](diffusion.md) · [ComfyUI](comfyui.md) · [Eski GPU'lar](older-gpus.md) · [Gizli kuantizasyon](hidden-quantization.md) · [Her bit genişliği ve 8 bit](varbit-and-8bit.md) · [Model ölçümleri](model-benchmarks.md) · [Topluluk ölçümleri](community-benchmarks.md)

> Bu bir çeviridir. [İngilizce asıl metinden](../../speech.md) farklıysa asıl metin geçerlidir.

---

# 🗣️ Metinden sese

AmaFloat, [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts) ile konuşur: 10 dil, dizüstü bilgisayar GPU'sunda, gerçek zamandan hızlı. `--hz` ile ağırlıklar VRAM'de kayıpsız sıkıştırılmış kalır ve ses dosyası bayt bayt aynıdır.

- 🚀 [Başlangıç](#start)
- 🛰️ [Sunucu](#server)
- 📊 [Sayılar nasıl okunur](#numbers)
- 🎯 [Orijinaliyle aynı mı?](#exact)
- ⚠️ [Sınırlamalar](#limitations)

<a id="start"></a>

## 🚀 Başlangıç

`pip install -U amafloat` (0.4.0 veya üstü), Windows ve Linux'ta Vulkan için `amafloat-tts` programını kurar. Linux'ta NVIDIA ile daha hızlısı: [`amafloat-colab.tar.gz`](https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz) içindeki CUDA programları; CUDA 13 kitaplıkları gerekir.

CUDA (NVIDIA, en hızlısı) veya Vulkan ile çalışır (`--features cuda` yerine `--no-default-features --features vulkan`):

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --bin amafloat-serve --features cuda
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir models/qwen3-tts

./target/release/amafloat-tts --model models/qwen3-tts --hz --voice ryan --language english \
  -t "Hello! This is a test." -o hello.wav
```

`--voices` modelin seslerini ve dillerini listeler. `-t` verilmezse metin standart girdiden okunur. `--seed` aynı metnin başka bir okunuşunu verir; `--temperature 0` her zaman aynısını verir.

**Tariften ses.** 1.7B VoiceDesign modelinde hazır ses yoktur: `--instruct` bir ses tarif eder (sunucuda `instructions`).

```bash
./target/release/amafloat-tts --model models/qwen3-tts-design --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

**Bir sesin kopyası.** Base modelleri (0.6B ve 1.7B) bir kayıttaki sesle konuşur: kayıt bir .wav dosyasıdır, en iyisi 3-15 s uzunluğundadır.

```bash
hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir models/qwen3-tts-base
./target/release/amafloat-tts --model models/qwen3-tts-base --hz --language english \
  --ref-audio voice.wav --ref-text "What is said in the recording." -t "Hello! This is a test." -o hello.wav
```

`--ref-text`, kayıtta söylenenle tam olarak aynı olmalıdır: metin yanlışsa model durmadan konuşabilir (özgün model de öyle). `--ref-text` olmadan yalnızca sesin karakteri alınır ve benzerlik azalır. **Yalnızca kullanma izniniz olan sesleri kopyalayın.**

**Daha küçük dosyalar (isteğe bağlı).** Model 2.49 GB yerine 1.73 GB yer kaplar ve `amafloat decompress` özgün dosyaları geri verir:

```bash
mkdir -p models/qwen3-tts-amaf/speech_tokenizer
cp models/qwen3-tts/*.json models/qwen3-tts/merges.txt models/qwen3-tts-amaf/
cp models/qwen3-tts/speech_tokenizer/*.json models/qwen3-tts-amaf/speech_tokenizer/
amafloat compress models/qwen3-tts/model.safetensors models/qwen3-tts-amaf/model.amaf
amafloat compress models/qwen3-tts/speech_tokenizer/model.safetensors models/qwen3-tts-amaf/speech_tokenizer/model.amaf
```

<a id="server"></a>

## 🛰️ Sunucu

`amafloat-serve` konuşma modelini `config.json` dosyasından tanır ve OpenAI konuşma API'sini sunar:

```bash
./target/release/amafloat-serve --model models/qwen3-tts --hz

curl http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Hello! This is a test.", "voice": "ryan", "language": "english"}' -o hello.wav
```

| Alan | Anlamı |
| :--- | :--- |
| `input` | Metin |
| `voice` | Modelin bir sesi (`GET /v1/audio/voices` listeler) |
| `language` | Varsayılan: auto. OpenAI'de bulunmayan bir alan |
| `instructions` | Nasıl söyleneceği (model destekliyorsa) |
| `ref_audio` | Base modelleri için: kayıt, base64 olarak bir .wav dosyası veya `data:` URL'si. Son kayıt saklanır, bu yüzden aynı kayıtla gelen sonraki istek daha çabuk başlar |
| `ref_text` | Kayıtta söylenenler, kelimesi kelimesine |
| `response_format` | `wav` (varsayılan) veya `pcm` (16 bit, mono, 24 kHz) |
| `stream` | Sesi üretilirken gönderir; `pcm` için varsayılan olarak açık |
| `temperature`, `seed` | Örnekleme; `seed` verilmezse her istek biraz farklı duyulur |

İstekler teker teker seslendirilir, diğerleri kuyrukta bekler. `--api-key`, `--rate-limit`, `--cors-origin` ve `--max-queue` [metin modellerindeki](serving.md) gibi çalışır.

<a id="numbers"></a>

## 📊 Sayılar nasıl okunur

Qwen3-TTS 0.6B CustomVoice, RTX 3050 Laptop 4 GB üzerinde, sunucu aracılığıyla:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="Qwen3-TTS, RTX 3050 4 GB: BF16 vs --hz" width="900">
</picture>

| | BF16 | `--hz` | |
|---|---:|---:|---:|
| VRAM'deki ağırlıklar, MiB | 1056 | **725** | −31% |
| Saniyedeki kare sayısı (gerçek zaman: 12.5) | 39.5 | **45.4** | ×1.15 |
| Tüm isteğin hızı, × gerçek zaman | 2.5 | **2.8** |  |
| Akışta ilk ses, ms | 279 | **261** |  |

- **4 GB'de 1.7B:** Qwen3-TTS 1.7B VoiceDesign, BF16 olarak bu karta sığmaz. `--hz` ile ağırlıkları 1982 MiB yer kaplar ve gerçek zamanın 1.8 katı hızda konuşur. 31 saniyelik konuşmada en yüksek kullanım 3.6 GB oldu; diğer programlara az VRAM kalır.
- **T4'te (16 GB) 1.7B:** `--hz` ile ağırlıklar 2910 yerine 1996 MiB yer kaplar ve hız gerçek zamanın 1.6–2.1 katıdır: BF16 ile aynı ya da en fazla %16 daha yavaş.
- **Aynı RTX 3050'de Vulkan:** `--hz` ile 0.6B modeli gerçek zamanın 2.2 katı, 1.7B ise 1.5 katı hızda konuşur; 0.6B'nin ilk sesi 0.33 sn sonra gelir. Burada da `--hz` ve BF16 aynı sesi verir. NVIDIA'da denendi; Intel UHD tümleşik GPU'da çalışır ama gerçek zamandan yaklaşık 14 kat yavaştır; AMD'de henüz denenmedi.
- **Ağırlıklar** iki kod çözücüye aittir. Ses kod çözücüsü kendi ağırlıklarını ekler (float32), metin gömmeleri ise RAM'de kalır (659 MiB).
- **Uzun metinler sığar:** 51 saniyelik konuşma `--hz` ile en fazla 2.6 GB VRAM kullandı.

<a id="exact"></a>

## 🎯 Orijinaliyle aynı mı?

Bu sayfadaki tüm modellerde `--hz` ve BF16 aynı sesi verir (1.7B modelleri T4'te karşılaştırıldı). Özgün PyTorch koduyla karşılaştırmak için ikisine de aynı kodları verdik (biri İngilizce, biri Rusça iki cümle, her biri 60 kare) ve float32 orijinale uzaklığı ölçtük:

| float32 orijinale uzaklık | BF16 orijinal | AmaFloat |
|---|---:|---:|
| Ana kod çözücü, KL ıraksaması (en / ru) | 0.00055 / 0.00109 | **0.00049 / 0.00096** |
| Kod tahmincisi, KL ıraksaması (en / ru) | 0.0133 / 0.0107 | **0.0023 / 0.0015** |
| Aynı kodlardan üretilen ses, SNR (en / ru) | 36 / 35 dB | **67 / 66 dB** |

Yani AmaFloat, float32'ye BF16 orijinalden daha yakındır; seste bunun nedeni ses kod çözücüsünün burada float32 kalmasıdır. Serbest üretimde ikisi cümleyi yine de farklı okur, aynı sesin iki ayrı kaydı gibi: yuvarlama bir kodu değiştirir, gerisi de onunla değişir.

**Ses klonlama.** AmaFloat aynı kayıttan, float32'deki özgün modelle aynı kodları (%100 / %99.95) elde eder. BF16'daki özgün model bunların yalnızca yarısını bulur, çünkü yuvarlama ince kodları değiştirir. Bir cümlenin 10 okunuşunda konuşma özgün modelinki kadar uzundur: 75-94 kareye karşı 79-88 kare.

<a id="limitations"></a>

## ⚠️ Sınırlamalar

- CUDA veya Vulkan (Metal henüz yok), tek GPU; `--kvz`, `--spec`, `--offload`, `--bit-split` veya `--parallel` ile kullanılamaz.
- Ses klonlama en çok 60 s'lik .wav dosyalarını kabul eder; diğerlerini `ffmpeg -i IN OUT.wav` ile dönüştürün.
- mp3 veya opus çıktısı ve `speed` yok.
