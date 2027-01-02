🌐 [English](../../../README.md) · [Русский](../ru/README.md) · [简体中文](../zh-CN/README.md) · [日本語](../ja/README.md) · [한국어](../ko/README.md) · [Español](../es/README.md) · [Português (Brasil)](../pt-BR/README.md) · [Français](../fr/README.md) · [Deutsch](../de/README.md) · [Italiano](../it/README.md) · **Türkçe**

**Genel bakış** · [Komut satırı](cli.md) · [Sunucu](serving.md) · [Difüzyon](diffusion.md) · [ComfyUI](comfyui.md) · [Eski GPU'lar](older-gpus.md) · [Gizli kuantizasyon](hidden-quantization.md) · [Her bit genişliği ve 8 bit](varbit-and-8bit.md) · [Model ölçümleri](model-benchmarks.md) · [Topluluk ölçümleri](community-benchmarks.md)

> Bu sayfa bir çeviridir. [İngilizce aslından](../../../README.md) farklıysa aslı geçerlidir.

---

<p align="center">
  <img src="../../readme/amafloat-avatar.webp" width="260" height="260" alt="AmaFloat projesinin amblemi">
</p>

<h1 align="center">AmaFloat</h1>

<p align="center"><strong>Kayıpsız BF16 ağırlık sıkıştırma ve çıkarım çalışma zamanı — bit düzeyinde aynı ağırlıklar, ~33% daha az VRAM, daha hızlı kod çözme</strong></p>

<p align="center">
  <a href="https://github.com/AmaLS367/AmaFloat/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/AmaLS367/AmaFloat/ci.yml?branch=master&style=flat-square&logo=githubactions&logoColor=white&label=CI" alt="CI"></a>
  <a href="https://pypi.org/project/amafloat/"><img src="https://img.shields.io/badge/PyPI-pip%20install%20amafloat-3775A9?style=flat-square&logo=pypi&logoColor=white" alt="PyPI"></a>
  <a href="https://github.com/AmaLS367/AmaFloat"><img src="https://img.shields.io/badge/Rust-2024%20Edition-000000?style=flat-square&logo=rust&logoColor=white" alt="Rust"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/CUDA-sm__75%2B-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA sm_75+"></a>
  <a href="#vulkan-engine"><img src="https://img.shields.io/badge/Vulkan-1.2-AC162C?style=flat-square&logo=vulkan&logoColor=white" alt="Vulkan 1.2"></a>
  <a href="#metal-engine"><img src="https://img.shields.io/badge/Metal-3%20(Apple%20Silicon)-000000?style=flat-square&logo=apple&logoColor=white" alt="Metal 3"></a>
  <a href="#cpu-benchmarks"><img src="https://img.shields.io/badge/CPU-x86__64%2FARM64-0EA5E9?style=flat-square" alt="CPU"></a>
  <a href="#mistralrs"><img src="https://img.shields.io/badge/mistral.rs---isq%20amaf-38BDF8?style=flat-square" alt="mistral.rs ISQ amaf"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Precision-Lossless%20BF16-4F46E5?style=flat-square" alt="Lossless BF16"></a>
  <a href="../../../LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0 License"></a>
</p>

<p align="center">
  <a href="https://hf.co/collections/AmaLS367/amafloat"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Ready--to--run%20.amaf%20models-FFD21E?style=for-the-badge" alt="AmaFloat models on Hugging Face"></a>
  <a href="https://modelscope.ai/profile/AmaLs367"><img src="https://img.shields.io/badge/ModelScope-Ready--to--run%20.amaf%20models-624AFF?style=for-the-badge" alt="AmaFloat models on ModelScope"></a>
  <br>
  <sub>SmolLM2 · Qwen2.5 / 3 / 3.5 / 4 · LFM3 · Gemma 4 · Phi-3.5 / 4-mini · Nanbeige 4.3 · SenseNova-Loop · Dory 2.0 · Muse Glimmer 1.5 — 4 GB'lık dizüstülerden 16 GB'lık T4 üzerinde Qwen3.5-9B'ye, Qwen4-35B-A3B'ye ve Muse Glimmer 1.5 30B'ye kadar</sub>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_colab.ipynb"><img src="https://img.shields.io/badge/Colab-Run%20on%20a%20free%20T4-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
  <a href="https://kaggle.com/kernels/welcome?src=https://github.com/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_kaggle.ipynb"><img src="https://img.shields.io/badge/Kaggle-Run%20on%20a%20free%20T4-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Open in Kaggle"></a>
  <br>
  <sub>Tarayıcıda dene: Colab'da hazır derlenmiş CUDA arşivi, ücretsiz bir T4 üzerinde BF16 ile <code>--hz</code> karşılaştırması</sub>
</p>

<p align="center">
  <a href="#quick-start">Hızlı başlangıç</a> ·
  <a href="#benchmarks">Ölçümler</a> ·
  <a href="#speculative-decoding">Spekülatif ve MTP</a> ·
  <a href="#bit-split">Bit-split</a> ·
  <a href="#qwen4-moe">Qwen4 MoE</a> ·
  <a href="#variants">Model varyantları</a> ·
  <a href="#diffusion">Difüzyon ve ComfyUI</a> ·
  <a href="#speech">Konuşma</a> ·
  <a href="#vulkan-engine">Vulkan &amp; Metal</a> ·
  <a href="#mistralrs">mistral.rs</a> ·
  <a href="serving.md">Sunucu</a> ·
  <a href="older-gpus.md">Eski GPU'lar</a> ·
  <a href="#how-it-works">Nasıl çalışır</a> ·
  <a href="#roadmap">Yol haritası</a>
</p>

**AmaFloat**, BF16 LLM'ler ve difüzyon modelleri için saf Rust, CUDA, Vulkan ve Metal ile yazılmış kayıpsız bir sıkıştırma codec'i ve çok arka uçlu bir çıkarım çalışma zamanıdır: **bit düzeyinde aynı çıktılar, ~33% daha az VRAM, daha hızlı kod çözme**.

Her BF16 ağırlığı, sabit 16 bit yerine yalnızca üssünün gerçekten ihtiyaç duyduğu kadar bit alır. Ağırlıklar VRAM'de Huffman kodlu kalır ve GEMV çekirdeğinin içinde, yazmaçlarda anında çözülür — kalibrasyon verisi yok, perplexity kaybı yok, kuantizasyon hatası yok.

- 🎯 **Bit düzeyinde kayıpsız BF16 (boyutun ~67%'si).** Ağırlıkları `.amaf` içinde BF16 boyutlarının **66.9–67.7%**'sine sıkıştırır (tensör başına CRC-32; dosyalar v3'tür, v4–v6 yalnızca [gizli kuantizasyon](hidden-quantization.md), temel modele göre bir delta ya da paketlenmiş kuantize ağırlıklar gerektirdiğinde kullanılır). Gidiş dönüş **SHA-256 ile bit düzeyinde aynıdır**, perplexity kaybı ve kalibrasyon veri kümesi yoktur.
- 🚀 **Daha hızlı kod çözme — ve eskiden sığmayan modeller artık tam hızda çalışıyor.**
  - **RTX 5080 16 GB:** VRAM'e sığan 4B–7B modellerde **+16.8% ile +27.2%** arası daha hızlı (`Qwen3-4B` `108.5 → 131.2`, `Gemma 4 E4B` `83.7 → 97.8`, `Mistral-7B-v0.2` `65.7 → 83.6 tok/s`, **2.0–3.7 GiB** tasarrufla) ve taşma yerine tüm ağırlıklar VRAM'de kaldığı için 8B–9B modellerde **×15.0 ile ×27.1** arası daha hızlı (`Llama-3.1-8B` `5.3 → 79.4`, `Qwen3-8B` `2.6 → 70.6`, `Qwen3.5-9B` `3.0 → 71.1 tok/s`).
  - **RTX 3050 4 GB:** **Gemma 4 E2B**, `3144 MiB` içinde **42.5 tok/s** ile kayıpsız çalışır (BF16'nın yalnızca ağırlıkları `4384 MiB` ister ve sığmaz); **LFM3-1.7B**, megakernel'de **+23.3%** daha hızlıdır (`47.2 → 58.2 tok/s`), `mistral.rs` içinde ise 24 katmanın tamamı GPU'da kaldığı için **×16.7** daha hızlıdır.
  - *Dürüst sınır:* küçük 0.6B modeller çok hızlı ya da ALU gücü düşük GPU'larda ALU sınırına takılabilir (`+15.9%` RTX 3050, `+2.0%` RTX 4080M, `−8.3%` RTX 5080, `−34.8%` RTX 2050, `~−10%` T4) — en büyük kazanç 1.7B ve üzeri modellerde ya da VRAM dar olduğunda gelir.
- ⚡ **Eksiksiz kayıpsız hızlandırma yığını.** **Spekülatif kod çözme (`--spec` / `--mtp`)** **×2.5–×2.7** hıza ulaşır (Qwen3.5-0.8B ile kod düzenlemede `102 → 277 tok/s`, çıktı bayt düzeyinde aynı), **kayıpsız KV önbelleği (`--kvz`)** KV VRAM'ini **0.77–0.81×** düzeyine indirir, **MoE uzman önbelleği (`--expert-cache`)** ise 114 GB'lık **Qwen4-35B-A3B**'yi 32 GB'lık bir GPU bütçesiyle **57.1 tok/s** hızında (**×2.6**) çalıştırır.
- 🎨 **`diffusers` ve ComfyUI'de bit düzeyinde aynı difüzyon.** Doğrudan takılan `amafloat-torch`, 4 GB'lık bir kartta SANA 600M'de **−280 MiB** (2048²'de adım başına `+0.7%`), Wan2.1 1.3B'de tepe VRAM'de **−896 MiB** tasarruf sağlar; uyarlanabilir VRAM bütçesi (`set_budget`) sunar.
- 🗣️ **4 GB'lik dizüstünde konuşma.** Qwen3-TTS, `amafloat-tts` veya OpenAI konuşma API'si ile 10 dil konuşur; 1.7B model, BF16'nın sığmadığı yerde **gerçek zamanın 1.8 katı** hızda çalışır ([ayrıntılar](#speech)).
- 🌐 **Tek satırda kurulum ve geniş ekosistem.** `pip install amafloat` (Windows ve Linux'ta Vulkan), taşınabilir CUDA megakernel'i (`sm_75+`), Apple Silicon için Metal 3, OpenAI / Ollama / Anthropic API sunucusu (`amafloat serve`), `mistral.rs --isq amaf` ve saf Rust `.amaf` codec'i (`amafloat-core`, sıfır ML/GPU bağımlılığı).

---

<a id="quick-start"></a>

## 🚀 Hızlı başlangıç

[AmaFloat'ı PyPI'dan](https://pypi.org/project/amafloat/) kur ve terminalde bir sohbet başlat. PyPI wheel'leri **Windows x64** ve **Linux x86-64 (glibc 2.39+)** için **Vulkan** motorunu içerir — Rust derleyicisi ya da CUDA toolkit gerekmez (yalnızca bir Vulkan GPU sürücüsü ve `curl`).

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

Örneği **uyumlu herhangi bir Hugging Face model kimliği, kısayol (`amafloat models`) ya da yerel klasörle** değiştir. Hub'dan ilk çalıştırmada AmaFloat varsa hazır `.amaf` ağırlıklarını indirir; yoksa BF16 `.safetensors` dosyalarını indirip parça parça, kayıpsız biçimde yerel önbelleğe (`~/.amafloat/models`) sıkıştırır.

Bir mesaj yazıp Enter'a bas. Yeni bir konuşma başlatmak için `/clear`, çıkmak için `/exit` kullan.

### OpenAI / Ollama / Anthropic API sunucusu başlatma

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

Herhangi bir OpenAI istemcisini `http://127.0.0.1:8080/v1` adresine yönlendir (aynı sunucu Ollama `/api/chat` ve Anthropic `/v1/messages` isteklerini de karşılar).

> [!TIP]
> **CUDA megakernel'ini mi istiyorsun (`--mtp`, `--offload`, `--bit-split`, birden çok GPU, NVIDIA'da en yüksek hız)?** `cargo build --release -p amafloat-cli -p amafloat-engine` ile kaynaktan derle — bkz. [Kaynaktan derleme](cli.md#source-builds).
>
> 🕰️ **GTX 1060 ya da başka bir eski kartın mı var?** Neyin sığdığını ve nasıl çalıştırılacağını gör: [Eski GPU, tam hassasiyetli ağırlıklar](older-gpus.md).
>
> 🧟 **Fermi bile çalışıyor.** 2010'dan kalma, ne Vulkan'ı ne CUDA'sı olan bir GT 730, tam hassasiyetli BF16 ağırlıklarla 18 tok/s hızında sohbet ediyor: [OpenGL arka ucu](older-gpus.md#opengl).
>
> **[CLI paketi kılavuzu](cli.md)** · [Bağımsız ZIP indirmeleri](https://github.com/AmaLS367/AmaFloat/releases/latest) · [Sunucu ve istemci kılavuzu](serving.md) · [vLLM](vllm.md) · [Metinden sese](speech.md) · [Difüzyon ve ComfyUI](diffusion.md) · [Gizli kuantizasyon](hidden-quantization.md)

---

### Desteklenen arka uçlar

| Arka uç | Durum | Notlar |
| :--- | :--- | :--- |
| **CUDA** (`sm_75+`) | ✅ Destekleniyor | Kalıcı megakernel (`amafloat-run` / `amafloat-serve`), spekülatif kod çözme (`--spec` / `--mtp` / `--dflash`; `--spec` / `--dflash` Vulkan'da da) ve `mistral.rs --isq amaf`. Tek bir derleme, `sm_75` PTX sayesinde Turing ve sonrası her NVIDIA GPU'da çalışır (T4, A10/A10G, A100, L4, H100, B200, RTX 20xx–50xx) (`sm_70` V100, CUDA 12 ile denenmedi). **Pascal**'ın (GTX 10xx, P100) kendi derlemesi var: [CUDA 12 ile `sm_60`](older-gpus.md), 🧪 henüz böyle bir GPU'da çalıştırılmadı. |
| **Vulkan** (`1.2`) | ✅ Destekleniyor | `pip install amafloat` ve bağımsız ZIP'lerin motoru (AMD, Intel, NVIDIA'da `--backend vulkan`): Llama benzeri modeller, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer 1.5, ana makineden görünen uzmanlarla Qwen4 MoE; BF16, `--hz`, `--kvz`, toplu prefill, anlık görüntüler ([ayrıntılar](#vulkan-engine)). |
| **Metal** (`Metal 3`) | ✅ Destekleniyor | Apple Silicon (`--backend metal`): aynı motor ve üretilmiş MSL çekirdekleri (`ops.comp` → SPIR-V → MSL), Vulkan'ın tüm modelleri ve seçenekleri ([ayrıntılar](#metal-engine)). Bir M3 Max'te BF16 ve `--hz` aynı logit'leri veriyor ([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50)). Hız için henüz ayarlanmadı. |
| **OpenGL** (`4.3`) | ✅ Destekleniyor | Linux, `--backend opengl`, kaynaktan derleme: Vulkan'ı ve güncel CUDA'sı olmayan GPU'lar. BF16 Llama benzeri modeller (`--hz` yok). Fermi ailesinden bir GT 730, SmolLM2-135M'i 18 tok/s hızında çalıştırıyor ([rehber](older-gpus.md#opengl)). Yeni, çok eski GPU'lar için. |
| **CPU** | ✅ Destekleniyor | `mistral.rs --cpu --dtype bf16 --isq amaf` (paylaşılan `HgemvLayout` ile ~46% daha az RAM), `amafloat-run --engine candle --cpu` ve `amafloat bench`. |
| **PyTorch / ComfyUI** | ✅ Destekleniyor | `diffusers` / Wan2.1 / SANA için `amafloat-torch` (`crates/amafloat-torch`, `import amafloat`) + [`comfyui/`](../../../comfyui) düğümleri ([ayrıntılar](#diffusion)). |

---

<a id="benchmarks"></a>

## 📊 Ölçümler

Aksi belirtilmedikçe geliştiricinin GPU ölçümleri bir **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, `sm_86`, ölçülen tepe ~172 GB/s, 40 W güç sınırı)** üzerinde yapıldı.

> [!TIP]
> **Kendi makinende ölç:** `python3 scripts/benchmark.py` çalıştır (GPU ya da yalnızca CPU, tek komut) ve sonucu paylaş. Topluluk gönderimlerinin tamamı: [docs/community-benchmarks.md](community-benchmarks.md).
>
> **Başka bir model mi istiyorsun?** [Sıkıştırılmasını / ölçülmesini iste](https://github.com/AmaLS367/AmaFloat/issues/new?template=model_request.yml): modelin adını yazman yeter.

### RTX 5080 16 GB (4B–9B): VRAM'de daha hızlı, BF16 taştığında ×15–×27

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="RTX 5080 16 GB topluluk ölçümleri: Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B ve Qwen3.5-9B için toplam VRAM ve kod çözme hızı, BF16 ve AmaFloat --hz" width="900">
</picture>

Batch 1 açgözlü (greedy) kod çözme, 400 token, Windows 11 ([topluluk çalıştırmaları #4–#9](community-benchmarks.md#rtx-5080-4b-9b)):

| Model | BF16 kod çözme | `--hz` kod çözme | Hızlanma | VRAM Δ | BF16'ya göre logitler |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3-4B-Instruct-2507** | `108.5 tok/s` | **`131.2 tok/s`** | **+21.0%** | `−2080 MiB` | aynı |
| **Gemma-4-E4B-it** | `83.7 tok/s` | **`97.8 tok/s`** | **+16.8%** | `−2142 MiB` | aynı |
| **Mistral-7B-Instruct-v0.2** | `65.7 tok/s` | **`83.6 tok/s`** | **+27.2%** | `−3808 MiB` | `\|diff\|` ≤ 0.094 |
| **Llama-3.1-8B-Instruct** | `5.3 tok/s` *(taşıyor)* | **`79.4 tok/s`** | **×15.0** | `−2838 MiB` | `\|diff\|` ≤ 0.109 |
| **Qwen3-8B** | `2.6 tok/s` *(taşıyor)* | **`70.6 tok/s`** | **×27.1** | `−2541 MiB` | `\|diff\|` ≤ 0.188 |
| **Qwen3.5-9B** | `3.0 tok/s` *(taşıyor)* | **`71.1 tok/s`** | **×23.4** | `−2160 MiB` | `\|diff\|` ≤ 0.125 |

### Kayıpsız ağırlık sıkıştırma (`.safetensors` → `.amaf`)

<p align="center">
  <img src="../../readme/compression.webp" width="960" alt=".amaf biçimine sıkıştırılan BF16 .safetensors ağırlıkları: Qwen3.5-0.8B 1.747 → 1.177 GB, LFM3-1.7B 3.458 → 2.325 GB, SHA-256 ile bit düzeyinde aynı gidiş dönüş">
</p>

| Model | BF16 boyutu | `.amaf` boyutu | Oran | Gidiş dönüş doğrulaması |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3.5-0.8B** | `1.747 GB` | `1.177 GB` | **67.4 %** | Bit düzeyinde aynı (SHA-256) |
| **LFM3-1.7B** | `3.458 GB` | `2.325 GB` | **67.2 %** | Bit düzeyinde aynı |

Diskteki sıkıştırmanın tam tablosu (**Qwen4-35B-A3B**'ye kadar: `113.647 → 76.309 GB`, **67.1%**; **Muse Glimmer 1.5 30B**: `59.553 → 40.126 GB`, **67.4%**): [docs/model-benchmarks.md#size-on-disk](model-benchmarks.md#size-on-disk).

> [!TIP]
> **8 bit (`FP8` / `INT8`), her bit genişliği (`1..=64`) ve gizli kuantizasyon**: `.amaf` her `.safetensors` dtype'ını işler (`FP8 E4M3`'te `~82.6%`, `INT8`'de `~88.3–89.0%`, tensör başına CRC-32; bkz. [docs/varbit-and-8bit.md](varbit-and-8bit.md)), geri açılmış kuantizasyon ızgaralarını (`int2`–`int8`, `FP8 E4M3`, `FP4 E2M1`) ve F32 içindeki BF16 ağırlıklarını kendiliğinden tanır (tamamen kuantize checkpoint'lerde `57–71%` tasarruf; bkz. [docs/hidden-quantization.md](hidden-quantization.md)). Daha yeni bir kodlama gerektirmeyen dosyalar v3 kalır.

<a id="mistralrs"></a>

### `mistral.rs` içinde uçtan uca (`--features cuda`, `flash-attn` olmadan)

`IsqType::AmaFloat` (`--isq amaf`) olarak eklendi: doğrusal projeksiyonları ve bağlı embedding'leri sıkıştırır, uyumsuz şekillerde/dtype'larda kendiliğinden `UnquantLinear`'a döner.

#### Qwen3.5-0.8B (`ISQ AmaFloat x187`, 0 atlanan, CUDA Graphs etkin)

<p align="center">
  <img src="../../readme/mistral-qwen.webp" width="960" alt="mistral.rs içinde Qwen3.5-0.8B: 512 MiB daha az VRAM, 420 MiB daha çok boş alan, 2.2–2.6x KV önbellek bağlamı, 6.8% daha hızlı kod çözme">
</p>

| Ölçüt | Saf BF16 (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Fark |
| :--- | :--- | :--- | :--- |
| **VRAM kullanımı (başlangıçta)** | `2031 MiB` | `1519 MiB` | **−512 MiB** |
| **Başlangıçtan sonra boş VRAM (`run`)** | `1751 MiB` | `2171 MiB` | **+420 MiB** |
| **Otomatik KV önbellek bütçesi** | `48 MiB` (`4,096` tok) | `107–127 MiB` (`9,056–10,784` tok) | **×2.2–2.6 bağlam** |
| **Kod çözme (`bench`, 128 tok @ d4, 3 yineleme)** | `100.0 ± 0.1 T/s` (`10.00 ms/tok`) | `106.8 ± 0.1 T/s` (`9.36 ms/tok`) | **+6.8 % daha hızlı** |
| **Prefill / TTFT (`bench`, 64 tok)** | `21.07 ms` (`3037.4 T/s`) | `39.84 ms` (`1606.4 T/s`) | +18.77 ms (geçici açma) |
| **Prefill / TTFT (`bench`, 256 tok)** | `58.53 ms` (`4374.3 T/s`) | `76.94 ms` (`3327.2 T/s`) | +18.41 ms (geçici açma) |

#### LFM3-1.7B (`3.3 GB` BF16 — 4 GB VRAM'e sığma gösterimi)

<p align="center">
  <img src="../../readme/mistral-lfm3.webp" width="960" alt="4 GB'lık GPU'da LFM3-1.7B: BF16 24 katmanın 6'sını CPU'ya taşır, AmaFloat 24'ünü de GPU'da tutar, kod çözme 16.7x daha hızlı">
</p>

| Ölçüt | Saf BF16 (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf -n 0:24`) | Fark |
| :--- | :--- | :--- | :--- |
| **4 GB'lık GPU'ya 100% sığar (24/24 katman)** | **Hayır** (`3439 MiB`, KV'ye `0 MiB` kalır) | **Evet** (`ISQ AmaFloat x154`, 24'ü de GPU'da) | **4 GB'a sığar** |
| **VRAM kullanımı (GPU'da 24 katman)** | `3439 MiB` | `2415 MiB` | **−1024 MiB** |
| **Başlangıçtan sonra boş VRAM** | `0 MiB` (tamamı GPU'da başlatılamaz) | `1345 MiB` (`16 MiB` KV / `512` ctx ile) | **+1345 MiB** |
| **Çalışan katman yerleşimi** | `18 GPU + 6 CPU` (otomatik taşıma) | `24 GPU + 0 CPU` | **CPU'ya hiçbir şey taşınmaz** |
| **Kod çözme (`bench`, 64 tok @ d4, 2 yineleme)** | `3.1 ± 0.0 T/s` (`321.90 ms/tok`) | `51.7 ± 0.1 T/s` (`19.35 ms/tok`) | **×16.7 daha hızlı** |
| **Prefill / TTFT (`bench`, 64 tok)** | `506.95 ms` (`126.2 T/s`) | `82.16 ms` (`779.0 T/s`) | **×6.2 daha hızlı** |
| **Prefill / TTFT (`bench`, 256 tok)** | `1052.17 ms` (`243.4 T/s`) | `140.03 ms` (`1828.2 T/s`) | **×7.5 daha hızlı** |

> [!NOTE]
> **`mistral.rs` içinde doğruluk**: `dequantize_w()`, `M > 1` cuBLAS matmul ve `embedding_forward`, `mistralrs-quant` CUDA testlerinde BF16 ile **bit bit aynı** olarak doğrulandı. Olgusal açgözlü kod çözme kelimesi kelimesine eşleşir; uzun açgözlü devamlar yalnızca neredeyse eşit logitlerde ayrılabilir, çünkü `hgemv` ile `UnquantLinear`'ın `gemv`/cuBLAS'ı BF16 FMA toplamlarını farklı sırayla yapar.

<a id="cpu-benchmarks"></a>

#### CPU (`mistral.rs --cpu --dtype bf16`, Intel Core i5-11400H üzerinde Qwen3.5-0.8B, 6C/12T)

<p align="center">
  <img src="../../readme/cpu.webp" width="960" alt="CPU'da Qwen3.5-0.8B: 46% daha az RAM, aynı kod çözme hızı">
</p>

`mistralrs bench --cpu --dtype bf16 --prompt-len 64 --gen-len 32` ile ölçüldü (`ISQ AmaFloat x187`); bellek `/proc/<pid>/status` üzerinden örneklendi (`--prompt-len 16 --gen-len 16`). Uçtan uca `mistral.rs --cpu`, aynı kod çözme hızında kararlı durum RAM'ini **~46%** azaltır (tek başına `amafloat bench`'te ise anında kod çözme hızdan yer — bellek bant genişliğiyle sınırlı, vektörleştirilmiş AVX2+FMA BF16 GEMV'ye göre `−79%` ile `−84%` arası — karşılığında ağırlıklar `~31%` küçülür; bkz. [topluluğun CPU sonuçları](community-benchmarks.md#cpu-results)).

| Ölçüt | Saf BF16 (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Fark |
| :--- | :--- | :--- | :--- |
| **Kararlı durum RSS (yüklü / bench)** | `3.3–3.4 GiB` | `1.78–1.87 GiB` | **−1.5 GiB (~−46 %)** |
| **Yükleme sırasında tepe RSS (`VmHWM`, geçici)** | `~3.88 GiB` | `~3.92 GiB` | ISQ kodlaması sırasında geçici |
| **TTFT / Prefill (`bench`, 64 tok)** | `54.3 ± 4.8 T/s` (`1188 ms`) | `40.7 ± 1.1 T/s` (`1575 ms`) | ~25 % daha yavaş (geçici açma) |
| **Kod çözme (`bench`, 32 tok @ d4)** | `1.5 ± 0.1 T/s` (`648 ms/tok`) | `1.5 ± 0.0 T/s` (`656 ms/tok`) | Aynı kod çözme hızı |

<a id="megakernel"></a>

### Bağımsız kalıcı megakernel (`amafloat-run --hz`)

<p align="center">
  <img src="../../readme/megakernel.webp" width="960" alt="Huffman kodlu ağırlıklarla bağımsız megakernel'in önceki ölçümü"><br>
  <em>Önceki çalıştırma. Aşağıdaki tablo <a href="model-benchmarks.md#rtx-3050">RTX 3050 ölçüm paketini</a> kullanır.</em>
</p>

Qwen3.5-0.8B kod çözme, batch 1, BF16, RTX 3050 Laptop 4 GB (ölçülen tepe ~172 GB/s):

| Motor | tok/s | ms/token | BF16 bellek sınırına (roofline) oranı |
| :--- | :--- | :--- | :--- |
| candle referansı | `58.1` | `17.2` | 51 % |
| işlem başına CUDA çekirdekleri + CUDA grafiği | `93.6` | `10.7` | 82 % |
| kalıcı megakernel (`amafloat-run` varsayılanı) | `101.9` | `9.81` | 89 % |
| **megakernel, VRAM'de Huffman kodlu ağırlıklar (`--hz`)** | **`121.2`** | **`8.25`** | **BF16 roofline'ının üstünde** |

- **Roofline**: token başına okunan 1.505 GB ağırlık / 172 GB/s = 8.75 ms; DeltaNet durumları token başına ~36 MB `f32` okuma ve yazma ekler (8.96 ms, megakernel bunun 91%'ine ulaşır). Dönüşümlü 3 tur × 400 token ortalaması, 2026-12-18.
- **Bit düzeyinde aynılık ve VRAM (`--hz`)**: logitler ve 400 token'lık açgözlü metin BF16 ile bit düzeyinde aynıdır; VRAM `1640 → 1192 MiB` (varsayılan HZ2 düzeniyle matrisler `1434 → 989 MiB`), **+19.0% kod çözme hızı** ([ölçüm paketinde](model-benchmarks.md#rtx-3050) `101.9 vs 121.3 tok/s`).
- **WikiText-2 perplexity** (`wiki.test.raw`, 2047 token): `12.6243` megakernel, `12.6243` `--hz`, `12.6377` işlem başına, `12.6363` candle ([model-benchmarks.md](model-benchmarks.md#rtx-3050) içindeki `10.8164` ilk 1023 token'ı puanlar).

---

### Desteklenen modeller (CUDA, Vulkan ve Metal)

Tek bir motor yığını başlıca açık ağırlıklı mimarilerin hepsini çalıştırır — BF16, `--hz` (VRAM'de sıkıştırılmış), `--kvz` (sıkıştırılmış KV önbelleği) ve toplu prefill — ve logitler BF16 ile bit düzeyinde aynıdır (Dory 2.0: CUDA'da `--hz` ve toplu prefill, henüz `--kvz` yok):

| Aile | `model_type` | Mimarinin temel özellikleri | Ölçülen öne çıkanlar |
| :--- | :--- | :--- | :--- |
| **Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon** | `llama`, `mistral`, `qwen2`, `qwen3`, `k2_horizon` | RMSNorm (gruplu RMSNorm dahil), GQA, RoPE (`default` / `linear` / `llama3`), isteğe bağlı q/k/v bias ve q/k normu, kayan pencere, SwiGLU, yerel `K % 256 ≠ 0` | **RTX 3050:** Qwen3-0.6B `126.9 → 147.1 tok/s (+15.9%, −352 MiB)`, Qwen2.5-0.5B `153.0 → 174.3 (+13.9%, −288 MiB)`, SmolLM2-360M `195.5 → 201.9 (+3.3%, −192 MiB)`<br>**T4 16 GB:** Qwen2.5-7B (`10344 MiB`) ve Qwen3-8B (`11528 MiB`) kayıpsız sığar |
| **Qwen3.5** | `qwen3_5*` | Melez Gated DeltaNet + kapılı dikkat, isteğe bağlı MTP başlığı (`--mtp`) | **RTX 3050:** `101.9 → 121.3 tok/s (+19.0%, −448 MiB)`<br>**RTX 5080:** Qwen3.5-9B `3.0 → 71.1 tok/s (×23.4)` |
| **SenseNova-Loop** | `sensenova_loop` | Bir aralığı token başına iki kez çalıştırılan Qwen3.5 katmanları (paylaşılan ağırlıklar, geçiş başına ayrı önbellek), hyper-connection'larla karıştırılan iki artık akış, YaRN RoPE, isteğe bağlı MTP başlığı (`--mtp`) | **T4 16 GB:** [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) `12754 MiB` içinde `8.3 tok/s` (BF16 sığmaz); 64 adımın 64'ünde modelin kendi koduyla aynı açgözlü token |
| **Dory 2.0** | `dory2` | Döngülü melez: 52 tek bloklu katmanın 24'ü token başına en çok 4 kez çalışır (paylaşılan ağırlıklar, geçiş başına ayrı durumlar), Gated DeltaProduct, dikkat ve ReLU² MLP blokları, geçiş başına modülasyon. CUDA, tek GPU; henüz `--kvz` ya da spekülatif kod çözme yok | **T4 16 GB:** [Dory2.0-4B](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat) `8242 → 6066 MiB`, bit düzeyinde aynı logitler (`13.9 → 10.7 tok/s`) |
| **LFM3** | `lfm3` | Kapılı kısa evrişim (genişlik ≤ 8), başlık başına sigmoid dikkat kapısı, kısmi RoPE'li/kayan pencereli katmanlar, sandviç normlar | **RTX 3050:** LFM3-1.7B `47.2 → 58.2 tok/s (+23.3%)`, VRAM `3496 → 2440 MiB` |
| **Gemma 4 (yoğun)** | `gemma4` | GeGLU, sandviç normlar, q/k/v RMSNorm, kayan (`head_dim 256`) + global (`head_dim 512`, orantılı RoPE) dikkat, paylaşılan KV, sabitlenmiş ana makine RAM'inde katman başına girdiler, logit softcap | **RTX 3050 4 GB:** **Gemma-4-E2B-it** `3144 MiB` içinde `42.5 tok/s` (BF16 ağırlıklar için `4384 MiB` ister ve sığmaz)<br>**RTX 5080:** **Gemma-4-E4B-it** `83.7 → 97.8 tok/s (+16.8%)` |
| **Phi-3 / Phi-3.5 / Phi-4-mini** | `phi3` | Birleşik `qkv_proj` / `gate_up_proj`, kısmi RoPE, LongRoPE (kısa/uzun katsayılar), `head_dim 96` | **T4:** Phi-4-mini `8050 → 5938 MiB`, Phi-3.5-mini `9042 → 6930 MiB`, bit düzeyinde aynı logitler |
| **Nanbeige 4.3** | `nanbeige` | Döngülü Llama katmanları (`num_loops` geçiş/token, paylaşılan ağırlıklar, geçiş başına KV önbelleği) | **T4:** Nanbeige4.3-3B `8914 → 6706 MiB` (`−2.2 GB`), bit düzeyinde aynı logitler |
| **Qwen4 MoE** | `qwen4_moe*` | 40 katman (DeltaNet + QSA seyrek dikkat), 4 hyper-connection akışı, 256 yönlendirilen uzman (en iyi 8), n-gram embedding'leri | **L40S (32 GB bütçe):** `--expert-cache` ile **Qwen4-35B-A3B** `57.1 tok/s` (statik yerleşime göre **×2.6**) |
| **Muse Glimmer 1.5** | `muse_glimmer` | Yoğun, 52 katman (kayan pencereli RoPE + global NoPE, 3:1), kanal başına sigmoid dikkat kapısı, ağırlıksız q/k normları, sandviç `(1 + w)` normları, normlanmış embedding'ler, gizli boyut 6656, logit çarpanı + softcap | **L40S 48 GB:** **Muse-Glimmer-1.5-30B** `38551 MiB` içinde `17.6 tok/s` (BF16 `54747 MiB` ister ve sığmaz)<br>**A100 80 GB:** BF16 `25.8`, `--hz` `24.7 tok/s`, `−16064 MiB` |

RTX 3050, T4 ve L40S sayılarının tümü yan yana: [docs/model-benchmarks.md](model-benchmarks.md).

<details>
<summary><strong>Megakernel'in uygulama ayrıntıları ve şu anki sınırları</strong></summary>

- **Akış düzeni v2 (HZ2, varsayılan) + `L2::128B` önceden getirme**: CUDA megakernel'i satırları çiftler hâlinde çözer (aynı bölgeden ileri + geri, her çiftin kendi yüksekliği var) ve `sm_75+` üzerinde `L2::128B` önceden getirme ipuçlarını kullanır (`HZ_L2B=0` kapatır). v1'e (`AMAF_HZ2=0`) göre ağırlıklar ~2% küçülür (Qwen3-0.6B `802.5 → 785.8 MiB`, Qwen3.5-0.8B `1006.4 → 988.6 MiB`, Gemma 4 E2B `2959.3 → 2924.7 MiB`) ve bit düzeyinde aynı logitlerle ~9% daha hızlı yüklenir; T4'te Qwen3-4B `--hz` ile `L2::128B`, DRAM okumalarını `7.87 → 7.49 GB/tok` düşürdü (`26.3 → 26.8 tok/s`). Bkz. [research/hz2/README.md](../../../research/hz2/README.md).
- **Yerel `K % 256 ≠ 0`** (SmolLM2 gizli boyut 960, Qwen2.5 gizli boyut 896): `HgemvLayout` 8 değerlik parçaları art arda numaralar ve şeritleri döndürür, böylece sıfır dolgusu saklanmaz (`mega_hz_anyk`). Motor kod çözme pencerelerini tahmin eder ve yerel ya da sıfır dolgulu K'yi seçer (`AMAF_HZ_KPAD=0/1` zorlar): Qwen2.5-0.5B yerel çalışır (dolgulu ile yerelin önceki karşılaştırması: `147.7 → 158.2 tok/s`, `870 → 806 MiB`; şu anki paket: `174.3 tok/s`, `776 MiB`); SmolLM2 dolgulu kalır.
- **Boştaki bloklara yayılan kod çözme dikkati**: başlık sayısı megakernel bloklarından azsa her başlığın anahtarları birkaç bloğa bölünür; parça sayısı `--kvz` ile de onsuz da aynıdır (toplamların yuvarlanması buna bağlıdır). ~3.6k bağlamda Qwen3-0.6B: `13.5 → 11.0 ms/token`.
- **Henüz desteklenmeyenler**: Gemma 4 MoE / `attention_k_eq_v` varyantları, 64 / 96 / 128 / 256 dışındaki `head_dim` (Gemma 4 global dikkati için ayrıca 512), Llama benzeri modellerde `yarn` RoPE, `hidden_size > 4096`, Llama benzeri modellerde 8 bit ağırlıklar ve `--no-mega`.

</details>

---

<a id="speculative-decoding"></a>

## ⚡ Spekülatif kod çözme (`--spec`) ve MTP (`--mtp`)

CUDA megakernel'inde Llama benzeri modeller, Qwen3.5, SenseNova-Loop, LFM3, Gemma 4, Phi-3/4, Nanbeige, Muse Glimmer ve Qwen4 MoE için **T token'lık bir doğrulama yolu (`SPEC_T = 4`)** vardır (BF16, `--hz`, `--kvz` ve bölünmüş K). Her GEMV ağırlıklarını tüm aday token'lar için bir kez okur ya da çözer ve kod çözmenin toplama sırasını aynen korur — bu yüzden **açgözlü çıktı, normal kod çözmeninkiyle bayt düzeyinde aynı kalır**. `amafloat-serve` **örneklemeli isteklerde** de spekülasyon yapar: her token kesin logit'lerden örneklenir ve taslak yalnızca örneklenen token ise sayılır; böylece aynı seed aynı metni verir.

- **`--spec` (prompt lookup)**: o anki bağlamdan maliyetsiz n-gram taslakları; kabul oranı düşükse EMA ile kendiliğinden geri çekilir. Dory 2.0 dışında desteklenen her modelde çalışır.
- **`--mtp` (Multi-Token Prediction, Qwen3.5 ve SenseNova-Loop)**: serbest metin, özet ve kodda birden çok token'lık devam taslakları için modelin yerleşik `mtp.*` başlığını yükler (`--spec`'i içerir; BF16 ve `--hz`, `--kvz` ile değil).
- **`--dflash <dir>` (DFlash 2 taslak modeli)**: CUDA'da ya da `--backend vulkan` ile, Llama benzeri, Muse Glimmer ya da Qwen4 hedef modelinin yanında (ör. [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), [Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant); bu ikisi tek GPU'da; taslak modeli hedefin kendi gömme matrisini ve `lm_head`'ini kullanır, `--hz` ile matrislerinin çoğu CUDA'da sıkıştırılmış kalır) bir [DFlash 2](https://github.com/z-lab/dflash) blok difüzyon taslak modeli çalıştırır (ör. [Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2), `.amaf` ya da `.safetensors` olarak); hedefin gizli durumlarını megakernel'den okur ve 7 token'lık bir blok taslağı çıkarır, 4 token'lık doğrulama bunların 3'ünü denetler (`--spec`'i içerir; BF16 ve `--hz`, `--kvz` ile değil).
- **`--assistant <dir>` (Gemma 4 asistanı)**: Google'ın küçük taslak modeli ([E2B](https://huggingface.co/google/gemma-4-E2B-it-assistant), [E4B](https://huggingface.co/google/gemma-4-E4B-it-assistant)), tek CUDA GPU'da Gemma 4'ün yanında. Hedefin kendi KV önbelleğine bakar, taslak başına yaklaşık 0.4 ms sürer ve güven değeri bir adımda 0, 1 ya da 3 taslağın denetleneceğine karar verir (`--spec` içerir; BF16 ve `--hz`, `--kvz` ya da `--bit-split` yok).

**RTX 3050 Laptop (4 GB)** üzerinde ölçüldü, açgözlü kod çözme, **bayt düzeyinde aynı çıktı**:

| Model ve kip | İş yükü | Temel | Spekülatif | Hızlanma |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | Kod düzenleme | `127 tok/s` | **`226 tok/s`** | **×1.78** |
| **Qwen3-0.6B** (`BF16 --spec`) | Yinelenen liste | `127 tok/s` | **`345 tok/s`** | **×2.71** |
| **Qwen3-0.6B** (`--hz --spec`) | Kod düzenleme / Yinelenen liste | `147 / 149 tok/s` | **`194 / 304 tok/s`** | **×1.33 / ×2.03** |
| **Qwen3.5-0.8B** (`BF16 --spec`) | Kod düzenleme | `102 tok/s` | **`277 tok/s`** | **×2.72** |
| **Qwen3.5-0.8B** (`--hz --spec`) | Kod düzenleme | `121 tok/s` | **`246 tok/s`** | **×2.04** |
| **Qwen3.5-0.8B** (`BF16 --mtp`, 400 tok) | Öykü / Özet / Kod / Kod düzenleme | `102 tok/s` | **`129 / 133 / 189 / 253 tok/s`** | **×1.27 – ×2.49** |
| **Qwen3.5-0.8B** (`--hz --mtp`, 400 tok) | Öykü / Özet / Kod / Kod düzenleme | `121 tok/s` | `116 / 121 /` **`171 / 229 tok/s`** | **×1.90'a kadar** |
| **Gemma-4-E2B-it** (`--hz --assistant`, 256 tok) | Hikâye / Açıklama / Kod | `42 / 42 / 43 tok/s` | **`44 / 55 / 59 tok/s`** | **×1.05 – ×1.37** |

Aynı GPU'da `amafloat-serve` üzerinden **örneklemeli istekler** (`top_p 0.95`, en fazla 300 token, her biri tek çalıştırma, **spekülasyonsuzla aynı metin**):

| Model ve mod | Görev | `T = 0` | `T = 0.7` | `T = 1.0` |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (`BF16 --mtp`) | Hikâye | `101 → 139 tok/s` (×1.37) | `95 → 106` (×1.12) | `83 → 87` (×1.05) |
| | Kod | `101 → 202` (×2.00) | `96 → 161` (**×1.68**) | `93 → 136` (**×1.47**) |
| | Kod düzenleme | `100 → 241` (×2.41) | `96 → 212` (**×2.21**) | `94 → 177` (**×1.88**) |
| **Qwen3.5-0.8B** (`--hz --mtp`) | Hikâye | `122 → 118` (×0.97) | `114 → 103` (×0.90) | `98 → 89` (×0.91) |
| | Kod | `121 → 180` (×1.48) | `115 → 149` (×1.30) | `111 → 129` (×1.16) |
| | Kod düzenleme | `119 → 214` (×1.79) | `115 → 194` (**×1.69**) | `112 → 163` (**×1.45**) |
| **Qwen3-0.6B** (`BF16 --spec`) | Hikâye | `122 → 118` (×0.97) | `118 → 111` (×0.95) | `114 → 110` (×0.96) |
| | Kod | `122 → 144` (×1.18) | `118 → 133` (×1.13) | `117 → 143` (×1.23) |
| | Kod düzenleme | `121 → 279` (×2.30) | `117 → 244` (**×2.09**) | `117 → 259` (**×2.21**) |

**T4 üzerinde Nanbeige4.3-3B** (`.amaf`, 400 token); prompt lookup ve DFlash 2 ayrı ayrı normal kod çözmeyle karşılaştırıldı:

| Hedef | İş yükü | Normal | `--spec` (prompt lookup) | `--dflash` (DFlash 2) |
| :--- | :--- | ---: | ---: | ---: |
| **BF16** | Sohbet / Kod / Matematik | `18.7 / 18.7 / 18.6 tok/s` | `19.0 / 24.3 / 23.4 tok/s` (×1.01 – ×1.30) | **`24.7 / 33.4 / 35.3 tok/s`** (**×1.32 – ×1.90**) |
| **`--hz`** | Sohbet / Kod / Matematik | `16.2 / 16.1 / 16.1 tok/s` | `15.5 / 20.3 / 19.2 tok/s` (×0.96 – ×1.26) | **`20.1 / 28.5 / 28.8 tok/s`** (**×1.24 – ×1.79**) |

Ayrıntılar, döngü başına maliyetler ve 8 token'lık doğrulama denemesi: [DFlash 2 ile Nanbeige4.3-3B](model-benchmarks.md#nanbeige-dflash2).

```bash
amafloat-run --model models/qwen3.5-0.8B --hz --mtp --chat --prompt "Refactor this function..."
amafloat-serve --model models/qwen3.5-0.8B --hz --mtp   # açgözlü ve örneklemeli API istekleri
amafloat-run --model models/nanbeige4.3-3b --dflash models/nanbeige4.3-3b-dflash2 --chat --prompt "Write a parser..."
```

---

<a id="bit-split"></a>

## ✂️ Ağırlık VRAM'inin yarısından azı, aynı çıktı (`--bit-split`)

`--bit-split` VRAM'de her ağırlığın yalnızca üst bitlerini, **BF16 boyutunun 43–44 %'ünü** tutar ve diğer bitleri ana makine RAM'ine taşır. VRAM'deki kırpılmış model sonraki token'ların taslağını çıkarır, ardından tam model hepsini tek geçişte denetler. Her token tam ağırlıklardan gelir, bu yüzden açgözlü çıktı normal çalıştırmayla **bit düzeyinde aynıdır**.

```bash
amafloat run ./models/my-model --bit-split     # CUDA build
amafloat serve ./models/my-model --bit-split   # API server
amafloat run ./models/my-model --bit-split grid   # 34 % of the BF16 size, slower
```

| RTX 3050 Laptop 4 GB | Kip | VRAM'deki ağırlıklar | Tepe VRAM | Kod çözme | Bit düzeyinde aynı |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Qwen3-0.6B** | BF16 | `1137 MiB` | `1750 MiB` | `122.1 tok/s` | ✅ |
| | `--hz` | `786 MiB` | `1430 MiB` | `142.4 tok/s` | ✅ |
| | **`--bit-split`** | **`502 MiB`** | **`1206 MiB`** | **`80.7 tok/s`** | ✅ |
| | `--hz --offload 11` (PCIe) | `558 MiB` | `1206 MiB` | `36.3 tok/s` | ✅ |
| | `--hz --offload 11` (CPU) | `558 MiB` | `1206 MiB` | `53.4 tok/s` | ❌ |
| **Gemma 4 E2B** | BF16 | `4384 MiB` | sığmaz | — | — |
| | `--hz` | `2925 MiB` | `3350 MiB` | `42.4 tok/s` | ✅ |
| | **`--bit-split`** | **`1895 MiB`** | **`2328 MiB`** | **`24.5 tok/s`** | ✅ |
| | `--hz --offload 6` (PCIe) | `2416 MiB` | `2998 MiB` | `13.7 tok/s` | ✅ |
| | `--hz --offload 6` (CPU) | `2416 MiB` | `2998 MiB` | `21.6 tok/s` | ❌ |
| **Gemma 4 E4B** | BF16 | `8859 MiB` | sığmaz | — | — |
| | **`--bit-split grid`** | **`3002 MiB`** | **`3439 MiB`** | **`10.4 tok/s`** | ✅ |

- **Sayılar nasıl okunur:** aynı tepe VRAM'de Qwen3-0.6B, PCIe üzerinden `--offload`'a göre **×2.2 daha hızlı** kod çözer, çünkü veri yolundaki tek bir gidiş geliş en çok 12 token'ı denetler. Bu istemlerde taslakların 77–97 %'si doğruydu; yanlış olan zaman kaybettirir, doğruluk kaybettirmez.
- **Ne zaman kullanılır:** model `--hz` ile sığmadığında. Sığıyorsa `--hz` daha hızlıdır.
- **Daha da az VRAM:** `--bit-split grid`, VRAM'de ağırlıkların kaba bir ızgarasını, **BF16 boyutunun 34 %'ünü** tutar (`grid-small`: 30–31 %) ve çıktı yine tam olarak aynıdır. Qwen3-0.6B `1126 MiB` tepe yapar ve 65 tok/s ile, Gemma 4 E2B `1930 MiB` ile 21 tok/s hızında kod çözer: aynı çalıştırmalarda `--bit-split`'ten 15–18 % daha yavaş, 40 % daha çok ana makine RAM'iyle ([sayılar](cli.md#smaller-still---bit-split-grid)).
- **💎 4 GB'lık dizüstünde Gemma 4 E4B:** 8.7 GiB BF16 ağırlık, `--bit-split grid` ve 3.0 GiB sayfa kilitli ana makine RAM'iyle 10.4 tok/s hızında çalışır ([sayılar](cli.md#smaller-still---bit-split-grid)).
- **Bedeli:** bu, bitlerin yerini değiştirir, daha iyi sıkıştırmaz. Ana makine RAM'i ağırlık başına yarım bayt tutar, sayfa kilitli olarak: Qwen3-0.6B için `284 MiB`, Gemma 4 E2B için `1.1 GiB`. İstemler BF16'ya göre yaklaşık 1.4× sürer.
- **API sunucusunda:** örnekleme, yapılandırılmış çıktı, araç çağrıları ve logprob'lar çalışır; yanıtlar aynı seed için BF16 sunucusununkilerdir. Taslak, isteğin örnekleyicisinin bir kopyasıyla tahmin eder: Qwen3-0.6B açgözlü modda 80 tok/s, 0.6 sıcaklıkta 59–69 ve 1.0'da 45 verir.
- **Kapsam:** tek CUDA GPU, aynı anda tek istek, her yoğun model: yalnızca dikkat kullananlar, LFM3, Qwen3.5 ve döngülü Nanbeige, SenseNova-Loop ve Dory 2.0. Qwen4 MoE bunun yerine `--expert-cache` kullanır. T4'te Dory 2.0 4B'nin ağırlıkları `grid` ile 7666 yerine 2665 MiB tutar ([sayılar](cli.md#bit-split-recurrent)). Desteklenmeyen birleşimler hatayla durur. Ayrıntılar: [docs/cli.md](cli.md#half-the-vram-for-the-weights---bit-split).

<details>
<summary><strong><code>--bit-split</code> nasıl çalışır</strong></summary>

- **VRAM'de:** işaret, üs ve 7 mantis bitinin üstteki 3'ü. İşaret ve üssün yüksek bitleri `--hz`'de olduğu gibi Huffman kodludur. Taslak, eksik bitleri aralıklarının ortasıyla doldurur.
- **Ana makine RAM'inde:** alttaki 4 mantis biti. Denetim için parça parça GPU'ya gider, VRAM'deki bitlerle birleşip özgün BF16 ağırlıklarını oluşturur, kullanılır ve atılır.
- **Tasarım gereği tam:** denetim, BF16 çekirdeklerini normal çalıştırmayla aynı toplama sırasıyla çalıştırır; bu yüzden yalnızca token'lar değil logitler de bit bit eşleşir.
- **Denetlendi:** her BF16 bit örüntüsü bölmeden sağ çıkar; token'lar ve tüm logitler beş gerçek modelde ve çok sayıda reddedilen taslak içeren yapay modellerde karşılaştırıldı. Gemma 4 E2B, BF16 ağırlıkları sığmadığı için `--hz` ile karşılaştırıldı. Gemma 4 E4B bir referans çalıştırmayla karşılaştırılmadı; aynı kodu kullanır.

</details>

---

<a id="qwen4-moe"></a>

## 🧩 Tüketici donanımında büyük MoE: Qwen4-35B-A3B

**Qwen4-35B-A3B** (40 katman, 256 yönlendirilen uzmandan en iyi 8'i, n-gram embedding'leri) **BF16'da 114 GB** tutar (diskte `.amaf` olarak `76.3 GB`). AmaFloat paylaşılan katmanları VRAM'de tutar, katman başına yalnızca etkin 8 uzmanı PCIe üzerinden ana makine RAM'inden aktarır ve **`--hz`** ile yönlendirilen uzmanları **73%**'e sıkıştırır (`61440 → 44920 MiB`) — bu, 32 GB'lık bir GPU bütçesinde (`--expert-vram 24000`) ana makine RAM'ini **17 GiB** azaltır ve kod çözmeyi **+45%** hızlandırır (`15.3 → 22.3 tok/s`).

**`--expert-cache`** eklenince uzman VRAM bütçesi, DMA ile dolan dinamik bir sık kullanılan uzman önbelleğine dönüşür: uzman seçimlerinin **89.8%**'i VRAM'de bulunur ve kod çözme aynı çıktıyla **`57.1 tok/s` (×2.6)** düzeyine çıkar. CUDA'da her uzman bir kez, VRAM'de ya da ana makine RAM'inde tutulur: bu bütçede `44920 MiB` yerine **`22217 MiB`** ana makine RAM'i, hızın yaklaşık 2%'si karşılığında. Tüm uzmanlar ana makine RAM'indeyken model yalnızca **`4129 MiB` VRAM** ile çalışır (`12.6 tok/s`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="L40S üzerinde Qwen4-35B-A3B: BF16 ve --hz uzman yerleşimleri için yönlendirilen uzmanların kullandığı ana makine RAM'i ve kod çözme hızı" width="900">
</picture>

Yerleşim ve prefill ölçümlerinin tamamı: [docs/model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram).

### 💻 Aynı model 4 GB'lık dizüstünde

**16 GB RAM'li RTX 3050 4 GB**'da uzmanlar NVMe SSD'den akıtılır, en sık kullanılanlar RAM ve VRAM'de tutulur, sonraki katmanınkiler önceden okunur: kuantalamasız **yaklaşık 7 tok/s** (kaynaktan CUDA derlemesi).

```bash
python3 scripts/run_qwen4.py   # GPU ve RAM'inize göre ayarları seçer
```

Çalışma şekli, ölçümler ve sınırlar: [docs/i18n/tr/qwen4-laptop.md](qwen4-laptop.md).

### 🎬 Aynı dizüstünde sesli video

**MiniMax H3 pruned** ve 32B metin kodlayıcısı, **BF16 olarak 91.7 GB**, ComfyUI'de 5 saniyelik sesli bir klibi (960×544) **yaklaşık 11 dakikada** üretir: niceleme yok, 4 adımlık turbo LoRA ile, ağırlıklar SSD'den okunur. İş akışı ve ölçümler (İngilizce): [docs/big-models-laptop.md](big-models-laptop.md#minimax-h3).

---

<a id="kvz"></a>

## 🗜️ Kayıpsız KV önbelleği (`--kvz`)

`--kvz`, K ve V önbellek satırlarını anında, **bit düzeyinde kayıpsız** sıkıştırır (satır başına `2 × head_dim` yerine `1.5 × head_dim + 8` bayt → **0.77–0.81×** KV VRAM'i; Muse Glimmer'da 0.84×); ender aykırı değerler için gerektiğinde açılan bir taşma havuzu vardır. **CUDA, Vulkan ve Metal** üzerinde Llama benzeri modeller, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer ve Qwen4'te desteklenir (Dory 2.0'da değil).

| Model | Bağlam | KV önbelleği (BF16 → `--kvz`) | Oran | Kod çözmeye etkisi | Taşma havuzu |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-8B** (`--hz`, T4) | `8192` | `1152 → 909 MiB` | **0.79×** | `+0.9%` (`76.79 → 77.51 ms/tok`) | `0.67 MiB` |
| **Qwen2.5-7B** (`--hz`, T4) | `8192` | `448 → 356 MiB` | **0.80×** | `+0.4%` (`70.91 → 71.17 ms/tok`) | `0.03 MiB` |
| **Qwen3.5-9B** (`--hz`, T4) | `8192` | `256 → 198 MiB` | **0.77×** | `+1.6%` (`75.25 → 76.42 ms/tok`) | `0.01 MiB` |
| **SenseNova-Loop-9B** (`--hz`, T4) | `8192` | `448 → 347 MiB` | **0.77×** | — | `0 MiB` |
| **Llama-3.2-3B** (T4) | `8192` | `896 → 705 MiB` | **0.79×** | `+2.9%` (`30.93 → 31.81 ms/tok`) | `0 MiB` |
| **Qwen3-0.6B** (RTX 3050) | `4096` | `448 → 354 MiB` | **0.79×** | `10.66 → 12.15 ms/tok` (~3.9k ctx) | `0.28 MiB` |
| **Gemma 4 E2B** (`--hz`, RTX 3050) | `4096` | `72 → 57 MiB` | **0.80×** | `+0.0%` (`27.18 → 27.19 ms/tok`, ~3.9k ctx) | `0.05 MiB` |

<details>
<summary><strong><code>--kvz</code> nasıl çalışır ve model bazında ayrıntılar</strong></summary>

- Her satır, işaret + mantis için bir bayt ve satırın en büyük üssüne göre 4 bitlik bir üs kodu ile en çok 3 kaçış üssü içeren 8 baytlık bir başlık saklar; daha çok kaçışı olan satırlar, gerektikçe büyüyen bir taşma havuzuna ham olarak gider (havuzu tüketen bir prefill parçası, büyümeden sonra yeniden çalıştırılır).
- Toplu prefill, BF16 ile bit düzeyinde aynı bir önbellek yazar. Kod çözme dikkati her K/V satırını GQA sorgu başlığı çifti başına bir kez okuyup çözer ve anahtarları bloklara böler. 0.3.0'dan beri bölme `--kvz` ile de onsuz da aynıdır, bu yüzden logitler bit düzeyinde aynıdır; öncesinde toplama sırası farklı olabiliyordu (`|ΔPPL| ≤ 0.2%`).
- RTX 3050'de `8192` bağlamla Qwen3.5-0.8B (`head_dim 256`, `0.77×`) `96 → 74 MiB` düşer ve ~6.7k token'da `12.66 → 11.15 ms/tok` ile kod çözer (KVZ anahtarları boştaki bloklara böler). Qwen4'te (`--kv-host` ile de) QSA yalnızca seçilen KVZ satırlarını yazar ve çözer.

</details>

---

<a id="cachez"></a>

## 💬 Sıkıştırılmış konuşma önbelleği (`--cachez`)

`amafloat-serve` önceki sohbetleri ana makine RAM'inde tutar, böylece birine geri dönmek prefill'ini atlar. `--cachez` onları **bit düzeyinde aynı olarak, yerin yaklaşık ⅔'ünde** saklar: `--cache-ram` 1.5× daha çok sohbet tutar ve geri yüklenen sohbet aynı token'lar ve logitlerle sürer. KV satırlarını ve yinelemeli durumları (Gated DeltaNet, kısa evrişimler), konuşma önbelleği olan her motorda sıkıştırır: CUDA, Vulkan ve Metal.

| RTX 3050 Laptop, i5-11400H | Önbellekteki sohbet | Sohbet başına RAM (normal → `--cachez`) | Oran | Kod çözme | Sohbet değiştirmenin ek süresi |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (DeltaNet + dikkat) | `1.0k tokens` | `32.2 → 22.4 MiB` | **0.70×** | `100.1 → 100.1 tok/s` | `+0.02 s` |
| | `2.7k tokens` | `52.5 → 35.0 MiB` | **0.67×** | `97.9 → 97.9 tok/s` | `+0.03 s` |
| **Qwen3-0.6B** (yalnızca dikkat) | `1.0k tokens` | `115 → 75 MiB` | **0.65×** | `112.9 → 112.8 tok/s` | `+0.06 s` |
| | `2.7k tokens` | `305 → 197 MiB` | **0.64×** | `98.0 → 95.0 tok/s` | `+0.12 s` |

- **Ne sıkışır:** KV satırları **0.65×** düzeyine, Gated DeltaNet durumları (ne kadar kısa olursa olsun Qwen3.5-0.8B sohbeti başına 18 MiB) **0.73–0.74×** düzeyine.
- **Bedeli:** kaydedilen sohbet arka planda, düşük öncelikli iş parçacıklarında sıkıştırılır ve bu bitmeden de geri yüklenebilir. Bir sohbete döndüğünde beklenecek tek şey açma işlemidir. Geçişten sonra, önceki sohbet sıkıştırılırken yanıtın ilk yarım saniyesi 3 %'e kadar daha yavaş çözülebilir (tablo tam olarak bu bölümü gösterir: 48 token). Sıkıştırılana kadar en çok iki kayıtlı sohbet, `--cache-ram`'e ek olarak tam boyutunu kaplar.
- **`--kvz` ile:** ikisi birlikte çalışır; etkin sohbet daha az VRAM, kayıtlılar daha az RAM kullanır. `--kvz` satırları normal satır olarak kaydedilir ve geri yüklemede yeniden kodlanır. Qwen3.5-0.8B'de 1.0k–2.7k token'lık bir sohbete dönmek ikisiyle birlikte 0.10–0.13 s sürer.
- **Denetlendi:** kaydet → sıkıştır → geri yükle sonrasında her durumun SHA-256'sı ve Qwen3.5-0.8B üzerinde, ortasında on tahliye olan 200 token'lık açgözlü bir çalıştırmanın tüm logitleri; BF16 ve `--hz`'de, `--kvz` ile ve onsuz.

<details>
<summary><strong><code>--cachez</code> nasıl çalışır</strong></summary>

- **KV satırları:** kanalının ortalamasına göre üs, kanalın alışılmış işaretine göre işaret ve en üst mantis biti rANS ile kodlanır; bağlam, kanalın dağılımının biçimidir. Diğer altı mantis biti rastgele görünür ve olduğu gibi saklanır.
- **DeltaNet durumları:** bir durum, dış çarpımların sönümlenen toplamıdır ve bazı katmanlarda düşük ranka yakındır. Her 128 × 128 matris ya kuantize düşük ranklı çarpanlar ve her değere olan kesin tamsayı uzaklığı olarak ya da satır ve sütun ölçeklerinden tahmin edilen üsler olarak saklanır; hangisi küçükse.
- **Güvenlik:** her parça bir CRC-32 taşır. Biri eşleşmezse sunucu o kaydı atar ve istemi yeniden çalıştırır.
- **VRAM'de değil:** etkin durumlar ham kalır. Sabit boyutlu bir biçim, 1.5 GB'lık bir modelde yaklaşık 2 MiB kazandırırdı; çekirdek durumu yerinde güncellediği için de sığmayan bir değer geri getirilemezdi.

</details>

---

<a id="variants"></a>

## 🧬 Model varyantları (`--base`, `--variant`)

Bir modelin düzenlenmiş kopyası (abliteration ve diğer düşük ranklı düzenlemeler) diskte neredeyse hiç, VRAM'de ise modelin küçük bir bölümü kadar yer tutar. İkisi de **bit düzeyinde aynıdır**: delta, türetilmiş `.safetensors` dosyasını bayt bayt geri verir.

```bash
# On disk: only the difference from the base model
amafloat compress --base base/model.safetensors derived/model.safetensors derived.amaf
amafloat decompress derived.amaf restored.safetensors --base base/model.safetensors

# In VRAM: serve both, the request's "model" picks one
amafloat-serve --model base --hz --variant heretic=derived.amaf
```

| LFM3-1.7B + LFM3-1.7B-heretic | Varyantsız | Varyantlarla |
| :--- | ---: | ---: |
| Diskte ikinci model | `3.458 GB` | **`17.2 MB`** |
| İkisinin VRAM'deki ağırlıkları (`--hz`) | `4500 MiB` (4 GB'a sığmaz) | **`2805 MiB`** |
| Kod çözme, RTX 3050 | `58.5 tok/s` | `58.2 tok/s` |

- **Disk:** temel modeldekilerle aynı tensörler birer başvurudur; düzenlenen matris, rank-1 çarpan çifti ve ağırlık başına kesin düzeltme olarak saklanır. Burada 286 tensörün 242'si aynı, 44'ü delta; kodlama 13 s sürer.
- **VRAM:** aynı tensörler bir kez yüklenir; yalnızca düzenlenen matrisler kendi sıkıştırılmış kopyasını alır. Çekirdekler değişmez ve varyantın çıktısı, türetilmiş modelin kendi çalıştırmasıyla aynıdır.

> [!NOTE]
> Delta, düzenleme düşük ranklıysa işe yarar. Sıradan bir ince ayar her ağırlığı bağımsız değiştirir; o zaman `compress --base` bu tensörleri her zamanki gibi saklar. `--variant`, CUDA megakernel'inde LFM3 içindir; `--kvz`, `--spec`, `--parallel` ya da `--gpus` olmadan.

---

## 🧩 Sıkıştırılmış modellerde LoRA, DoRA ve Heretic (`amafloat mod`)

LoRA, rsLoRA, DoRA, IA³, Heretic, delta ya da yedek ağırlıkları bir `.amaf` modeline onu açmadan uygulayın: yeni bir
modele birleştirilmiş ya da yanında bir katman (overlay) olarak.

```bash
amafloat mod merge ./model ./model-styled -m ./my-lora@0.8
amafloat mod overlay ./model ./styled -m ./my-lora@0.8 && amafloat run ./model --overlay ./styled
```

Değişikliğin dokunmadığı ağırlıklar bitlerini aynen korur; overlay ile birleştirme aynı bitleri verir.
Rehber ve ölçümler: [docs/modifications.md](modifications.md).

---

<a id="diffusion"></a>

## 🎨 Difüzyon modelleri: `diffusers` ve ComfyUI

**`amafloat-torch`**, herhangi bir PyTorch `Linear`, `Conv` ya da `Embedding` katmanının BF16 ağırlıklarını VRAM'de Huffman kodlu tutar (BF16'nın ~69%'u) ve her grubu çalıştırmadan hemen önce yan bir CUDA akışında önceden getirip çözer — sonuç **bit düzeyinde aynı latent'ler ve bayt düzeyinde aynı PNG'lerdir**. Boş VRAM elverdikçe en sık kullanılan katmanları BF16 olarak çözülmüş tutmak için **`set_budget()`** kullan.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB: diffusers'ta SANA 600M ve ComfyUI'de Wan2.1 1.3B için VRAM'deki denoiser ağırlıkları ve üretim sırasındaki tepe VRAM, BF16 ve AmaFloat" width="900">
</picture>

| İş yükü (RTX 3050 4 GB) | Denoiser VRAM'i | Tepe VRAM | Adım başına ek yük | BF16'ya göre çıktı |
| :--- | ---: | ---: | ---: | :--- |
| **SANA 600M** (`diffusers`, 1024²) | `1124 → 835 MiB` | `1815 → 1535 MiB` (**−280 MiB**) | `+2.2%` (2048²'de `+0.7%`) | **Bayt düzeyinde aynı PNG** |
| **Wan2.1 1.3B** (`ComfyUI`, 480×320×17f) | `2704 → 1922 MiB` | `3370 → 2474 MiB` (**−896 MiB**) | `+2.4%` (768 MiB bütçeyle `+1.0%`) | **Bit düzeyinde aynı latent'ler** |

```python
import amafloat
amafloat.compress(pipe.transformer)   # one line: Huffman-coded weights in VRAM, bit-identical output
amafloat.set_budget(pipe.transformer) # optional: fill free VRAM with resident BF16 layers for full speed
```

Tam `diffusers` API'si, `save`/`load`, ComfyUI düğümleri ve hız–bütçe eğrileri: [docs/diffusion.md](diffusion.md) ve [comfyui/README.md](comfyui.md).

<sub>🎨 Aynı anda birden çok LoRA; kayıpsız sıkıştırılmış saklanır, etkin olmayanlar VRAM kullanmaz: <a href="diffusion.md#lora">Multi-LoRA</a> (<code>amafloat-torch</code> 0.3.0'dan itibaren).</sub>

### ComfyUI düğümlerini kurma

ComfyUI klasöründe tek komut, derlenecek bir şey yok ([Windows portable](comfyui.md#-install), [resimli kılavuz](comfyui.md)):

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

### ComfyUI için topluluk checkpoint'leri

[GavChap](https://github.com/GavChap), OpenMOSS-Team'in [MOSS Image Base](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_base_bf16.amaf.safetensors) ve [MOSS Image SFT](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_sft_bf16.amaf.safetensors) modellerini AmaFloat'a dönüştürdü. Her checkpoint 10.16 GB'tan 7.00 GB'a indi (31.18% daha küçük).

GavChap'in denemelerinde SFT, LoRA'lı ve LoRA'sız olarak BF16 referansıyla pikseli pikseline aynı görüntüleri üretti. Kurulum yönergeleri ve doğrulama ayrıntıları için [model kartına](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat) bak.

---

<a id="speech"></a>

## 🗣️ Metinden sese: Qwen3-TTS

**`amafloat-tts`** ve `amafloat-serve` içindeki **`/v1/audio/speech`**, [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts) ile 10 dil konuşur; 4 GB'lik bir dizüstünde gerçek zamandan hızlıdır. Ağırlıklar VRAM'de Huffman kodlu kalır. **1.7B model BF16 olarak 4 GB'ye sığmaz; sıkıştırılmış hâliyle orada gerçek zamanın 1.8 katı hızda çalışır.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="RTX 3050 4 GB: Qwen3-TTS'nin VRAM'deki ağırlıkları ve hızı, BF16 ve AmaFloat" width="900">
</picture>

| Model (RTX 3050 4 GB) | VRAM'deki ağırlıklar | Hız, × gerçek zaman | İlk ses | BF16'ya göre çıktı |
| :--- | ---: | ---: | ---: | :--- |
| **[0.6B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-CustomVoice-AmaFloat)**, 9 hazır ses | `1056 → 725 MiB` (**−31%**) | `2.5 → 2.8` | `279 → 261 ms` | **Bayt bayt aynı ses** |
| **[1.7B VoiceDesign](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat)**, tarifinize göre bir ses | BF16 sığmıyor → `1982 MiB` | `1.8` | `414 ms` | **Bayt bayt aynı ses** (T4) |

Ayrıca hazır: aynı 9 ses ve üslup talimatlarıyla [1.7B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-CustomVoice-AmaFloat), ve **kısa bir kayıttan ses kopyalayan** [0.6B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-Base-AmaFloat) ile [1.7B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-Base-AmaFloat) (`--ref-audio`).

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --features cuda
hf download AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat --local-dir models/tts
./target/release/amafloat-tts --model models/tts --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

[🔊 Model sayfalarında dinleyin](https://huggingface.co/collections/AmaLS367/amafloat-voice-6b3627ab8edf9a7e5fc6233a) · Sesler, sunucu seçenekleri ve orijinalle karşılaştırma: [docs/speech.md](speech.md)

<sub><code>pip install -U amafloat</code> (0.4.0 veya üstü), Windows ve Linux'ta Vulkan için <code>amafloat-tts</code> programını kurar. Linux'ta NVIDIA ile daha hızlısı: <a href="https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz"><code>amafloat-colab.tar.gz</code></a> içindeki CUDA programları; CUDA 13 kitaplıkları gerekir.</sub>

---

<a id="vulkan-engine"></a>

## 🌐 Platformlar arası arka uçlar: Vulkan ve Metal

### Vulkan motoru (`amafloat-run --backend vulkan` / `pip install amafloat`)

Hızlı motorun işlem listesini **AMD, Intel ve NVIDIA** GPU'larda, BF16 ve `--hz` için aynı GEMV toplama sırasıyla çalıştırır; bu yüzden logitleri bit düzeyinde aynıdır. Llama benzeri modelleri, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4 (yoğun), Muse Glimmer 1.5 ve Qwen4 MoE'yi (`--expert-vram`, `--expert-cache`, `--kv-host`), ayrıca `--kvz`, toplu prefill ve konuşma anlık görüntülerini destekler.

| Model (RTX 3050 Laptop, Vulkan) | BF16 kod çözme | `--hz` kod çözme | Toplu prefill (`~2.3k` tok) | CPU ref. göre (200 adım) |
| :--- | ---: | ---: | ---: | :--- |
| **Qwen3-0.6B** | `112 tok/s` | **`116 tok/s`** | `806 / 770 tok/s` (**×6.1 / ×5.9**) | max \|Δlogit\| 0.56 |
| **Qwen3.5-0.8B** | `93 tok/s` | **`97 tok/s`** | `1220 / 1134 tok/s` (**×8.9 / ×8.2**) | max \|Δlogit\| 0.38 |
| **Gemma 4 E2B** (yalnızca `--hz`) | — | **`35 tok/s`** | `353 tok/s` (**×8.8**) | maks \|Δlogit\| 0.94 (CUDA'ya göre) |
| **Qwen4 MoE** (6 katmanlı deneme) | — | — | `3611 tok/s` (**×4.7**) | max \|Δlogit\| 0.60 |

```bash
cargo build --release -p amafloat-engine --no-default-features --features vulkan --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --backend vulkan --hz --chat --prompt "Hi"
target/release/vk-check --model models/qwen3-0.6b --chat --both   # compare against CPU reference
```

<details>
<summary><strong>Vulkan motorunun teknik ayrıntıları ve aygıt gereksinimleri</strong></summary>

- **Çalışma modeli**: bir token'ın her işlemi tek bir hesaplama dispatch'idir (`shaders/ops.comp`, işlem tablosunu buffer device address ile okur); aralarına bariyer konarak bir komut arabelleğine bir kez kaydedilir. RTX 3050'de CUDA megakernel'i daha hızlı kalır (Qwen3-0.6B'de `127/147`, Vulkan `112/116`, BF16/`--hz`), çünkü dispatch bariyerleri işlemler arasında GPU'yu boşta bırakır.
- **Toplu prefill**: istemler en çok 256 token'lık parçalarla çalışır (`AMAF_VK_PF_SECS`, `AMAF_VK_PF_MB`, 16 token'dan başlayan tembel arabellek büyümesi ve otomatik geri düşme, 16 girdilik LRU grafik önbelleği, `AMAF_VK_PREFILL=0` kapatır). Intel UHD'de (TGL) prefill `10 → 28 tok/s` hızlanır (534 token). Toplu çalışan bir istem, token token çalışandan farklı yuvarlanır: BF16'ya toplu prefill için VRAM kalmaz ama `--hz`'ye kalırsa logitleri farklı olabilir; ikisinde de `AMAF_VK_PREFILL=0` ile bit düzeyinde aynıdır. Toplu işlenen istem, token token işlenenden farklı yuvarlar: BF16'ya toplu işleme için VRAM kalmayıp `--hz`'ye kaldığında logit'ler farklı olabilir; ikisinde de `AMAF_VK_PREFILL=0` ile bit düzeyinde aynıdır.
- **`--kvz` ve anlık görüntüler**: bit düzeyinde aynı KVZ (`--ctx 2048` ile `Gemma 4 E2B`: KV `36 → 27.6 MiB`; 300 token'da `Qwen3-0.6B`: 109 KB taşma). Anlık görüntüler tüm modellerde, `--kvz` ile de çalışır.
- **Gereksinimler**: buffer device address, scalar block layout, 16 bit depolama, `shaderInt64` ve 32'lik alt grup boyutu olan Vulkan 1.2 (wave64, 32 şeritlik iki küme olarak çalışır). Derlemek için `glslc` gerekir (`GLSLC=path`). `lavapipe` desteklenmez. AMD'de çalışır ama henüz ayarlanmadı: raporlar: Strix Halo raporları [#25](https://github.com/AmaLS367/AmaFloat/issues/25), Radeon RX 9070 raporu [#48](https://github.com/AmaLS367/AmaFloat/issues/48). Intel UHD (TGL) doğru çalışır (Gemma 4 E2B'de `0.2 tok/s`).
- **Doğrulama**: `AMAF_REQUIRE_VULKAN=1` / `scripts/check.sh --vulkan` (`.github/workflows/vulkan-hw.yml` içinde de yinelenir).

</details>

<a id="metal-engine"></a>

### Metal motoru (`amafloat-run --backend metal`)

> [!NOTE]
> Mac olmadan geliştirildi: üretilen MSL 3.0 bir CPU emülatöründe test ediliyor, Metal host kodu `aarch64-apple-darwin` için derleniyor. Gerçek donanımdaki ilk çalıştırmalar (M3 Max, Qwen3-0.6B ve Qwen3-8B) BF16 ve `--hz` için aynı logit'leri veriyor; `--hz` ağırlık belleğinin %28–30'unu kazandırıyor ama BF16 hızının %35–42'siyle çözüyor ([sonuçlar](../../community-benchmarks.md#12-apple-m3-max)). Benchmark ve ayar katkıları beklenir!

`amafloat-gpu`'nun `device.rs` API'si üzerinde birebir aynı Rust motorunu (`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`) paylaşır; `ops.comp` derleme sırasında derlenir (`glslc` → `spirv-cross --force-temporary` → MSL 3.0). Birleşik bellekli Apple Silicon'da tüm arabellekler paylaşılan belleği kullanır (kopyasız Qwen4 uzmanları, `--kv-host` ve prefill çalışma alanı). Vulkan'ın tüm modellerini ve bayraklarını destekler (`--hz`, `--kvz`, toplu prefill, anlık görüntüler, `amafloat-serve`).

| Metal yolunun doğrulanması (CPU MSL emülatörü) | Referansa göre (teacher-forced) | BF16 vs `--hz` | Normal KV'ye göre KVZ |
| :--- | :--- | :---: | :---: |
| **Qwen3-0.6B** | maks \|Δlogit\| 0.28 (CPU ref.), açgözlü aynı | bit düzeyinde aynı | bit düzeyinde aynı |
| **Qwen3.5-0.8B** | maks \|Δlogit\| 0.47, açgözlü aynı | bit düzeyinde aynı | bit düzeyinde aynı |
| **Gemma 4 E2B** `--hz` | CUDA megakernel'ine göre maks \|Δlogit\| 0.63 | — | — |
| **Qwen4 MoE** (6 katmanlı deneme) | max \|Δlogit\| 0.06 (Vulkan: 0.06) | bit düzeyinde aynı | — |
| **2 katmanlı yapay paket** (Qwen3, LFM3, Nanbeige, Phi-3, Qwen4) | `cargo test` paketinin tamamı (`KVZ`, `--kv-host`, `--expert-cache`, prefill geri düşmesi, anlık görüntüler) | ✅ | ✅ |

```bash
# On macOS (needs `brew install shaderc spirv-cross`):
cargo build --release -p amafloat-engine --no-default-features --features metal --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --hz --chat --prompt "Hi"   # metal is default on macOS without CUDA
```

<details>
<summary><strong>Metal emülatörü ve macOS derlemesi üzerine notlar</strong></summary>

- Apple GPU'larda threadgroup belleği 32 KB'tır (bf16 olarak hazırlanan matris girdisi `K` = 15360'a kadar sığar; Muse Glimmer 30B'nin MLP'si gibi daha genişleri cihaz belleğinde hazırlanır). `AMAF_MTL_CORES` tahmin edilen GPU çekirdek sayısını değiştirir; `AMAF_MTL_U64=1` 64 bit akışlı derlemeleri seçer.
- Linux'ta CPU emülatörüyle denetim: `AMAF_TEST_BACKEND=metal cargo test --release -p amafloat-engine --no-default-features --features metal-emu --test vulkan_synthetic`.

</details>

<a id="vulkan-metal"></a>

### Bağımsız GPU çekirdekleri (`amafloat-gpu`)

`mistral.rs` çekirdek kümesi (`hgemv` + bias, `dequant_bf16`, `gather_rows`) ve 8 bit `hgemv8` (`LB = 8 / 10 / 12`), Vulkan compute (GLSL → SPIR-V) ve Metal (MSL) ile yazıldı; `reference.rs` ile bit düzeyinde aynıdır.

`gpu-bench` (Vulkan, RTX 3050 Laptop, Qwen3.5-0.8B katman 0 matrisleri — Huffman ve normal BF16):

| Matris | BF16 | Huffman (Vulkan) | Vulkan'da hızlanma | CUDA (`gemv-bench hg`) |
| :--- | ---: | ---: | ---: | ---: |
| `mlp.gate_up` 7168×1024 | `92.0 us` | `98.1 us` (`--gps 32` ile `71.5 us`) | x0.94–1.26 | x1.29 |
| `mlp.down` 1024×3584 | `46.3 us` | `37.2 us` | x1.24 | x1.26 |
| `delta.in_proj` 8192×1024 | `102.5 us` | `81.2 us` | x1.26 | x1.28 |
| `delta.out_proj` 1024×2048 | `27.6 us` | `23.8 us` | x1.16 | x1.17 |
| `lm_head` 248320×1024 | `3027 us` | `2165–2266 us` | **x1.34–1.40** | x1.31 |

<details>
<summary><strong><code>amafloat-gpu</code> komutları ve donanım notları</strong></summary>

```bash
cargo run --release -p amafloat-gpu --bin gpu-bench -- list                      # Vulkan devices
cargo run --release -p amafloat-gpu --bin gpu-bench -- --device 1 all           # check + benchmark
cargo run --release -p amafloat-gpu --bin gpu-bench -- --backend metal all      # on macOS
cd crates/amafloat-gpu && tools/metal-emu/run.sh ../../models/qwen3.5-0.8B      # MSL on the CPU
```

- RTX 3050 (FTZ kopyası) ve Intel UHD (TGL) iGPU (`DenormPreserve`) üzerinde bit düzeyinde aynı olduğu doğrulandı. Intel UHD, SIMD32 yazmaç taşmaları (333 taşma) yüzünden BF16'dan ~10× yavaştır.
- 8 bit (`LB = 10`, FP8 / INT8 varsayılanı): Vulkan'da normal 8 bite göre x0.58–0.62 (`LB = 12` ile x0.45); CUDA x0.67–0.79. `AMAF_VK_STATS=1` pipeline istatistiklerini yazdırır.

</details>

---

<a id="how-it-works"></a>

## ⚙️ Nasıl çalışır

Her BF16 değeri **8 bitlik bir yüksek bayttan** (işaret + 8 üs bitinin üstteki 7'si — eğitilmiş sinir ağlarında çok çarpık) ve **8 bitlik bir düşük bayttan** (son üs biti + 7 mantis biti — neredeyse tekdüze entropi) oluşur.

```
BF16 weight [16 bits] ──┬──► High byte (sign + exp[7:1])   ──► Canonical Huffman (len ≤ 8, 256-entry LUT)
                        └──► Low byte  (exp[0] + mantissa) ──► Stored raw (natural row-major order)
```

`mistral.rs` içinde (`AmaFloatLayer`) ağırlıklar VRAM'de sıkıştırılmış kalır ve her işlem kendi yoluna gider:

```
                   ┌── M == 1 (Decode) ─────► amafloat_hgemv (register Huffman decode + FMA + bias)
AmaFloatLayer ─────┼── M > 1  (Prefill) ────► amafloat_dequant_bf16 (temp BF16) ─► cuBLAS matmul ─► drop
                   └── Embedding lookup ────► amafloat_gather_rows (O(1) slice, warp-per-row decode)
```

<details>
<summary><strong>Teknik derinlemesine bakış: GPU düzeni, yazmaçlarda kod çözme, toplu prefill ve spekülatif doğrulama</strong></summary>

- **Düzen (`crates/amafloat-core/src/hgemv.rs` &amp; `hgemv2.rs`)**: yüksek baytta kanonik Huffman (`≤ 8` bit → paylaşılan bellekte 256 girdilik LUT), düşük bayt ham. Satırlar `R = 4` ile gruplanır, gruplar dilimlere ayrılır; birleşik okumalar için sözcük sütunlarında şerit başına 4 bağımsız bit akışı vardır. HZ2 (CUDA megakernel'inde varsayılan) ileri ve geri akışları çift başına yükseklikle ve `L2::128B` önceden getirme ipuçlarıyla eşler.
- **Kod çözme döngüsü ve zamanlama**: sola hizalı 64 bitlik yazmaç arabelleği bir sözcük önceden doldurulur; FMA'lar `dot8` değerlendirme sırasını korur. Megakernel warp'ları dilimleri atomik bir iş kuyruğundan çeker ve ilk dilimi ızgara bariyerinden önce L2'ye ısıtır.
- **Rastgele satır erişimi (embedding'ler)**: megakernel'de her 4. grupta bit konumları (~3.8 MB), `mistral.rs`'te (`amafloat_gather_rows`) ise ek VRAM olmadan O(1) dilim bulma + satır başına bir warp ile kod çözme.
- **Yazmaç / güç profili**: `128` yazmaç, `2` blok/SM, `0` taşma. 40 W'lık RTX 3050 Laptop'ta kod çözücü ALU ile sınırlıdır (`~1360 MHz`, BF16 için `~1560 MHz`).
- **Toplu prefill**: `AMAF_PREFILL_T` (512; `--hz` ile bir kez çözülen matris 2 parçaya, `--offload` ile bir kez kopyalanan matris 4 parçaya yeter) boyutlu parçalarda token başına işlem tabloları; GEMV'ler `pf_stage` → `pf_dequant` → cuBLAS GEMM → `pf_finish` olur; `sm_80+`, FlashAttention-2 tarzı tensör çekirdeği dikkatini kullanır (`fattn.cu`).
- **Spekülatif doğrulama (`SPEC_T = 4`)**: her ağırlığı 4 aday token için bir kez, kod çözmenin toplama sırasıyla aynen çözer; DeltaNet/conv halkaları kabul edilen durumları kaydedip geri yükler, böylece açgözlü çıktılar bayt düzeyinde aynı kalır.
- **Mikro ölçüm**: `gemv-bench hg` Huffman'ı BF16'ya karşı yalıtılmış olarak ölçer (RTX 3050'de `x1.17–1.31`); `-DHZ_TRACE` ile `--profile` blok başına zaman çizelgeleri verir.

</details>

---

<a id="architecture"></a>

## 🏗️ Mimari ve depo düzeni

| Bileşen | Görev |
| :--- | :--- |
| [`crates/amafloat-core`](../../../crates/amafloat-core) | Saf Rust (sıfır ML/GPU bağımlılığı) Huffman, varbit (`1..=64` bit) ve gizli kuantizasyon ızgarası codec'i (`rowint.rs`), `.amaf` kabı (v3–v6, v1 ve v2'yi okur; tensör başına CRC-32), safetensors okuyucu, entropi istatistikleri, GPU düzenleri (`hgemv.rs`, `hgemv2.rs`) ve rayon ile CPU GEMV / geri açma / satır toplama (`cpu.rs`) |
| [`crates/amafloat-cli`](../../../crates/amafloat-cli) | `amafloat` CLI'si: `run`, `serve`, `benchmark`, `pull`, `models`, `list`, `doctor`, `analyze`, `compress`, `decompress`, `verify`, `check`, `info`, `bench`, `scan`, `mod` ([kılavuz](cli.md)) |
| [`crates/amafloat-mods`](../../../crates/amafloat-mods) | `.amaf` modelleri için ağırlık değişiklikleri (LoRA, DoRA, IA³, Heretic, delta, değiştirme): CPU ve CUDA'da birleştirme ve overlay ([belgeler](modifications.md)) |
| [`crates/amafloat-scan`](../../../crates/amafloat-scan) | `amafloat scan`'in arkasındaki örüntü tarayıcı: `.gguf`, `.safetensors` ve `.amaf` modellerinde sıkıştırılabilir yapı bulur ve değerini bayt olarak hesaplar ([belgeler](cli.md#pattern-scan)) |
| [`crates/amafloat-engine`](../../../crates/amafloat-engine) | Kalıcı CUDA megakernel'i (`fast.rs`, `fast_q4.rs`, `mega.cu`, `--spec`/`--mtp`, `--kvz`, toplu prefill), Vulkan ve Metal motorları (`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`), candle referansları (`qwen35.rs`, `llama.rs`, `qwen4.rs`), `amafloat-run`, OpenAI/Ollama/Anthropic `amafloat-serve`, `gemv-bench`, `vk-check` |
| [`crates/amafloat-gpu`](../../../crates/amafloat-gpu) | Vulkan (`amafloat.comp`, `vulkan.rs`) ve Metal (`amafloat.metal`, `metal.rs`) çekirdekleri (BF16 / 8 bit GEMV, geri açma, toplama); `device.rs` arkasında birleşik motor çekirdekleri (`ops.comp` → SPIR-V / MSL); CPU kopyası (`reference.rs`), `gpu-bench`, CPU'da MSL emülatörleri (`tools/metal-emu`, `emu.rs`) |
| [`crates/amafloat-cuda`](../../../crates/amafloat-cuda) | CLI ile PyTorch bağdaştırıcısının ortak CUDA blok/sözlük çözücüleri, VRAM ölçümleri ve formül araması; Python ve PyTorch olmadan derlenir |
| [`crates/amafloat-torch`](../../../crates/amafloat-torch) | PyTorch / `diffusers` paketi **`amafloat-torch`** (`import amafloat`, PyPI'daki `amafloat` CLI paketinden ayrı): VRAM'de Huffman kodlu BF16/FP16/F32 ve paketlenmiş önceden kuantize ızgara ağırlıkları, grup başına çözülür (`kernels/flat.cu`); yan akışta önceden getirme, bağlı ağırlıkların paylaşımı, `pin_large`, `save` / `load`, `set_budget` ve [`comfyui/`](../../../comfyui) içinde ComfyUI düğümleri ([docs/diffusion.md](diffusion.md), [docs/hidden-quantization.md](hidden-quantization.md)) |
| `mistralrs-quant` entegrasyonu | `AmaFloatLayer` (`QuantMethod`), `IsqType::AmaFloat` (`--isq amaf`), CUDA çekirdekleri (`amafloat_hgemv`, `amafloat_dequant_bf16`, `amafloat_gather_rows`), `amafloat_core::cpu` üzerinden CPU yolu ve `UnquantLinear`'a geri düşme |

---

<a id="roadmap"></a>

## 🗺️ Yol haritası

### ⚡ Hız

BF16 çözmenin zaten bellek bant genişliğine takıldığı yerde `--hz`, BF16'dan belirgin biçimde hızlı olmalı. CUDA dışında henüz değil, çünkü sınır Huffman çözücü. Bütün bunlarda çıktı bit düzeyinde aynı kalır.

- [ ] Çözücü benchmark'ı: AMD ve Apple GPU'lu test edenler için, tek kısa komutla ölçülen birkaç GEMV çekirdeği varyantı
- [ ] Metal'de `--hz` çözme: bir M3 Max'te BF16 hızının %32–42'si ([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50), [#51](https://github.com/AmaLS367/AmaFloat/issues/51)). Önce 64 bit akışlar (`AMAF_MTL_U64=1`), sonra çekirdek başına profil
- [ ] Muse Glimmer 30B'nin Metal'de BF16 çözmesi: bir M3 Max'te 128 token boyunca 2.0 tok/s, llama.cpp ~7.1 ([#51](https://github.com/AmaLS367/AmaFloat/issues/51)). Önce geniş GEMV girdilerini cihaz belleğinden okumanın maliyeti ölçülecek: daha küçük bir modelde onunla ve onsuz (`AMAF_VK_XCAP`)
- [ ] Metal, büyük modellerin uzun çalışmaları: aynı model 16 token'da 4.1 tok/s, 128'de 2.0 yapıyor. Nedenini bulmak (bellek baskısı, ısı ya da bizim kod)
- [ ] AMD'de Vulkan `--hz` çözme: bir RX 9070'te Qwen3-4B / 8B için BF16'ya göre yalnızca +%4.8 / +%6.0 ([#48](https://github.com/AmaLS367/AmaFloat/issues/48)), Strix Halo'da Qwen4-35B-A3B için 13.9 tok/s ([#25](https://github.com/AmaLS367/AmaFloat/issues/25)). `op_gemv_hz` içindeki SGPR taşmaları giderildi (64 bit bölmeler); gerçek bir kartta yeniden ölçülecek
- [ ] `--hz` ile çok küçük modeller: RX 9070'te Qwen3.5-0.8B için −%13.5, M3 Max'te Qwen3-0.6B için −%57.9
- [ ] Metal'de prefill: GEMM için SIMD-group matris komutları (Qwen3-8B BF16 bir M3 Max'te 241 tok/s okuyor, llama.cpp daha uzun bir istemde 827; Muse Glimmer 30B 177 token'da 5–24 tok/s, çalıştırmadan çalıştırmaya değişiyor)
- [ ] Vulkan'da prefill: cooperative matrix GEMM ve bir prefill attention çekirdeği
- [ ] `--hz` ile prefill: her parça önce her matrisi BF16'ya çözüyor (RX 9070'te Qwen3-4B için −%8 ile −%30)
- [ ] `--hz` ile yükleme süresi: her açılışta ağırlıkları yeniden sıkıştırmak yerine GPU yerleşimini `.amaf` içinde saklamak (RX 9070'te Qwen3-8B: 12.4 sn, BF16 5.1 sn)

### Sırada

- [ ] basalt / strata motorları için destek
- [ ] Vulkan: yoğun modeller için `--offload`
- [ ] Windows: TUI'yi ve ComfyUI kurucusunu gerçek bir PC'de denemek

### Sonra

- [ ] Difüzyon: FLUX.1 / Wan 14B / SD3.5 benchmark'ları, geniş modellerde LoRA hızıyla
- [ ] Qwen4'ün blok bazlı `.amaf` okumalarının ötesinde sıkıştırılmış n-gram tabloları: genel iş yükleri için hızlı O(1) arama

### `--bit-split` başka cephelerde

- [ ] RAM'den büyük MoE: az kullanılan uzmanların tam bitleri SSD'de
- [ ] `--offload` ile: 4 GB'ta 7–8B yoğun modeller için grid'in bazı katmanları da host RAM'de
- [ ] `--kvz` ile, aynı VRAM'de daha uzun bağlam
- [ ] `.amaf`'tan Gemma 4: katman başına embedding'den tek satırlar okumak
- [ ] `--gpus`
- [ ] Vulkan ve Metal

### Donanım bekliyor

- [ ] Metal: `--parallel` için çok token'lı GEMV'ler

### Araştırma

- [ ] Ağırlık başına entropinin ötesinde, ağırlıkları diğer satırlardan tahmin etmek

### Deneyler

Söz değil, yapılıp ölçülecek fikirler. Yalnızca aynı çıktıyla daha hızlı olurlarsa kalırlar.

- 🧪 `--bit-split`: Huffman kodu olmayan düz 5–6 bitlik ağırlıklardan taslak. Taslak sürenin yarısından fazlasını alıyor ve bellek bant genişliğiyle değil çözmeyle sınırlı
- 🧪 `--bit-split`: ağırlıklar üzerinde geçiş başına 4 yerine 8 token denetlemek; uzun taslaklar böylece kazançlı olabilir

<details>
<summary><strong>Tamamlanan aşamalar (19 tane)</strong></summary>

- [x] Codec ve kap: `.safetensors` ↔ `.amaf` (tensör başına CRC-32, her bit genişliği `1..=64`, 8 bit `FP8`/`INT8` GEMV, gizli kuantizasyon `rowint` / `f32_wide`), CPU referansı (`amafloat-core`)
- [x] PyPI'da `amafloat` CLI'si (`pip install amafloat`) + `run`, `serve`, `benchmark`, `pull`, `doctor` ve codec araçlarını içeren bağımsız GitHub Release ZIP'leri
- [x] Hızlı, kalıcı BF16 CUDA megakernel'i (roofline'ın ~90%'ı) ve VRAM'de `--hz` Huffman kod çözme (HZ2 eşli akışlar + `L2::128B` önceden getirme)
- [x] `HgemvLayout` içinde yerel `K % 256 ≠ 0` (sıfır dolgusu yok)
- [x] Mimariler: Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon, Qwen3.5 (DeltaNet + kapılı dikkat), LFM3, Gemma 4 (yoğun), Phi-3 / Phi-3.5 / Phi-4-mini, Nanbeige 4.3 (döngülü katmanlar), Dory 2.0 (döngülü katmanlar, CUDA), Qwen4-35B-A3B MoE (`--expert-cache`, `--kv-host`), Muse Glimmer 1.5 30B
- [x] Spekülatif kod çözme (Dory 2.0 dışındaki tüm megakernel modellerinde `--spec` prompt lookup), Qwen3.5 ve SenseNova-Loop'un MTP başlıkları (`--mtp`) ve DFlash 2 taslak modelleri (`--dflash`, Nanbeige4.3-3B'de ×1.24–×1.90), bayt düzeyinde aynı çıktı
- [x] `amafloat-serve` içinde eşzamanlı isteklerin toplu işlenmesi (`--parallel`, adım başına en fazla 4 istek, bit düzeyinde aynı logit'ler; Qwen4 MoE dahil CUDA ve Vulkan'da tüm modeller; `--kvz` ile de, CUDA'da `--bit-split` ile de)
- [x] CUDA megakernel'inde, `serve` ve `benchmark`'ta katmanları birden çok GPU'ya bölme (`--gpus 0,1`, `--gpu-layers` ile eşit olmayan bölmeler)
- [x] Yoğun modellerde katmanları CPU/RAM'e taşıma (`--offload`): PCIe üzerinden bit düzeyinde aynı ya da CPU'da; CUDA megakernel'i
- [x] Bitleri bölünmüş ağırlıklar ([`--bit-split`](#bit-split)): VRAM'de BF16 ağırlık boyutunun 43–44 %'ü (`grid` ile 34 %), diğer bitler ana makine RAM'inde, bit düzeyinde aynı açgözlü çıktı, her yoğun model; CUDA megakernel'i
- [x] Toplu prefill (cuBLAS GEMM + `sm_80+` FlashAttention-2 tarzı tensör çekirdeği kernel'i)
- [x] CUDA, Vulkan ve Metal'de kayıpsız sıkıştırılmış KV önbelleği (`--kvz`)
- [x] OpenAI / Ollama / Anthropic sunucusu (`amafloat-serve`): akış, araç çağrıları, yapılandırılmış çıktı (`llguidance`), logprob'lar, `n`, konuşma önbelleği (`--cachez`: kayıpsız sıkıştırılmış)
- [x] `mistral.rs` entegrasyonu (CUDA ve CPU'da `--isq amaf`)
- [x] Vulkan arka ucu (`amafloat-run` / `amafloat-serve --backend vulkan` + `amafloat-gpu` çekirdekleri): toplu prefill (×4.7–×8.9), `--kvz`, anlık görüntüler, Qwen4 MoE
- [x] Metal arka ucu (`--backend metal`): MSL 3.0 çekirdekleri ve motor, CPU emülasyonunda ve `aarch64-apple-darwin` derlemesiyle doğrulandı
- [x] OpenGL arka ucu (`--backend opengl`, Linux): Vulkan'sız GPU'larda BF16 Llama benzeri modeller, Fermi GT 730 üzerinde test edildi
- [x] Difüzyon (`amafloat-torch` + ComfyUI düğümleri): SANA 600M (`−280 MiB`), Wan2.1 1.3B (`−896 MiB`), `set_budget` VRAM melezi
- [x] GPU'suz CI: rustfmt, clippy `-D warnings`, testler, `--engine mock` ile SDK doğrulaması, konteynerde CUDA PTX derlemeleri

</details>

---

<a id="contributing"></a>

## 🤝 Katkıda bulunma

Hata bildirimleri, kendi donanımındaki ölçümler (özellikle Apple Silicon ve AMD GPU'lar) ve yeni mimariler memnuniyetle karşılanır: bkz. [CONTRIBUTING.md](../../../CONTRIBUTING.md). `scripts/check.sh`, CI'nin çalıştırdıklarını GPU olmadan çalıştırır. Neyin ne zaman değiştiği: [CHANGELOG.md](../../../CHANGELOG.md).

---

<a id="prior-art"></a>

## 📚 Önceki çalışmalar ve lisans

| Proje | İlişki |
| :--- | :--- |
| **DFloat11** | LLM'ler için entropi kodlu kayıpsız ağırlık sıkıştırma |
| **[NWC](https://github.com/parda21/NWC)** | Sinir ağı ağırlıklarının sıkıştırılması |
| **[nf12](https://github.com/dphnAI/nf12)** | Kayıpsız/kayıpsıza yakın kayan noktalı ağırlık sıkıştırma |
| **[ZipServ](https://github.com/HPMLL/ZipServ_ASPLOS26)** | LLM sunumu için hızlı GPU'da açma |
| **[q12h](https://github.com/wcarsond/q12h)** | Ağırlıklar ve FlashAttention KV önbelleği için sabit adımlı kayıpsız bf16 (Q12KV); AmaFloat'ın kayıpsız KV önbellek sıkıştırmasına esin verdi |
| **[mistral.rs](https://github.com/EricLBuehler/mistral.rs)** | `--isq amaf` entegrasyonunu barındıran yüksek başarımlı Rust LLM çıkarım motoru |

[Apache-2.0](../../../LICENSE) lisansıyla dağıtılır.

---

[🌐 Tüm diller](../README.md) · [Komut satırı](cli.md) ➡️
