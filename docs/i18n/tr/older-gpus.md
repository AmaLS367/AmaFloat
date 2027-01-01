🌐 [English](../../../docs/older-gpus.md) · [Русский](../ru/older-gpus.md) · [简体中文](../zh-CN/older-gpus.md) · [日本語](../ja/older-gpus.md) · [한국어](../ko/older-gpus.md) · [Español](../es/older-gpus.md) · [Português (Brasil)](../pt-BR/older-gpus.md) · [Français](../fr/older-gpus.md) · [Deutsch](../de/older-gpus.md) · [Italiano](../it/older-gpus.md) · **Türkçe**

[Genel bakış](README.md) · [Komut satırı](cli.md) · [Sunucu](serving.md) · [Difüzyon](diffusion.md) · [ComfyUI](comfyui.md) · **Eski GPU'lar** · [Gizli kuantizasyon](hidden-quantization.md) · [Her bit genişliği ve 8 bit](varbit-and-8bit.md) · [Model ölçümleri](model-benchmarks.md) · [Topluluk ölçümleri](community-benchmarks.md)

> Bu sayfa bir çeviridir. [İngilizce aslından](../../older-gpus.md) farklıysa aslı geçerlidir.

---

# 🕰️ Eski GPU, tam hassasiyetli ağırlıklar: GTX 10xx, P100 ve arkadaşları

**GTX 1060'ının işi daha bitmedi.** 3, 6 ya da 8 GB'lık bir kartta üçte bir daha az VRAM, *bellek yetmiyor* ile çalışan bir model arasındaki farktır. AmaFloat o üçte biri **hiçbir şeyi kuantize etmeden** geri verir: ağırlıklar GPU'da kayıpsız sıkıştırılmış kalır ve yanıtlar BF16 ile bit bit aynıdır.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/older-gpus-vram-dark.svg">
  <img src="../../assets/older-gpus-vram-light.svg" alt="Kart boyutuna karşı BF16 ve AmaFloat --hz toplam VRAM'i: LFM3-1.7B 3 GB'lık, Phi-3.5-mini 8 GB'lık karta yalnızca --hz ile sığar" width="900">
</picture>

**Başla:** [Kartını bul](#find-your-card) · [Ne sığar](#what-fits) · [İki dakikada başlangıç](#vulkan) · [Pascal'da CUDA](#cuda) · [OpenGL ile Fermi](#opengl)

**Sonra:** [Kartını bildir](#report) · [Sorun giderme](#troubleshooting) · [ComfyUI](#comfyui) · [Kaputun altında](#under-the-hood)

> [!IMPORTANT]
> ✅ **Gerçek bir GTX 1080'de çalışıyor.** Linux'ta yapılan bir topluluk bildirimi ([#52](https://github.com/AmaLS367/AmaFloat/issues/52)) BF16, `--hz` ve `--spec` ile aynı metni verdi; hızlı prompt işleme de çalışıyor. Windows, P100 ve bu kartlarda ComfyUI henüz denenmedi. Sende var mı? [Dört komut](#report) sonraki kullanıcıya yardımcı olur.

---

<a id="find-your-card"></a>

## 🔍 Kartını bul

| GPU'n | Aile | ⚡ CUDA megakernel'i | 🌋 Vulkan |
| :--- | :--- | :--- | :--- |
| **GTX 16xx, RTX 20xx ve daha yenisi**, T4 | Turing+ · `sm_75+` | ✅ [normal derleme](serving.md#2-build) | ✅ `pip install amafloat` |
| **Titan V, V100** | Volta · `sm_70` | 🧪 CUDA 12 ile normal derleme | 🧪 dene |
| **GTX 1050 – 1080 Ti**, Titan Xp, P4, P40, P100 | Pascal · `sm_60` / `sm_61` | ✅ [**Pascal derlemesi**](#cuda) | 🧪 dene |
| **GTX 750 Ti, 9xx** | Maxwell · `sm_5x` | — | 🧪 dene |
| **GTX 6xx / 7xx**, GT 730 (GK208) | Kepler · `sm_3x` | — | 🎲 [sürücü izin verirse](#vulkan) |
| **GTX 4xx / 5xx**, GT 730 (GF108) | Fermi · `sm_2x` | — | — Vulkan sürücüsü yok, ama ✅ [**OpenGL**](#opengl) var |

✅ ölçüldü · 🧪 çalışmalı, henüz kimse bir çalıştırma bildirmedi · 🎲 zayıf bir ihtimal

Evet, GT 730 orada iki kez var: iki farklı yonga aynı adla satıldı. Hangi aileden olduğunu görmek için:

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv     # 6.1 means sm_61, Pascal
```

<a id="what-fits"></a>

## 🎒 Ne sığar

| Kartın | Model | BF16 | AmaFloat `--hz` | |
| :--- | :--- | ---: | ---: | :--- |
| **2–3 GB** · GTX 1050, 1060 3 GB | Qwen3-0.6B | 1672 MiB | **1320 MiB** | daha uzun bir sohbete yer kalır |
| | Qwen3.5-0.8B | 1640 MiB | **1192 MiB** | daha uzun bir sohbete yer kalır |
| **3 GB** · GTX 1060 3 GB | **LFM3-1.7B** | 3496 MiB ❌ | **2440 MiB** ✅ | **yalnızca AmaFloat ile** |
| **4–6 GB** · GTX 1050 Ti, 1060 6 GB | **Gemma 4 E2B** | yalnızca ağırlıklar 4384 MiB | **3144 MiB** ✅ | 4 GB'ta **yalnızca AmaFloat ile** |
| **8 GB** · GTX 1070, 1080 | Phi-4-mini | 8050 MiB, ağzına kadar | **5938 MiB** ✅ | 2 GB artar |
| | **Phi-3.5-mini** | 9042 MiB ❌ | **6930 MiB** ✅ | **yalnızca AmaFloat ile** |
| **16 GB** · P100 | **Qwen2.5-7B** | bellek yetmiyor | **10344 MiB** ✅ | **yalnızca AmaFloat ile** |

**Sayılar nasıl okunur**

- 💾 **Kazanç seninle birlikte gelir.** Ağırlıklar her GPU'da tam olarak aynı boyuttadır, bu yüzden RTX 3050 ve T4'te ölçülen bu toplamlar kartın için iyi bir yol göstericidir. Aynı GPU'daki masaüstü için biraz yer bırak.
- 🏎️ **Eski kart burada yavaş kart demek değil.** Kod çözme çoğunlukla bellek hızına bağlıdır ve GTX 1060 6 GB kâğıt üzerinde **192 GB/s** sunar; ölçümleri yaptığımız RTX 3050 Laptop (ölçülen ~172 GB/s) ile aynı düzeyde.
- ⚖️ ***Dürüst sınır:*** ağırlıkları açmak hesaplama gücü de ister ve Pascal'da bu daha azdır. Bazı GPU'larda ikisi de sığdığında `--hz`, BF16'dan yavaştır. 130 W ile sınırlanmış bir GTX 1080, LFM3-1.7B'yi `--hz` ile **69.7 tok/s** (BF16: 62.5), Qwen3-0.6B'yi 139.9 tok/s (BF16: 143.2) ve `--hz --spec` ile **273 tok/s** hızında çalıştırır ([#52](https://github.com/AmaLS367/AmaFloat/issues/52)).

<a id="vulkan"></a>

## 🌋 İki dakikada başlangıç: Vulkan

Rust yok, CUDA toolkit yok, derlenecek bir şey yok. **Önce bunu dene:**

```bash
pip install amafloat
amafloat doctor                  # does it see your card?
amafloat run Qwen/Qwen3-0.6B     # chat
```

<details>
<summary><b>Pascal'dan eski bir kartın mı var? Önce sürücüyü denetle</b></summary>

AmaFloat, şu özellikleri `true` olan Vulkan 1.2 ve 32'lik alt gruplar gerektirir:

```bash
vulkaninfo | grep -E 'deviceName|apiVersion|shaderInt64|bufferDeviceAddress |scalarBlockLayout|storageBuffer16BitAccess|subgroupSize '
```

`vulkaninfo`, Linux'ta `vulkan-tools` paketiyle gelir.

</details>

<a id="cuda"></a>

## ⚡ Tam güç: Pascal'da CUDA megakernel'i

`--mtp` ve megakernel mi istiyorsun? NVIDIA, Pascal'ı CUDA 13'ten çıkardı ama **CUDA 12 onun için hâlâ derliyor**, biz de öyle.

**Gerekenler:** [Rust](https://rustup.rs), bir CUDA **12.4–12.9** toolkit'i ve onu destekleyen bir NVIDIA sürücüsü (580 serisi Pascal için sonuncudur).

### 🐧 Linux

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
AMAF_PTX_ARCH=60 CUDA_COMPUTE_CAP=70 CUDARC_CUDA_VERSION=12060 \
  cargo build --release -p amafloat-cli -p amafloat-engine
```

Bu, CUDA 12.6 içindir. 12.4 ile `12040`, 12.8 ile `12080` yaz. Toolkit alışılmadık bir yerde mi? `CUDA_ROOT=/path/to/cuda` ekle.

<a id="windows"></a>

### 🪟 Windows

**Önce kur:**

- 🧰 **Desktop development with C++** ile [Visual Studio 2022 Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe)
- 🦀 [Rust](https://rustup.rs), [Git](https://git-scm.com) ve Python
- 🟩 [CUDA Toolkit 12.6](https://developer.nvidia.com/cuda-toolkit-archive), **13 değil**. *Custom*'ı seç ve seninki daha yeniyse sürücünün işaretini kaldır

Sonra Başlat menüsünden **x64 Native Tools Command Prompt for VS 2022**'yi aç (PowerShell'i değil):

```bat
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat

set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
set "CUDA_ROOT=%CUDA_PATH%"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "NVCC_APPEND_FLAGS=-allow-unsupported-compiler"
set "AMAF_PTX_ARCH=60"
set "CUDA_COMPUTE_CAP=70"
set "CUDARC_CUDA_VERSION=12060"

nvcc --version
cargo build --release -p amafloat-cli -p amafloat-engine
```

`nvcc --version` 12.6 demelidir. İlk derleme biraz sürer, o yüzden çayı ocağa koy. ☕

> [!NOTE]
> 🧪 **Çifte öncü bölgesi.** Ne bu derleme ne de Windows + Pascal'da megakernel henüz denendi. Megakernel bir *cooperative launch* gerektirir ve Windows sürücüsünün bu kartlarda buna izin verip vermediğini bilmiyoruz. Reddederse [bize söyle](#report). [Vulkan motoru](#vulkan) buna ihtiyaç duymaz.

> [!TIP]
> **Bu derlemeyi Pascal için sakla.** Daha yeni kartlarda da çalışır, yalnızca daha yavaş: RTX 3050'de yaklaşık 5 % (Qwen3-0.6B `--hz`) ve `--spec` ile 16–18 %. Onlar [normal derlemeyi](serving.md#2-build) hak ediyor.

<details>
<summary><b>O eski bilgisayarda Rust yok mu? Başka birinde Docker ile derle</b></summary>

```bash
scripts/build_colab.sh --pascal      # → target/colab-pascal/amafloat-<commit>-pascal.tar.gz
```

Arşivi kopyala ve aç. Eski bilgisayara yalnızca sürücüsü ve CUDA 12 kitaplıkları gerekir, derleyici gerekmez.

</details>

<a id="opengl"></a>

## 🧟 Vulkan da CUDA da yok mu? OpenGL

Eskiden burada Fermi için «dinlenme vakti» yazıyordu. Sonra bir **GT 730 2 GB** (GF108, 2010 yapımı bir yonga),
SmolLM2-135M'i tam BF16 hassasiyetinde, Linux ile gelen açık kaynak sürücüyle **18 tok/s** hızında çalıştırdı.

OpenGL motoru yalnızca **Linux ve OpenGL 4.3** ister. Araç takımı, kapalı sürücü ya da shader derleyicisi gerekmez:

```bash
cargo build --release -p amafloat-engine --no-default-features --features opengl --bin amafloat-run --bin amafloat-serve

hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir models/smollm2-135m
target/release/amafloat-run --backend opengl --model models/smollm2-135m --chat --prompt "Why is the sky blue?"
```

| GT 730 (GF108, 2 GB DDR3, nouveau), SmolLM2-135M-Instruct | İstem | Üretim |
| :--- | ---: | ---: |
| Kısa sohbet (16 token girdi) | 46 tok/s | **17.8 tok/s** |
| Uzun istem (713 token girdi) | 45 tok/s | **13.4 tok/s** |

**Sayılar nasıl okunur**

- 🐌 **Kart tam hızda bile değildi.** nouveau onu 700 MHz yerine 405 MHz'de bırakıyor ve bunu değiştirmedik.
- 🧩 **Neler çalışır:** BF16 ağırlıklı Llama benzeri modeller (Llama, SmolLM2, Mistral, Qwen2, Qwen3), `.safetensors` ya da
  `.amaf` dosyasından, `amafloat-run` ve `amafloat-serve` ile.
- ⚖️ ***Dürüst sınır:*** ağırlıklar VRAM'de **sıkıştırılmadan** durur. Burada `--hz`, `--kvz` ve spekülatif çözme yok:
  `.amaf` yalnızca diskten tasarruf sağlar. Vulkan'ı olan her şeyde [Vulkan](#vulkan) kullanın.
- 🎯 **CPU ile karşılaştırıldı:** gerçek modelde 32 adımda logit'ler en fazla 0.38 farklı çıkıyor ve en olası token yalnızca
  ikisi neredeyse eşitken değişiyor. Aynı testler bir RTX 3050 ve bir Intel UHD üzerinde de geçiyor.

Birden çok GPU mu var? `--device N` ile birini seçin. `AMAF_GL_PROFILE=1` zamanın nereye gittiğini gösterir.

<a id="report"></a>

## 🏁 Kartını bildir: dört komut

```bash
pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

P="$(printf 'The history of computing began long before electronics. %.0s' {1..30})"
run() { target/release/amafloat-run --model models/qwen3-0.6b --ctx 1024 --max-tokens 100 --ignore-eos --prompt "$P" "$@"; }

nvidia-smi
run                        # 1️⃣ plain BF16
run --hz                   # 2️⃣ compressed weights
run --hz --spec            # 3️⃣ compressed + speculative decoding
AMAF_PREFILL=0 run --hz    # 4️⃣ the prompt token by token
```

<details>
<summary><b>🪟 Aynısı Windows'ta</b></summary>

Derlemeyi yaptığın Komut İstemi penceresinde:

```bat
pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

set "P=The history of computing began long before electronics. People used tables, gears and looms to calculate. Then came relays, vacuum tubes and transistors, and every step made machines smaller and faster."
set "R=target\release\amafloat-run --model models/qwen3-0.6b --ctx 1024 --max-tokens 100 --ignore-eos"

nvidia-smi
%R% --prompt "%P%"
%R% --prompt "%P%" --hz
%R% --prompt "%P%" --hz --spec
set "AMAF_PREFILL=0"
%R% --prompt "%P%" --hz
```

</details>

- 🎯 **1, 2 ve 3 aynı metni mi yazdırıyor?** Kayıpsızlık iş başında demektir ve GTX'in 🧪'den ✅'e geçer.
- 🔁 **4 bir iki sözcük farklı mı?** Sorun değil: aynı sayıları başka sırayla toplar.
- 🚨 **Anlamsız metin ya da birbiriyle uyuşmayan iki aynı çalıştırma mı?** Gerçek bir Pascal hatası buldun. En çok onu istiyoruz.

Uçsa da çökse de çıktının tamamıyla **[📬 bir issue aç](https://github.com/AmaLS367/AmaFloat/issues/new/choose)**. İkisi de bu sayfayı ilerletir.

<a id="troubleshooting"></a>

## 🛠️ Sorun giderme

<details>
<summary><b>Bir şey ters giderse</b></summary>

| Mesaj | Çözüm |
| :--- | :--- |
| `... is sm_61, this build needs sm_75+` | Bu normal derleme. `AMAF_PTX_ARCH=60` ve CUDA 12 ile yeniden derle. |
| `nvcc cannot target sm_60, use a CUDA 12 toolkit` | `nvcc`, CUDA 13'ten geliyor. `CUDA_ROOT`'u bir CUDA 12 toolkit'ine yönlendir. |
| `the NVIDIA driver is older than the CUDA toolkit` | Sürücüyü güncelle (580 serisine kadar) ya da daha eski bir CUDA 12 kullan. |
| `batched prefill off (...)` | Yanıtlar doğru kalır, yalnızca uzun istemler yavaşlar. Lütfen bize yaz: Pascal'ın bunu yapıp yapmadığını bilmek istiyoruz. |
| `--dflash` bir cuBLAS hatasıyla duruyor | Aynı neden. `--spec` buna ihtiyaç duymaz. |
| `need ... shared bytes per block, device limit ...` | Bu modelin MLP'si BF16'da kart için fazla geniş. `--hz` dene: o girdiyi yarı yere sığdırır. |
| Windows'ta ilk çalıştırmada `NOT_SUPPORTED` | Sürücü bu kartta cooperative launch'a izin vermiyor olabilir. [Vulkan](#vulkan) kullan ve lütfen bildir. |
| `--engine candle` başarısız oluyor | Beklenen durum, `sm_70` gerektirir. Hızlı olan zaten varsayılan motordur. |

</details>

<a id="comfyui"></a>

## 🎨 GTX 10xx'te ComfyUI

Görüntüler de var: `amafloat-torch` wheel'leri **0.2.1'den itibaren** `sm_60` için derlenir, yani tek wheel Pascal ve sonrasının hepsini kapsar. PyTorch'un kendisi de kartını hâlâ desteklemelidir, bu yüzden CUDA 12.6 derlemesini seç. Pascal'da ComfyUI için henüz bildirim yok.

👉 [Düğümleri kur](comfyui.md#-install)

<a id="under-the-hood"></a>

## 🔬 Kaputun altında: Pascal'a ne gerekti

- 🚦 **Yeni bir trafik ışığı.** Megakernel, blokları her adımdan sonra birbirini bekleyen tek bir uzun GPU programıdır. Yeni GPU'larda bunun için özel komutlar vardır; Pascal'da işi bellek çitleri ve atomik bir sayaç görür.
- 🧠 **Birbiriyle konuşmayan önbellekler.** Pascal'da bir çekirdeğin L1 önbelleği, başka bir çekirdeğin az önce yazdığını fark etmez; bu yüzden bir blok sessizce eski bir değer okuyup anlamsız yanıt verebilirdi. Pascal derlemesi bu tür verileri paylaşılan L2'den okur. Ağırlıklar hiç değişmez, bu yüzden hızlı yolda kalırlar.
- 🧮 **Güven ama doğrula.** Hızlı istem işleme, cuBLAS'ın BF16 matris çarpımına dayanır. Pascal'da motor önce minik bir tanesini dener ve yanıtı denetler; yanlışsa ya da yoksa istemler token token gider.
- 🤖 **Çalışır kalır.** CI her çekirdeği `sm_60` için derler, böylece yeni GPU'lar için yapılan bir değişiklik eskilerin derlemesini sessizce bozamaz.

---

⬅️ [ComfyUI](comfyui.md) · [🌐 Tüm diller](../README.md) · [Gizli kuantizasyon](hidden-quantization.md) ➡️
