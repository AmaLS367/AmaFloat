🌐 [English](../../../docs/modifications.md) · [Русский](../ru/modifications.md) · [简体中文](../zh-CN/modifications.md) · [日本語](../ja/modifications.md) · [한국어](../ko/modifications.md) · [Español](../es/modifications.md) · [Português (Brasil)](../pt-BR/modifications.md) · [Français](../fr/modifications.md) · [Deutsch](../de/modifications.md) · [Italiano](../it/modifications.md) · **Türkçe**

[Genel bakış](README.md) · [Komut satırı](cli.md) · [Sunucu](serving.md) · [Difüzyon](diffusion.md) · [ComfyUI](comfyui.md) · [Eski GPU'lar](older-gpus.md) · [Gizli kuantizasyon](hidden-quantization.md) · [Her bit genişliği ve 8 bit](varbit-and-8bit.md) · [Model ölçümleri](model-benchmarks.md) · [Topluluk ölçümleri](community-benchmarks.md)

> Bu bir çeviridir. [İngilizce asıl metinden](../../modifications.md) farklıysa asıl metin geçerlidir.

---

# 🧩 Sıkıştırılmış modellerde LoRA ve diğer değişiklikler

[Hızlı başlangıç](#quick-start) · [Neler destekleniyor](#what-is-supported) · [Birleştirme mi katman mı?](#merge-or-overlay) · [Birlikte kullanma](#combining) · [Sonuçlar](#results) · [Python ve Rust](#python-and-rust) · [Neler reddedilir](#what-is-refused) · [Perde arkası](#under-the-hood)

Bir LoRA, DoRA ya da Heretic düzenlemesini **doğrudan bir `.amaf` modeline** uygula. AmaFloat tensörleri birer birer çözer,
GPU'da float32 olarak değiştirir, kendi dtype'ına yuvarlar ve yeniden kodlar. Model hiç açılmaz, özgün dosyalar yalnızca okunur
ve değişikliğin dokunmadığı her ağırlık bitlerini aynen korur.

> [!TIP]
> **Tek satırda:** `amafloat mod merge model/ new-model/ -m my-lora` yeni bir model yazar;
> `amafloat mod overlay model/ my-overlay/ -m my-lora` değişikliği modelin yanında, LoRA boyutunda tutar.

<a id="quick-start"></a>

## 🚀 Hızlı başlangıç

```bash
# What would change, does it fit, how much disk does a merge need? Writes nothing.
amafloat mod info ./qwen3-amaf -m ./my-lora

# A new .amaf model
amafloat mod merge ./qwen3-amaf ./qwen3-styled -m ./my-lora@0.8

# Or an overlay: the model stays as it is
amafloat mod overlay ./qwen3-amaf ./styled -m ./my-lora@0.8
amafloat run ./qwen3-amaf --overlay ./styled      # serve and benchmark take it too

# Change an overlay later
amafloat mod list ./styled
amafloat mod set ./styled my-lora --scale 0.5     # or --off, --on
```

Bir değişiklik `[TÜR:]YOL[@ÖLÇEK]` biçiminde yazılır. Yol, bir dosya ya da PEFT'in kaydettiği türden bir dizindir. Ölçek
varsayılan olarak 1'dir: değişiklik yayımlandığı gibi uygulanır.

<a id="what-is-supported"></a>

## 📋 Neler destekleniyor

| Değişiklik | Kendiliğinden tanınır | Dosyalar | Neyle karşılaştırıldı |
| :--- | :---: | :--- | :--- |
| **LoRA** | evet | PEFT, diffusers, kohya / ComfyUI anahtar adları | PEFT 0.22: aynı bitler |
| **rsLoRA** | evet (`use_rslora`) | PEFT | PEFT 0.22: aynı bitler |
| **DoRA** | evet | PEFT (`lora_magnitude_vector`), `dora_scale` | PEFT 0.22: BF16 aynı bitler, FP16 son basamakta en çok 1 birim |
| **IA³** | evet | PEFT | PEFT 0.22: aynı bitler |
| **Heretic** | evet | `edit_basis.safetensors` | Yayımcının `apply_edit_basis.py` betiği, Qwen4-35B-A3B üzerinde ([sonuçlar](#results)) |
| **Delta** | hayır: `delta:YOL` | Eklenecek tensörler, modeldeki adlarıyla (`.diff`, `.diff_b` de) | Doğrudan aritmetik |
| **Replacement** | hayır: `replace:YOL` | Yeni değerler, modeldeki adlarıyla; modelin dtype'ı olduğu sürece her dtype | Bayt bayt |

Hepsi `.safetensors` okur, `.amaf` dosyalarını da.

- 🧱 **Katmanlar:** doğrusal, embedding ve konvolüsyon katmanları, GPT-2 `Conv1D` (`fan_in_fan_out`), eğitilmiş bias'lar,
  `modules_to_save`, `rank_pattern` ve `alpha_pattern`.
- 🧠 **MoE:** tüm uzman yığını için bir adaptör (PEFT `target_parameters`) ve tek bir uzman için bir adaptör
  (`experts.17.down_proj`); model tüm uzmanları tek tensörde tutsa ya da gate ve up izdüşümlerini birleştirmiş olsa bile.
- 🖼️ **Her model:** mimari değil, tensör adları ve biçimleri belirler. Metin modelleri çok kipli sürümleriyle eşleşir
  (`model.layers…` ve `model.language_model.layers…`), difüzyon ön ekleri de bilinir.
- 🔢 **Dtype'lar:** BF16, FP16 ve F32 ağırlıklar. Kuantize ağırlıklar yalnızca değiştirilerek yazılabilir.

<a id="merge-or-overlay"></a>

## ⚖️ Birleştirme mi katman mı?

| | Birleştirme (merge) | Katman (overlay) |
| :--- | :--- | :--- |
| Sonuç | Yeni bir `.amaf` modeli | Değişiklik dosyalarını içeren küçük bir dizin |
| Disk | Değişen tensör içeren her parça bütünüyle; diğerleri sabit bağlantı | Değişikliklerin boyutu |
| Çıkarım | Her model gibi | Birleştirilmiş modelle aynı hız ve aynı bitler |
| Yükleme | Her model gibi | Düzenlemeler her yüklemede hesaplanır |
| Nerede çalışır | `.amaf` okuyan her yerde | `run`, `serve`, `benchmark` ve `amafloat.AmafFile` |

> [!NOTE]
> **Sabit bağlantılar:** değişmeyen parçalar diskteki aynı dosyanın iki adıdır. Modellerden herhangi birini rahatça sil;
> dosyaları yerinde düzenleme. `--copy` ayrı kopyalar oluşturur.

> [!NOTE]
> **SSD'den uzmanlar** ([dizüstünde Qwen4](big-models-laptop.md#qwen4)): bir katmanla ilk çalıştırma, değişen uzmanları
> `<uzman dosyası>.overlay` dosyasına yazar; her katman ve ölçek için bir kez. Sonraki katman bu dosyanın yerini alır.

Bir katman hangi model için yapıldığını hatırlar ve biçimi aynı olsa bile başkasını reddeder. Bir katmanı
`amafloat mod merge model/ out/ --overlay ./styled` ile birleştir.

<a id="combining"></a>

## 🔗 Birlikte kullanma

`-m` seçeneğini yinele. Değişiklikler **verilen sırayla**, her biri öncekilerin bıraktığına uygulanır ve sonuç sonda bir kez
yuvarlanır.

```bash
amafloat mod merge ./model ./out -m heretic/edit_basis.safetensors -m ./style-lora@0.6 -m delta:fix.safetensors@-1
```

**Ölçek ne demek:** LoRA, delta ve bir Heretic düzenlemesinin güçleri ölçekle çarpılır. IA³ çarpanları 1'den kendi değerine
gider. DoRA ve replacement için eski ağırlıktan yenisine giden yolun oranıdır. 0'da hiçbir şey değişmez.

<a id="results"></a>

## 📊 Sonuçlar

**Qwen4-35B-A3B Heretic**, RTX 3050 4 GB, 16 GB RAM ve NVMe SSD'li bir dizüstünde: 1466 tensörden 52'si değişir; 33 parçanın
17'sinde 14.4 GB BF16 ağırlık.

| | Birleştirme | Katman |
| :--- | ---: | ---: |
| Oluşturma süresi | 68.9 s (19.9 s'si sonucu geri okuma) | 0.1 s'nin altında |
| Diskteki yeni veri | 37 GB: 17 parça bütünüyle yazılır, 9.7 GB'ı değişmiştir; 16'sı sabit bağlantı | 0.7 MB; uzmanlar SSD'den akıtıldığında ayrıca 9.8 GB değişmiş uzman |
| En yüksek RAM (anonim) | 1.1 GB | – |
| Düzenleme için VRAM | 384 MiB | 384 MiB |
| Uzmanlar SSD'deyken yükleme | – | 46 s, ilk seferde 89 s; temel model 34 s |
| Uzmanlar SSD'deyken çözme | – | 6.97 ve 6.99 tok/s; temel model 6.88 ve 6.94 |

**Yayımcının betiğine karşı**, üç parçada (1.23 milyar değişen ağırlık): BF16 değerlerinin 99.967 %'si aynıdır. Gerisi yuvarlamadır:

| Tam (float64) aritmetikle karşılaştırma, bir katmanın uzmanlarından örnek | Ters yöne yuvarlanan değerler |
| :--- | ---: |
| **AmaFloat, CPU ve CUDA** | **0.0013 %** |
| CUDA'da `apply_edit_basis.py` | 0.0051 % |
| CPU'da `apply_edit_basis.py` | 0.0338 % |

**Sayıları okumak**

- 🎯 **Betik kendi bitlerini de yinelemiyor:** CPU ve CUDA sonuçları değerlerin 0.035 %'sinde farklıdır.
- 🔒 **Başka hiçbir şey oynamıyor.** Diğer 1414 tensör kodlanmış baytlarını korur; kaynak dosyalar öncesi ve sonrası karşılaştırıldı.
- ⚡ **Düzenlemenin kendisi RTX 3050'de 1.4 GB/s hızındadır.** Bir birleştirmenin yarısı yeni ağırlıkları kodlayıp yazmaktır.
- 🚀 **Çıkarımda bedeli yok:** katman ağırlıkları yüklenirken değiştirir, çekirdekler eskisi gibi çalışır. Altı aileden sentetik
  modellerde bir katmanın logitleri birleştirilmiş modelinkilerle bit bit aynıdır.

<a id="python-and-rust"></a>

## 🐍 Python ve Rust

```python
import amafloat   # amafloat-torch

amafloat.merge("model-amaf", "styled", [("style-lora", 0.8), "delta:fix.safetensors"])

amafloat.create_overlay("model-amaf", "overlay", ["style-lora@0.8"])
f = amafloat.AmafFile("model-amaf/model.amaf", overlay="overlay")
f.tensor("model.norm.weight")          # decoded, with the overlay applied
```

Büyük bir modelin tek parçası için `model=<dizin>` ver: değişiklikler onun tüm tensörlerine göre denetlenir.
Çalışan bir difüzyon hattında LoRA değiştirmek için [`amafloat.load_lora`](diffusion.md) kullan.

```rust
use amafloat_mods::{Device, Executor, Limits, MergeOptions, ModSpec, Model, Plan, Registry, merge};

let model = Model::open("model-amaf".as_ref())?;
let plan = Plan::new(&model.space, &[ModSpec::new("style-lora").scale(0.8)], &Registry::default())?;
let exec = Executor::new(Device::Auto, Limits::default())?;
merge(&model, &plan, "styled".as_ref(), &exec, &MergeOptions::default(), |line| println!("{line}"))?;
```

**Kendi biçimin** `Format`'ı uygular: dosyasını okur ve değişikliği birkaç işlemle anlatır (düşük ranklı çarpım ekle, izdüşür,
normları koru ya da belirle, satırları ölçekle, ekle, değiştir, harmanla) ya da kendi işlemini getirir.
`Registry::default().with(MyFormat)` ile ver. Kodek ve GPU kodu değişmez.

<a id="what-is-refused"></a>

## 🚫 Neler reddedilir

Hiçbir şey sessizce atlanmaz. Şu durumlarda AmaFloat durur, tensörleri adlarıyla bildirir ve yarım çıktı bırakmaz:

- dosyadaki bir anahtarın modelde yeri yoksa ya da birden çok tensörü gösterebiliyorsa;
- bir biçim, bir rank ya da bir yapılandırma alanı uymuyorsa;
- bir ağırlık sonsuz ya da NaN olacaksa;
- diskte sonuç için yer yoksa.

Desteklenmeyenler: LoHa, LoKr, OFT, VeRA, trainable tokens, ara tensörlü LoCon, PiSSA, OLoRA, CorDA, LoftQ ya da LoRA-GA ile
ilklendirilmiş adaptörler (temel ağırlıkları da değiştirirler), katman çoğaltma ve pickle dosyaları (`adapter_model.bin`).
Bir katman, dosyasından satır satır okunan Gemma 4'ün katman başına embedding tablosunu değiştiremez: bunun yerine birleştir.

> [!IMPORTANT]
> Bir adaptör hangi ağırlıklarda eğitildiğini kaydetmez. Adlar, biçimler ve yapılandırma denetlenir, temel modelin adı
> gösterilir; ama aynı mimarinin başka bir ince ayarı için hazırlanmış bir LoRA da uyar.

<a id="under-the-hood"></a>

## 🔍 Perde arkası

- **Birleştirme**, değişmeyen tensörlerin kodlanmış baytlarını olduğu gibi, ancak tamamlanınca adını alan bir dosyaya kopyalar,
  sonra sonucu geri okur: değişen tensörler hesaplanana çözülmeli, diğerleri aynı baytlar olmalıdır. `--no-verify` bunu atlar.
- **Bellek:** bir tensör, boş VRAM'e sığan bloklar hâlinde düzenlenir (`--vram` sınır koyar). CUDA derlemesi, GPU ya da yeterli
  VRAM yoksa aynı işi CPU yapar (`--device cpu`).
- **CPU ve CUDA aynı bitleri verir.** Her toplamın sırası ve kesinliği sabittir, bu yüzden bir makinedeki birleştirme başka bir
  makinedeki katmana eşittir.
- **CUDA** kaynaktan derleme ister: `cargo build --release -p amafloat-cli --features cuda`. `amafloat` wheel'leri CPU'da düzenler, `amafloat-torch` ikisinde de.
- `python scripts/verify_mods.py` PEFT ile karşılaştırmayı yineler.
