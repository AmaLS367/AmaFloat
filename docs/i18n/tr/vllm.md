🌐 [English](../../../docs/vllm.md) · [Русский](../ru/vllm.md) · [简体中文](../zh-CN/vllm.md) · [日本語](../ja/vllm.md) · [한국어](../ko/vllm.md) · [Español](../es/vllm.md) · [Português (Brasil)](../pt-BR/vllm.md) · [Français](../fr/vllm.md) · [Deutsch](../de/vllm.md) · [Italiano](../it/vllm.md) · **Türkçe**

[Genel bakış](README.md) · [Komut satırı](cli.md) · [Sunucu](serving.md) · [Difüzyon](diffusion.md) · [ComfyUI](comfyui.md) · [Eski GPU'lar](older-gpus.md) · [Gizli kuantizasyon](hidden-quantization.md) · [Her bit genişliği ve 8 bit](varbit-and-8bit.md) · [Model ölçümleri](model-benchmarks.md) · [Topluluk ölçümleri](community-benchmarks.md)

> Bu bir çeviridir. [İngilizce asıl metinden](../../vllm.md) farklıysa asıl metin geçerlidir.

---

# ⚡ vLLM'de AmaFloat modelleri

`amafloat-torch` bir [vLLM](https://github.com/vllm-project/vllm) eklentisidir: vLLM `.amaf` modellerini oldukları gibi okur.
Çıktı, BF16 modelininkiyle bit bit aynıdır.

- 🚀 [Başlangıç](#start)
- 🎛️ [İki mod](#modes)
- 📊 [Sayıları okumak](#numbers)
- ⚙️ [Nasıl çalışır](#how)
- ⚠️ [Sınırlamalar](#limitations)

<a id="start"></a>

## 🚀 Başlangıç

```bash
pip install vllm amafloat-torch
vllm serve AmaLS367/Qwen3-0.6B-AmaFloat
```

vLLM eklentiyi kendisi bulur; seçenek gerekmez. Python'da:

```python
from vllm import LLM

llm = LLM("AmaLS367/Qwen3-0.6B-AmaFloat")
print(llm.generate("The capital of France is")[0].outputs[0].text)
```

<a id="modes"></a>

## 🎛️ İki mod

| | Varsayılan | `--quantization amafloat` |
|---|---|---|
| VRAM'deki ağırlıklar | BF16, yüklenirken bir kez çözülür | sıkıştırılmış, her kullanımdan önce çözülür |
| Çıktı | BF16 ile aynı | BF16 ile aynı |
| Hız | BF16 ile aynı | daha düşük; ne kadar olduğu GPU, model ve batch'e bağlı |
| VRAM | BF16 ile aynı | doğrusal katmanlar yaklaşık 70% yer tutar |
| Ne zaman | model sığdığında | BF16 sığmadığında |

`--quantization amafloat` sıradan BF16 / FP16 modellerde de çalışır. `--load-format amafloat`, yanında `.safetensors`, `.bin`
ya da `.pt` dosyaları olsa bile `.amaf` dosyalarını alır; bu seçenek olmadan onlar kullanılır.

<a id="numbers"></a>

## 📊 Sayıları okumak

RTX 3050 Laptop 4 GB, `torch.compile` ve CUDA graphs ile vLLM 0.36.0, greedy, istek başına 128 yeni token, toplam tok/s,
mod başına tek çalıştırma. Qwen3-0.6B:

| | BF16 | `.amaf`, varsayılan | | `--quantization amafloat` | |
|---|---:|---:|---:|---:|---:|
| VRAM'deki model, GiB | 1.12 | 1.12 | | **0.90** | −20% |
| 1 istek | 121.1 | 120.6 | ×1.00 | 50.1 | ×0.41 |
| 4 istek | 434.1 | 429.5 | ×0.99 | 188.9 | ×0.44 |
| 16 istek | 1510.2 | 1493.5 | ×0.99 | 706.8 | ×0.47 |
| 32 istek | 2368.4 | 2342.4 | ×0.99 | 1249.2 | ×0.53 |
| İlk token, 851 tokenlık istem, ms | 96.7 | 97.6 | | 112.2 | |

- **Aynı çıktı:** 6 istem × 64 tokenın tokenları ve log-olasılıkları iki modda da BF16 ile özdeştir.
- **Hız:** varsayılanda model yüklendikten sonra BF16 modelinin kendisidir; 1% tek çalıştırmaların dalgalanması içindedir.
  Sıkıştırılmış mod her ağırlığı adım başına bir kez çözer. Bedeli GPU'ya bağlıdır; bu oranlar küçük bir karta aittir.
- **Bellek:** sıkıştırılmış katmanlar BF16'nın 70%'i kadardır. Embedding BF16 kalır ve bu kadar küçük bir modelde bütünün büyük
  bir parçasıdır, bu yüzden toplam daha az küçülür.

**BF16 sığmadığında:** LFM3-1.7B aynı 4 GB kartta BF16 ile daha başlarken belleği tüketir. Sıkıştırılmış hâli 2.58 GiB yer tutar
ve 1 / 2 / 4 istekte 18.5 / 35.0 / 69.2 tok/s verir. vLLM 0.36.0, KV önbelleğini boyutlandırırken 1 GiB boş bırakır; bu burada
fazladır. Bu çalıştırmanın ayarları:

```bash
vllm serve ./lfm3-1.7b-amaf --quantization amafloat --enforce-eager --no-enable-extensible-kv-cache \
  --gpu-memory-utilization 0.95 --max-model-len 1024 --max-num-seqs 4 --max-num-batched-tokens 1024
```

<a id="how"></a>

## ⚙️ Nasıl çalışır

Eklenti yalnızca vLLM'in kayıt işlevlerini kullanır; vLLM'de hiçbir şey yamalanmaz.

- **Varsayılan:** bir model yükleyici `.amaf` dosyalarını çözer ve vLLM'e özgün tensörleri verir; vLLM de onları her zamanki gibi
  birleştirip parçalar. Ondan sonrası sıradan modeldir.
- **`--quantization amafloat`:** bir katman tamamlanır tamamlanmaz GPU için sıkıştırılır, bir kez çözülüp özgünüyle
  karşılaştırılır. Aynı anda yalnızca bir katman sıkıştırılmamış durur, bu yüzden BF16 modelinin hiç sığması gerekmez. Her
  kullanımdan önce katman, tüm katmanların paylaştığı tek bir arabelleğe çözülür ve vLLM'in kendi matris çarpımı onun üzerinde çalışır.

<a id="limitations"></a>

## ⚠️ Sınırlamalar

- vLLM 0.36.0 ile tek bir NVIDIA GPU'da denendi. Tensör paralelliği, LoRA, sleep mode ve ağırlık yeniden yükleme denenmedi.
- `--quantization amafloat` ile embedding'ler, onlara bağlı çıkış katmanı ve MoE modellerinin uzmanları BF16 kalır. Bu yüzden
  Qwen4-35B-A3B gibi MoE modelleri neredeyse hiç tasarruf etmez; onlar için [`amafloat-serve`](serving.md) kullan.
- Zaten kuantize modellerin (FP8, GPTQ, AWQ) `.amaf` dosyalarının vLLM'in kendi yöntemiyle yüklenmesi amaçlanır; bu denenmedi.
