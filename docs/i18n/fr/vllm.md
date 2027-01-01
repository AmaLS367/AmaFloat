🌐 [English](../../../docs/vllm.md) · [Русский](../ru/vllm.md) · [简体中文](../zh-CN/vllm.md) · [日本語](../ja/vllm.md) · [한국어](../ko/vllm.md) · [Español](../es/vllm.md) · [Português (Brasil)](../pt-BR/vllm.md) · **Français** · [Deutsch](../de/vllm.md) · [Italiano](../it/vllm.md) · [Türkçe](../tr/vllm.md)

[Présentation](README.md) · [Ligne de commande](cli.md) · [Serveur](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Anciens GPU](older-gpus.md) · [Quantification cachée](hidden-quantization.md) · [Toute largeur de bits et 8 bits](varbit-and-8bit.md) · [Benchmarks des modèles](model-benchmarks.md) · [Benchmarks de la communauté](community-benchmarks.md)

> Ceci est une traduction. En cas d'écart avec l'[original anglais](../../vllm.md), l'original fait foi.

---

# ⚡ Modèles AmaFloat dans vLLM

`amafloat-torch` est un plugin [vLLM](https://github.com/vllm-project/vllm) : vLLM lit les modèles `.amaf` tels quels. La sortie
est celle du modèle BF16, bit pour bit.

- 🚀 [Démarrage](#start)
- 🎛️ [Deux modes](#modes)
- 📊 [Lire les chiffres](#numbers)
- ⚙️ [Fonctionnement](#how)
- ⚠️ [Limites](#limitations)

<a id="start"></a>

## 🚀 Démarrage

```bash
pip install vllm amafloat-torch
vllm serve AmaLS367/Qwen3-0.6B-AmaFloat
```

vLLM trouve le plugin tout seul ; aucune option n'est nécessaire. En Python :

```python
from vllm import LLM

llm = LLM("AmaLS367/Qwen3-0.6B-AmaFloat")
print(llm.generate("The capital of France is")[0].outputs[0].text)
```

<a id="modes"></a>

## 🎛️ Deux modes

| | Par défaut | `--quantization amafloat` |
|---|---|---|
| Poids en VRAM | BF16, décodés une fois au chargement | compressés, décodés avant chaque usage |
| Sortie | identique à BF16 | identique à BF16 |
| Vitesse | identique à BF16 | plus faible ; l'écart dépend du GPU, du modèle et du batch |
| VRAM | identique à BF16 | les couches linéaires prennent environ 70% |
| À utiliser | quand le modèle tient | quand BF16 ne tient pas |

`--quantization amafloat` fonctionne aussi pour les modèles BF16 / FP16 ordinaires. `--load-format amafloat` prend les fichiers
`.amaf` même si le modèle a aussi des fichiers `.safetensors`, `.bin` ou `.pt` à côté ; sans lui, ce sont ceux-là qui sont utilisés.

<a id="numbers"></a>

## 📊 Lire les chiffres

RTX 3050 Laptop 4 GB, vLLM 0.36.0 avec `torch.compile` et CUDA graphs, greedy, 128 nouveaux tokens par requête, tok/s au total,
une exécution par mode. Qwen3-0.6B :

| | BF16 | `.amaf`, par défaut | | `--quantization amafloat` | |
|---|---:|---:|---:|---:|---:|
| Modèle en VRAM, GiB | 1.12 | 1.12 | | **0.90** | −20% |
| 1 requête | 121.1 | 120.6 | ×1.00 | 50.1 | ×0.41 |
| 4 requêtes | 434.1 | 429.5 | ×0.99 | 188.9 | ×0.44 |
| 16 requêtes | 1510.2 | 1493.5 | ×0.99 | 706.8 | ×0.47 |
| 32 requêtes | 2368.4 | 2342.4 | ×0.99 | 1249.2 | ×0.53 |
| Premier token, prompt de 851 tokens, ms | 96.7 | 97.6 | | 112.2 | |

- **Même sortie :** les tokens et les log-probabilités de 6 prompts × 64 tokens sont identiques à BF16 dans les deux modes.
- **Vitesse :** par défaut, une fois chargé, c'est le modèle BF16 ; 1% est dans la variation d'exécutions isolées. Le mode
  compressé décode chaque poids une fois par étape. Le coût dépend du GPU ; ces rapports valent pour une petite carte.
- **Mémoire :** les couches compressées prennent 70% de BF16. L'embedding reste en BF16, et dans un modèle aussi petit c'est une
  grande part de l'ensemble, donc le total diminue moins.

**Quand BF16 ne tient pas :** LFM3-1.7B sur la même carte de 4 GB manque de mémoire au démarrage en BF16. Compressé, il occupe
2.58 GiB et donne 18.5 / 35.0 / 69.2 tok/s pour 1 / 2 / 4 requêtes. vLLM 0.36.0 garde 1 GiB libre quand il dimensionne le cache
KV, ce qui est trop ici ; les réglages de cette exécution étaient :

```bash
vllm serve ./lfm3-1.7b-amaf --quantization amafloat --enforce-eager --no-enable-extensible-kv-cache \
  --gpu-memory-utilization 0.95 --max-model-len 1024 --max-num-seqs 4 --max-num-batched-tokens 1024
```

<a id="how"></a>

## ⚙️ Fonctionnement

Le plugin n'utilise que les fonctions d'enregistrement de vLLM ; rien n'est patché dans vLLM.

- **Par défaut :** un chargeur de modèle décode les fichiers `.amaf` et donne à vLLM les tenseurs d'origine, que vLLM fusionne et
  répartit comme d'habitude. Ensuite, c'est le modèle ordinaire.
- **`--quantization amafloat` :** dès qu'une couche est complète, elle est compressée pour le GPU, décodée une fois et comparée à
  l'originale. Une seule couche à la fois est non compressée, donc le modèle BF16 n'a jamais à tenir. Avant chaque usage, la
  couche est décodée dans un tampon partagé par toutes, et le produit matriciel de vLLM s'exécute dessus.

<a id="limitations"></a>

## ⚠️ Limites

- Testé avec vLLM 0.36.0 sur un GPU NVIDIA. Le parallélisme de tenseurs, LoRA, le sleep mode et le rechargement des poids ne sont
  pas testés.
- Avec `--quantization amafloat`, les embeddings, la tête de sortie qui leur est liée et les experts des modèles MoE restent en
  BF16. Les modèles MoE comme Qwen4-35B-A3B n'économisent donc presque rien ; utilisez [`amafloat-serve`](serving.md) pour eux.
- Les fichiers `.amaf` de modèles déjà quantifiés (FP8, GPTQ, AWQ) sont censés se charger avec la méthode propre de vLLM ; ce
  n'est pas testé.
