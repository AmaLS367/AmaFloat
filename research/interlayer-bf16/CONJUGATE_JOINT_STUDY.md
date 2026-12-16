# Совместное lossless-кодирование сопряжённых матриц (`Gate`, `Up`, `Down.T`, Attention, ViT) в Qwen3.5-0.8B

> [!NOTE]
> **Главное итоговое число (452/452 BF16-тензора верифицированы независимым декодером побитово):**
> **34.74% сжатия** (**`10.4416` бит/вес**, **`1 140 014 092` байт** вместо `1 746 872 384` байт исходного BF16).
> Превзойдён целевой ориентир `34.7%`: дополнительно **−4 442 373 байт (−4.44 МБ)** сверх Фазы 13 (`34.49%`, `10.4823 bpw`) и **−36 941 177 байт (−36.94 МБ)** сверх AmaFloat `.amaf` (`32.63%`, `10.7800 bpw`).

---

## 1. Открытие понейронной сопряжённой зависимости (Фаза 14)

Ранее глобальная корреляция между `Gate`, `Up` и `Down.T` казалась нулевой (`r ≈ 0.000`) только потому, что разные нейроны `i ∈ [0..3583]` имеют **противоположные знаки** сонаправленности, которые взаимно обнуляются при усреднении по матрице.

В [14_mlp_conjugate_24layers.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/14_mlp_conjugate_24layers.py) на всех 24 слоях LM (и проверено строго out-of-sample: обучение коэффициентов на столбцах `0:512`, оценка на `512:1024`) обнаружено:

1. **Зависимость сохраняется на обычных весах (`bulk ≤ 2σ`, ~79.3% матрицы) ПОСЛЕ удаления масштабов строк и столбцов (`dual-norm`):**
   - `r_aligned(G, D)` на обычных весах: `+0.075` (L0) → `+0.143` (L6) → `+0.156` (L12) → **`+0.259` (L23)**.
   - `r_aligned(U, D)` на обычных весах: **`+0.306` (L0)** → `+0.289` (L6) → `+0.219` (L12) → **`+0.250` (L23)**.
   - Согласие знака `b15` на обычных весах достигает **`0.5920`** (L23), давая **`+0.0460` бит/вес** только на знаке!
   - При этом биты мантиссы `b6, b4, b0` по отдельности остаются `~0.0000 bpb`, поэтому выигрыш реализуется через **непрерывное условное распределение $P(w_B \mid \hat{\mu}_{i,c}, \hat{\sigma}_{i,c})$**, которое одновременно сжимает знак, экспоненту и верхние биты мантиссы.
2. **Оптимальные порядки и величины по всей модели (out-of-sample, bpw):**
   - **LM MLP (24 слоя):** оптимальный порядок `U -> G -> D` (`Down.T | Gate, Up` даёт в среднем **`+0.1475 bpw`** по всем 24 слоям, до `+0.2230 bpw` на L23).
   - **LM LinearAttn (18 слоёв):** `K | Q` = **`+0.0787 bpw`**, `Z | V` = `+0.0340 bpw`, `O.T | V, Z` = **`+0.1264 bpw`**.
   - **LM FullAttn (6 слоёв):** `O.T | Qh, Qgate` = `+0.0307 bpw`.
   - **Visual ViT (12 блоков):** `fc2.T | fc1` = **`+0.1345 bpw`**, `proj.T | V` = **`+0.1870 bpw`**.

---

## 2. Моделирование условных распределений (Фаза 15)

В [15_conditional_dist_modeling.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/15_conditional_dist_modeling.py) измерена точная кросс-энтропия (по всем 65,536 бинам BF16, out-of-sample `512:1024`) для разных моделей условного распределения $P(w_B \mid \text{decoded } A)$:

| Цель | Однотензорная `EmpCDF` | Понейронное среднее + `EmpCDF` | + Гетероскед. масштаб | Чистый выигрыш (с коэф.) |
|---|---:|---:|---:|---:|
| `L0.down_proj \| G, U` | 10.4715 | 10.3252 | 10.3254 | **+0.1149 bpw** |
| `L6.down_proj \| G, U` | 10.4826 | 10.3177 | 10.3173 | **+0.1340 bpw** |
| `L12.down_proj \| G, U` | 10.4766 | 10.3501 | 10.3492 | **+0.0961 bpw** |
| `L23.down_proj \| G, U` | 10.4763 | 10.2511 | 10.2508 | **+0.1943 bpw** |
| `L12.lin.K \| Q` | 10.4832 | 10.3767 | 10.3765 | **+0.0911 bpw** |
| `L12.lin.O.T \| V, Z` | 10.4894 | 10.4340 | 10.4333 | **+0.0249 bpw** |
| `vis6.fc2.T \| fc1` | 10.4799 | 10.2683 | 10.2677 | **+0.1914 bpw** |
| `vis6.proj.T \| V` | 10.4790 | 10.3781 | 10.3775 | **+0.0807 bpw** |

- **GPU MLP (RTX 3050)** поверх линейного условного среднего и двухосной L1-шкалы не добавил дополнительного выигрыша (`-0.0001 bpw` на переносе `L22 -> L23`).
- **`embed_tokens` (`29.11%` модели):** переход на **`VQ K=64 + Empirical-CDF Range Coder`** с поканальной L1-шкалой снизил битрейт на отложенной выборке до `10.3326 bpw` (`+0.126 bpw` против однотензорной CDF).

---

## 3. Автономный 64-битный C Range Coder и полная 452/452 верификация (Фаза 16)

В [fast_cdf_coder.c](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/fast_cdf_coder.c) реализован 64-битный carryless Range Encoder и **полностью независимый декодер** (выполняющий 16-шаговый бинарный поиск по кумулятивным частотам всех 65,536 бинов BF16 через 4096-точечную LUT).

В [16_joint_codec_full_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/16_joint_codec_full_verify.py) выполнен полный прогон по **всем 452/452 BF16-тензорам** с независимым декодированием и проверкой `SHA-256` / `np.array_equal`:

| Семейство / Этап | Веса | Фаза 13 (bpw) | Фаза 16 (bpw) | Экономия (Фаза 16) | Побед совместного режима |
|---|---:|---:|---:|---:|---|
| **`lm_embed` (`VQ K=64 + EmpCDF`)** | 254.28M | 10.3967 | **10.3250** | **35.47%** | 266 дубл. + VQ64 |
| **`lm_mlp_down` (`\| G, U`)** | 88.08M | 10.5097 | **10.4257** | **34.84%** | **24 / 24** слоёв |
| **`lm_linattn_out_proj` (`\| V, Z`)** | 37.75M | 10.5406 | **10.4622** | **34.61%** | **17 / 18** слоёв |
| **`lm_linattn_in_proj_qkv` (`K \| Q`)** | 113.25M | 10.5278 | **10.5111** | **34.31%** | **16 / 18** слоёв |
| **`vis_mlp_fc2` (`\| fc1`)** | 28.32M | 10.5171 | **10.4168** | **34.90%** | **8 / 12** блоков |
| **`vis_attn_proj` (`\| V`)** | 7.08M | 10.5280 | **10.4712** | **34.56%** | **7 / 12** блоков |
| **Вся модель (452/452 BF16)** | **873.44M** | **10.4823** | **10.4416** | **34.74%** | **1 140 014 092 Б** |

## Артефакты
- [scripts/fast_cdf_coder.c](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/fast_cdf_coder.c) — 64-битный C Range Encoder / Independent Decoder
- [scripts/14_mlp_conjugate_24layers.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/14_mlp_conjugate_24layers.py) → [results/phase14_mlp_conjugate.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase14_mlp_conjugate.json)
- [scripts/15_conditional_dist_modeling.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/15_conditional_dist_modeling.py) → [results/phase15_conditional_dist.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase15_conditional_dist.json)
- [scripts/16_joint_codec_full_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/16_joint_codec_full_verify.py) → [results/phase16_joint_verified.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase16_joint_verified.json)
