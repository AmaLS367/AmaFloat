# Глубокое экспериментальное исследование межслойных зависимостей BF16-весов Qwen3.5-0.8B для lossless-сжатия

> [!NOTE]
> **Обновления:**
> - **Канальные RMS-профили:** [CHANNEL_RMS_STUDY.md](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/CHANNEL_RMS_STUDY.md) — **10.4851 bpw (34.47%)**.
> - **Концентрация энергии и выбросы:** [OUTLIER_ENERGY_STUDY.md](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/OUTLIER_ENERGY_STUDY.md) — **10.4823 bpw (34.49%)**.
> - **Совместное кодирование сопряжённых матриц (`Gate, Up, Down.T` + VQ64 EmpCDF):** [CONJUGATE_JOINT_STUDY.md](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/CONJUGATE_JOINT_STUDY.md) — **10.44165 bpw (34.74%, 1 140 014 092 Б)**, 452/452 побитово верифицированы независимым декодером.
> - **Фаза 17 — Прорыв за 35% (`embed` + `D->G->U` + DeltaNet/FullAttn/ViT DAG + float32 Cauchy LUT + Sinkhorn):** [PHASE17_BREAKTHROUGH_STUDY.md](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/PHASE17_BREAKTHROUGH_STUDY.md) — **10.39805 bpw (35.012%, 1 135 253 657 Б)**, 452/452 побитово верифицированы независимым C-декодером (`SHA-256` 100%, `-4 760 435 Б` относительно Фазы 16).
> - **Фаза 18 — Самодостаточный архив + Self-Dictionary OMP + 2×2 Patch-Phase DAG:** [PHASE18_STANDALONE_OMP_STUDY.md](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/PHASE18_STANDALONE_OMP_STUDY.md) — **10.26925 bpw (35.817%, 1 121 191 345 Б по фактическому файлу [qwen3.5-0.8B.p18.bin](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/qwen3.5-0.8B.p18.bin))**, 452/452 восстановлены в отдельном процессе [18_decode_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/18_decode_verify.py) (`SHA-256` 100%, `-14 062 312 Б` относительно Фазы 17).
> - **Фаза 19 — Межслойные скользящие словари (`W=2`) + Унифицированный адаптивный OLS-OMP + Порог >36%:** [PHASE19_CROSS_LAYER_ADAPTIVE_STUDY.md](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/PHASE19_CROSS_LAYER_ADAPTIVE_STUDY.md) — **10.23430 bpw (36.036%, 1 117 376 030 Б по фактическому файлу [qwen3.5-0.8B.p19.bin](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/qwen3.5-0.8B.p19.bin))**, 452/452 восстановлены в отдельном процессе [19_decode_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/19_decode_verify.py) (`SHA-256` 100%, `EOF` точный, `171.5 с`, `RSS=858 МБ`, `-3 815 315 Б` относительно Фазы 18).
> - **Фаза 20 — Потоковый 64-битный CDF + Нулевой 2D Block-Cholesky (`ColChol`) + Whitened-IRLS OMP + `SortedGaps` + ViT `even_bias`:** [PHASE20_2D_CHOLESKY_IRLS_STUDY.md](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/PHASE20_2D_CHOLESKY_IRLS_STUDY.md) — **10.19865 bpw (36.258%, 1 113 483 429 Б по фактическому файлу [qwen3.5-0.8B.p20.bin](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/qwen3.5-0.8B.p20.bin))**, 452/452 восстановлены в отдельном процессе [20_decode_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/20_decode_verify.py) (`SHA-256` 100%, `EOF` точный, `378.1 с`, `RSS=1130.2 МБ`, `-3 892 601 Б` относительно Фазы 19).
> - **Фаза 21 — Перенос AM20 на другие модели (Qwen3-0.6B/-Base, Qwen2.5-0.5B, LFM3-1.7B, Gemma-3-1B, Llama-3.2-1B) с фиксированными настройками:** [PHASE21_CROSS_MODEL_TRANSFER_STUDY.md](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/PHASE21_CROSS_MODEL_TRANSFER_STUDY.md) — **35.71–35.94%** на всех моделях, −4.5…−5.2% к AmaFloat v1, все тензоры восстановлены по SHA-256 отдельным процессом с замаскированными исходными весами.

> [!NOTE]
> **Главный вывод исследования:**
> - **Цель >33% достигнута и побитово верифицирована на всей модели (452/452 BF16-тензора, SHA-256 100% совпадает):**
>   реальный C-rANS кодек сжёг **1 746 872 384 Б → 1 153 117 207 Б** (**10.5617 бит/вес**, экономия **33.99%**), что на **23.84 МБ** (+1.36 п.п.) меньше текущего `.amaf` (`10.780 bpw`, `32.63%`).
> - **Амбициозная цель ≥50% (≤8.00 бит/вес) математически недостижима** через межслойные или структурные зависимости BF16-весов Qwen3.5-0.8B: знак (`0.9999` бит) и 7 бит мантиссы (`6.9716` бит, из которых `b3..b0` имеют энтропию `0.9997..1.0000` бит/бит) практически статистически независимы как внутри слоя, так и между слоями при любых линейных, подпространственных, перестановочных и нелинейных нейросетевых предикторах. С учётом всех обнаруженных межслойных и структурных закономерностей (VQ на `embed_tokens`, гетероскедастичность каналов, 2D/временные предикторы в `visual`, `layernorm` и `in_proj_a/b`) информационный предел по всей модели составляет **~10.45–10.47 bpw (~34.6–34.7% экономии)**.

---

## 1. Архитектура Qwen3.5-0.8B и базовая битовая анатомия (Фаза 1)

Модель (`model.safetensors-00001-of-00001.safetensors`) содержит **488 тензоров**, из них **452 BF16-тензора** (**873 436 192** весов = **1 746 872 384 байт**) и 36 мелких F32-тензоров (2 592 элемента = 0.01 МБ).

| Блок архитектуры | Тензоры | Параметры (BF16) | Доля модели | Идеал `H(hi)+8` | `H(se)+CE(mant\|exp)` |
|---|---|---:|---:|---:|---:|
| **`lm_embed`** (`embed_tokens [248320, 1024]`, tied `lm_head`) | 1 | 254 279 680 | **29.11%** | 10.6867 bpw | 10.5001 bpw |
| **`lm_mlp`** (24 слоя × `gate`, `up`, `down`) | 72 | 264 241 152 | **30.25%** | 10.7315 bpw | 10.5538 bpw |
| **`lm_linattn`** (18 слоёв Gated DeltaNet: `in_proj_qkv/z/a/b`, `out_proj`, `conv1d`, `dt_bias`) | 126 | 190 480 416 | **21.81%** | 10.7582 bpw | 10.6186 bpw |
| **`lm_fullattn`** (6 слоёв `3,7,11,15,19,23`: `q/k/v/o_proj`, `q/k_norm`) | 36 | 44 046 336 | **5.04%** | 10.7773 bpw | 10.6433 bpw |
| **`lm_norm`** (48 слоёвых + 1 финальный RMSNorm) | 49 | 50 176 | 0.01% | 8.8668 bpw | 7.9107 bpw |
| **`model.visual`** (12 ViT-блоков, `patch_embed`, `pos_embed`, `merger`) | 153 | 100 592 896 | **11.52%** | 10.6929 bpw | 10.5453 bpw |
| **`mtp`** (Multi-Token Prediction: `fc` + `layers.0` + нормы) | 15 | 20 451 328 | **2.34%** | 10.7852 bpw | 10.6464 bpw |
| **Вся модель (взвешенно по 452 тензорам)** | **452** | **873 436 192** | **100.00%** | **10.7236 bpw** | **10.5580 bpw** |

### Побитовая энтропия BF16 (`b15..b0`) по всей модели

- **Знак `b15`:** `H = 0.9999` бит (`p1 ≈ 0.500`)
- **Экспонента `b14..b7` (`exp8`):** `[0.0004, 0.0006, 0.0006, 0.0214, 0.9935, 0.9835, 0.9783, 0.9999]` (в сумме совместная `H(exp8) = 2.6271` бит/вес)
- **Мантисса `b6..b0` (`mant7`):** `[0.9798, 0.9947, 0.9988, 0.9997, 1.0000, 1.0000, 0.9999]` (`H(mant7) = 6.9716` бит/вес)
- **Внутри-весовая связка:** `H(u16) = 10.5555 bpw`, `H(sign, exp8) + CE_oot(mant7 | exp8) = 10.5580 bpw`.

> [!IMPORTANT]
> **Почему `H(mant7) = 6.9716 < 7.000`?** Внутри каждой экспоненты значения распределены неравномерно (плотность $\propto 2^{-e}(1+m/128)^{-(\nu+1)}$ убывает с ростом мантиссы на хвостах и имеет форму колокола около нуля), давая `~0.028 bpw` на `b6..b4`. Младшие биты `b3..b0` имеют энтропию ровно `1.0000` бит/бит (в LM-части `b0_p1 = 0.5001`).

---

## 2. Методическое открытие: почему наивный ULP-остаток ломается и как Continuous-CDF это исправляет

На первых этапах эксперимента мы использовали биективную порядковую разность BF16: `ord(w_true) - ord(w_pred)`. Она давала **отрицательный** выигрыш (`-0.39 .. -1.48 bpw`) даже при сильных корреляциях ($r = 0.91$ в `conv1d`, $R^2 = 0.24$ в VQ на `embed_tokens`).

**Причина:** в BF16 между `+0.0` и типичными весами `~1e-4` лежат ~126 неиспользуемых экспонент (~16 000 «мёртвых» ULP-кодов по обе стороны от нуля). Когда знак предсказания `w_pred` отличается от знака `w_true`, разность `ord` скачет через `~32 000` мёртвых кодов, взрывая энтропию остатка.

**Решение (Фаза 5B):** **Continuous-CDF Bin-Integral Lossless Coding** — для каждого конечного кода BF16 $u$ задаётся точный интервал $[a_u, b_u] \subset \mathbb{R}$, и его точная lossless-вероятность при непрерывном прогнозе $(\hat{w}, \sigma, \nu)$ равна:
$$P(u \mid \hat{w}, \sigma) = (1 - \varepsilon)\bigl[F_\nu((b_u - \hat{w})/\sigma) - F_\nu((a_u - \hat{w})/\sigma)\bigr] + \frac{\varepsilon}{65536}, \quad \sum_{u=0}^{65535} P(u) = 1.$$
Это сразу перевело ряд гипотез (`embed_tokens` VQ, `in_proj_b`, `Git Re-Basin`, `down_proj` масштабы каналов) из глубокого минуса в честный статистически значимый плюс.

---

## 3. Сводная таблица всех проверенных гипотез (положительных и отрицательных)

Все оценки приведены на отложенных срезах (`out-of-sample`) с полным учётом стоимости предикторов, матриц, кодовых книг, перестановок и таблиц частот.

| ID | Гипотеза и область | База (bpw) | Held-out (bpw) | Накладные (bpw) | Чистый выигрыш | Статус |
|---|---|---:|---:|---:|---:|---|
| **P1** | Отказ от `H(hi)+8` в пользу `H(sign, exp8) + CE(mant7\|exp8)` (вся модель) | 10.780 | 10.558 | 0.000 | **+0.222 bpw** | **Успех** |
| **P2-lin** | Координатная линейная регрессия $W_B \approx \alpha W_A + \beta$ (MLP, LinAttn, FullAttn, ViT, MTP) | 10.56–10.65 | `R² ≈ 0.000` | 0.000 | **≤ 0.000 bpw** | **Неудача** |
| **P2-gauss** | Многослойный гауссовский потолок (24 слоя MLP / 18 LinAttn / 6 FullAttn / 12 ViT) | 10.56 | — | 0.000 | **0.0000–0.0018** | **Неудача** |
| **P2-ln** | Межслойный AR на `layernorm` (`L11 -> L12`, $r = 0.9905$) с CDF (Фаза 5B) | 9.224 | 5.981 | ~0.01 | **+3.242 bpw** | **Успех** (0.01% модели) |
| **P2-ab** | Межслойная регрессия `in_proj_b` (`L12 -> L13`, $r = 0.5444$) с CDF (Фаза 5B) | 10.653 | 10.551 | ~0.00 | **+0.103 bpw** | **Успех** (0.03% модели) |
| **P3-op** | Матричные операторы $W_B \approx W_A M$ ($r \in \{32..1024\}$) на отложенных строках | 10.58 | `R²_oot < 0` | 1.27–4.00 | **-1.27..-1.60** | **Неудача** |
| **P3-perm** | Выравнивание нейронов MLP + знак (Git Re-Basin, `L22 -> L23`) с CDF (Фаза 5B) | 10.572 | 10.525 | 0.0039 | **+0.043 bpw** | **Маргинально** |
| **P3-klt** | Общий канальный базис KLT (`L0..11 -> L12..23`, `gate_proj`) сверх масштабирования каналов | 10.58 | — | — | **+0.005 bpw** | **Неудача** |
| **P4-nn** | GPU MLP (значения, экспоненты, отдельные биты `b15, b6, b3, b0`) | 10.58 | `R²_te < 0` | 0.000 | **0.0000 bpb** (биты) | **Неудача** |
| **P5B-het-qkv** | Гетероскедастичная шкала строк+столбцов $\sigma_{i,j}$ с CDF (`L12.in_proj_qkv`) | 10.667 | 10.518 | 0.018 | **+0.131 bpw** | **Успех** |
| **P5B-het-dp** | Канальный масштаб `down_proj` из предыдущего слоя ($R^2_{\text{oot}} = 0.9855$) с CDF | 10.645 | 10.554 | ~0.00 | **+0.091 bpw** | **Успех** |
| **P5B-emb-dup** | Точная дедупликация **266 строк** в `embed_tokens` (ID 177..248319) | 10.500 | 10.498 | 0.0002 | **+0.011 bpw** (на тензор) | **Успех** (29.1% модели) |
| **P5B-emb-vq** | VQ `K=64` на `embed_tokens` с **CDF** (оценка на 16k held-out строк) | 10.504 | 10.337 | 0.010 | **+0.157 bpw** | **Успех** (29.1% модели) |
| **P5B-emb-svd** | Низкоранговый SVD `embed_tokens` (`r=64, 128, 256`) с CDF | 10.504 | 10.00–10.24 | 1.00–4.02 | **-0.74..-3.52** | **Неудача** |
| **P5B-pos** | 2D пространственный AR (`left, top, topleft`) на `visual.pos_embed [48,48,768]` с CDF | 10.767 | 7.739 | ~0.00 | **+3.029 bpw** | **Успех** (0.20% модели) |
| **P5B-patch** | Временной предиктор `t0 -> t1` (`r=0.931`) на `visual.patch_embed` с CDF | 10.864 (`t1`) | 9.445 (`t1`) | ~0.00 | **+1.419 bpw** (`t1`) | **Успех** (0.14% модели) |
| **P5B-conv1d** | Каузальный AR по тапам `linear_attn.conv1d` с CDF | 13.067 | 13.362 | ~0.00 | **-0.295 bpw** | **Неудача** |
| **P6-verified** | **Полный реальный C-rANS кодек (все 452 тензора, SHA-256 452/452)** | **10.780** | **10.5617** | учтены | **+0.218 bpw** | **Верифицировано** |

---

## 4. Ключевые научные находки по структуре весов Qwen3.5-0.8B

1. **Остаточный поток и канальная гетероскедастичность ($r = 0.98 - 0.996$):**
   В отличие от самих значений весов (которые практически ортогональны/некоррелированы между слоями), **RMS-профили каналов остаточного потока (`d=1024`) сильно скоррелированы по всей глубине модели**: для `mlp.down_proj` корреляция соседних слоёв достигает `0.98–0.996` (средняя внедиагональная по всем 24 слоям `0.7805`), а межслойное предсказание масштаба канала даёт $R^2_{\text{oot}} = 0.9855$ и реальный выигрыш `+0.091 bpw` при нулевых затратах на столбцовые масштабы. В `linear_attn.in_proj_qkv` строчно-столбцовая шкала даёт `+0.131 bpw`.
2. **Анатомия `embed_tokens` (`29.11%` всей модели):**
   - Матрица `[248320, 1024]` имеет эффективный ранг всего **370.2 из 1024**, содержит **266 точных дубликатов строк** (в диапазоне ID `177..248319` — неиспользуемые/резервные токены) и правые сингулярные векторы, заметно пересекающиеся с выходным подпространством 23-го слоя (`mean_cos = 0.309`).
   - 1-NN косинусное сходство по 12 000 случайных строк имеет медиану `0.631` (90-й перцентиль `0.775`, только `0.59%` пар > `0.9`). При этом VQ всего с `K=64` центроидами в связке с CDF даёт **+0.157 bpw** чистой экономии на всём `embed_tokens`.
3. **Криминалистика визуального энкодера (`model.visual`, `11.52%` модели):**
   - В отличие от языковой части (где младший бит мантиссы строго равномерен: `b0_p1 = 0.5001`), во **всех** визуальных слоях наблюдается систематический сдвиг `b0` в сторону `0`: `vis_attn_qkv` (`0.4613`), `vis_attn_proj` (`0.4636`), `vis_mlp_fc1/fc2` (`0.477–0.478`), `vis_patch_embed` (`0.4667`). Это характерный след обучения/конвертации через FP16 с округлением к чётному (round-to-nearest-even).
   - `visual.pos_embed` (`[48, 48, 768]`) обладает сильной 2D пространственной гладкостью ($r_x = 0.9847$, $r_y = 0.9855$), снижая битрейт до **8.6972 bpw** в реальном C-rANS (и до **7.739 bpw** с 2D AR + CDF).
   - `visual.patch_embed.proj` (`[768, 3, 2, 16, 16]`) имеет высокую временную корреляцию между кадрами `t=0` и `t=1` ($r = 0.9308$).
4. **Пики 2D FFT (`q_proj`, `embed_tokens`):**
   Высокий пик-к-среднему в 2D FFT (`427.85x` в `q_proj`, `302.81x` в `embed_tokens`) частично вызван строчными/столбцовыми средними (`ky=0` полосы), а после их вычитания остаётся структурированный спектр по `kx=51` в `q_proj` (`195.66x`) — однако его амплитуда недостаточна для сжатия мантисс, так как основная энергия остаётся равномерным шумом в `b3..b0`.
5. **Информационно-теоретический предел для цели 50% (≤8.00 bpw):**
   - Знак (`1.000` бит) и младшие 4 бита мантиссы (`4.000` бит) дают **5.000 бит** практически чистого шума (GPU-предикторы дали `0.0000` бит/бит выигрыша), ещё `~2.97` бит несут старшие 3 бита мантиссы (`b6..b4`), и `~2.55–2.63` бит — экспонента `exp8`.
   - Сумма условной энтропии при любых проверенных межслойных предикторах никогда не опускается ниже **~10.45 bpw** (~34.7% сжатия). Чтобы достичь 50% (8.00 bpw) lossless, потребовалось бы угадывать не только всю экспоненту и знак, но и ~2.5 бита мантиссы на каждый вес — что противоречит измеренной энтропии и статистической независимости весов между слоями.

---

## 5. Побитово точная верификация всей модели (Фаза 6)

Реализован быстрый C-кодек `fast_rans.c` (`libfast_rans.so`, 32-битный rANS, $M=16384$) с потоковым чанкованием (`<=4M` элементов), побитовым сравнением каждого чанка и проверкой **SHA-256 для всех 452/452 BF16-тензоров** (включая все таблицы частот, заголовки, битовую маску дубликатов `embed_tokens` и метаданные предикторов):

| Вариант | Размер (байт) | Бит/вес (bpw) | Экономия vs BF16 | Верификация |
|---|---:|---:|---:|---|
| Сырой BF16 (`.safetensors`) | 1 746 872 384 | 16.0000 | 0.00% | эталон |
| AmaFloat `.amaf` v1 (текущий) | ~1 176 955 268 | 10.7800 | 32.63% | SHA-256 |
| AmaFloat v1 идеал `H(hi)+8` | — | 10.7236 | 32.98% | энтропия |
| **Наш верифицированный C-rANS кодек** | **1 153 117 207** | **10.5617** | **33.99%** | **452/452 SHA-256 OK** |
| *Оценка потолка с CDF-VQ (`embed_tokens`) + канальными масштабами* | *~1 141 000 000* | *~10.45* | *~34.7%* | *out-of-sample CDF* |

### Ключевые верифицированные компоненты C-rANS:
- `embed_tokens` (254.28M): **10.4981 bpw** (`34.39%` экономии, 266 дубликатов удалено, SHA-256 OK)
- `lm_mlp_up` (88.08M): **10.5269 bpw** (`34.21%`)
- `vis_mlp_fc1/fc2` (56.67M): **10.5528–10.5593 bpw** (`34.00–34.05%`)
- `lm_mlp_down` (88.08M): **10.5708 bpw** (`33.93%`)
- `lm_mlp_gate` (88.08M): **10.5911 bpw** (`33.81%`)
- `lm_linattn_in_proj_qkv` (113.25M): **10.6099 bpw** (`33.69%`)
- `visual.pos_embed` (1.77M): **8.6972 bpw** (`45.64%`, 2D left ULP + Class+Suffix C-rANS, SHA-256 OK)
- `visual.patch_embed.proj` (1.18M): **10.6818 bpw** (`33.24%`, `t0 -> t1` + Class+Suffix C-rANS, SHA-256 OK)

---

## 6. Воспроизведение и артефакты

Все скрипты и сырые результаты сохранены в `research/interlayer-bf16/`:
- [scripts/common.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/common.py) — базовые утилиты, биекция `bf16_to_ord`, rANS, логгер.
- [scripts/fast_rans.c](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/fast_rans.c) — C99-ядро rANS.
- [scripts/01_inventory_baseline.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/01_inventory_baseline.py) → [results/phase1_inventory.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase1_inventory.json)
- [scripts/02_direct_interlayer_scan.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/02_direct_interlayer_scan.py) → [results/phase2_interlayer_scan.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase2_interlayer_scan.json)
- [scripts/03_subspace_alignment.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/03_subspace_alignment.py) → [results/phase3_subspace_alignment.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase3_subspace_alignment.json)
- [scripts/04_nonlinear_and_bitlevel.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/04_nonlinear_and_bitlevel.py) → [results/phase4_nonlinear_bitlevel.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase4_nonlinear_bitlevel.json)
- [scripts/05_special_structures.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/05_special_structures.py) → [results/phase5_special_structures.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase5_special_structures.json)
- [scripts/05b_deep_forensics_and_cdf.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/05b_deep_forensics_and_cdf.py) → [results/phase5b_deep_forensics.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase5b_deep_forensics.json)
- [scripts/06_deep_dive_and_codec.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/06_deep_dive_and_codec.py) → [results/phase6_codec_verification.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase6_codec_verification.json)
- Журнал всех экспериментов: [results/experiments.jsonl](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/experiments.jsonl)
