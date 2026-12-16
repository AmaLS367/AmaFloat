# Исследование концентрации энергии и аномально крупных весов внутри каналов Qwen3.5-0.8B

> [!NOTE]
> **Главное итоговое число (452/452 BF16-тензора верифицированы побитово):**
> **34.49% сжатия** (**`10.4823` бит/вес**, **`1 144 456 465` байт** вместо `1 746 872 384` байт).
> Эволюция: AmaFloat `.amaf` (`32.63%`, `10.7800 bpw`) → Фаза 6 (`33.99%`, `10.5617 bpw`) → Фаза 10 (`34.47%`, `10.4851 bpw`) → **Фаза 13 (`34.49%`, `10.4823 bpw`)**, дополнительно **−301 521 байт** сверх Фазы 10 и **−32.50 МБ** сверх `.amaf`.

---

## 1. Анатомия концентрации энергии и аномально крупных весов (Фаза 11)

В [11_outlier_energy_anatomy.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/11_outlier_energy_anatomy.py) исследованы распределение энергии $\sum w^2$, пространственная локализация, сопряжённость координат и битовая структура выбросов (`|w| > 4·MAD`):

1. **Концентрация по строкам и доминанта `Row 0`:**
   - В читателях (`in_proj_qkv`, `q_proj`, `gate_proj`, `in_proj_z`) от **42.1% до 49.6%** всех топ-0.1% самых крупных весов сосредоточены всего в **1% строк**!
   - Во всех трёх писателях остаточного потока (`down_proj`, `o_proj`, `out_proj`) доминантный канал выбросов — **строка `0`** (`dominant_row_id = 0`), при этом топ-1% весов несут `11.1–12.7%` всей энергии матрицы (в `gate_proj` — `18.0%`).
2. **Внутрислойная координатная связка выбросов:**
   - Аномально крупные веса в функционально связанных матрицах появляются на **одних и тех же координатах `(i, c)`** в десятки раз чаще случайного:
     - `L23.gate -> up`: **lift = 99.7×** на топ-0.1% (5.81× на топ-1%)
     - `L23.gate -> down.T`: **lift = 56.4×** на топ-0.1%
     - `L0.linV -> Z`: **lift = 48.6×** (в `L12.linV -> Z` `sign_both = 0.290` — анти-корреляция знака!)
     - `L22.linZ -> out.T`: **lift = 45.3×**
   - Поскольку это `0.1%–1%` весов, их вклад в условную энтропию экспоненты составляет `0.0002–0.0022 bpw`.
3. **Битовая структура выбросов (`|w| > 4σ`) против основной массы (`≤ 4σ`):**
   - Энтропия `H(u16)` у самих выбросов заметно ниже: **`5.84–7.84 bpw`** против **`10.49–10.65 bpw`** у основной массы (выбросы занимают лишь 1–2 старшие экспоненты).
   - Главный побочный эффект выбросов для сжатия — **искажение оценки `L2 RMS`**: редкие спайки завышают `L2 RMS` относительно робастной шкалы основной массы (`L2/MedScale` до **3.41×** в `out_proj`, **2.45×** в `in_proj_qkv`, **1.93×** в `gate_proj`), сдвигая октавный контекст `k` и фазу `phi` для миллионов обычных весов.

---

## 2. Проверка гипотез lossless-сжатия (Фаза 12)

В [12_outlier_and_robust_scale_hypotheses.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/12_outlier_and_robust_scale_hypotheses.py) все гипотезы проверены на реальном C-rANS с полным учётом байтов метаданных и таблиц частот:

1. **Робастная оценка масштаба (`L1 mean(|w|)` и `geom_mean`) vs `L2 RMS` — УСПЕХ:**
   - Замена `L2 RMS` на **`L1 mean(|w|)`** (или геометрическое среднее) внутри `dual_shift_phi8` стабильно улучшает сжатие на всех плотных LM-матрицах (`gate_proj`: `10.5353 -> 10.5313`, `q_proj`: `10.5329 -> 10.5278`, `in_proj_qkv`: `10.5377 -> 10.5347`, `out_proj`: `10.5492 -> 10.5471`, `o_proj`: `10.5393 -> 10.5370`, `down_proj`: `10.5133 -> 10.5124`).
2. **Явное вынесение топ-0.5% выбросов (`sparse_out05pct`) — ОТРИЦАТЕЛЬНЫЙ РЕЗУЛЬТАТ:**
   - Сжатие битовой маски позиций `0.5%` весов стоит `~0.045 bpw` (`H(0.005) = 0.0454` бит/вес), что превышает выигрыш от очистки остатка (итог: проигрыш `+0.007..+0.025 bpw`).
3. **Суб-блоки размером 256 (`block256_geom_phi8`) — ОТРИЦАТЕЛЬНЫЙ РЕЗУЛЬТАТ:**
   - Накладные расходы на масштабы 256-элементных блоков перекрывают локальный выигрыш (`+0.03..+0.11 bpw` хуже `dual_shift_phi8`).
4. **Двухосная шкала и 16 контекстов мантиссы на `embed_tokens` — ОТРИЦАТЕЛЬНЫЙ РЕЗУЛЬТАТ; адаптивный `m4/m8` — УСПЕХ:**
   - 16 контекстов мантиссы на каждый из 1024 столбцов добавляют ~4.2 МБ таблиц (`10.3788 -> 10.4416 bpw`), а адаптивный выбор `min(m4, m8)` на столбец экономит таблицы и улучшает `embed_tokens` до **`10.3967 bpw`**.

---

## 3. Полная верификация 452/452 и исчерпание потенциала (Фаза 13)

В [13_full_model_outlier_codec_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/13_full_model_outlier_codec_verify.py) объединены `L1 dual_shift_phi8` (на 198 матрицах) с компактными таблицами активных символов, адаптивный `m4/m8` поканальный C-rANS на `embed_tokens` (с удалением 266 дубликатов строк) и специальные кодеки (`visual.pos_embed`, `visual.patch_embed`, `layernorm`).

- **Итог:** **452/452 BF16-тензоров верифицированы побитово точно** (`1 144 456 465 Б` = **`10.4823 bpw`**, **`34.49%` экономии**).
- Оставшиеся ~10.48 bpw распределены как `~2.55 bpw` (условная экспонента) + `~1.00 bpw` (знак) + `~6.93 bpw` (мантисса `mant7 | exp8`), что практически совпадает с эмпирическим пределом независимых каналов и доказывает исчерпание данного направления.

## Артефакты
- [scripts/11_outlier_energy_anatomy.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/11_outlier_energy_anatomy.py) → [results/phase11_outlier_anatomy.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase11_outlier_anatomy.json)
- [scripts/12_outlier_and_robust_scale_hypotheses.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/12_outlier_and_robust_scale_hypotheses.py) → [results/phase12_outlier_hypotheses.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase12_outlier_hypotheses.json)
- [scripts/13_full_model_outlier_codec_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/13_full_model_outlier_codec_verify.py) → [results/phase13_full_verified.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase13_full_verified.json)
