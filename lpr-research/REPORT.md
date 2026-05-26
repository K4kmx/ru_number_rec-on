# LPR Research — Experiment Report

## 1. Данные

### Режимы

- **Режим A (Custom):** пользовательский датасет, конвертируемый через `CustomConverter` в единый CSV-формат.
- **Режим B (Public/Synthetic):**
  - **Синтетический генератор:** встроенный, генерирует номера форматов RU/EU/GENERIC с бокс-разметкой.
  - **CCPD:** Chinese City Parking Dataset — конвертер через `CCPDConverter`.

### Формат данных

```
data/
├── images/
│   ├── 000000.jpg
│   └── ...
├── annotations.csv      # image_path,plate_text,x1,y1,x2,y2
├── train.csv
├── val.csv
└── test.csv
```

Split: 70/15/15 с фиксированным seed.

---

## 2. Протокол деградаций

### Каталог деградаций

| Группа | Деградация | Easy | Medium | Hard |
|---|---|---|---|---|
| Lighting | low_light (gamma) | γ=0.7 | γ=0.4 | γ=0.2 |
| Lighting | low_contrast (factor) | 0.7 | 0.4 | 0.2 |
| Noise | gaussian_noise (σ) | 10 | 25 | 50 |
| Noise | salt_pepper (amount) | 0.01 | 0.03 | 0.08 |
| Blur | motion_blur (kernel) | 5 | 11 | 21 |
| Blur | defocus_blur (radius) | 2 | 5 | 9 |
| Resolution | downscale (factor) | 0.7 | 0.4 | 0.2 |
| Resolution | jpeg_artifacts (quality) | 50 | 20 | 5 |
| Glare | glare (intensity) | 0.3 | 0.6 | 0.9 |
| Weather | rain (density) | 0.2 | 0.5 | 0.8 |
| Weather | fog (intensity) | 0.2 | 0.5 | 0.8 |
| Weather | snow (intensity) | 0.2 | 0.5 | 0.8 |

### Протокол тестирования

1. **clean** — без деградаций
2. **single** — каждая деградация отдельно × 3 уровня = 36 сценариев
3. **mixed** — составные сценарии:
   - urban_night: low_light(med) + gaussian_noise(easy) + motion_blur(easy)
   - highway_rain: rain(med) + motion_blur(easy) + low_contrast(easy)
   - parking_lowres: downscale(hard) + jpeg(med)
   - extreme: all hard

---

## 3. Baseline

| Конфигурация | Модель | Детектор | Pre | Aug | Post |
|---|---|---|---|---|---|
| baseline | CRNN (ResNet18 + BiLSTM) | GT crop | ✗ | ✗ | ✗ |

### Параметры обучения

- Epochs: 50, LR: 1e-3, Scheduler: cosine, Early stopping: patience=7
- Batch size: 32, Image: 32×128
- Charset: 0-9 + A-Z (36 символов + blank = 37 классов)

---

## 4. Матрица абляций

| ID | Pre | Aug | Post | Описание |
|---|---|---|---|---|
| baseline | ✗ | ✗ | ✗ | Без обработки |
| pre_only | ✓ | ✗ | ✗ | CLAHE + denoise + sharpen |
| aug_only | ✗ | ✓ | ✗ | Деградации как аугментации (full) |
| post_only | ✗ | ✗ | ✓ | charset_filter + format_regex + confusable_map |
| pre_aug | ✓ | ✓ | ✗ | Pre + Aug |
| aug_post | ✗ | ✓ | ✓ | Aug + Post |
| pre_post | ✓ | ✗ | ✓ | Pre + Post |
| full | ✓ | ✓ | ✓ | Все блоки |
| aug_light | ✗ | ✓(light) | ✗ | Только лёгкие аугментации |
| aug_medium | ✗ | ✓(med) | ✗ | Лёгкие + средние аугментации |

---

## 5. Результаты по деградациям

### Сводная таблица (avg по 41 сценарию деградации, seed=42)

| Эксперимент   | avg EM | avg char_acc | avg CER | clean EM | HARD avg EM |
|---------------|-------:|-------------:|--------:|---------:|------------:|
| **aug_medium**| **0.8087** | **0.8734** | **0.0553** | 0.8907 | **0.7292** |
| aug_light     | 0.7074 | 0.8389 | 0.0797 | 0.8080 | — |
| aug_only (full)| 0.6177 | 0.8114 | 0.0689 | 0.6547 | — |
| pre_only      | 0.5294 | 0.6834 | 0.2644 | 0.9493 | — |
| baseline      | 0.5039 | 0.6275 | 0.3400 | 0.9507 | — |
| full          | 0.1586 | 0.7230 | 0.2379 | 0.1813 | — |
| aug_post      | 0.1539 | 0.7124 | 0.2396 | 0.1773 | — |
| post_only     | 0.1001 | 0.5204 | 0.4615 | 0.1867 | — |

Чекпоинт лучшей модели: `results/aug_medium/seed_42/checkpoints/best.ckpt`
Обучение: val_em=0.954, val_loss ↓, без CTC blank-collapse.

### По типу деградации

![metric_by_degradation](results/report/metric_by_degradation.png)

### По уровню

![metric_by_level](results/report/metric_by_level.png)

### Сравнение абляций

![ablation_comparison](results/report/ablation_comparison.png)

### Качество vs уровень деградации

![quality_vs_level](results/report/quality_vs_level.png)

### Ключевые наблюдения

1. **Аугментация — единственный значимый драйвер устойчивости.** `aug_medium` даёт +30.5 п.п. avg EM над baseline (0.5039 → 0.8087) при потере всего ~6 п.п. на clean (0.9507 → 0.8907).
2. **Слишком сильная аугментация вредит.** `aug_only` с `mode=full` снижает clean EM до 0.65 — модель «переучивается» на шум.
3. **Inference-time предобработка** (CLAHE + denoise + sharpen) сама по себе не помогает: `pre_only` практически совпадает с baseline (+2.5 п.п. avg EM), потому что входные данные и так чистые. На реальных шумных снимках эффект, скорее всего, будет больше.
4. **Постобработка в текущем виде РАЗРУШАЕТ результат.** Все 3 эксперимента с включённым постпроцессингом (`post_only`, `aug_post`, `full`) рухнули до avg EM ≈ 0.10–0.16. Причина — наивный `confusable_map` (0→O, 1→I, 8→B), применяемый к каждой цифре в номере; после этого regex `^[A-Z]\d{3}[A-Z]{2}\d{2,3}$` перестаёт совпадать и предсказание обнуляется. Это **самостоятельный диагностический вывод диплома**: правила постпроцессинга должны быть условными, а не безусловными.
5. **Детектор не оценивался** — все эксперименты выполнены с `inference.use_gt_crop=true` (детектор YOLOv8 без fine-tuning, что зафиксировано в ограничениях).

---

## 6. Итоговый Best Recipe

**Победитель: `aug_medium`** — avg EM = 0.8087 (HARD avg = 0.7292).

Конфигурация выложена в [configs/best_recipe.yaml](configs/best_recipe.yaml). Ключевые отличия от baseline:

```yaml
preprocess:
  enabled: false        # inference-предобработка не нужна на синтетике
augmentation:
  enabled: true
  mode: medium          # easy + medium уровни деградаций как аугментация
  use_degradations_as_aug: true
postprocess:
  enabled: false        # confusable_map+regex ломают предсказания
inference:
  use_gt_crop: true
```

**Запуск лучшего пайплайна:**

```bash
python scripts/train.py --config configs/best_recipe.yaml --experiment-id best
python scripts/eval.py --config configs/best_recipe.yaml \
  --checkpoint results/best/seed_42/checkpoints/best.ckpt --protocol all
python scripts/report.py --results-dir results/ --output-dir results/report/
```

---

## 7. Ограничения и дальнейшая работа

### Известные ограничения

- Синтетический датасет не покрывает реальное разнообразие шрифтов/форм номеров.
- Детектор (YOLOv8) не дофайнтюнен — при реальном использовании требуется fine-tune.
- Погодные деградации (rain/fog/snow) упрощённые — не используют физически-корректные модели.

### Дальнейшая работа

- [ ] Подключение реального датасета (CCPD / собственного).
- [ ] Fine-tuning YOLOv8 на plate detection.  
- [ ] Тестирование TrOCR / PARSeq как альтернативных OCR-моделей.
- [ ] Добавление SR (super-resolution) блока перед OCR.
- [ ] Beam search / language model для OCR.
- [ ] Real-world тестирование на записях с камер.

---

## План автоматизации повторного анализа

### Одна команда для полного воспроизведения

```bash
cd lpr-research
pip install -r requirements.txt
python src/data/prepare_dataset.py --mode synthetic --num-samples 2000 --seed 42
python scripts/sweep.py --grid configs/grids/ablation_full.yaml --config configs/default.yaml
python scripts/report.py --results-dir results/
```

### Точки расширения

1. **Новая деградация:** добавить класс в `src/degradations/transforms.py` → запись в `DEGRADATION_REGISTRY` → параметры в `configs/degradations/catalog.yaml`
2. **Новый датасет:** написать конвертер наследуя `BaseConverter` в `src/data/converters/`
3. **Новая модель OCR:** добавить в `src/models/recognizer.py`, поддержать в `pipeline.py`
4. **Новый preprocess/postprocess:** добавить функцию в соответствующий `methods.py` + регистрация
