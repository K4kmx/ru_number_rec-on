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

> _(Заполняется после запуска экспериментов)_

### По типу деградации
![metric_by_degradation](results/report/metric_by_degradation.png)

### По уровню
![metric_by_level](results/report/metric_by_level.png)

### Сравнение абляций
![ablation_comparison](results/report/ablation_comparison.png)

### Качество vs уровень деградации
![quality_vs_level](results/report/quality_vs_level.png)

---

## 6. Итоговый Best Recipe

> _(Определяется по результатам: макс. avg exact_match по всем деградациям при допустимой потере на clean)_

```yaml
# best_recipe.yaml — конкретный конфиг лучшего пайплайна
# Заполняется после экспериментов
```

**Запуск лучшего пайплайна:**
```bash
python scripts/train.py --config configs/grids/best_recipe.yaml --experiment-id best
python scripts/eval.py --config configs/grids/best_recipe.yaml --checkpoint results/best/seed_42/checkpoints/best*.ckpt --protocol all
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

### Одна команда для полного воспроизведения:
```bash
cd lpr-research
pip install -r requirements.txt
python src/data/prepare_dataset.py --mode synthetic --num-samples 2000 --seed 42
python scripts/sweep.py --grid configs/grids/ablation_full.yaml --config configs/default.yaml
python scripts/report.py --results-dir results/
```

### Точки расширения:
1. **Новая деградация:** добавить класс в `src/degradations/transforms.py` → запись в `DEGRADATION_REGISTRY` → параметры в `configs/degradations/catalog.yaml`
2. **Новый датасет:** написать конвертер наследуя `BaseConverter` в `src/data/converters/`
3. **Новая модель OCR:** добавить в `src/models/recognizer.py`, поддержать в `pipeline.py`
4. **Новый preprocess/postprocess:** добавить функцию в соответствующий `methods.py` + регистрация
