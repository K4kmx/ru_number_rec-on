# TrOCR Research Framework — Degradation Robustness Study

Полнофункциональная исследовательская платформа для изучения влияния деградаций изображений и методов pre/aug/post-обработки на устойчивость TrOCR при распознавании российских автомобильных номеров.

---

## Архитектура

```
lpr-research/
├── configs/
│   ├── train.yaml                      # Конфиг обучения TrOCR
│   ├── grids/
│   │   └── ablation_grid.yaml          # Сетка 8 абляционных экспериментов
│   └── degradations/
│       └── catalog.yaml                # 12 деградаций × 3 уровня = 36 видов + композиции
│
├── src/
│   ├── data/
│   │   ├── dataset.py                  # LPRDataset (CRNN, legacy)
│   │   └── trocr_dataset.py            # TrOCRDataset с поддержкой деградаций
│   ├── models/
│   │   ├── recognizer.py               # CRNNLightning (legacy)
│   │   └── trocr_wrapper.py            # TrOCRWrapper для инференса
│   ├── degradations/
│   │   ├── transforms.py               # 12 albumentations-совместимых деградаций
│   │   └── catalog.py                  # DegradationCatalog — управление деградациями
│   ├── preprocess/
│   │   └── methods.py                  # Preprocessor: CLAHE, denoise, sharpen, grayscale, normalize
│   ├── postprocess/
│   │   └── methods.py                  # Postprocessor: charset_filter, format_regex, confusable_map, upper_strip, remove_spaces
│   ├── eval/
│   │   ├── metrics.py                  # Метрики: exact_match, char_accuracy, CER, edit_distance, IoU
│   │   └── reporter.py                 # ReportGenerator: таблицы, графики, галерея ошибок
│   └── utils/
│       ├── seed.py                     # set_seed(), get_device()
│       ├── config.py                   # OmegaConf utilities
│       └── logging.py                  # setup_logger(), ResultLogger
│
└── scripts/
    ├── train_trocr_research.py         # Обучение TrOCR с деградациями/pre/post
    ├── eval_trocr_research.py          # Оценка на протоколе деградаций
    ├── sweep_trocr.py                  # Запуск ablation grid
    └── report.py                       # Генерация агрегированного отчёта
```

---

## Компоненты

### 1. Каталог деградаций (configs/degradations/catalog.yaml)

**12 типов деградаций** × **3 уровня сложности** (easy/medium/hard) = **36 вариантов** + **4 смешанных сценария**

#### Группы:
- **Освещение**: low_light, low_contrast
- **Шум**: gaussian_noise, salt_pepper
- **Размытие**: motion_blur, defocus_blur
- **Разрешение**: downscale, jpeg_artifacts
- **Блики**: glare
- **Погода**: rain, fog, snow

#### Смешанные композиции:
- `urban_night`: low_light (hard) + motion_blur (medium)
- `highway_rain`: rain (medium) + motion_blur (easy)
- `parking_lowres`: downscale (hard) + low_light (easy)
- `extreme`: gaussian_noise (hard) + low_contrast (hard) + defocus_blur (medium)

### 2. Методы обработки

#### Предобработка (Preprocessor) — inference-time
- `clahe`: Адаптивная эквализация гистограммы
- `denoise`: Шумоподавление (fastNlMeans / bilateral / gaussian)
- `sharpen`: Unsharp masking
- `grayscale`: Конвертация в grayscale
- `normalize`: Нормализация пикселей

#### Аугментация (Augmentation) — train-time
- Режимы: `light` (easy), `medium` (easy+medium), `full` (все уровни)
- Применяет деградации из каталога как аугментации во время обучения

#### Постобработка (Postprocessor) — inference-time
- `charset_filter`: Фильтрация недопустимых символов
- `format_regex`: Проверка формата номера
- `confusable_map`: Коррекция путающихся символов (0↔O, 1↔I, 8↔B, 5↔S, 2↔Z)
- `upper_strip`: Верхний регистр + удаление пробелов
- `remove_spaces`: Удаление разделителей

### 3. Абляционная сетка (configs/grids/ablation_grid.yaml)

**8 экспериментов** для изучения эффекта pre/aug/post:

| ID | Pre | Aug | Post | Описание |
|----|-----|-----|------|----------|
| baseline | ❌ | ❌ | ❌ | Чистый fine-tuned TrOCR |
| pre_only | ✅ | ❌ | ❌ | Только предобработка |
| aug_only | ❌ | ✅ | ❌ | Только аугментация (medium) |
| post_only | ❌ | ❌ | ✅ | Только постобработка |
| pre_aug | ✅ | ✅ | ❌ | Предобработка + аугментация |
| aug_post | ❌ | ✅ | ✅ | Аугментация + постобработка |
| pre_post | ✅ | ❌ | ✅ | Предобработка + постобработка |
| pre_aug_post | ✅ | ✅ | ✅ | Все три компонента (full mode) |

---

## Использование

### Быстрый старт

```powershell
# 1. Обучение baseline (без pre/aug/post)
python scripts/train_trocr_research.py `
  --config configs/train.yaml `
  --experiment-id baseline

# 2. Оценка на протоколе деградаций
python scripts/eval_trocr_research.py `
  --config configs/train.yaml `
  --model-path results/baseline/seed_42/best_model `
  --experiment-id baseline `
  --protocol all

# 3. Запуск ablation sweep (все 8 экспериментов)
python scripts/sweep_trocr.py `
  --grid configs/grids/ablation_grid.yaml `
  --config configs/train.yaml

# 4. Генерация отчёта
python scripts/report.py --results-dir results/
```

### Детальные команды

#### Обучение с кастомными параметрами
```powershell
python scripts/train_trocr_research.py `
  --config configs/train.yaml `
  --experiment-id aug_only `
  --override augmentation.enabled=true `
  --override augmentation.mode=full `
  --override training.epochs=20 `
  --override training.batch_size=16
```

#### Оценка на отдельных протоколах
```powershell
# Только clean (без деградаций)
python scripts/eval_trocr_research.py ... --protocol clean

# Только одиночные деградации (36 сценариев)
python scripts/eval_trocr_research.py ... --protocol single

# Только смешанные композиции (4 сценария)
python scripts/eval_trocr_research.py ... --protocol mixed

# Всё (41 сценарий: 1 clean + 36 single + 4 mixed)
python scripts/eval_trocr_research.py ... --protocol all
```

#### Sweep с частичным выполнением
```powershell
# Только обучение (без eval)
python scripts/sweep_trocr.py --grid configs/grids/ablation_grid.yaml --skip-eval

# Только eval (если модели уже обучены)
python scripts/sweep_trocr.py --grid configs/grids/ablation_grid.yaml --skip-train
```

---

## Протокол воспроизводимости

### 1. Контроль seed
- Seed фиксируется в `project.seed` (default: 42)
- Применяется к: Python random, NumPy, PyTorch, CUDA
- Используется deterministicCUDANN (если `project.deterministic=true`)

### 2. Версии
```
Python: 3.11.9
PyTorch: 2.9.0+cu128
transformers: 4.48.1
albumentations: 1.3.1
omegaconf: 2.3.0
rapidfuzz: 3.14.3
```

### 3. Контроль split
- **Строгое разделение по CSV**: train.csv / val.csv / test.csv
- **Данные**:
  - Train: 862 изображений
  - Val: 185 изображений
  - Test: 185 изображений
- **Внимание**: Существует text-overlap (55-56 повторяющихся plate_text), но файлы уникальны
- Разделение выполняется на уровне CSV row, не директории

### 4. Логирование
Каждый эксперимент сохраняет:
- `config.yaml` — полный конфиг
- `train_summary.json` — метрики обучения
- `eval/results.csv` — результаты по всем сценариям
- `eval/errors.json` — галерея ошибок
- `eval/error_gallery.png` — визуализация ошибок
- `best_model/` — веса модели + processor

---

## Метрики

### Recognition Metrics
- **Exact Match (EM)**: Точное совпадение строк (plate-level accuracy)
- **Character Accuracy (CA)**: Посимвольная точность
- **Character Error Rate (CER)**: Levenshtein distance / target_length
- **Mean Edit Distance**: Усреднённое нормализованное расстояние редактирования

### Detection Metrics (опционально)
- **Detection IoU**: Средний IoU между pred/gt bbox
- **Detection Recall@50**: Полнота при IoU ≥ 0.5
- **Detection Recall@75**: Полнота при IoU ≥ 0.75

---

## Выходные Артефакты

### scripts/report.py генерирует:
1. **summary_table.csv** — сводная таблица метрик по экспериментам
2. **metric_by_degradation.png** — столбчатая диаграмма: метрика по типу деградации
3. **metric_by_level.png** — сгруппированная диаграмма: метрика по уровням (easy/medium/hard)
4. **ablation_comparison.png** — сравнение абляций
5. **quality_vs_level.png** — линейный график: качество vs уровень деградации
6. **REPORT_GENERATED.md** — автоматический markdown-отчёт со встроенными графиками

### best_recipe.yaml (создаётся вручную после анализа)
Конфигурация лучшей комбинации pre/aug/post для продакшена.

---

## Критерии завершения исследования

### Минимальные требования ✅
- [x] Baseline модель обучена (80% EM на clean)
- [x] Протокол деградаций реализован (41 сценарий)
- [x] Ablation grid выполнена (8 экспериментов)
- [x] Метрики зафиксированы на test set
- [x] Отчёт сгенерирован с графиками

### Оптимальные критерии
- **Качество на clean**: EM ≥ 85%, CER ≤ 8%
- **Устойчивость к easy**: EM ≥ 75% (усреднённо по всем easy)
- **Устойчивость к medium**: EM ≥ 60%
- **Устойчивость к hard**: EM ≥ 40%
- **Degradation impact**: Δ EM (clean → hard) ≤ 30%
- **Pre/aug/post gain**: Best recipe улучшает baseline ≥ 5% на hard

---

## Расширения

### Добавление новой деградации
1. Создать класс в `src/degradations/transforms.py` (наследник `A.ImageOnlyTransform`)
2. Зарегистрировать в `DEGRADATION_REGISTRY`
3. Добавить в `configs/degradations/catalog.yaml` с уровнями easy/medium/hard

### Добавление нового метода предобработки
1. Создать функцию в `src/preprocess/methods.py`
2. Зарегистрировать в `PREPROCESS_REGISTRY`
3. Добавить в `configs/train.yaml` → `preprocess.methods`

### Добавление нового метода постобработки
1. Создать функцию в `src/postprocess/methods.py`
2. Зарегистрировать в `POSTPROCESS_REGISTRY`
3. Добавить в `configs/train.yaml` → `postprocess.methods`

---

## Hardware Requirements

- **GPU**: NVIDIA RTX 3060+ (8GB+ VRAM)
- **CPU**: 8+ cores для data loading
- **RAM**: 16GB+
- **Storage**: 10GB для модели + результаты

### Timing (на RTX 5060 Laptop, 8GB):
- Обучение baseline (15 epochs): ~16 минут
- Eval на clean (185 samples): ~20 секунд
- Eval на single (36 scenarios × 185): ~12 минут
- Full ablation sweep (8 experiments × 41 scenarios): ~3 часа (если параллельно не запускать)

---

## Troubleshooting

### MemoryError / CUDA OOM
```yaml
training:
  batch_size: 4
  gradient_accumulation_steps: 2
  fp16: true
```

### Медленная загрузка данных
```yaml
training:
  dataloader_num_workers: 0  # На Windows рекомендуется 0
```

### Воспроизводимость не соблюдается
```yaml
project:
  seed: 42
  deterministic: true
  device: cuda  # Фиксированный device
```

---

## Лицензия и Цитирование

Если используете этот framework, укажите:

```
@misc{lpr-trocr-research-2026,
  title={TrOCR Degradation Robustness Framework for Russian License Plates},
  author={Senior ML Research Engineer},
  year={2026},
  howpublished={\url{https://github.com/yourusername/lpr-research}},
}
```

---

## Контакты и Support

- **Issues**: GitHub Issues
- **Discussions**: GitHub Discussions
- **Email**: [your-email]

---

## Changelog

### v1.0.0 (2026-02-17)
- ✅ Полная реализация research framework
- ✅ 12 деградаций × 3 уровня + композиции
- ✅ Ablation grid (8 экспериментов)
- ✅ Pre/Aug/Post методы
- ✅ Автоматическая генерация отчётов
- ✅ CLI-интерфейс с OmegaConf
- ✅ Воспроизводимость (seed control, split control)
- ✅ Baseline TrOCR: 80% EM, 9.64% CER на clean test

---

**Готово к запуску!** 🚀
