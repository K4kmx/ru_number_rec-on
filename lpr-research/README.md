# LPR Research

**License Plate Recognition on Degraded Images** — исследовательский проект по сравнению методов предобработки, аугментаций и постобработки для распознавания автомобильных номеров на деградированных изображениях.

---

## 🚀 NEW: TrOCR Research Framework (v1.0)

**Статус**: ✅ Полностью реализован и протестирован

Новая полнофункциональная платформа для изучения влияния деградаций изображений на устойчивость TrOCR при распознавании российских автомобильных номеров:

- **12 деградаций** × **3 уровня сложности** = 36 вариантов + 4 смешанных композиции
- **8 абляционных экспериментов**: baseline, pre_only, aug_only, post_only, pre_aug, aug_post, pre_post, pre_aug_post
- **Автоматическая генерация отчётов** с графиками и метриками
- **CLI-интерфейс** с OmegaConf конфигами
- **Воспроизводимость**: seed control, split control, версии зафиксированы

### Быстрый старт (TrOCR Framework)

```powershell
# 1. Обучение baseline
python lpr-research/scripts/train_trocr_research.py `
  --config lpr-research/configs/train.yaml `
  --experiment-id baseline

# 2. Оценка на протоколе деградаций
python lpr-research/scripts/eval_trocr_research.py `
  --config lpr-research/configs/train.yaml `
  --model-path lpr-research/results/baseline/seed_42/best_model `
  --experiment-id baseline `
  --protocol all

# 3. Ablation sweep (все 8 экспериментов)
python lpr-research/scripts/sweep_trocr.py `
  --grid lpr-research/configs/grids/ablation_grid.yaml `
  --config lpr-research/configs/train.yaml

# 4. Генерация отчёта
python lpr-research/scripts/report.py --results-dir lpr-research/results
```

### Baseline результаты (TrOCR)

- **Модель**: microsoft/trocr-base-handwritten (fine-tuned)
- **Dataset**: Roboflow Russian License Plates (Train: 862, Val: 185, Test: 185)
- **Exact Match (clean test)**: 80.0%
- **Character Error Rate**: 9.64%
- **Training time**: ~16 минут на RTX 5060 (8GB VRAM)

### Документация TrOCR Framework

- **[RESEARCH_FRAMEWORK.md](RESEARCH_FRAMEWORK.md)** — полное описание архитектуры, компонентов, протокола
- **[USAGE_GUIDE.md](USAGE_GUIDE.md)** — пошаговое руководство (7 шагов от baseline до production)
- **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)** — история проекта, решения, артефакты
- **[QUICK_START.md](QUICK_START.md)** — мгновенный старт с TrOCR

---

## 🔧 Legacy: CRNN Pipeline (v0.x)

Оригинальный CRNN-based пайплайн (сохранён для истории):

## Быстрый старт (Legacy CRNN)

```bash
# 1. Установка зависимостей
pip install -r requirements.txt

# 2. Подготовка данных (синтетический датасет)
python src/data/prepare_dataset.py --mode synthetic --dst-dir data/ --num-samples 2000 --seed 42

# 3. Обучение baseline
python scripts/train.py --config configs/default.yaml --experiment-id baseline

# 4. Оценка на протоколе деградаций
python scripts/eval.py --config configs/default.yaml --checkpoint results/baseline/seed_42/checkpoints/best*.ckpt --protocol all

# 5. Sweep абляций
python scripts/sweep.py --grid configs/grids/ablation_quick.yaml

# 6. Генерация отчёта
python scripts/report.py --results-dir results/
```

## Структура проекта

```
lpr-research/
├── configs/                    # YAML конфигурации
│   ├── default.yaml            # Главный конфиг
│   ├── degradations/
│   │   └── catalog.yaml        # Каталог деградаций (параметры, уровни)
│   └── grids/
│       ├── ablation_full.yaml  # Полная матрица абляций (10 эксп × 2 сида)
│       └── ablation_quick.yaml # Быстрая версия (3 эксп × 1 сид)
├── src/
│   ├── data/                   # Датасеты, конвертеры, DataModule
│   │   ├── converters/         # CCPD, Custom конвертеры
│   │   ├── dataset.py          # LPRDataset, LPRDataModule
│   │   ├── synthetic.py        # Генератор синтетических номеров
│   │   └── prepare_dataset.py  # CLI подготовки данных
│   ├── degradations/           # Каталог и компоновщик деградаций
│   │   ├── transforms.py       # 12 деградаций (albumentations-совместимые)
│   │   └── catalog.py          # Загрузчик каталога, построитель пайплайнов
│   ├── models/                 # Детектор, распознаватель, пайплайн
│   │   ├── detector.py         # YOLOv8 wrapper + GT crop
│   │   ├── recognizer.py       # CRNN (CTC) + EasyOCR baseline
│   │   └── pipeline.py         # Полный пайплайн: detect → pre → OCR → post
│   ├── preprocess/             # Inference-time предобработка (CLAHE, denoise, sharpen)
│   ├── postprocess/            # Постобработка (charset filter, regex, confusable map)
│   ├── eval/                   # Метрики + генератор отчётов
│   │   ├── metrics.py          # EM, Char Acc, CER, IoU, Recall
│   │   └── reporter.py         # Таблицы, графики, markdown
│   └── utils/                  # Seed, config, logging
├── scripts/                    # CLI entrypoints
│   ├── train.py                # Обучение CRNN
│   ├── eval.py                 # Оценка с протоколом деградаций
│   ├── sweep.py                # Запуск матрицы абляций
│   └── report.py               # Агрегация результатов + отчёт
├── notebooks/
│   └── demo_colab.ipynb        # Colab-ready ноутбук
├── results/                    # Артефакты экспериментов
├── REPORT.md                   # Шаблон отчёта
└── requirements.txt
```

## Пайплайн

```
[Input Image] → [Degradation*] → [Detector (YOLOv8)] → [Crop] → [Preprocess*] → [CRNN OCR] → [Postprocess*] → [Plate Text]
                 * = опционально
```

## Каталог деградаций (12 типов)

| Группа | Тип | Easy | Medium | Hard |
|---|---|---|---|---|
| Lighting | Low light (gamma) | 0.7 | 0.4 | 0.2 |
| Lighting | Low contrast | 0.7 | 0.4 | 0.2 |
| Noise | Gaussian (σ) | 10 | 25 | 50 |
| Noise | Salt & Pepper | 0.01 | 0.03 | 0.08 |
| Blur | Motion (kernel) | 5 | 11 | 21 |
| Blur | Defocus (radius) | 2 | 5 | 9 |
| Resolution | Downscale (factor) | 0.7 | 0.4 | 0.2 |
| Resolution | JPEG (quality) | 50 | 20 | 5 |
| Glare | Intensity | 0.3 | 0.6 | 0.9 |
| Weather | Rain | 0.2 | 0.5 | 0.8 |
| Weather | Fog | 0.2 | 0.5 | 0.8 |
| Weather | Snow | 0.2 | 0.5 | 0.8 |

## Матрица абляций

| ID | Pre | Aug | Post |
|---|---|---|---|
| baseline | ✗ | ✗ | ✗ |
| pre_only | ✓ | ✗ | ✗ |
| aug_only | ✗ | ✓ | ✗ |
| post_only | ✗ | ✗ | ✓ |
| pre_aug | ✓ | ✓ | ✗ |
| aug_post | ✗ | ✓ | ✓ |
| pre_post | ✓ | ✗ | ✓ |
| full | ✓ | ✓ | ✓ |

## Метрики

- **Exact Match Accuracy** — строка целиком
- **Character Accuracy** — посимвольная точность
- **CER** — Character Error Rate (edit distance / target length)
- **Detection IoU/Recall** — качество локализации

## CLI

```bash
# Подготовка данных
python src/data/prepare_dataset.py --mode synthetic|ccpd|custom --dst-dir data/

# Обучение
python scripts/train.py --config configs/default.yaml --experiment-id <ID> [--override key=val]

# Оценка
python scripts/eval.py --config configs/default.yaml --checkpoint <path> --protocol clean|single|mixed|all

# Sweep
python scripts/sweep.py --grid configs/grids/ablation_full.yaml

# Отчёт
python scripts/report.py --results-dir results/
```

## Расширение проекта

### Добавить новую деградацию
1. Класс в `src/degradations/transforms.py` (наследует `A.ImageOnlyTransform`)
2. Регистрация в `DEGRADATION_REGISTRY`
3. Параметры и уровни в `configs/degradations/catalog.yaml`

### Добавить новый датасет
1. Конвертер в `src/data/converters/` (наследует `BaseConverter`)
2. Добавить в `prepare_dataset.py`

### Добавить OCR модель
1. Класс в `src/models/recognizer.py`
2. Поддержка в `pipeline.py` → `build_pipeline()`

## Воспроизведение через 6 месяцев

```bash
pip install -r requirements.txt
python src/data/prepare_dataset.py --mode synthetic --num-samples 2000 --seed 42
python scripts/sweep.py --grid configs/grids/ablation_full.yaml --config configs/default.yaml
python scripts/report.py --results-dir results/
```
