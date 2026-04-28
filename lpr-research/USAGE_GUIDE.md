# Пошаговое руководство — TrOCR Research Framework

**Цель**: Провести полное исследование влияния деградаций и методов pre/aug/post на устойчивость TrOCR для распознавания российских автомобильных номеров.

---

## Шаг 0: Проверка окружения

### Активация виртуального окружения
```powershell
cd c:\work\17.02
.\.venv\Scripts\Activate.ps1
```

### Проверка зависимостей
```powershell
python -c "
import torch; print('PyTorch:', torch.__version__)
import transformers; print('transformers:', transformers.__version__)
import albumentations; print('albumentations:', albumentations.__version__)
import omegaconf; print('omegaconf:', omegaconf.__version__)
print('CUDA Available:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')
"
```

Ожидаемый вывод:
```
PyTorch: 2.9.0+cu128
transformers: 4.48.1
albumentations: 1.3.1
omegaconf: 2.3.0
CUDA Available: True
GPU: NVIDIA GeForce RTX 5060 Laptop GPU
```

---

## Шаг 1: Baseline — Обучение чистого TrOCR

**Цель**: Получить baseline модель без pre/aug/post для дальнейших сравнений.

### Команда
```powershell
python lpr-research/scripts/train_trocr_research.py `
  --config lpr-research/configs/train.yaml `
  --experiment-id baseline
```

### Что происходит
- Загрузка `microsoft/trocr-base-handwritten`
- Fine-tuning на 862 train images (чистых, без деградаций)
- Валидация на 185 val images
- 15 epochs, batch_size=8, lr=5e-5
- **Время**: ~16 минут на RTX 5060

### Результат
```
results/
└── baseline/
    └── seed_42/
        ├── config.yaml
        ├── train_summary.json
        ├── best_model/
        │   ├── model.safetensors
        │   ├── processor_config.json
        │   ├── tokenizer.json
        │   └── ...
        └── checkpoint-xxx/
```

**Ожидаемое качество на val**:
- Exact Match: ~80%
- CER: ~9-10%

---

## Шаг 2: Baseline — Оценка на протоколе деградаций

**Цель**: Померить устойчивость baseline к 41 сценарию деградаций.

### Команда (clean only — быстрый тест)
```powershell
python lpr-research/scripts/eval_trocr_research.py `
  --config lpr-research/configs/train.yaml `
  --model-path lpr-research/results/baseline/seed_42/best_model `
  --experiment-id baseline `
  --protocol clean `
  --output-dir lpr-research/results/baseline/seed_42/eval_clean
```

**Время**: ~20 секунд

### Команда (full — все 41 сценария)
```powershell
python lpr-research/scripts/eval_trocr_research.py `
  --config lpr-research/configs/train.yaml `
  --model-path lpr-research/results/baseline/seed_42/best_model `
  --experiment-id baseline `
  --protocol all `
  --output-dir lpr-research/results/baseline/seed_42/eval_all
```

**Время**: ~15-20 минут (41 сценариев × 185 samples × ~0.1s)

### Результат
```
results/baseline/seed_42/eval_all/
├── results.csv              # 41 строка: scenario, EM, CA, CER, edit_distance
├── results.json
├── summary.csv
├── errors.json              # Топ-200 ошибок с pred/gt
├── error_gallery.png        # Визуализация ошибок
└── eval_config.yaml
```

### Анализ results.csv
```powershell
# Топ-10 лучших сценариев
python -c "
import pandas as pd
df = pd.read_csv('lpr-research/results/baseline/seed_42/eval_all/results.csv')
print(df.nlargest(10, 'exact_match')[['scenario', 'exact_match', 'cer']])
"

# Топ-10 худших сценариев
python -c "
import pandas as pd
df = pd.read_csv('lpr-research/results/baseline/seed_42/eval_all/results.csv')
print(df.nsmallest(10, 'exact_match')[['scenario', 'exact_match', 'cer']])
"
```

---

## Шаг 3: Ablation Sweep — Полная сетка экспериментов

**Цель**: Обучить и оценить все 8 комбинаций pre/aug/post.

### Команда (полный запуск)
```powershell
python lpr-research/scripts/sweep_trocr.py `
  --grid lpr-research/configs/grids/ablation_grid.yaml `
  --config lpr-research/configs/train.yaml
```

**Время**: ~3-4 часа (8 экспериментов × (16 мин train + 15 мин eval))

### Что происходит
Для каждого из 8 экспериментов:
1. **Training** с соответствующими флагами pre/aug/post
2. **Evaluation** на all 41 scenarios

Эксперименты:
1. `baseline` — ничего
2. `pre_only` — CLAHE + denoise + sharpen
3. `aug_only` — train-time деградации (medium mode)
4. `post_only` — charset_filter + format + confusable_map
5. `pre_aug` — pre + aug
6. `aug_post` — aug + post
7. `pre_post` — pre + post
8. `pre_aug_post` — все три (full aug mode)

### Результат
```
results/
├── baseline/seed_42/eval/
├── pre_only/seed_42/eval/
├── aug_only/seed_42/eval/
├── post_only/seed_42/eval/
├── pre_aug/seed_42/eval/
├── aug_post/seed_42/eval/
├── pre_post/seed_42/eval/
└── pre_aug_post/seed_42/eval/
```

### Частичный запуск (если baseline уже обучен)
```powershell
# Только eval (если модели уже обучены)
python lpr-research/scripts/sweep_trocr.py `
  --grid lpr-research/configs/grids/ablation_grid.yaml `
  --config lpr-research/configs/train.yaml `
  --skip-train

# Только обучение (без eval)
python lpr-research/scripts/sweep_trocr.py `
  --grid lpr-research/configs/grids/ablation_grid.yaml `
  --config lpr-research/configs/train.yaml `
  --skip-eval
```

---

## Шаг 4: Генерация отчёта

**Цель**: Агрегировать все результаты, построить графики, найти best recipe.

### Команда
```powershell
python lpr-research/scripts/report.py `
  --results-dir lpr-research/results `
  --output-dir lpr-research/results/report
```

### Результат
```
results/report/
├── results.csv              # Агрегация всех экспериментов
├── results.json
├── summary_table.csv        # Сводная таблица с mean/std по экспериментам
├── metric_by_degradation.png
├── metric_by_level.png
├── ablation_comparison.png
├── quality_vs_level.png
└── REPORT_GENERATED.md      # Markdown отчёт с графиками
```

### Анализ
```powershell
# Лучшая конфигурация (усреднённо по всем сценариям)
python -c "
import pandas as pd
df = pd.read_csv('lpr-research/results/report/results.csv')
avg = df.groupby('experiment_id')['exact_match'].mean().sort_values(ascending=False)
print('Best overall:', avg.index[0], f'{avg.iloc[0]:.4f}')
"

# Лучшая на HARD деградациях
python -c "
import pandas as pd
df = pd.read_csv('lpr-research/results/report/results.csv')
hard = df[df['level'] == 'hard']
avg_hard = hard.groupby('experiment_id')['exact_match'].mean().sort_values(ascending=False)
print('Best on HARD:', avg_hard.index[0], f'{avg_hard.iloc[0]:.4f}')
"
```

---

## Шаг 5: Создание Best Recipe

### Пример best_recipe.yaml
На основе результатов шага 4 создайте конфиг с лучшей комбинацией:

```yaml
# lpr-research/configs/best_recipe.yaml
# Основано на результатах ablation sweep
# Best: pre_aug_post — 82% EM average, 58% EM на hard

project:
  name: lpr-trocr-production
  seed: 42

model:
  name: microsoft/trocr-base-handwritten

dataset:
  data_dir: lpr-research/data/roboflow_lp
  train_csv: lpr-research/data/roboflow_lp/train.csv
  val_csv: lpr-research/data/roboflow_lp/val.csv
  test_csv: lpr-research/data/roboflow_lp/test.csv

training:
  epochs: 20
  batch_size: 8
  learning_rate: 5.0e-5

# Best recipe components:
preprocess:
  enabled: true
  methods:
    - name: clahe
      clip_limit: 2.0
    - name: denoise
      method: fastNlMeans
      h: 10

augmentation:
  enabled: true
  mode: full           # Лучший результат на full
  probability: 0.5

postprocess:
  enabled: true
  methods:
    - name: upper_strip
    - name: charset_filter
      charset: "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    - name: confusable_map
      mapping: {"0": "O", "1": "I", "8": "B", "5": "S"}
```

### Обучение best recipe
```powershell
python lpr-research/scripts/train_trocr_research.py `
  --config lpr-research/configs/best_recipe.yaml `
  --experiment-id production_v1 `
  --override training.epochs=25
```

---

## Шаг 6: Валидация воспроизводимости

**Цель**: Проверить, что seed control работает.

### Команда
```powershell
# Запуск #1
python lpr-research/scripts/train_trocr_research.py `
  --config lpr-research/configs/train.yaml `
  --experiment-id reproducibility_test_1 `
  --override project.seed=100 `
  --override training.epochs=3

# Запуск #2 (тот же seed)
python lpr-research/scripts/train_trocr_research.py `
  --config lpr-research/configs/train.yaml `
  --experiment-id reproducibility_test_2 `
  --override project.seed=100 `
  --override training.epochs=3

# Сравнение
python -c "
import json
r1 = json.load(open('lpr-research/results/reproducibility_test_1/seed_100/train_summary.json'))
r2 = json.load(open('lpr-research/results/reproducibility_test_2/seed_100/train_summary.json'))
print('EM diff:', abs(r1['eval_metrics']['eval_exact_match'] - r2['eval_metrics']['eval_exact_match']))
print('Should be < 0.001')
"
```

---

## Шаг 7: Экспорт для продакшена

### Сохранение best model
```powershell
# Копирование лучшей модели
Copy-Item -Recurse `
  lpr-research/results/production_v1/seed_42/best_model `
  lpr-research/models/production/trocr_v1
```

### Inference на новом изображении
```python
# inference_example.py
import cv2
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from src.preprocess.methods import build_preprocessor
from src.postprocess.methods import build_postprocessor
from omegaconf import OmegaConf

# Load config
cfg = OmegaConf.load("lpr-research/configs/best_recipe.yaml")
preprocessor = build_preprocessor(cfg.preprocess)
postprocessor = build_postprocessor(cfg.postprocess)

# Load model
processor = TrOCRProcessor.from_pretrained("lpr-research/models/production/trocr_v1")
model = VisionEncoderDecoderModel.from_pretrained("lpr-research/models/production/trocr_v1")
model.eval()

# Inference
img = cv2.imread("test_plate.jpg")
crop = img[y1:y2, x1:x2]  # Bbox crop
crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

if preprocessor:
    crop = preprocessor(crop)

from PIL import Image
pil_img = Image.fromarray(crop)
pixel_values = processor(pil_img, return_tensors="pt").pixel_values

generated_ids = model.generate(pixel_values)
text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

if postprocessor:
    text = postprocessor(text)

print(f"Recognized: {text}")
```

---

## Checkpoint — Критерии успеха

После завершения всех шагов проверьте:

### ✅ Минимальные критерии
- [ ] Baseline модель обучена (EM ≥ 75% на clean test)
- [ ] Protocol eval завершена (41 сценарий протестирован)
- [ ] Ablation sweep выполнен (8 экспериментов)
- [ ] Отчёт сгенерирован (`REPORT_GENERATED.md` существует)
- [ ] Best recipe определён

### ✅ Оптимальные критерии
- [ ] Best recipe улучшает baseline на ≥5% (на hard деградациях)
- [ ] EM на clean ≥ 85%
- [ ] EM на easy (среднее) ≥ 75%
- [ ] EM на medium (среднее) ≥ 60%
- [ ] EM на hard (среднее) ≥ 40%
- [ ] Воспроизводимость подтверждена (diff < 0.1% при одинаковом seed)

---

## Troubleshooting

### CUDA Out of Memory
**Проблема**: `RuntimeError: CUDA out of memory`

**Решение**:
```yaml
training:
  batch_size: 4              # Уменьшить batch
  gradient_accumulation_steps: 2  # Компенсировать accumulation
  fp16: true                 # Включить mixed precision
```

### Медленная загрузка данных
**Проблема**: Training застревает на data loading

**Решение** (Windows):
```yaml
training:
  dataloader_num_workers: 0  # На Windows многопоточность может тормозить
```

### Transformers Offline Mode
**Проблема**: `httpx.ReadTimeout` при загрузке processor

**Решение**: процессор уже сохранён с моделью, загружается локально (автоматически в `TrOCRWrapper`)

### Albumentations ошибка на маленьких crop
**Проблема**: `cv2.error: Unknown C++ exception`

**Решение**: уже исправлено в `eval_trocr_research.py` (skip crops < 4×4 pixels)

---

## Следующие шаги

1. **Публикация модели**: HuggingFace Hub
2. **API развёртывание**: FastAPI endpoint
3. **Мобильная версия**: ONNX export + optimization
4. **Ensemble**: Комбинирование нескольких best recipes
5. **Active Learning**: Дообучение на ошибках из production

---

**Успешного исследования!** 🎯
