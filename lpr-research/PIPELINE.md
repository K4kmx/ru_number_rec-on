# Пайплайн выполнения экспериментов

## 1. Обучение baseline модели

```bash
# Обучение CRNN на 30 эпох
python scripts/train_quick.py

# Результаты будут в: results/roboflow_ru/seed_42/checkpoints/
```

## 2. Быстрая проверка модели

```bash
# Тест на 10 случайных примерах
python scripts/quick_test.py --checkpoint results/roboflow_ru/seed_42/checkpoints/last.ckpt --num-samples 10
```

## 3. Визуализация деградаций

```bash
# Создание примеров деградаций
python scripts/visualize_degradations.py \
  --image data/roboflow_lp/images/test/A000AA-17_bmp.rf.b678a2c76397aff99ed3f25a8a4c37c8.jpg \
  --output-dir results/degradations_viz
```

## 4. Полная оценка на всех деградациях

```bash
# Оценка модели на всех сценариях деградаций (clean + 36 single + mixed)
python scripts/eval_degradations.py \
  --checkpoint results/roboflow_ru/seed_42/checkpoints/last.ckpt \
  --config configs/roboflow_ru.yaml \
  --output results/eval_degradations.json
```

## 5. Генерация финального отчёта

```bash
# Создание графиков и markdown отчёта
python scripts/generate_report.py \
  --results results/eval_degradations.json \
  --output-dir results/report

# Отчёт будет в: results/report/REPORT_FINAL.md
```

## 6. Просмотр результатов

Откройте файлы:
- `results/report/REPORT_FINAL.md` - итоговый отчёт
- `results/report/*.png` - графики
- `results/report/results_detailed.csv` - детальные результаты в CSV

## Полный автоматический запуск

```bash
# Получить путь к лучшему чекпоинту
$checkpoint = (Get-ChildItem -Path "results/roboflow_ru/seed_42/checkpoints" -Filter "*.ckpt" | 
               Where-Object { $_.Name -like "*val_exact_match*" } | 
               Sort-Object LastWriteTime -Descending | 
               Select-Object -First 1).FullName

# Быстрый тест
python scripts/quick_test.py --checkpoint $checkpoint

# Визуализация деградаций (первое тестовое изображение)
$testImage = (Get-ChildItem -Path "data/roboflow_lp/images/test" -Filter "*.jpg" | Select-Object -First 1).FullName
python scripts/visualize_degradations.py --image $testImage --output-dir results/degradations_viz

# Полная оценка
python scripts/eval_degradations.py --checkpoint $checkpoint --output results/eval_degradations.json

# Генерация отчёта
python scripts/generate_report.py --results results/eval_degradations.json --output-dir results/report
```

## Структура результатов

```
results/
├── roboflow_ru/
│   └── seed_42/
│       ├── checkpoints/
│       │   ├── last.ckpt                    # Последний чекпоинт
│       │   └── epoch_XX-val_exact_match_*.ckpt  # Лучшие модели
│       └── lightning_logs/                   # TensorBoard логи
├── degradations_viz/                         # Визуализации деградаций
│   ├── degradations_lighting.png
│   ├── degradations_noise.png
│   └── ...
├── eval_degradations.json                    # Результаты оценки (JSON)
└── report/                                   # Финальный отчёт
    ├── REPORT_FINAL.md
    ├── results_detailed.csv
    ├── exact_match_by_degradation.png
    ├── quality_vs_degradation_level.png
    └── best_worst_scenarios.png
```

## Ожидаемое время выполнения

- Обучение (30 epochs, CPU): ~15-20 минут
- Быстрый тест: <1 минута
- Визуализация деградаций: ~2 минуты
- Полная оценка (43 test × 40 scenarios): ~5-10 минут
- Генерация отчёта: <1 минута

**Итого**: ~25-35 минут для полного пайплайна
