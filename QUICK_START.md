# ⚡ БЫСТРЫЙ СТАРТ

Готовая модель для распознавания российских автомобильных номеров с точностью **80%**.

---

## 🚀 Использование модели (2 минуты)

### Шаг 1: Установка зависимостей
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install transformers pillow
```

### Шаг 2: Запуск распознавания
```bash
# Одно изображение
python lpr-research/scripts/predict_trocr.py --image path/to/plate.jpg

# Папка с изображениями
python lpr-research/scripts/predict_trocr.py --image_dir path/to/folder/
```

### Шаг 3: Python API
```python
from transformers import VisionEncoderDecoderModel, TrOCRProcessor
from PIL import Image

# Загрузка модели (один раз)
model = VisionEncoderDecoderModel.from_pretrained(
    "lpr-research/results/trocr/best_model"
)
processor = TrOCRProcessor.from_pretrained(
    "microsoft/trocr-base-handwritten"
)

# Распознавание номера
image = Image.open("plate.jpg")
pixel_values = processor(image, return_tensors="pt").pixel_values
generated_ids = model.generate(pixel_values)
text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

print(f"Номер: {text}")  # → "Y552BC"
```

---

## 📊 Что умеет модель?

✅ Распознает российские номера формата: **X123XX**  
✅ Работает на GPU (RTX 5060) и CPU  
✅ Точность: **80% Exact Match**, CER **9.64%**  
✅ Скорость: ~1 изображение/сек на GPU  

**Примеры:**
```
Y552BC → Y552BC  ✅
H550MT → H550MT  ✅
H781AA → H781AA  ✅
H400HB → H400HB  ✅
```

---

## 🛠️ Переобучение модели

### Требования
- GPU с 8+ GB памяти (опционально, но рекомендуется)
- PyTorch 2.9.0 + CUDA 12.8
- Python 3.11+

### Запуск обучения
```bash
# Установка библиотек
pip install transformers datasets evaluate accelerate jiwer

# Обучение (15 эпох, ~16 минут на RTX 5060)
python lpr-research/scripts/train_trocr.py
```

### Результат
```
Модель сохранена в: lpr-research/results/trocr/best_model/
Test Exact Match: 80.00%
Test CER: 9.64%
```

---

## 📁 Структура проекта

```
17.02/
├── lpr-research/
│   ├── results/trocr/best_model/  ← ОБУЧЕННАЯ МОДЕЛЬ ⭐
│   ├── scripts/
│   │   ├── predict_trocr.py       ← Inference скрипт
│   │   └── train_trocr.py         ← Обучение
│   └── data/roboflow_lp/          ← Датасет (1,232 изображений)
│
├── FINAL_REPORT.md                ← Полный отчет (350+ строк)
├── PROJECT_SUMMARY.md             ← Краткое резюме
├── PROJECT_ARTIFACTS.md           ← Список всех файлов
└── README.md                      ← Документация
```

---

## 💡 Полезные ссылки

- [FINAL_REPORT.md](FINAL_REPORT.md) - Детальный отчет проекта
- [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) - Краткое резюме
- [README.md](README.md) - Полная документация
- [MODEL_OPTIONS.md](lpr-research/MODEL_OPTIONS.md) - Сравнение моделей
- [PROBLEM_REPORT.md](lpr-research/PROBLEM_REPORT.md) - Анализ CRNN провала

---

## ⚙️ Технические детали

**Модель:** microsoft/trocr-base-handwritten (fine-tuned)  
**Архитектура:** Vision Encoder-Decoder (ViT + GPT-2)  
**Размер:** 1.33 GB  
**Датасет:** Roboflow Russian License Plates (1,232 изображений)  

**Обучение:**
- Learning rate: 5e-5
- Batch size: 8
- Epochs: 15
- FP16: True
- Время: 16 минут (GPU RTX 5060)

---

## 🎯 Результаты

| Метрика | Значение |
|---------|----------|
| Test Exact Match | **80.00%** |
| Test CER | **9.64%** |
| Val Exact Match | 75.14% |
| Val CER | 10.54% |

**Статус:** ✅ PRODUCTION READY

---

## 📞 Поддержка

Если возникли вопросы:
1. Проверьте [README.md](README.md)
2. Изучите [FINAL_REPORT.md](FINAL_REPORT.md)
3. Посмотрите примеры в `lpr-research/scripts/`

---

**Проект создан 17 февраля 2026 г.**

*Russian License Plate Recognition - 80% Accuracy - TrOCR*
