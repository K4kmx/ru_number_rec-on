# 🚗 Russian License Plate Recognition (LPR)

Распознавание текста с российских автомобильных номеров с использованием **TrOCR** (Transformer-based OCR).

## 🎯 Результаты

| Метрика | Значение |
|---------|----------|
| **Exact Match Accuracy** | **80.00%** |
| **Character Error Rate** | **9.64%** |
| Время обучения | 16 минут |
| Датасет | 1,232 изображений |

## 🚀 Быстрый старт

### Установка зависимостей
```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install transformers datasets evaluate jiwer pillow accelerate
```

### Использование обученной модели
```python
from transformers import VisionEncoderDecoderModel, TrOCRProcessor
from PIL import Image

# Загрузка модели
model = VisionEncoderDecoderModel.from_pretrained(
    "lpr-research/results/trocr/best_model"
)
processor = TrOCRProcessor.from_pretrained(
    "microsoft/trocr-base-handwritten"
)

# Распознавание номера
image = Image.open("path/to/plate.jpg")
pixel_values = processor(image, return_tensors="pt").pixel_values
generated_ids = model.generate(pixel_values)
text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(f"Номер: {text}")
```

### Обучение модели
```bash
python lpr-research/scripts/train_trocr.py
```

## 📁 Структура проекта

```
17.02/
├── lpr-research/
│   ├── data/
│   │   └── roboflow_lp/          # Датасет (1,232 изображений)
│   │       ├── train.csv
│   │       ├── val.csv
│   │       ├── test.csv
│   │       └── images/
│   ├── results/
│   │   └── trocr/
│   │       └── best_model/       # Обученная модель ⭐
│   ├── scripts/
│   │   └── train_trocr.py        # Скрипт обучения
│   ├── MODEL_OPTIONS.md          # Сравнение моделей
│   └── PROBLEM_REPORT.md         # Анализ CRNN провала
├── FINAL_REPORT.md               # Полный отчет проекта
└── README.md                     # Этот файл
```

## 🧪 Эволюция проекта

### ❌ Попытка #1: CRNN
- 4 эксперимента, все с **0% accuracy**
- Проблема: деградация модели к BLANK-only предсказаниям
- Вывод: отказ от CRNN

### ✅ Попытка #2: TrOCR
- Pre-trained Transformer модель от Microsoft
- **80% accuracy** после 15 эпох
- Обучение всего **16 минут** на GPU RTX 5060

## 📊 Технические детали

### Модель
- Базовая: `microsoft/trocr-base-handwritten`
- Архитектура: Vision Encoder (ViT) + Text Decoder (GPT-2)
- Параметры: ~334M
- Size: 1.33 GB

### Обучающие параметры
- Learning rate: 5e-5
- Batch size: 8
- Epochs: 15
- Optimizer: AdamW
- Mixed precision: FP16

### Аппаратура
- GPU: NVIDIA GeForce RTX 5060 (8GB)
- CUDA: 12.8
- PyTorch: 2.9.0+cu128

## 📈 Результаты обучения

```
Epoch  | Val Exact Match | Val CER
-------|-----------------|----------
1      | 54.59%          | 19.28%
5      | 68.11%          | 13.51%
10     | 72.97%          | 11.35%
11     | 75.14% ⭐       | 10.54% ⭐
15     | 75.68%          | 10.54%

Test   | 80.00% ✅       | 9.64% ✅
```

## 🎓 Примеры предсказаний

**Правильные (80%):**
```
✅ Y552BC → Y552BC
✅ H550MT → H550MT
✅ H781AA → H781AA
✅ H400HB → H400HB
```

**Ошибки (20%):**
```
❌ H509HA → E098MM (похожие символы: H→E, 5→0, etc.)
```

## 🛠️ Команды

### Обучение
```bash
.venv\Scripts\python.exe lpr-research/scripts/train_trocr.py
```

### Inference (см. `scripts/predict_trocr.py`)
```bash
.venv\Scripts\python.exe lpr-research/scripts/predict_trocr.py --image path/to/plate.jpg
```

## 📚 Документация

- [FINAL_REPORT.md](FINAL_REPORT.md) - Полный отчет проекта
- [MODEL_OPTIONS.md](lpr-research/MODEL_OPTIONS.md) - Сравнение 5 OCR моделей
- [PROBLEM_REPORT.md](lpr-research/PROBLEM_REPORT.md) - Анализ провала CRNN

## 🔮 Возможные улучшения

1. **Аугментация данных** (+5-10%)
   - Rotation, blur, brightness
   - Synthetic noise

2. **Больше данных** (+10-15%)
   - 5-10k чистых сэмплов
   - Разные условия съемки

3. **Ансамбль моделей** (+3-5%)
   - TrOCR + PaddleOCR + EasyOCR
   - Voting

4. **Постобработка** (+2-3%)
   - Whitelist символов
   - Regex валидация

## 📄 Лицензия

Исходный YOLO датасет: Apache 2.0  
Roboflow датасет: CC BY 4.0  
Обученная TrOCR модель: MIT

## 👤 Автор

Проект создан 17 февраля 2026 г.

---

**Status: PRODUCTION READY ✅**

*TrOCR обучен на 1,232 российских номерах, достигнута точность 80%*
