"""Анализ формата нового датасета."""

import cv2
from pathlib import Path
import random

data_dir = Path("c:/work/17.02/lpr-research/data/new_dataset/train/train")
images_dir = data_dir / "images"
labels_dir = data_dir / "labels"

# Проверка 5 случайных изображений
image_files = list(images_dir.glob("*.[jb][pm][gp]"))
print(f"[INFO] Всего изображений: {len(image_files)}")
print("=" * 60)

samples = random.sample(image_files, min(5, len(image_files)))

for img_path in samples:
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[ERROR] Не удалось загрузить {img_path.name}")
        continue
    
    h, w = img.shape[:2]
    print(f"\n[IMAGE] {img_path.name}")
    print(f"  Размер: {w}x{h}")
    
    # Читаем label
    label_path = labels_dir / (img_path.stem + ".txt")
    if label_path.exists():
        with open(label_path, 'r') as f:
            lines = f.read().strip().split('\n')
            print(f"  Bbox count: {len(lines)}")
            for i, line in enumerate(lines[:3]):  # Первые 3 bbox
                parts = line.strip().split()
                if len(parts) == 5:
                    cls, cx, cy, bw, bh = map(float, parts)
                    # Конвертируем в абсолютные координаты
                    x1 = int((cx - bw/2) * w)
                    y1 = int((cy - bh/2) * h)
                    x2 = int((cx + bw/2) * w)
                    y2 = int((cy + bh/2) * h)
                    print(f"    Bbox {i+1}: class={int(cls)}, pos=({x1},{y1},{x2},{y2}), size={x2-x1}x{y2-y1}")
    else:
        print(f"  [WARNING] Label не найден: {label_path.name}")

print("\n" + "=" * 60)
print("[CONCLUSION]")
print("Это датасет для ДЕТЕКЦИИ номеров, не для РАСПОЗНАВАНИЯ текста!")
print("У нас есть только bbox, но нет текста номеров.")
print("\nНужно:")
print("1. Вырезать номера по bbox")
print("2. Использовать OCR или ручную разметку для получения текста")
print("3. ИЛИ использовать предыдущий датасет roboflow_lp с текстом")
