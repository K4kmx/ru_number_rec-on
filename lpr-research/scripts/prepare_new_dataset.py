"""Вырезание номеров из нового датасета и генерация меток через EasyOCR."""

import cv2
import easyocr
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import re

# Инициализация EasyOCR
print("[INFO] Инициализация EasyOCR (может занять 1-2 минуты)...")
reader = easyocr.Reader(['en'], gpu=False, verbose=False)

def clean_plate_text(text: str) -> str:
    """Очистка распознанного текста номера."""
    # Удаляем пробелы и оставляем только буквы/цифры
    text = re.sub(r'[^A-Z0-9А-Я]', '', text.upper())
    return text

def crop_and_ocr(img_path: Path, label_path: Path, output_dir: Path) -> list:
    """Вырезает номера по bbox и распознает текст."""
    img = cv2.imread(str(img_path))
    if img is None:
        return []
    
    h, w = img.shape[:2]
    results = []
    
    # Читаем все bbox из файла
    with open(label_path, 'r') as f:
        lines = f.read().strip().split('\n')
    
    for idx, line in enumerate(lines):
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        
        cls, cx, cy, bw, bh = map(float, parts)
        
        # Конвертируем в абсолютные координаты
        x1 = int((cx - bw/2) * w)
        y1 = int((cy - bh/2) * h)
        x2 = int((cx + bw/2) * w)
        y2 = int((cy + bh/2) * h)
        
        # Проверка валидности bbox
        if x1 >= x2 or y1 >= y2 or x1 < 0 or y1 < 0 or x2 > w or y2 > h:
            continue
        
        # Вырезаем номер
        plate_crop = img[y1:y2, x1:x2]
        if plate_crop.size == 0:
            continue
        
        # OCR распознавание
        try:
            ocr_results = reader.readtext(plate_crop, detail=0)
            if not ocr_results:
                continue
            
            # Объединяем все распознанные тексты
            plate_text = ''.join(ocr_results)
            plate_text = clean_plate_text(plate_text)
            
            # Пропускаем слишком короткие или длинные номера
            if len(plate_text) < 6 or len(plate_text) > 10:
                continue
            
            # Сохраняем вырезанный номер
            output_name = f"{img_path.stem}_{idx}.jpg"
            output_path = output_dir / output_name
            cv2.imwrite(str(output_path), plate_crop)
            
            results.append({
                'image_path': str(output_path.relative_to(output_dir.parent.parent)),
                'plate_text': plate_text,
                'x1': 0,
                'y1': 0,
                'x2': plate_crop.shape[1],
                'y2': plate_crop.shape[0]
            })
        except Exception as e:
            continue
    
    return results

def process_split(split_name: str, base_dir: Path, output_base: Path):
    """Обработка одного split (train/val/test)."""
    print(f"\n[INFO] Обработка {split_name}...")
    
    images_dir = base_dir / split_name / split_name / "images"
    labels_dir = base_dir / split_name / split_name / "labels"
    output_dir = output_base / split_name / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    image_files = list(images_dir.glob("*.[jb][pm][gp]"))
    all_data = []
    
    for img_path in tqdm(image_files, desc=f"{split_name}"):
        label_path = labels_dir / (img_path.stem + ".txt")
        if not label_path.exists():
            continue
        
        data = crop_and_ocr(img_path, label_path, output_dir)
        all_data.extend(data)
    
    # Сохранение CSV
    df = pd.DataFrame(all_data)
    csv_path = output_base / f"{split_name}.csv"
    df.to_csv(csv_path, index=False)
    
    print(f"[SUCCESS] {split_name}: {len(all_data)} номеров распознано")
    print(f"  CSV: {csv_path}")
    
    return df

def main():
    """Основная функция."""
    base_dir = Path("c:/work/17.02/lpr-research/data/new_dataset")
    output_base = Path("c:/work/17.02/lpr-research/data/new_dataset_processed")
    output_base.mkdir(exist_ok=True)
    
    # Обработка всех splits
    all_dfs = {}
    for split in ['train', 'val', 'test']:
        df = process_split(split, base_dir, output_base)
        all_dfs[split] = df
    
    print("\n" + "=" * 60)
    print("[СТАТИСТИКА]")
    for split, df in all_dfs.items():
        print(f"  {split}: {len(df)} изображений")
        if len(df) > 0:
            print(f"    Уникальных номеров: {df['plate_text'].nunique()}")
            print(f"    Средняя длина: {df['plate_text'].str.len().mean():.1f} символов")
    
    print("\n[ГОТОВО] Датасет обработан и сохранен в:")
    print(f"  {output_base}/")

if __name__ == "__main__":
    main()
