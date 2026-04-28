"""Быстрая обработка подмножества нового датасета для тестового запуска."""

import cv2
import easyocr
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import re
import random

# Параметры подмножества
TRAIN_LIMIT = 2000
VAL_LIMIT = 500
TEST_LIMIT = 500

# Инициализация EasyOCR
print("[INFO] Инициализация EasyOCR...")
reader = easyocr.Reader(['en'], gpu=False, verbose=False)

def clean_plate_text(text: str) -> str:
    """Очистка распознанного текста номера."""
    text = re.sub(r'[^A-Z0-9А-Я]', '', text.upper())
    return text

def crop_and_ocr(img_path: Path, label_path: Path, output_dir: Path) -> list:
    """Вырезает номера по bbox и распознает текст."""
    img = cv2.imread(str(img_path))
    if img is None:
        return []
    
    h, w = img.shape[:2]
    results = []
    
    with open(label_path, 'r') as f:
        lines = f.read().strip().split('\n')
    
    for idx, line in enumerate(lines):
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        
        cls, cx, cy, bw, bh = map(float, parts)
        
        x1 = max(0, int((cx - bw/2) * w))
        y1 = max(0, int((cy - bh/2) * h))
        x2 = min(w, int((cx + bw/2) * w))
        y2 = min(h, int((cy + bh/2) * h))
        
        if x1 >= x2 or y1 >= y2:
            continue
        
        plate_crop = img[y1:y2, x1:x2]
        if plate_crop.size == 0:
            continue
        
        try:
            ocr_results = reader.readtext(plate_crop, detail=0)
            if not ocr_results:
                continue
            
            plate_text = ''.join(ocr_results)
            plate_text = clean_plate_text(plate_text)
            
            if len(plate_text) < 6 or len(plate_text) > 10:
                continue
            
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
        except:
            continue
    
    return results

def process_split(split_name: str, base_dir: Path, output_base: Path, limit: int):
    """Обработка одного split с ограничением."""
    print(f"\n[INFO] Обработка {split_name} (лимит: {limit})...")
    
    images_dir = base_dir / split_name / split_name / "images"
    labels_dir = base_dir / split_name / split_name / "labels"
    output_dir = output_base / split_name / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Случайный выбор изображений
    image_files = list(images_dir.glob("*.[jb][pm][gp]"))
    image_files = random.sample(image_files, min(limit, len(image_files)))
    
    all_data = []
    
    for img_path in tqdm(image_files, desc=f"{split_name}"):
        label_path = labels_dir / (img_path.stem + ".txt")
        if not label_path.exists():
            continue
        
        data = crop_and_ocr(img_path, label_path, output_dir)
        all_data.extend(data)
    
    df = pd.DataFrame(all_data)
    csv_path = output_base / f"{split_name}.csv"
    df.to_csv(csv_path, index=False)
    
    print(f"[SUCCESS] {split_name}: {len(all_data)} номеров из {len(image_files)} изображений")
    
    return df

def main():
    """Основная функция."""
    random.seed(42)
    
    base_dir = Path("c:/work/17.02/lpr-research/data/new_dataset")
    output_base = Path("c:/work/17.02/lpr-research/data/new_dataset_processed")
    output_base.mkdir(exist_ok=True)
    
    limits = {'train': TRAIN_LIMIT, 'val': VAL_LIMIT, 'test': TEST_LIMIT}
    all_dfs = {}
    
    for split in ['train', 'val', 'test']:
        df = process_split(split, base_dir, output_base, limits[split])
        all_dfs[split] = df
    
    print("\n" + "=" * 60)
    print("[СТАТИСТИКА]")
    for split, df in all_dfs.items():
        print(f"  {split}: {len(df)} изображений, {df['plate_text'].nunique()} уникальных")
    
    total = sum(len(df) for df in all_dfs.values())
    print(f"\n[ИТОГО] {total} изображений обработано")
    print(f"[ГОТОВО] Сохранено в: {output_base}/")

if __name__ == "__main__":
    main()
