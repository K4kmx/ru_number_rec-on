"""Улучшенная обработка с предобработкой изображений и фильтрацией OCR."""

import cv2
import easyocr
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import re
import random

# Параметры
TRAIN_LIMIT = 2000
VAL_LIMIT = 500
TEST_LIMIT = 500
MIN_CONFIDENCE = 0.3      # Минимальная уверенность OCR
MIN_PLATE_WIDTH = 200     # Минимальная ширина номера для OCR
TARGET_HEIGHT = 64        # Целевая высота для OCR

print("[INFO] Инициализация EasyOCR...")
reader = easyocr.Reader(['en'], gpu=False, verbose=False)

def fix_common_mistakes(text: str) -> str:
    """Исправление типичных ошибок OCR."""
    # Замены для русских номеров (латиница)
    replacements = {
        'O': '0',   # O → 0 в цифровых позициях
        'I': '1',   # I → 1
        'l': '1',   # l → 1
        'S': '5',   # S → 5 в цифрах
        'Z': '2',   # Z → 2
        'B': '8',   # B → 8 в некоторых случаях
    }
    
    result = []
    for i, char in enumerate(text):
        # Если это должна быть цифра (позиции 1-3 в формате A123BC77)
        if len(text) >= 8:
            if 1 <= i <= 3 or i >= len(text) - 2:  # Цифровые позиции
                if char in replacements:
                    result.append(replacements[char])
                else:
                    result.append(char)
            else:
                result.append(char)
        else:
            result.append(char)
    
    return ''.join(result)

def preprocess_plate_image(img: np.ndarray) -> np.ndarray:
    """Предобработка изображения номера для улучшения OCR."""
    # 1. Убедимся что изображение достаточно большое
    h, w = img.shape[:2]
    if w < MIN_PLATE_WIDTH:
        scale = MIN_PLATE_WIDTH / w
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    
    # 2. Resize до целевой высоты с сохранением пропорций
    h, w = img.shape[:2]
    if h != TARGET_HEIGHT:
        scale = TARGET_HEIGHT / h
        new_w = int(w * scale)
        img = cv2.resize(img, (new_w, TARGET_HEIGHT), interpolation=cv2.INTER_CUBIC)
    
    # 3. Конвертация в grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    
    # 4. CLAHE для улучшения контраста
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    
    # 5. Небольшое sharpening
    kernel = np.array([[-1,-1,-1],
                       [-1, 9,-1],
                       [-1,-1,-1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    
    # 6. Denoising
    denoised = cv2.fastNlMeansDenoising(sharpened, h=10)
    
    # Конвертируем обратно в BGR для EasyOCR
    result = cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)
    
    return result

def clean_plate_text(text: str) -> str:
    """Очистка распознанного текста."""
    text = re.sub(r'[^A-Z0-9А-Я]', '', text.upper())
    text = fix_common_mistakes(text)
    return text

def validate_plate_format(text: str) -> bool:
    """Проверка формата номера."""
    # Русский формат: A123BC77 или A123BC777 (8-9 символов)
    # Допускаем также 7-10 символов с некоторой гибкостью
    if len(text) < 7 or len(text) > 10:
        return False
    
    # Должны быть и буквы и цифры
    has_letters = any(c.isalpha() for c in text)
    has_digits = any(c.isdigit() for c in text)
    
    return has_letters and has_digits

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
        
        # Добавляем небольшой padding для лучшего OCR
        padding = 0.05
        x1 = max(0, int((cx - bw/2 - padding*bw) * w))
        y1 = max(0, int((cy - bh/2 - padding*bh) * h))
        x2 = min(w, int((cx + bw/2 + padding*bw) * w))
        y2 = min(h, int((cy + bh/2 + padding*bh) * h))
        
        if x1 >= x2 or y1 >= y2:
            continue
        
        plate_crop = img[y1:y2, x1:x2]
        if plate_crop.size == 0 or plate_crop.shape[0] < 10 or plate_crop.shape[1] < 30:
            continue
        
        try:
            # Предобработка
            processed = preprocess_plate_image(plate_crop)
            
            # OCR с confidence score
            ocr_results = reader.readtext(processed, detail=1)
            
            if not ocr_results:
                continue
            
            # Фильтрация по confidence и объединение
            valid_texts = []
            for (bbox, text, conf) in ocr_results:
                if conf >= MIN_CONFIDENCE:
                    valid_texts.append(text)
            
            if not valid_texts:
                continue
            
            plate_text = ''.join(valid_texts)
            plate_text = clean_plate_text(plate_text)
            
            # Валидация формата
            if not validate_plate_format(plate_text):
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

def process_split(split_name: str, base_dir: Path, output_base: Path, limit: int):
    """Обработка одного split."""
    print(f"\n[INFO] Обработка {split_name} (лимит: {limit})...")
    
    images_dir = base_dir / split_name / split_name / "images"
    labels_dir = base_dir / split_name / split_name / "labels"
    output_dir = output_base / split_name / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    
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
    
    # Статистика качества
    if len(all_data) > 0:
        lengths = df['plate_text'].str.len()
        valid_count = ((lengths >= 8) & (lengths <= 9)).sum()
        print(f"[SUCCESS] {split_name}: {len(all_data)} номеров")
        print(f"  Валидных (8-9 символов): {valid_count}/{len(all_data)} ({100*valid_count/len(all_data):.1f}%)")
    else:
        print(f"[WARNING] {split_name}: 0 номеров распознано!")
    
    return df

def main():
    """Основная функция."""
    random.seed(42)
    
    base_dir = Path("c:/work/17.02/lpr-research/data/new_dataset")
    output_base = Path("c:/work/17.02/lpr-research/data/new_dataset_processed")
    output_base.mkdir(exist_ok=True)
    
    # Очищаем предыдущие результаты
    for csv_file in output_base.glob("*.csv"):
        csv_file.unlink()
    
    limits = {'train': TRAIN_LIMIT, 'val': VAL_LIMIT, 'test': TEST_LIMIT}
    all_dfs = {}
    
    for split in ['train', 'val', 'test']:
        df = process_split(split, base_dir, output_base, limits[split])
        all_dfs[split] = df
    
    print("\n" + "=" * 60)
    print("[ИТОГОВАЯ СТАТИСТИКА]")
    for split, df in all_dfs.items():
        if len(df) > 0:
            lengths = df['plate_text'].str.len()
            valid = ((lengths >= 8) & (lengths <= 9)).sum()
            print(f"  {split}: {len(df)} номеров, {valid} валидных ({100*valid/len(df):.1f}%)")
    
    total = sum(len(df) for df in all_dfs.values())
    print(f"\n[ИТОГО] {total} изображений обработано")
    print(f"[ГОТОВО] Сохранено в: {output_base}/")

if __name__ == "__main__":
    main()
