"""Проверка качества OCR распознавания."""

import pandas as pd
from pathlib import Path
import cv2
import random
import re

def analyze_ocr_results():
    """Анализ качества OCR."""
    
    # Загрузка CSV
    train_csv = Path("c:/work/17.02/lpr-research/data/new_dataset_processed/train.csv")
    val_csv = Path("c:/work/17.02/lpr-research/data/new_dataset_processed/val.csv")
    
    df_train = pd.read_csv(train_csv)
    df_val = pd.read_csv(val_csv)
    
    print("=" * 70)
    print("[СТАТИСТИКА OCR РАСПОЗНАВАНИЯ]")
    print("=" * 70)
    
    for name, df in [("TRAIN", df_train), ("VAL", df_val)]:
        print(f"\n{name}:")
        print(f"  Всего номеров: {len(df)}")
        print(f"  Уникальных: {df['plate_text'].nunique()}")
        
        # Анализ длины
        lengths = df['plate_text'].str.len()
        print(f"\n  Длина номеров:")
        print(f"    Min: {lengths.min()}, Max: {lengths.max()}, Mean: {lengths.mean():.1f}")
        print(f"    Распределение: {dict(lengths.value_counts().head(5))}")
        
        # Анализ символов
        all_chars = set(''.join(df['plate_text'].tolist()))
        print(f"\n  Использованные символы ({len(all_chars)}): {''.join(sorted(all_chars))}")
        
        # Проверка паттернов
        # Типичный русский номер: A123BC77 или A123BC777
        valid_pattern = re.compile(r'^[A-Z]\d{3}[A-Z]{2}\d{2,3}$')
        valid_count = df['plate_text'].apply(lambda x: bool(valid_pattern.match(x))).sum()
        print(f"\n  Валидный формат (A123BC77): {valid_count}/{len(df)} ({100*valid_count/len(df):.1f}%)")
        
        # Неполные номера
        short_plates = df[df['plate_text'].str.len() < 8]
        if len(short_plates) > 0:
            print(f"\n  ⚠ Короткие номера (<8 символов): {len(short_plates)}")
            print(f"    Примеры: {list(short_plates['plate_text'].head(5))}")
        
        # Длинные номера
        long_plates = df[df['plate_text'].str.len() > 9]
        if len(long_plates) > 0:
            print(f"\n  ⚠ Длинные номера (>9 символов): {len(long_plates)}")
            print(f"    Примеры: {list(long_plates['plate_text'].head(5))}")
    
    # Визуальная проверка случайных примеров
    print("\n" + "=" * 70)
    print("[ВИЗУАЛЬНАЯ ПРОВЕРКА - 10 СЛУЧАЙНЫХ НОМЕРОВ]")
    print("=" * 70)
    
    samples = df_train.sample(min(10, len(df_train)))
    data_root = Path("c:/work/17.02/lpr-research/data")
    
    for idx, row in samples.iterrows():
        img_path = data_root / row['image_path']
        if img_path.exists():
            img = cv2.imread(str(img_path))
            if img is not None:
                h, w = img.shape[:2]
                print(f"\n{row['plate_text']:12s} | Размер: {w:4d}x{h:3d} | {img_path.name}")
    
    # Рекомендации
    print("\n" + "=" * 70)
    print("[РЕКОМЕНДАЦИИ]")
    print("=" * 70)
    
    total_valid = (df_train['plate_text'].str.len() >= 8).sum() + (df_val['plate_text'].str.len() >= 8).sum()
    total_all = len(df_train) + len(df_val)
    quality_ratio = 100 * total_valid / total_all
    
    print(f"\nТекущее качество: {quality_ratio:.1f}% номеров валидной длины")
    
    if quality_ratio < 70:
        print("\n❌ НИЗКОЕ КАЧЕСТВО! Рекомендации:")
        print("  1. Увеличить контраст перед OCR")
        print("  2. Использовать предобработку (resize, denoise)")
        print("  3. Настроить порог уверенности EasyOCR")
        print("  4. Попробовать другую OCR модель (Tesseract, PaddleOCR)")
    elif quality_ratio < 85:
        print("\n⚠ СРЕДНЕЕ КАЧЕСТВО. Можно улучшить:")
        print("  1. Добавить предобработку изображений")
        print("  2. Фильтровать результаты по confidence score")
        print("  3. Увеличить размер изображений перед OCR")
    else:
        print("\n✅ ХОРОШЕЕ КАЧЕСТВО! Можно продолжать обучение.")
        print("  Небольшой процент ошибок OCR не критичен для обучения.")

if __name__ == "__main__":
    analyze_ocr_results()
