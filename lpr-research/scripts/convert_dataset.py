"""Конвертация Roboflow датасета в формат проекта (CSV)."""

import os
import sys
import re
import csv
from pathlib import Path
import cv2
from tqdm import tqdm

# Добавить путь к проекту
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def extract_plate_text(filename: str) -> str:
    """Извлечение текста номера из имени файла (формат: A000AA-17_bmp.rf.hash.jpg)."""
    # Паттерн русского номера: 1 буква + 3 цифры + 2 буквы + регион
    match = re.match(r'^([A-Z]\d{3}[A-Z]{2})-(\d+)', filename)
    if match:
        letters_digits = match.group(1)  # A000AA
        region = match.group(2)          # 17
        # Формат: буква + цифры + буквы (без региона в тексте для простоты)
        return letters_digits
    return None


def convert_split(src_dir: Path, dst_dir: Path, split_name: str) -> int:
    """Конвертация одного сплита (train/valid/test)."""
    print(f"\n📁 Обработка {split_name}...")
    
    src_split_dir = src_dir / split_name
    dst_images_dir = dst_dir / "images" / split_name
    dst_images_dir.mkdir(parents=True, exist_ok=True)
    
    csv_rows = []
    processed = 0
    
    # Обработка всех изображений
    image_files = list(src_split_dir.glob("*.jpg")) + list(src_split_dir.glob("*.png"))
    
    for img_path in tqdm(image_files, desc=split_name):
        # Извлечь текст номера из имени файла
        plate_text = extract_plate_text(img_path.stem)
        
        if plate_text is None:
            continue  # Пропустить файлы без номера в названии
        
        # Загрузить изображение для получения размеров
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        h, w = img.shape[:2]
        
        # Копировать изображение в новую структуру
        dst_img_path = dst_images_dir / img_path.name
        cv2.imwrite(str(dst_img_path), img)
        
        # Относительный путь для CSV
        rel_img_path = f"images/{split_name}/{img_path.name}"
        
        # Использовать всё изображение как bbox (т.к. нет детальной разметки)
        # В реальности номер занимает часть изображения, но мы это упростим
        csv_rows.append({
            'image_path': rel_img_path,
            'plate_text': plate_text,
            'x1': 0,
            'y1': 0,
            'x2': w,
            'y2': h
        })
        processed += 1
    
    # Сохранить CSV для этого сплита
    csv_path = dst_dir / f"{split_name}.csv"
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['image_path', 'plate_text', 'x1', 'y1', 'x2', 'y2'])
        writer.writeheader()
        writer.writerows(csv_rows)
    
    print(f"✅ {split_name}: обработано {processed} изображений, сохранено в {csv_path}")
    return processed


def main():
    """Главная функция конвертации."""
    # Пути
    src_dir = Path(r"c:\work\17.02\dataset_raw")
    dst_dir = Path(r"c:\work\17.02\lpr-research\data\roboflow_lp")
    
    print(f"🔄 Конвертация датасета...")
    print(f"   Источник: {src_dir}")
    print(f"   Назначение: {dst_dir}")
    
    # Создать выходную директорию
    dst_dir.mkdir(parents=True, exist_ok=True)
    
    # Конвертировать каждый сплит
    stats = {}
    for split in ['train', 'valid', 'test']:
        count = convert_split(src_dir, dst_dir, split)
        stats[split] = count
    
    # Итоговая статистика
    print(f"\n📊 Итоговая статистика:")
    print(f"   Train: {stats['train']} изображений")
    print(f"   Valid: {stats['valid']} изображений")
    print(f"   Test:  {stats['test']} изображений")
    print(f"   Всего: {sum(stats.values())} изображений")
    print(f"\n✨ Конвертация завершена! Данные сохранены в {dst_dir}")


if __name__ == "__main__":
    main()
