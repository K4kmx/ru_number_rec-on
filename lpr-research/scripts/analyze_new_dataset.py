"""Анализ и распаковка нового датасета."""

import os
import zipfile
from pathlib import Path
import shutil

# Пути
base_dir = Path("c:/work/17.02")
project_dir = base_dir / "lpr-research"
data_dir = project_dir / "data" / "new_dataset"

print("[INFO] Распаковка архивов...")
print("=" * 60)

archives = {
    'train': base_dir / 'train.zip',
    'val': base_dir / 'val.zip',
    'test': base_dir / 'test.zip'
}

# Создаем директории
data_dir.mkdir(parents=True, exist_ok=True)

# Распаковываем архивы
for split_name, archive_path in archives.items():
    if not archive_path.exists():
        print(f"[WARNING] {archive_path} не найден")
        continue
    
    dest_dir = data_dir / split_name
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[EXTRACT] {split_name}.zip -> {dest_dir}")
    try:
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(dest_dir)
        print(f"  [OK] Распаковано")
    except Exception as e:
        print(f"  [ERROR] {e}")

print("\n" + "=" * 60)
print("[INFO] Анализ распакованных данных...")
print("=" * 60)

# Анализируем структуру
for split_name in ['train', 'val', 'test']:
    split_dir = data_dir / split_name
    if not split_dir.exists():
        print(f"\n[{split_name.upper()}] Не найдена")
        continue
    
    # Подсчет файлов
    all_files = list(split_dir.rglob('*'))
    image_files = [f for f in all_files if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
    txt_files = [f for f in all_files if f.suffix.lower() == '.txt']
    xml_files = [f for f in all_files if f.suffix.lower() == '.xml']
    json_files = [f for f in all_files if f.suffix.lower() == '.json']
    
    print(f"\n[{split_name.upper()}]")
    print(f"  Всего файлов: {len(all_files)}")
    print(f"  Изображений: {len(image_files)}")
    print(f"  TXT: {len(txt_files)}")
    print(f"  XML: {len(xml_files)}")
    print(f"  JSON: {len(json_files)}")
    
    # Показываем структуру папок
    dirs = [d for d in all_files if d.is_dir()]
    if dirs:
        print(f"  Подпапки: {len(dirs)}")
        for d in dirs[:5]:
            print(f"    - {d.relative_to(split_dir)}")
    
    # Примеры файлов
    if image_files:
        print(f"  Примеры изображений:")
        for img in image_files[:3]:
            print(f"    - {img.name}")
    
    if txt_files:
        print(f"  Примеры TXT:")
        for txt in txt_files[:3]:
            print(f"    - {txt.name}")

print("\n" + "=" * 60)
print("[DONE] Анализ завершен")
