"""Исправление путей к изображениям в combined датасете."""
import pandas as pd
from pathlib import Path

# Загрузка всех CSV
data_dir = Path("c:/work/17.02/lpr-research/data/combined")

for csv_file in ['train.csv', 'val.csv', 'test.csv']:
    csv_path = data_dir / csv_file
    if not csv_path.exists():
        continue
    
    df = pd.read_csv(csv_path)
    print(f"\n[{csv_file}] Обработка {len(df)} записей")
    
    # Исправление путей - убираем ../ префикс для путей относительно data/
    def fix_path(path_str):
        path = Path(path_str)
        # Убираем начальный ../ если есть
        if len(path.parts) > 0 and path.parts[0] == '..':
            # Возвращаем путь без ../
            return str(Path(*path.parts[1:]))
        return path_str
    
    df['image_path'] = df['image_path'].apply(fix_path)
    
    # Сохранение
    df.to_csv(csv_path, index=False)
    print(f"  Примеры путей:")
    print(f"    {df['image_path'].iloc[0]}")
    if len(df) > 1:
        print(f"    {df['image_path'].iloc[len(df)//2]}")

print("\n[ГОТОВО] Пути исправлены")
