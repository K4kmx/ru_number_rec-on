"""Объединение train/val/test CSV в один файл."""
import pandas as pd
from pathlib import Path

data_dir = Path("c:/work/17.02/lpr-research/data/combined")

# Загрузка всех splits
dfs = []
for split in ['train', 'val', 'test']:
    csv_path = data_dir / f"{split}.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df['split'] = split  # Добавляем метку split
        dfs.append(df)
        print(f"[OK] {split}: {len(df)} записей")

# Объединение
combined_df = pd.concat(dfs, ignore_index=True)

# Удаляем служебные колонки
if 'split' in combined_df.columns:
    combined_df = combined_df.drop('split', axis=1)
if 'source' in combined_df.columns:
    combined_df = combined_df.drop('source', axis=1)

# Сохранение
output_path = data_dir / "all.csv"
combined_df.to_csv(output_path, index=False)

print(f"\n[ГОТОВО] Создан {output_path}")
print(f"Всего записей: {len(combined_df)}")
print(f"Колонки: {list(combined_df.columns)}")
