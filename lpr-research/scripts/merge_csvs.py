"""Объединение сплитов в один CSV для LPRDataModule."""

import pandas as pd
from pathlib import Path

data_dir = Path("c:/work/17.02/lpr-research/data/roboflow_lp")

# Загрузка всех сплитов
train_df = pd.read_csv(data_dir / "train.csv")
valid_df = pd.read_csv(data_dir / "valid.csv")
test_df = pd.read_csv(data_dir / "test.csv")

# Объединение
all_df = pd.concat([train_df, valid_df, test_df], ignore_index=True)

# Сохранение
all_csv_path = data_dir / "all.csv"
all_df.to_csv(all_csv_path, index=False)

print(f"✅ Объединено {len(all_df)} записей")
print(f"   Train: {len(train_df)}")
print(f"   Valid: {len(valid_df)}")
print(f"   Test: {len(test_df)}")
print(f"   Сохранено в: {all_csv_path}")
