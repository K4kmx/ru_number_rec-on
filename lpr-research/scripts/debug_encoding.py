"""Отладка кодирования текста."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import LPRDataset

# Создаём минимальный dataset
dataset = LPRDataset(
    data_dir='data/roboflow_lp',
    csv_path='data/roboflow_lp/train.csv',
    charset="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    img_h=32,
    img_w=128,
    use_gt_crop=True,
)

print(f"Dataset size: {len(dataset)}")
print(f"Charset: {dataset.charset}")
print(f"Num classes: {dataset.num_classes}")

# Проверка 5 примеров
for i in range(min(5, len(dataset))):
    sample = dataset[i]
    text = sample['plate_text']
    encoded = sample['label'].tolist()
    decoded = dataset.decode_text(encoded)
    
    print(f"\n{i+1}. Original: {text}")
    print(f"   Encoded: {encoded}")
    print(f"   Decoded: {decoded}")
    print(f"   Match: {text == decoded}")
    print(f"   Crop shape: {sample['crop'].shape}")
    
# Проверка кодирования каждого символа
print(f"\n📊 Character encoding:")
test_chars = "0123456789ABCEHKMOPTXY"
for ch in test_chars:
    if ch in dataset.char2idx:
        print(f"   {ch} -> {dataset.char2idx[ch]}")
    else:
        print(f"   {ch} -> ❌ NOT IN CHARSET")
