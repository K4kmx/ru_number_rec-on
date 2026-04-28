"""Проверка данных и bbox."""

import cv2
import pandas as pd
from pathlib import Path

df = pd.read_csv('data/roboflow_lp/train.csv')
print(f"Total samples: {len(df)}")

# Проверка первых 5 записей
for i in range(min(5, len(df))):
    row = df.iloc[i]
    print(f"\n{i+1}. {row.image_path}")
    print(f"   Text: {row.plate_text}")
    print(f"   Bbox: ({row.x1}, {row.y1}, {row.x2}, {row.y2})")
    
    img_path = Path('data/roboflow_lp') / row.image_path
    if img_path.exists():
        img = cv2.imread(str(img_path))
        print(f"   Image shape: {img.shape}")
        
        # Проверка валидности bbox
        x1, y1, x2, y2 = row.x1, row.y1, row.x2, row.y2
        if x2 > x1 and y2 > y1:
            crop = img[y1:y2, x1:x2]
            print(f"   Crop shape: {crop.shape}")
            print(f"   ✅ Valid bbox")
        else:
            print(f"   ❌ Invalid bbox (x2={x2}, x1={x1}, y2={y2}, y1={y1})")
    else:
        print(f"   ❌ File not found: {img_path}")

# Статистика bbox
print(f"\n📊 Bbox statistics:")
print(f"   Valid bbox (x2>x1 and y2>y1): {((df.x2 > df.x1) & (df.y2 > df.y1)).sum()} / {len(df)}")
print(f"   Zero bbox (all zeros): {((df.x1==0) & (df.y1==0) & (df.x2==0) & (df.y2==0)).sum()}")
print(f"   Starting at (0,0): {((df.x1==0) & (df.y1==0)).sum()}")
print(f"   Avg bbox width: {(df.x2 - df.x1).mean():.1f}")
print(f"   Avg bbox height: {(df.y2 - df.y1).mean():.1f}")
