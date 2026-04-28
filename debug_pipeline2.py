"""Check for problematic bboxes and test with exactly those images."""
import sys
sys.path.insert(0, 'lpr-research')
import cv2
import numpy as np
import pandas as pd
from src.degradations.catalog import load_catalog

df = pd.read_csv('lpr-research/data/roboflow_lp/train.csv')
df['img_path'] = df['image_path'].apply(lambda p: f"lpr-research/data/roboflow_lp/{p}" if not p.startswith('lpr-research') else p)

# Check bbox sizes
df['w'] = df['x2'] - df['x1']
df['h'] = df['y2'] - df['y1']
print("Width stats:", df['w'].describe().to_string())
print("\nHeight stats:", df['h'].describe().to_string())
print("\nSmall crops (w<10 or h<5):")
small = df[(df['w'] < 10) | (df['h'] < 5)]
print(small[['image_path','x1','y1','x2','y2','w','h']].head(20))

# Build pipeline
catalog = load_catalog('lpr-research/configs/degradations/catalog.yaml')
pipeline = catalog.build_augmentation_pipeline(mode='medium', seed=42)

# Test the first 30 images (around step 32 in training)
print("\nTesting images 25-40 (around crash point)...")
for i, row in df.iloc[25:45].iterrows():
    img = cv2.imread(row['img_path'])
    if img is None:
        print(f"  {i}: LOAD FAILED {row['img_path']}")
        continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x1, y1, x2, y2 = int(row['x1']), int(row['y1']), int(row['x2']), int(row['y2'])
    if x2 > x1 and y2 > y1:
        crop = img[y1:y2, x1:x2]
    else:
        crop = img
    print(f"  {i}: shape={crop.shape}, C_CONT={crop.flags['C_CONTIGUOUS']}, dtype={crop.dtype}")
    try:
        for _ in range(5):
            result = pipeline(image=crop)["image"]
        print(f"     -> OK")
    except Exception as e:
        print(f"     -> CRASH: {e}")
