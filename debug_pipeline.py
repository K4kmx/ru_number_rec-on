"""Reproduce crash using actual images and full augmentation pipeline."""
import sys
sys.path.insert(0, 'lpr-research')
import cv2
import numpy as np
import pandas as pd
import albumentations as A
from src.degradations.catalog import load_catalog

catalog = load_catalog('lpr-research/configs/degradations/catalog.yaml')
pipeline = catalog.build_augmentation_pipeline(mode='medium', seed=42)

print("Pipeline transforms:", [type(t).__name__ for t in pipeline.transforms])

# Load some images
df = pd.read_csv('lpr-research/data/roboflow_lp/train.csv')
print(f"\nTesting {len(df)} images...")

errors = 0
for i, row in df.iterrows():
    img = cv2.imread(row['image_path'])
    if img is None:
        continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    try:
        for trial in range(3):  # Multiple tries to trigger randomness
            result = pipeline(image=img)["image"]
        if i % 100 == 0:
            print(f"  {i}/{len(df)} OK")
    except Exception as e:
        print(f"  CRASH at image {i}: {row['image_path']}")
        print(f"  img.dtype={img.dtype}, shape={img.shape}, C_CONTIGUOUS={img.flags['C_CONTIGUOUS']}")
        print(f"  Error: {e}")
        errors += 1
        if errors >= 3:
            break

print(f"\nDone. Errors: {errors}")
