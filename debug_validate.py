"""Quick validation: test all transforms with various problematic inputs."""
import sys
sys.path.insert(0, 'lpr-research')
import cv2
import numpy as np
from src.degradations.catalog import load_catalog

catalog = load_catalog('lpr-research/configs/degradations/catalog.yaml')

for mode in ['medium', 'full']:
    pipeline = catalog.build_augmentation_pipeline(mode=mode, seed=42)
    print(f"\nMode: {mode}, transforms: {[type(t).__name__ for t in pipeline.transforms]}")
    
    # Test with non-contiguous crop (exactly like in training)
    full_img = np.random.randint(0, 255, (500, 800, 3), dtype=np.uint8)
    crop = full_img[50:82, 100:228]  # Non-contiguous slice, 32x128
    print(f"  Crop: shape={crop.shape}, C_CONTIGUOUS={crop.flags['C_CONTIGUOUS']}")
    
    errors = 0
    for trial in range(100):
        np.random.seed(trial)
        try:
            result = pipeline(image=crop)["image"]
        except Exception as e:
            print(f"  CRASH at trial {trial}: {e}")
            errors += 1
    print(f"  100 trials: {100-errors} OK, {errors} errors")

print("\nAll validation tests done!")
