"""Debug script to reproduce and fix the DefocusBlur GaussianBlur crash."""
import sys
sys.path.insert(0, 'lpr-research')
import cv2
import numpy as np

print(f"OpenCV version: {cv2.__version__}")

# Simulate various inputs that DefocusBlur might receive
test_cases = [
    ("uint8 C-contiguous", np.random.randint(0, 255, (32, 128, 3), dtype=np.uint8)),
    ("uint8 Fortran-order", np.asfortranarray(np.random.randint(0, 255, (32, 128, 3), dtype=np.uint8))),
    ("float32 C-contiguous", np.random.rand(32, 128, 3).astype(np.float32) * 255),
    ("float64 C-contiguous", np.random.rand(32, 128, 3) * 255),
    ("uint8 slice (non-contiguous)", np.random.randint(0, 255, (64, 256, 3), dtype=np.uint8)[::2, ::2]),
]

ksize = 11  # radius=5

for name, img in test_cases:
    print(f"\nTest: {name}")
    print(f"  dtype={img.dtype}, shape={img.shape}, C_contiguous={img.flags['C_CONTIGUOUS']}, F_contiguous={img.flags['F_CONTIGUOUS']}")
    
    # Apply our fix
    img_fixed = np.ascontiguousarray(img)
    if img_fixed.dtype != np.uint8:
        img_fixed = np.clip(img_fixed, 0, 255).astype(np.uint8)
    
    print(f"  After fix: dtype={img_fixed.dtype}, C_contiguous={img_fixed.flags['C_CONTIGUOUS']}")
    
    try:
        result = cv2.GaussianBlur(img_fixed, (ksize, ksize), 0)
        print(f"  GaussianBlur: OK -> dtype={result.dtype}")
    except Exception as e:
        print(f"  GaussianBlur FAILED: {e}")
        
        # Try alternative fallback
        try:
            result2 = cv2.blur(img_fixed, (ksize, ksize))
            print(f"  cv2.blur fallback: OK -> dtype={result2.dtype}")
        except Exception as e2:
            print(f"  cv2.blur also FAILED: {e2}")

print("\nAll tests completed.")
