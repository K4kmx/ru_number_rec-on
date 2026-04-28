"""TrOCR-совместимый dataset с поддержкой деградаций и предобработки.

Интегрируется с:
- src.degradations (albumentations transforms)
- src.preprocess (CLAHE, denoise, sharpen)
- TrOCRProcessor для подготовки входов модели
"""

import csv
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


class TrOCRDataset(Dataset):
    """Dataset для TrOCR: загрузка из CSV, bbox-crop, деградации, предобработка.

    CSV schema: image_path, plate_text, x1, y1, x2, y2

    Pipeline:
        load image → crop by bbox → apply degradation → apply preprocess → TrOCRProcessor
    """

    def __init__(
        self,
        csv_path: str,
        data_dir: str,
        processor,
        max_target_length: int = 10,
        degradation_transform: Optional[Callable] = None,
        preprocessor: Optional[Callable] = None,
    ):
        """
        Args:
            csv_path: путь к CSV файлу
            data_dir: базовая директория для image_path
            processor: TrOCRProcessor
            max_target_length: макс. длина токенизированного текста
            degradation_transform: albumentations Compose (train-time aug или eval-time degradation)
            preprocessor: Preprocessor из src.preprocess (inference-time)
        """
        self.data_dir = Path(data_dir)
        self.processor = processor
        self.max_target_length = max_target_length
        self.degradation_transform = degradation_transform
        self.preprocessor = preprocessor
        self.records = self._load_csv(csv_path)

    def _load_csv(self, csv_path: str) -> List[Dict]:
        records = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = self.data_dir / row["image_path"]
                if img_path.exists():
                    records.append({
                        "image_path": str(img_path),
                        "text": row["plate_text"],
                        "bbox": [
                            int(row["x1"]), int(row["y1"]),
                            int(row["x2"]), int(row["y2"]),
                        ],
                    })
        return records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]

        # 1. Load + crop
        image = cv2.imread(rec["image_path"])
        if image is None:
            raise FileNotFoundError(f"Image not found: {rec['image_path']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        x1, y1, x2, y2 = rec["bbox"]
        if x2 > x1 and y2 > y1:
            image = image[y1:y2, x1:x2].copy()  # .copy() ensures C-contiguous array

        # 2. Degradation (albumentations)
        if self.degradation_transform is not None:
            image = self.degradation_transform(image=image)["image"]
            # Safety: ensure uint8 contiguous array after degradation
            if image.dtype != np.uint8:
                image = np.clip(image, 0, 255).astype(np.uint8)
            if not image.flags['C_CONTIGUOUS']:
                image = np.ascontiguousarray(image)

        # 3. Preprocess (inference-time enhancement)
        if self.preprocessor is not None:
            image = self.preprocessor(image)

        # 4. TrOCR processor
        pil_image = Image.fromarray(image)
        pixel_values = self.processor(pil_image, return_tensors="pt").pixel_values

        # 5. Tokenize label
        labels = self.processor.tokenizer(
            rec["text"],
            padding="max_length",
            max_length=self.max_target_length,
            truncation=True,
        ).input_ids
        labels = [
            l if l != self.processor.tokenizer.pad_token_id else -100
            for l in labels
        ]

        return {
            "pixel_values": pixel_values.squeeze(),
            "labels": torch.tensor(labels),
        }

    def get_record(self, idx: int) -> Dict:
        """Возврат raw record без обработки (для отладки / галереи ошибок)."""
        return self.records[idx]

    def get_raw_image(self, idx: int) -> np.ndarray:
        """Загрузка и crop изображения без деградаций (RGB numpy)."""
        rec = self.records[idx]
        image = cv2.imread(rec["image_path"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        x1, y1, x2, y2 = rec["bbox"]
        if x2 > x1 and y2 > y1:
            image = image[y1:y2, x1:x2]
        return image
