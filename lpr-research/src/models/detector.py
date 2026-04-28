"""Обёртка детектора номерных знаков (YOLOv8)."""

from typing import List, Dict, Tuple, Optional
from pathlib import Path

import cv2
import numpy as np
import torch


class PlateDetector:
    """Детектор номерных знаков на основе YOLOv8.

    Обёртка над ultralytics YOLO для детекции номеров.
    Возвращает всё изображение при отсутствии детекций.
    """

    def __init__(
        self,
        weights: str = "yolov8n.pt",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        img_size: int = 640,
        device: str = "auto",
    ):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.img_size = img_size
        self.device = device
        self._model = None
        self._weights = weights

    def _load_model(self):
        """Ленивая загрузка модели YOLO."""
        if self._model is None:
            try:
                from ultralytics import YOLO
                self._model = YOLO(self._weights)
                if self.device != "auto":
                    self._model.to(self.device)
            except ImportError:
                raise ImportError("ultralytics package required. Install: pip install ultralytics")

    def detect(self, image: np.ndarray) -> List[Dict]:
        """Детектировать номера на изображении.

        Args:
            image: BGR numpy array.

        Returns:
            Список словарей: [{bbox: [x1,y1,x2,y2], conf: float, crop: np.ndarray}]
        """
        self._load_model()
        results = self._model(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.img_size,
            verbose=False,
        )

        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0].cpu().numpy())
                # Вырезать регион номера
                h, w = image.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                crop = image[y1:y2, x1:x2].copy()
                detections.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "conf": conf,
                    "crop": crop,
                })

        return detections

    def detect_batch(self, images: List[np.ndarray]) -> List[List[Dict]]:
        """Пакетная детекция."""
        return [self.detect(img) for img in images]

    def train(
        self,
        data_yaml: str,
        epochs: int = 50,
        img_size: int = 640,
        batch_size: int = 16,
        project: str = "results/detector",
        name: str = "train",
    ):
        """Дообучение детектора на датасете номеров."""
        self._load_model()
        self._model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=img_size,
            batch=batch_size,
            project=project,
            name=name,
        )


class GTCropDetector:
    """Псевдо-детектор, использующий ground-truth bbox (для абляционных экспериментов)."""

    def detect_from_gt(self, image: np.ndarray, bbox: List[int]) -> List[Dict]:
        """Возврат GT bbox как детекции."""
        x1, y1, x2, y2 = bbox
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop = image[y1:y2, x1:x2].copy()
        return [{
            "bbox": [x1, y1, x2, y2],
            "conf": 1.0,
            "crop": crop,
        }]
