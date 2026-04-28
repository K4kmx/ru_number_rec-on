"""Полный LPR-пайплайн: детекция → предобработка → распознавание → постобработка."""

from typing import Dict, List, Optional, Any
from pathlib import Path

import cv2
import numpy as np
import torch

from .detector import PlateDetector, GTCropDetector
from .recognizer import CRNN, CRNNLightning, EasyOCRRecognizer


class LPRPipeline:
    """Полный пайплайн распознавания номерных знаков.

    Этапы:
        1. Детекция (или GT crop)
        2. Предобработка (опционально)
        3. Распознавание (CRNN или EasyOCR)
        4. Постобработка (опционально)
    """

    def __init__(
        self,
        detector: Optional[Any] = None,
        recognizer: Optional[Any] = None,
        preprocessor: Optional[Any] = None,
        postprocessor: Optional[Any] = None,
        use_gt_crop: bool = False,
        charset: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        img_h: int = 32,
        img_w: int = 128,
        device: str = "cpu",
    ):
        self.use_gt_crop = use_gt_crop
        self.charset = charset
        self.img_h = img_h
        self.img_w = img_w
        self.device = device

        # Инициализация компонентов
        if use_gt_crop:
            self.detector = GTCropDetector()
        else:
            self.detector = detector or PlateDetector()

        self.recognizer = recognizer
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor

        # Отображение символов для декодирования
        self.idx2char = {i + 1: c for i, c in enumerate(charset)}

    def _preprocess_crop(self, crop: np.ndarray) -> np.ndarray:
        """Применение предобработки к вырезке номера."""
        if self.preprocessor is not None:
            crop = self.preprocessor(crop)
        return crop

    def _postprocess_text(self, text: str) -> str:
        """Применение постобработки к распознанному тексту."""
        if self.postprocessor is not None:
            text = self.postprocessor(text)
        return text

    def _recognize_crop(self, crop: np.ndarray) -> str:
        """Распознать текст с предобработанной вырезки."""
        if isinstance(self.recognizer, EasyOCRRecognizer):
            return self.recognizer.recognize(crop)
        elif isinstance(self.recognizer, (CRNNLightning, CRNN)):
            # Подготовка тензора
            resized = cv2.resize(crop, (self.img_w, self.img_h))
            if len(resized.shape) == 2:
                resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
            tensor = torch.from_numpy(resized).float() / 255.0
            tensor = tensor.permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]
            tensor = tensor.to(self.device)

            model = self.recognizer
            if isinstance(model, CRNNLightning):
                model = model.model
            model.eval()
            with torch.no_grad():
                log_probs = model(tensor)  # [T, 1, C]
                _, preds = log_probs.max(2)
                preds = preds.squeeze(1)  # [T]

            # Декодирование
            chars = []
            prev = -1
            for idx in preds:
                idx = idx.item()
                if idx != 0 and idx != prev:
                    if idx in self.idx2char:
                        chars.append(self.idx2char[idx])
                prev = idx
            return "".join(chars)
        else:
            raise ValueError(f"Unknown recognizer type: {type(self.recognizer)}")

    def predict(self, image: np.ndarray, gt_bbox: Optional[List[int]] = None) -> List[Dict]:
        """Запуск полного пайплайна на одном изображении.

        Args:
            image: BGR numpy array.
            gt_bbox: Ground-truth bbox [x1, y1, x2, y2] (для GT crop mode).

        Returns:
            Список предсказаний: [{text: str, bbox: [x1,y1,x2,y2], conf: float}]
        """
        # Этап 1: Детекция
        if self.use_gt_crop and gt_bbox is not None:
            detections = self.detector.detect_from_gt(image, gt_bbox)
        elif not self.use_gt_crop:
            detections = self.detector.detect(image)
        else:
            # Fallback: использовать всё изображение
            h, w = image.shape[:2]
            detections = [{"bbox": [0, 0, w, h], "conf": 1.0, "crop": image.copy()}]

        results = []
        for det in detections:
            crop = det["crop"]

            # Этап 2: Предобработка
            crop = self._preprocess_crop(crop)

            # Этап 3: Распознавание
            text = self._recognize_crop(crop)

            # Этап 4: Постобработка
            text = self._postprocess_text(text)

            results.append({
                "text": text,
                "bbox": det["bbox"],
                "conf": det["conf"],
            })

        return results

    def predict_batch(self, images: List[np.ndarray], gt_bboxes: Optional[List] = None) -> List[List[Dict]]:
        """Пакетное предсказание."""
        results = []
        for i, img in enumerate(images):
            gt_bbox = gt_bboxes[i] if gt_bboxes else None
            results.append(self.predict(img, gt_bbox))
        return results


def build_pipeline(cfg, checkpoint_path: Optional[str] = None, device: str = "cpu") -> LPRPipeline:
    """Создание пайплайна из конфига.

    Args:
        cfg: OmegaConf конфиг.
        checkpoint_path: Путь к recognizer checkpoint.
        device: Устройство.
    """
    from src.preprocess.methods import build_preprocessor
    from src.postprocess.methods import build_postprocessor

    # Detector
    use_gt_crop = cfg.get("inference", {}).get("use_gt_crop", False)
    detector = None
    if not use_gt_crop:
        det_cfg = cfg.model.detector
        detector = PlateDetector(
            weights=det_cfg.weights,
            conf_threshold=det_cfg.conf_threshold,
            iou_threshold=det_cfg.iou_threshold,
            img_size=det_cfg.img_size,
            device=device,
        )

    # Recognizer
    rec_cfg = cfg.model.recognizer
    charset = rec_cfg.charset
    if rec_cfg.name == "crnn":
        recognizer = CRNNLightning(
            charset=charset,
            img_h=rec_cfg.img_h,
            img_w=rec_cfg.img_w,
            hidden_size=rec_cfg.hidden_size,
            num_layers=rec_cfg.num_layers,
        )
        if checkpoint_path:
            recognizer = CRNNLightning.load_from_checkpoint(checkpoint_path)
        recognizer = recognizer.to(device)
        recognizer.eval()
    elif rec_cfg.name == "easyocr":
        recognizer = EasyOCRRecognizer(gpu=(device != "cpu"))
    else:
        raise ValueError(f"Unknown recognizer: {rec_cfg.name}")

    # Preprocessor
    preprocessor = None
    if cfg.get("preprocess", {}).get("enabled", False):
        preprocessor = build_preprocessor(cfg.preprocess)

    # Postprocessor
    postprocessor = None
    if cfg.get("postprocess", {}).get("enabled", False):
        postprocessor = build_postprocessor(cfg.postprocess)

    return LPRPipeline(
        detector=detector,
        recognizer=recognizer,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        use_gt_crop=use_gt_crop,
        charset=charset,
        img_h=rec_cfg.img_h,
        img_w=rec_cfg.img_w,
        device=device,
    )
