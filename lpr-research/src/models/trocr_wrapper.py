"""TrOCR inference wrapper: загрузка модели, генерация текста, постобработка.

Интегрируется с:
- src.postprocess (charset_filter, format_regex, confusable_map)
- src.preprocess (CLAHE, denoise, sharpen)
- src.data.trocr_dataset (деградации)
"""

from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
import numpy as np
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


class TrOCRWrapper:
    """Обёртка TrOCR для инференса с пред/пост-обработкой."""

    def __init__(
        self,
        model_path: str,
        processor_name: str = "microsoft/trocr-base-handwritten",
        device: Optional[str] = None,
        generation_kwargs: Optional[Dict] = None,
        preprocessor=None,
        postprocessor=None,
    ):
        """
        Args:
            model_path: путь к fine-tuned модели (или HuggingFace hub name)
            processor_name: HuggingFace processor ID (или локальный путь)
            device: "cuda" / "cpu" / None (auto)
            generation_kwargs: доп. параметры для model.generate()
            preprocessor: Preprocessor из src.preprocess
            postprocessor: Postprocessor из src.postprocess
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Попытка загрузки processor из директории модели (оффлайн),
        # fallback на processor_name (Hub)
        try:
            self.processor = TrOCRProcessor.from_pretrained(
                model_path, local_files_only=True
            )
        except Exception:
            self.processor = TrOCRProcessor.from_pretrained(processor_name)

        self.model = VisionEncoderDecoderModel.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

        self.generation_kwargs = generation_kwargs or {
            "max_new_tokens": 12,
            "num_beams": 4,
        }

        self.preprocessor = preprocessor
        self.postprocessor = postprocessor

    @torch.no_grad()
    def predict_image(
        self,
        image: Union[np.ndarray, Image.Image],
        return_raw: bool = False,
    ) -> Union[str, tuple]:
        """Распознавание одного изображения.

        Args:
            image: RGB numpy array или PIL Image
            return_raw: если True, возвращает кортеж (processed_text, raw_text)

        Returns:
            распознанный текст (с постобработкой, если задана).
            Если return_raw=True — (processed_text, raw_text).
        """
        # Preprocess
        if isinstance(image, np.ndarray):
            if self.preprocessor is not None:
                image = self.preprocessor(image)
            image = Image.fromarray(image)

        pixel_values = self.processor(image, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(self.device)

        generated_ids = self.model.generate(pixel_values, **self.generation_kwargs)
        raw_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        if self.postprocessor is not None:
            processed_text = self.postprocessor(raw_text)
        else:
            processed_text = raw_text

        if return_raw:
            return processed_text, raw_text
        return processed_text

    @torch.no_grad()
    def predict_batch(
        self, images: List[Union[np.ndarray, Image.Image]]
    ) -> List[str]:
        """Batch inference.

        Args:
            images: список RGB numpy или PIL Image

        Returns:
            список распознанных текстов
        """
        pil_images = []
        for img in images:
            if isinstance(img, np.ndarray):
                if self.preprocessor is not None:
                    img = self.preprocessor(img)
                img = Image.fromarray(img)
            pil_images.append(img)

        pixel_values = self.processor(
            pil_images, return_tensors="pt", padding=True
        ).pixel_values
        pixel_values = pixel_values.to(self.device)

        generated_ids = self.model.generate(pixel_values, **self.generation_kwargs)
        texts = self.processor.batch_decode(generated_ids, skip_special_tokens=True)

        if self.postprocessor is not None:
            texts = [self.postprocessor(t) for t in texts]

        return texts

    @torch.no_grad()
    def predict_pixel_values(self, pixel_values: torch.Tensor) -> List[str]:
        """Inference из уже подготовленных pixel_values (для eval pipeline).

        Args:
            pixel_values: [B, C, H, W] тензор

        Returns:
            список распознанных текстов (без постобработки!)
        """
        pixel_values = pixel_values.to(self.device)
        generated_ids = self.model.generate(pixel_values, **self.generation_kwargs)
        texts = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        return texts
