"""Методы предобработки вырезок номеров в режиме инференса."""

from typing import List, Dict, Any, Callable, Optional
import cv2
import numpy as np
from omegaconf import DictConfig


class Preprocessor:
    """Цепочка операций предобработки, применяемых к вырезке номера в инференсе."""

    def __init__(self, methods: List[Callable]):
        self.methods = methods

    def __call__(self, image: np.ndarray) -> np.ndarray:
        for method in self.methods:
            image = method(image)
        return image


def clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)) -> np.ndarray:
    """Применение CLAHE (адаптивная эквализация гистограммы с ограничением контраста)."""
    if len(image.shape) == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        cl = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        lab[:, :, 0] = cl.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    else:
        cl = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        return cl.apply(image)


def denoise(image: np.ndarray, method: str = "fastNlMeans", h: float = 10) -> np.ndarray:
    """Применение шумоподавления."""
    # Ensure contiguous uint8 for OpenCV functions
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if not image.flags['C_CONTIGUOUS']:
        image = np.ascontiguousarray(image)
    if method == "fastNlMeans":
        try:
            if len(image.shape) == 3:
                return cv2.fastNlMeansDenoisingColored(image, None, h, h, 7, 21)
            else:
                return cv2.fastNlMeansDenoising(image, None, h, 7, 21)
        except Exception:
            # Fallback to gaussian if fastNlMeans fails
            return cv2.GaussianBlur(image, (3, 3), 0)
    elif method == "bilateral":
        return cv2.bilateralFilter(image, 9, 75, 75)
    elif method == "gaussian":
        return cv2.GaussianBlur(image, (3, 3), 0)
    else:
        return image


def sharpen(image: np.ndarray, kernel_size: int = 3, amount: float = 0.5) -> np.ndarray:
    """Применение unsharp masking для повышения резкости."""
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Конвертация в grayscale и обратно в 3-канальное."""
    if len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return image


def normalize(image: np.ndarray) -> np.ndarray:
    """Нормализация значений пикселей в диапазоне [0, 255]."""
    return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)


# ── Реестр ──
PREPROCESS_REGISTRY = {
    "clahe": clahe,
    "denoise": denoise,
    "sharpen": sharpen,
    "grayscale": to_grayscale,
    "normalize": normalize,
}


def build_preprocessor(cfg: DictConfig) -> Optional[Preprocessor]:
    """Создание preprocessor из конфига."""
    if not cfg.get("enabled", False):
        return None

    methods = []
    for method_cfg in cfg.get("methods", []):
        name = method_cfg["name"]
        if name not in PREPROCESS_REGISTRY:
            raise ValueError(f"Unknown preprocess method: {name}. Available: {list(PREPROCESS_REGISTRY.keys())}")

        func = PREPROCESS_REGISTRY[name]
        # Извлечение параметров (исключить 'name')
        params = {k: v for k, v in method_cfg.items() if k != "name"}

        # Создание partial
        import functools
        methods.append(functools.partial(func, **params))

    return Preprocessor(methods) if methods else None
