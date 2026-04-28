"""Отдельные трансформы деградаций, реализованные как albumentations-совместимые callable."""

import cv2
import numpy as np
from typing import Dict, Any, Optional

import albumentations as A


# ═══════════════════════════════════════════════════════════════
# Освещение
# ═══════════════════════════════════════════════════════════════

class LowLight(A.ImageOnlyTransform):
    """Симуляция низкой освещённости через гамма-коррекцию."""

    def __init__(self, gamma: float = 0.4, always_apply=False, p=1.0):
        super().__init__(always_apply, p)
        self.gamma = gamma

    def apply(self, img, **params):
        table = np.array([((i / 255.0) ** (1.0 / self.gamma)) * 255
                          for i in range(256)]).astype(np.uint8)
        # Инверсия gamma для затемнения: используем gamma напрямую
        table = np.array([((i / 255.0) ** self.gamma) * 255
                          for i in range(256)]).astype(np.uint8)
        return cv2.LUT(img, table)

    def get_transform_init_args_names(self):
        return ("gamma",)


class LowContrast(A.ImageOnlyTransform):
    """Снижение контраста изображения."""

    def __init__(self, factor: float = 0.4, always_apply=False, p=1.0):
        super().__init__(always_apply, p)
        self.factor = factor

    def apply(self, img, **params):
        mean = np.mean(img, axis=(0, 1), keepdims=True).astype(np.float32)
        result = (img.astype(np.float32) - mean) * self.factor + mean
        return np.clip(result, 0, 255).astype(np.uint8)

    def get_transform_init_args_names(self):
        return ("factor",)


# ═══════════════════════════════════════════════════════════════
# Шум
# ═══════════════════════════════════════════════════════════════

class GaussianNoise(A.ImageOnlyTransform):
    """Аддитивный гауссовский шум."""

    def __init__(self, sigma: float = 25, always_apply=False, p=1.0):
        super().__init__(always_apply, p)
        self.sigma = sigma

    def apply(self, img, **params):
        noise = np.random.normal(0, self.sigma, img.shape).astype(np.float32)
        result = img.astype(np.float32) + noise
        return np.clip(result, 0, 255).astype(np.uint8)

    def get_transform_init_args_names(self):
        return ("sigma",)


class SaltPepper(A.ImageOnlyTransform):
    """Шум 'соль и перец'."""

    def __init__(self, amount: float = 0.03, always_apply=False, p=1.0):
        super().__init__(always_apply, p)
        self.amount = amount

    def apply(self, img, **params):
        result = img.copy()
        h, w = img.shape[:2]
        num_pixels = int(self.amount * h * w)

        # Соль
        coords = (np.random.randint(0, h, num_pixels), np.random.randint(0, w, num_pixels))
        result[coords] = 255

        # Перец
        coords = (np.random.randint(0, h, num_pixels), np.random.randint(0, w, num_pixels))
        result[coords] = 0

        return result

    def get_transform_init_args_names(self):
        return ("amount",)


# ═══════════════════════════════════════════════════════════════
# Размытие
# ═══════════════════════════════════════════════════════════════

class MotionBlur(A.ImageOnlyTransform):
    """Направленное размытие в движении (motion blur)."""

    def __init__(self, kernel_size: int = 11, always_apply=False, p=1.0):
        super().__init__(always_apply, p)
        self.kernel_size = kernel_size

    def apply(self, img, **params):
        kernel = np.zeros((self.kernel_size, self.kernel_size))
        # Случайный угол
        angle = np.random.uniform(0, 360)
        rad = np.deg2rad(angle)
        cx, cy = self.kernel_size // 2, self.kernel_size // 2
        for i in range(self.kernel_size):
            x = int(cx + (i - cx) * np.cos(rad))
            y = int(cy + (i - cy) * np.sin(rad))
            x = int(np.clip(x, 0, self.kernel_size - 1))
            y = int(np.clip(y, 0, self.kernel_size - 1))
            kernel[y, x] = 1.0
        kernel /= kernel.sum() + 1e-8
        kernel = kernel.astype(np.float32)
        result = cv2.filter2D(img, -1, kernel)
        # Ensure output is uint8 contiguous (some OpenCV versions return float)
        return np.ascontiguousarray(np.clip(result, 0, 255).astype(np.uint8))

    def get_transform_init_args_names(self):
        return ("kernel_size",)


class DefocusBlur(A.ImageOnlyTransform):
    """Размытие при нев фокусе / гауссовое размытие."""

    def __init__(self, radius: int = 5, always_apply=False, p=1.0):
        super().__init__(always_apply, p)
        self.radius = radius

    def apply(self, img, **params):
        ksize = self.radius * 2 + 1
        # Force a fresh C-contiguous uint8 copy — eliminates all aliasing & dtype issues
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        img = img.copy()  # always fresh allocation
        try:
            return cv2.GaussianBlur(img, (ksize, ksize), 0)
        except Exception:
            # Fallback: box blur (never crashes)
            try:
                return cv2.blur(img, (ksize, ksize))
            except Exception:
                return img

    def get_transform_init_args_names(self):
        return ("radius",)


# ═══════════════════════════════════════════════════════════════
# Разрешение / Сжатие
# ═══════════════════════════════════════════════════════════════

class Downscale(A.ImageOnlyTransform):
    """Уменьшение с последующим увеличением — симуляция низкого разрешения."""

    def __init__(self, factor: float = 0.4, always_apply=False, p=1.0):
        super().__init__(always_apply, p)
        self.factor = factor

    def apply(self, img, **params):
        h, w = img.shape[:2]
        new_h, new_w = max(1, int(h * self.factor)), max(1, int(w * self.factor))
        small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    def get_transform_init_args_names(self):
        return ("factor",)


class JPEGArtifacts(A.ImageOnlyTransform):
    """Артефакты JPEG сжатия."""

    def __init__(self, quality: int = 20, always_apply=False, p=1.0):
        super().__init__(always_apply, p)
        self.quality = quality

    def apply(self, img, **params):
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
        # Ensure contiguous uint8 for imencode
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        elif not img.flags['C_CONTIGUOUS']:
            img = img.copy()
        _, encoded = cv2.imencode(".jpg", img, encode_param)
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    def get_transform_init_args_names(self):
        return ("quality",)


# ═══════════════════════════════════════════════════════════════
# Засветы
# ═══════════════════════════════════════════════════════════════

class Glare(A.ImageOnlyTransform):
    """Симуляция солнечного засвета / эффекта блика (bloom)."""

    def __init__(self, intensity: float = 0.6, always_apply=False, p=1.0):
        super().__init__(always_apply, p)
        self.intensity = intensity

    def apply(self, img, **params):
        h, w = img.shape[:2]
        # Случайный центр засвета
        cx = np.random.randint(w // 4, 3 * w // 4)
        cy = np.random.randint(h // 4, 3 * h // 4)
        radius = int(min(h, w) * 0.3 * self.intensity)

        # Создание радиального градиента
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(np.float32)
        mask = np.clip(1.0 - dist / (radius + 1e-8), 0, 1) * self.intensity * 255

        result = img.astype(np.float32)
        for c in range(3):
            result[:, :, c] += mask
        return np.clip(result, 0, 255).astype(np.uint8)

    def get_transform_init_args_names(self):
        return ("intensity",)


# ═══════════════════════════════════════════════════════════════
# Погода
# ═══════════════════════════════════════════════════════════════

class Rain(A.ImageOnlyTransform):
    """Симуляция струй дождя."""

    def __init__(self, density: float = 0.5, always_apply=False, p=1.0):
        super().__init__(always_apply, p)
        self.density = density

    def apply(self, img, **params):
        h, w = img.shape[:2]
        rain_layer = np.zeros_like(img, dtype=np.float32)
        num_drops = int(self.density * 1500)

        for _ in range(num_drops):
            x = np.random.randint(0, w)
            y = np.random.randint(0, h)
            length = np.random.randint(10, 30)
            angle = np.random.uniform(-10, 10)  # Почти вертикально
            x2 = x + int(length * np.sin(np.deg2rad(angle)))
            y2 = min(h - 1, y + int(length * np.cos(np.deg2rad(angle))))
            cv2.line(rain_layer, (x, y), (x2, y2), (200, 200, 200), 1)

        # Смешивание
        alpha = 0.3 + self.density * 0.4
        result = img.astype(np.float32) * (1 - alpha) + rain_layer * alpha
        return np.clip(result, 0, 255).astype(np.uint8)

    def get_transform_init_args_names(self):
        return ("density",)


class Fog(A.ImageOnlyTransform):
    """Симуляция тумана / дымки."""

    def __init__(self, intensity: float = 0.5, always_apply=False, p=1.0):
        super().__init__(always_apply, p)
        self.intensity = intensity

    def apply(self, img, **params):
        h, w = img.shape[:2]
        # Атмосферный свет (беловатый)
        A_val = 220
        # Карта пропускания — случайная вариация
        t = 1.0 - self.intensity * np.random.uniform(0.5, 1.0, (h, w)).astype(np.float32)
        t = np.ascontiguousarray(t)  # ensure contiguous for GaussianBlur
        t = cv2.GaussianBlur(t, (0, 0), sigmaX=min(w, h) * 0.1)
        t = np.clip(t, 0.1, 1.0)

        result = np.zeros_like(img, dtype=np.float32)
        for c in range(3):
            result[:, :, c] = img[:, :, c].astype(np.float32) * t + A_val * (1 - t)
        return np.clip(result, 0, 255).astype(np.uint8)

    def get_transform_init_args_names(self):
        return ("intensity",)


class Snow(A.ImageOnlyTransform):
    """Симуляция частиц снега на изображении."""

    def __init__(self, intensity: float = 0.5, always_apply=False, p=1.0):
        super().__init__(always_apply, p)
        self.intensity = intensity

    def apply(self, img, **params):
        h, w = img.shape[:2]
        # Небольшое осветление изображения
        result = img.astype(np.float32) + self.intensity * 30
        result = np.clip(result, 0, 255)

        # Добавление снежинок
        num_flakes = int(self.intensity * 2000)
        for _ in range(num_flakes):
            x = np.random.randint(0, w)
            y = np.random.randint(0, h)
            radius = np.random.randint(1, 3)
            cv2.circle(result, (x, y), radius, (255, 255, 255), -1)

        return result.astype(np.uint8)

    def get_transform_init_args_names(self):
        return ("intensity",)


# ═══════════════════════════════════════════════════════════════
# Реестр
# ═══════════════════════════════════════════════════════════════

DEGRADATION_REGISTRY = {
    "low_light": LowLight,
    "low_contrast": LowContrast,
    "gaussian_noise": GaussianNoise,
    "salt_pepper": SaltPepper,
    "motion_blur": MotionBlur,
    "defocus_blur": DefocusBlur,
    "downscale": Downscale,
    "jpeg_artifacts": JPEGArtifacts,
    "glare": Glare,
    "rain": Rain,
    "fog": Fog,
    "snow": Snow,
}


def build_degradation(name: str, params: Dict[str, Any], p: float = 1.0):
    """Инстанцирование трансформа деградации по имени и параметрам."""
    if name not in DEGRADATION_REGISTRY:
        raise ValueError(f"Unknown degradation: {name}. Available: {list(DEGRADATION_REGISTRY.keys())}")
    cls = DEGRADATION_REGISTRY[name]
    return cls(**params, p=p)
