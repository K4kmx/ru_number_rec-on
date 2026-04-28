"""Синтетический генератор номерных знаков для быстрого тестирования без внешних данных."""

import random
import string
from pathlib import Path
from typing import List, Dict, Any, Optional

import cv2
import numpy as np


# Шаблоны форматов номеров
PLATE_FORMATS = {
    "RU": {
        "pattern": "L###LL##",  # A123BC77
        "letters": "ABEKMHOPCTYX",  # Латиница, совместимая с кириллицей
        "digits": "0123456789",
    },
    "EU": {
        "pattern": "LL####",
        "letters": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "digits": "0123456789",
    },
    "GENERIC": {
        "pattern": "LLL####",
        "letters": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "digits": "0123456789",
    },
}


def _generate_plate_text(format_name: str = "GENERIC", rng: random.Random = None) -> str:
    """Генерация случайного текста номера по шаблону формата."""
    if rng is None:
        rng = random.Random()
    fmt = PLATE_FORMATS[format_name]
    text = ""
    for ch in fmt["pattern"]:
        if ch == "L":
            text += rng.choice(fmt["letters"])
        elif ch == "#":
            text += rng.choice(fmt["digits"])
        else:
            text += ch
    return text


def _render_plate_image(
    text: str,
    img_w: int = 200,
    img_h: int = 60,
    rng: random.Random = None,
) -> np.ndarray:
    """Отрисовка синтетического изображения номера с помощью OpenCV."""
    if rng is None:
        rng = random.Random()

    # Фон: белый/светло-серый с небольшой вариацией
    bg_val = rng.randint(200, 255)
    img = np.full((img_h, img_w, 3), bg_val, dtype=np.uint8)

    # Добавление небольшой рамки
    cv2.rectangle(img, (2, 2), (img_w - 3, img_h - 3), (0, 0, 0), 2)

    # Отрисовка текста
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.2
    thickness = 2
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]

    # Подстройка размера шрифта для вмещения
    while text_size[0] > img_w - 20 and font_scale > 0.3:
        font_scale -= 0.1
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]

    x = (img_w - text_size[0]) // 2
    y = (img_h + text_size[1]) // 2

    # Цвет текста: тёмный
    color = (rng.randint(0, 30), rng.randint(0, 30), rng.randint(0, 30))
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)

    return img


def _render_plate_in_scene(
    plate_img: np.ndarray,
    scene_w: int = 640,
    scene_h: int = 480,
    rng: random.Random = None,
) -> tuple:
    """Размещение номера на случайном фоне-сцене. Возвращает (scene_img, bbox)."""
    if rng is None:
        rng = random.Random()

    # Случайный фон
    bg_color = rng.randint(60, 180)
    scene = np.full((scene_h, scene_w, 3), bg_color, dtype=np.uint8)
    # Добавление шума на фон
    noise = np.random.RandomState(rng.randint(0, 2**31)).randint(0, 30, scene.shape, dtype=np.uint8)
    scene = cv2.add(scene, noise)

    ph, pw = plate_img.shape[:2]

    # Случайное масштабирование
    scale = rng.uniform(0.5, 1.5)
    new_pw = int(pw * scale)
    new_ph = int(ph * scale)
    new_pw = min(new_pw, scene_w - 20)
    new_ph = min(new_ph, scene_h - 20)

    plate_resized = cv2.resize(plate_img, (new_pw, new_ph))

    # Случайная позиция
    max_x = scene_w - new_pw - 10
    max_y = scene_h - new_ph - 10
    x1 = rng.randint(10, max(11, max_x))
    y1 = rng.randint(10, max(11, max_y))
    x2 = x1 + new_pw
    y2 = y1 + new_ph

    scene[y1:y2, x1:x2] = plate_resized

    return scene, (x1, y1, x2, y2)


def generate_synthetic_dataset(
    dst_dir: str,
    num_samples: int = 1000,
    plate_format: str = "GENERIC",
    seed: int = 42,
    scene_w: int = 640,
    scene_h: int = 480,
) -> Path:
    """Generate synthetic dataset in unified format.

    Args:
        dst_dir: Output directory.
        num_samples: Number of images to generate.
        plate_format: Plate format template name.
        seed: Random seed.

    Returns:
        Path to annotations CSV.
    """
    import csv as csv_mod

    dst = Path(dst_dir)
    images_dir = dst / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    np_rng = np.random.RandomState(seed)

    records = []
    for i in range(num_samples):
        text = _generate_plate_text(plate_format, rng)
        plate_img = _render_plate_image(text, rng=rng)
        scene, bbox = _render_plate_in_scene(plate_img, scene_w, scene_h, rng)

        fname = f"{i:06d}.jpg"
        cv2.imwrite(str(images_dir / fname), scene)

        records.append({
            "image_path": f"images/{fname}",
            "plate_text": text,
            "x1": bbox[0],
            "y1": bbox[1],
            "x2": bbox[2],
            "y2": bbox[3],
        })

    csv_path = dst / "annotations.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv_mod.DictWriter(f, fieldnames=["image_path", "plate_text", "x1", "y1", "x2", "y2"])
        writer.writeheader()
        writer.writerows(records)

    print(f"[Synthetic] Generated {num_samples} samples in {dst_dir}")
    return csv_path
