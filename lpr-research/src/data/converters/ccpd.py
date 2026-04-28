"""Конвертер CCPD (Chinese City Parking Dataset).

CCPD кодирует информацию о номере в имени файла:
    <area>-<tilt>-<bbox>-<corners>-<lp_number>-<brightness>-<blurriness>.jpg
    bbox: x1&y1_x2&y2  (относительно 720x1160 изображения)
    lp_number: индексы в массивах провинций/букв/цифробукв
"""

import shutil
from pathlib import Path
from typing import List, Dict, Any

from .base import BaseConverter

# Массивы символов CCPD
PROVINCES = [
    "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
    "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
    "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁",
    "新", "警", "学", "O"
]

ALPHAS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K",
    "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V",
    "W", "X", "Y", "Z", "O"
]

ADS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K",
    "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V",
    "W", "X", "Y", "Z", "0", "1", "2", "3", "4", "5",
    "6", "7", "8", "9", "O"
]


class CCPDConverter(BaseConverter):
    """Конвертация датасета CCPD в единый формат.

    Поддерживает структуру CCPD2019/2020: изображения в подкаталогах
    (ccpd_base, ccpd_blur, ccpd_challenge и т.д.).
    """

    def __init__(self, src_dir: str, dst_dir: str, subsets: List[str] = None):
        super().__init__(src_dir, dst_dir)
        self.subsets = subsets or ["ccpd_base"]

    def _decode_filename(self, fname: str) -> Dict[str, Any]:
        """Декодирование имени файла CCPD в текст номера и bbox."""
        stem = Path(fname).stem
        parts = stem.split("-")
        if len(parts) < 7:
            return None

        # Bbox: parts[2] = "x1&y1_x2&y2"
        bbox_str = parts[2]
        bbox_parts = bbox_str.split("_")
        x1, y1 = [int(x) for x in bbox_parts[0].split("&")]
        x2, y2 = [int(x) for x in bbox_parts[1].split("&")]

        # Текст номера: parts[4] = "idx0_idx1_idx2_idx3_idx4_idx5_idx6"
        lp_str = parts[4]
        lp_indices = [int(x) for x in lp_str.split("_")]
        if len(lp_indices) < 7:
            return None

        # Декодирование: провинция + буква + 5 цифробукв
        plate_text = PROVINCES[lp_indices[0]] + ALPHAS[lp_indices[1]]
        for idx in lp_indices[2:]:
            plate_text += ADS[idx]

        return {"plate_text": plate_text, "x1": x1, "y1": y1, "x2": x2, "y2": y2}

    def parse(self) -> List[Dict[str, Any]]:
        records = []
        counter = 0
        for subset in self.subsets:
            subset_dir = self.src_dir / subset
            if not subset_dir.exists():
                print(f"[CCPD] Warning: {subset_dir} not found, skipping.")
                continue

            for img_path in sorted(subset_dir.glob("*.jpg")):
                info = self._decode_filename(img_path.name)
                if info is None:
                    continue

                # Копирование изображения в единую папку images
                new_name = f"{counter:06d}.jpg"
                dst_path = self.images_dir / new_name
                if not dst_path.exists():
                    shutil.copy2(img_path, dst_path)

                records.append({
                    "image_path": f"images/{new_name}",
                    "plate_text": info["plate_text"],
                    "x1": info["x1"],
                    "y1": info["y1"],
                    "x2": info["x2"],
                    "y2": info["y2"],
                })
                counter += 1

        return records
