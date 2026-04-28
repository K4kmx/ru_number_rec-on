"""Базовый интерфейс конвертера для унификации датасетов."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Dict, Any
import csv
import json


class BaseConverter(ABC):
    """Конвертация датасета в единый формат: CSV + папка images/.

    Схема единого CSV:
        image_path,plate_text,x1,y1,x2,y2
    Координаты в абсолютных пикселях. Если нет bbox, все устанавливаются в -1.
    """

    def __init__(self, src_dir: str, dst_dir: str):
        self.src_dir = Path(src_dir)
        self.dst_dir = Path(dst_dir)
        self.images_dir = self.dst_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def parse(self) -> List[Dict[str, Any]]:
        """Парсинг исходного датасета и возврат списка записей.

        Каждая запись: {image_path: str, plate_text: str, x1: int, y1: int, x2: int, y2: int}
        """
        ...

    def convert(self) -> Path:
        """Запуск полной конвертации: парсинг + запись CSV."""
        records = self.parse()
        csv_path = self.dst_dir / "annotations.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["image_path", "plate_text", "x1", "y1", "x2", "y2"])
            writer.writeheader()
            writer.writerows(records)
        print(f"[Converter] Wrote {len(records)} records to {csv_path}")
        return csv_path

    @staticmethod
    def write_jsonl(records: List[Dict], path: Path) -> None:
        """Alternative serialization to JSONL."""
        with open(path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
