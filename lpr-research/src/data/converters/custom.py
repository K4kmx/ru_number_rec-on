"""Конвертер пользовательского датасета (режим A).

Ожидаемая структура входных данных:
    <src_dir>/
        images/
            img001.jpg
            img002.jpg
            ...
        labels.csv   (или labels.json)

labels.csv столбцы: filename, plate_text, [x1, y1, x2, y2]
"""

import shutil
import csv
import json
from pathlib import Path
from typing import List, Dict, Any

from .base import BaseConverter


class CustomConverter(BaseConverter):
    """Конвертация пользовательского датасета в единый формат."""

    def __init__(self, src_dir: str, dst_dir: str, label_file: str = "labels.csv"):
        super().__init__(src_dir, dst_dir)
        self.label_file = label_file

    def parse(self) -> List[Dict[str, Any]]:
        records = []
        label_path = self.src_dir / self.label_file

        if label_path.suffix == ".csv":
            records = self._parse_csv(label_path)
        elif label_path.suffix in (".json", ".jsonl"):
            records = self._parse_json(label_path)
        else:
            raise ValueError(f"Unsupported label format: {label_path.suffix}")

        return records

    def _parse_csv(self, path: Path) -> List[Dict[str, Any]]:
        records = []
        counter = 0
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                src_img = self.src_dir / "images" / row["filename"]
                if not src_img.exists():
                    continue

                new_name = f"{counter:06d}{src_img.suffix}"
                dst_img = self.images_dir / new_name
                if not dst_img.exists():
                    shutil.copy2(src_img, dst_img)

                records.append({
                    "image_path": f"images/{new_name}",
                    "plate_text": row["plate_text"].strip().upper(),
                    "x1": int(row.get("x1", -1)),
                    "y1": int(row.get("y1", -1)),
                    "x2": int(row.get("x2", -1)),
                    "y2": int(row.get("y2", -1)),
                })
                counter += 1

        return records

    def _parse_json(self, path: Path) -> List[Dict[str, Any]]:
        records = []
        counter = 0

        if path.suffix == ".jsonl":
            with open(path, "r", encoding="utf-8") as f:
                items = [json.loads(line) for line in f if line.strip()]
        else:
            with open(path, "r", encoding="utf-8") as f:
                items = json.load(f)
            if isinstance(items, dict):
                items = items.get("annotations", items.get("data", []))

        for item in items:
            src_img = self.src_dir / "images" / item["filename"]
            if not src_img.exists():
                continue

            new_name = f"{counter:06d}{src_img.suffix}"
            dst_img = self.images_dir / new_name
            if not dst_img.exists():
                shutil.copy2(src_img, dst_img)

            bbox = item.get("bbox", [-1, -1, -1, -1])
            records.append({
                "image_path": f"images/{new_name}",
                "plate_text": item["plate_text"].strip().upper(),
                "x1": int(bbox[0]),
                "y1": int(bbox[1]),
                "x2": int(bbox[2]),
                "y2": int(bbox[3]),
            })
            counter += 1

        return records
