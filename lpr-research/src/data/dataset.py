"""Основной dataset и DataModule для LPR исследования."""

import csv
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from sklearn.model_selection import train_test_split


class LPRDataset(Dataset):
    """Единый LPR датасет: загрузка из CSV + папки images.

    Схема CSV: image_path, plate_text, x1, y1, x2, y2
    """

    def __init__(
        self,
        data_dir: str,
        csv_path: str,
        charset: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        img_h: int = 32,
        img_w: int = 128,
        transform: Optional[Callable] = None,
        mode: str = "recognition",  # "recognition" (только crop) | "detection" (полное изобр.) | "both"
        use_gt_crop: bool = True,
    ):
        self.data_dir = Path(data_dir)
        self.charset = charset
        self.char2idx = {c: i + 1 for i, c in enumerate(charset)}  # 0 = blank (CTC)
        self.idx2char = {i + 1: c for i, c in enumerate(charset)}
        self.num_classes = len(charset) + 1  # +1 для CTC blank
        self.img_h = img_h
        self.img_w = img_w
        self.transform = transform
        self.mode = mode
        self.use_gt_crop = use_gt_crop

        self.records = self._load_csv(csv_path)

    def _load_csv(self, csv_path: str) -> List[Dict]:
        records = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append({
                    "image_path": str(self.data_dir / row["image_path"]),
                    "plate_text": row["plate_text"],
                    "x1": int(row["x1"]),
                    "y1": int(row["y1"]),
                    "x2": int(row["x2"]),
                    "y2": int(row["y2"]),
                })
        return records

    def encode_text(self, text: str) -> List[int]:
        """Кодирование текста номера в индексы (для CTC)."""
        encoded = []
        for ch in text.upper():
            if ch in self.char2idx:
                encoded.append(self.char2idx[ch])
        return encoded

    def decode_text(self, indices: List[int]) -> str:
        """Декодирование выходных индексов CTC в строку (жадно, удаляя blank и дубли)."""
        chars = []
        prev = -1
        for idx in indices:
            if idx != 0 and idx != prev:  # 0 = blank
                if idx in self.idx2char:
                    chars.append(self.idx2char[idx])
            prev = idx
        return "".join(chars)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        rec = self.records[idx]
        img = cv2.imread(rec["image_path"])
        if img is None:
            raise FileNotFoundError(f"Image not found: {rec['image_path']}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        bbox = [rec["x1"], rec["y1"], rec["x2"], rec["y2"]]
        plate_text = rec["plate_text"]

        # Применение трансформаций деградации/аугментации на полное изображение
        if self.transform is not None:
            img = self.transform(image=img)["image"]

        result = {"plate_text": plate_text}

        if self.mode in ("recognition", "both") and self.use_gt_crop:
            # Вырезание области номера
            x1, y1, x2, y2 = bbox
            if x1 >= 0 and y1 >= 0:
                crop = img[y1:y2, x1:x2]
            else:
                crop = img  # Нет bbox — используем полное изображение
            crop = cv2.resize(crop, (self.img_w, self.img_h))
            crop = crop.astype(np.float32) / 255.0
            crop = torch.from_numpy(crop).permute(2, 0, 1)  # CHW
            result["crop"] = crop

            encoded = self.encode_text(plate_text)
            result["label"] = torch.tensor(encoded, dtype=torch.long)
            result["label_length"] = torch.tensor(len(encoded), dtype=torch.long)

        if self.mode in ("detection", "both"):
            full_img = cv2.resize(img, (640, 640))
            full_img = full_img.astype(np.float32) / 255.0
            full_img = torch.from_numpy(full_img).permute(2, 0, 1)
            result["image"] = full_img
            result["bbox"] = torch.tensor(bbox, dtype=torch.float32)

        return result


def collate_fn(batch: List[Dict]) -> Dict:
    """Пользовательский collate для меток переменной длины."""
    result = {}
    if "crop" in batch[0]:
        result["crop"] = torch.stack([b["crop"] for b in batch])
    if "image" in batch[0]:
        result["image"] = torch.stack([b["image"] for b in batch])
    if "label" in batch[0]:
        result["label"] = torch.cat([b["label"] for b in batch])
        result["label_length"] = torch.stack([b["label_length"] for b in batch])
    if "bbox" in batch[0]:
        result["bbox"] = torch.stack([b["bbox"] for b in batch])
    result["plate_text"] = [b["plate_text"] for b in batch]
    return result


class LPRDataModule(pl.LightningDataModule):
    """Обёртка Lightning DataModule для train/val/test разбиений."""

    def __init__(
        self,
        data_dir: str,
        csv_path: str,
        charset: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        img_h: int = 32,
        img_w: int = 128,
        batch_size: int = 32,
        num_workers: int = 4,
        split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
        seed: int = 42,
        train_transform: Optional[Callable] = None,
        val_transform: Optional[Callable] = None,
        mode: str = "recognition",
        use_gt_crop: bool = True,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.csv_path = csv_path
        self.charset = charset
        self.img_h = img_h
        self.img_w = img_w
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.split_ratios = split_ratios
        self.seed = seed
        self.train_transform = train_transform
        self.val_transform = val_transform
        self.mode = mode
        self.use_gt_crop = use_gt_crop

    def setup(self, stage=None):
        # Load all records
        all_records = []
        with open(self.csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                all_records.append(row)

        # Split
        train_ratio, val_ratio, test_ratio = self.split_ratios
        train_recs, temp_recs = train_test_split(
            all_records, test_size=(val_ratio + test_ratio), random_state=self.seed
        )
        relative_test = test_ratio / (val_ratio + test_ratio)
        val_recs, test_recs = train_test_split(
            temp_recs, test_size=relative_test, random_state=self.seed
        )

        # Write split CSVs
        data_dir = Path(self.data_dir)
        for split_name, recs in [("train", train_recs), ("val", val_recs), ("test", test_recs)]:
            split_csv = data_dir / f"{split_name}.csv"
            with open(split_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["image_path", "plate_text", "x1", "y1", "x2", "y2"])
                writer.writeheader()
                writer.writerows(recs)

        # Create datasets
        common_kwargs = dict(
            data_dir=self.data_dir,
            charset=self.charset,
            img_h=self.img_h,
            img_w=self.img_w,
            mode=self.mode,
            use_gt_crop=self.use_gt_crop,
        )
        self.train_ds = LPRDataset(csv_path=str(data_dir / "train.csv"), transform=self.train_transform, **common_kwargs)
        self.val_ds = LPRDataset(csv_path=str(data_dir / "val.csv"), transform=self.val_transform, **common_kwargs)
        self.test_ds = LPRDataset(csv_path=str(data_dir / "test.csv"), transform=self.val_transform, **common_kwargs)

    def train_dataloader(self):
        return DataLoader(
            self.train_ds, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, collate_fn=collate_fn, pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, collate_fn=collate_fn, pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, collate_fn=collate_fn, pin_memory=True,
        )
