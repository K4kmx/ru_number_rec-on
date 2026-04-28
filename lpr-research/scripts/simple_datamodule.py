"""Упрощенный DataModule для использования готовых train/val/test splits."""

import pytorch_lightning as pl
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Optional, Callable

from src.data.dataset import LPRDataset, collate_fn


class SimpleLPRDataModule(pl.LightningDataModule):
    """DataModule для готовых train/val/test CSV файлов."""

    def __init__(
        self,
        data_dir: str,
        charset: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        img_h: int = 32,
        img_w: int = 128,
        batch_size: int = 32,
        num_workers: int = 0,
        train_transform: Optional[Callable] = None,
        val_transform: Optional[Callable] = None,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.charset = charset
        self.img_h = img_h
        self.img_w = img_w
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_transform = train_transform
        self.val_transform = val_transform

    def setup(self, stage=None):
        """Загрузка готовых splits."""
        # Для combined датасета используем родитель (data/), для других - сам data_dir
        # Определяем по наличию "combined" в пути
        if "combined" in str(self.data_dir):
            base_data_dir = self.data_dir.parent
        else:
            base_data_dir = self.data_dir
        
        common_kwargs = dict(
            data_dir=str(base_data_dir),
            charset=self.charset,
            img_h=self.img_h,
            img_w=self.img_w,
            mode="recognition",
            use_gt_crop=True,
        )
        
        self.train_ds = LPRDataset(
            csv_path=str(self.data_dir / "train.csv"), 
            transform=self.train_transform, 
            **common_kwargs
        )
        self.val_ds = LPRDataset(
            csv_path=str(self.data_dir / "val.csv"), 
            transform=self.val_transform, 
            **common_kwargs
        )
        self.test_ds = LPRDataset(
            csv_path=str(self.data_dir / "test.csv"), 
            transform=self.val_transform, 
            **common_kwargs
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_ds, 
            batch_size=self.batch_size, 
            shuffle=True,
            num_workers=self.num_workers, 
            collate_fn=collate_fn, 
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds, 
            batch_size=self.batch_size, 
            shuffle=False,
            num_workers=self.num_workers, 
            collate_fn=collate_fn, 
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds, 
            batch_size=self.batch_size, 
            shuffle=False,
            num_workers=self.num_workers, 
            collate_fn=collate_fn, 
            pin_memory=True,
        )
