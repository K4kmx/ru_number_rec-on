"""Быстрый тест обучения CRNN на Roboflow датасете."""

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from omegaconf import OmegaConf

from src.utils.seed import set_seed, get_device
from src.utils.config import load_config
from src.utils.logging import setup_logger
from src.data.dataset import LPRDataModule
from src.models.recognizer import CRNNLightning


def main():
    """Быстрое обучение для теста."""
    # Настройка
    config_path = "configs/roboflow_ru.yaml"
    print(f"🔧 Загрузка конфига: {config_path}")
    
    cfg = load_config(config_path)
    set_seed(cfg.project.seed)
    device = get_device(cfg.project.device)
    
    print(f"📊 Датасет: {cfg.dataset.root}")
    print(f"🎯 Device: {device}")
    print(f"📈 Epochs: {cfg.training.epochs}")
    
    # Создание DataModule
    print("\n📦 Подготовка данных...")
    datamodule = LPRDataModule(
        data_dir=cfg.dataset.root,
        csv_path=str(Path(cfg.dataset.root) / "all.csv"),
        batch_size=cfg.dataset.batch_size,
        num_workers=cfg.dataset.num_workers,
        charset=cfg.model.recognizer.charset,
        img_h=cfg.model.recognizer.img_h,
        img_w=cfg.model.recognizer.img_w,
        seed=cfg.project.seed,
        mode="recognition",
        use_gt_crop=True,
    )
    
    # Создание модели
    print("🧠 Создание модели CRNN...")
    model = CRNNLightning(
        charset=cfg.model.recognizer.charset,
        img_h=cfg.model.recognizer.img_h,
        img_w=cfg.model.recognizer.img_w,
        hidden_size=cfg.model.recognizer.hidden_size,
        num_layers=cfg.model.recognizer.num_layers,
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
        scheduler=cfg.training.scheduler,
        epochs=cfg.training.epochs,
    )
    
    # Callbacks
    output_dir = Path(cfg.project.output_dir) / f"seed_{cfg.project.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=output_dir / "checkpoints",
        filename="epoch_{epoch:02d}-val_exact_match_{val_exact_match:.3f}",
        monitor="val_exact_match",
        mode="max",
        save_top_k=3,
        save_last=True,
    )
    
    # Trainer
    print("🚀 Запуск обучения...")
    trainer = pl.Trainer(
        max_epochs=cfg.training.epochs,
        accelerator="cpu",  # Используем CPU для совместимости
        devices=1,
        callbacks=[checkpoint_callback],
        default_root_dir=str(output_dir),
        log_every_n_steps=10,
        enable_progress_bar=True,
    )
    
    # Обучение
    trainer.fit(model, datamodule=datamodule)
    
    # Тестирование
    print("\n📊 Тестирование на test set...")
    results = trainer.test(model, datamodule=datamodule)
    
    print(f"\n✅ Обучение завершено!")
    print(f"   Результаты: {results}")
    print(f"   Чекпоинты сохранены: {checkpoint_callback.dirpath}")


if __name__ == "__main__":
    main()
