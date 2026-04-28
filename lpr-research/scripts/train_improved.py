"""Оптимизированное обучение с улучшенными параметрами."""

import sys
import os
from pathlib import Path

# Установка рабочей директории
script_dir = Path(__file__).parent
project_root = script_dir.parent
os.chdir(project_root)
sys.path.insert(0, str(project_root))

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from omegaconf import OmegaConf
import albumentations as A

from src.utils.seed import set_seed, get_device
from src.utils.config import load_config
from src.utils.logging import setup_logger
from src.data.dataset import LPRDataModule
from src.models.recognizer import CRNNLightning


def get_train_transforms():
    """Безопасные аугментации для обучения."""
    return A.Compose([
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.GaussNoise(var_limit=(5.0, 15.0), p=0.3),
    ], p=0.7)


def main():
    """Обучение с улучшенными параметрами."""
    config_path = "configs/roboflow_ru.yaml"
    print(f"[CONFIG] Загрузка конфига: {config_path}")
    
    cfg = load_config(config_path)
    set_seed(cfg.project.seed)
    device = get_device(cfg.project.device)
    
    print(f"\n[DATASET] Датасет: {cfg.dataset.root}")
    print(f"[DEVICE] Device: {device}")
    print(f"[TRAINING] Epochs: {cfg.training.epochs}")
    print(f"[TRAINING] Batch size: {cfg.dataset.batch_size}")
    print(f"[MODEL] Hidden size: {cfg.model.recognizer.hidden_size}")
    print(f"[MODEL] Image size: {cfg.model.recognizer.img_w}x{cfg.model.recognizer.img_h}")
    
    # Создание DataModule с аугментациями
    print("\n[DATA] Подготовка данных с аугментациями...")
    datamodule = LPRDataModule(
        data_dir=cfg.dataset.root,
        csv_path=str(Path(cfg.dataset.root) / "all.csv"),
        batch_size=cfg.dataset.batch_size,
        num_workers=0,  # Отключаем многопоточность для стабильности
        charset=cfg.model.recognizer.charset,
        img_h=cfg.model.recognizer.img_h,
        img_w=cfg.model.recognizer.img_w,
        seed=cfg.project.seed,
        mode="recognition",
        use_gt_crop=True,
        train_transform=get_train_transforms(),
    )
    
    # Создание модели
    print("[MODEL] Создание улучшенной CRNN...")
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
    
    # Вывод размера модели
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[MODEL] Параметров: {total_params:,} (trainable: {trainable_params:,})")
    
    # Callbacks
    output_dir = Path(cfg.project.output_dir) / "improved" / f"seed_{cfg.project.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=output_dir / "checkpoints",
        filename="epoch_{epoch:02d}-val_em_{val_exact_match:.3f}",
        monitor="val_exact_match",
        mode="max",
        save_top_k=5,
        save_last=True,
    )
    
    early_stop_callback = EarlyStopping(
        monitor="val_exact_match",
        patience=cfg.training.early_stopping.patience,
        mode="max",
        verbose=True,
    )
    
    # Trainer
    print("[TRAINING] Запуск обучения...")
    trainer = pl.Trainer(
        max_epochs=cfg.training.epochs,
        accelerator="cpu",
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback],
        default_root_dir=str(output_dir),
        log_every_n_steps=5,
        enable_progress_bar=True,
        gradient_clip_val=cfg.training.gradient_clip,
    )
    
    # Обучение
    trainer.fit(model, datamodule=datamodule)
    
    # Тестирование
    print("\n[TEST] Тестирование на test set...")
    results = trainer.test(model, datamodule=datamodule, ckpt_path="best")
    
    print(f"\n[DONE] Обучение завершено!")
    print(f"   Test Exact Match: {results[0].get('test_exact_match', 0):.4f}")
    print(f"   Test Char Accuracy: {results[0].get('test_char_accuracy', 0):.4f}")
    print(f"   Чекпоинты: {checkpoint_callback.dirpath}")
    print(f"   Лучший чекпоинт: {checkpoint_callback.best_model_path}")


if __name__ == "__main__":
    main()
