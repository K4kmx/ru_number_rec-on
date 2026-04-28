"""Обучение с пониженным learning rate для предотвращения деградации."""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger

from src.models.recognizer import CRNNLightning
from scripts.simple_datamodule import SimpleLPRDataModule


def main():
    print("=" * 60)
    print("[ОБУЧЕНИЕ С ПОНИЖЕННЫМ LR]")
    print("=" * 60)
    print("Изменения от предыдущего:")
    print("  - Learning Rate: 3e-4 → 3e-5 (снижен в 10x)")
    print("  - Weight Decay: 1e-5 → 5e-6")
    print("  - Patience: 25 → 30 эпох")
    print("=" * 60)
    
    pl.seed_everything(42)
    
    # DataModule
    datamodule = SimpleLPRDataModule(
        data_dir=Path("lpr-research/data/roboflow_lp"),
        batch_size=32,
        num_workers=0,
        img_h=32,
        img_w=256,
        charset="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    )
    
    datamodule.setup("fit")
    print(f"\n[СТАТИСТИКА ДАТАСЕТА]")
    print(f"  Train: {len(datamodule.train_ds)} изображений")
    print(f"  Val: {len(datamodule.val_ds)} изображений")
    print(f"  Test: {len(datamodule.test_ds)} изображений")
    
    # Модель
    model = CRNNLightning(
        charset="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        img_h=32,
        img_w=256,
        hidden_size=512,
        num_layers=3,
        lr=3e-5,  # Снижен в 10x
        weight_decay=5e-6,  # Снижен
        scheduler="cosine",
        epochs=100,
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n[МОДЕЛЬ]")
    print(f"  Параметров: {total_params / 1e6:.1f}M")
    print(f"  LR: {model.lr:.0e}")
    print(f"  Weight Decay: {model.weight_decay:.0e}")
    
    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath="lpr-research/results/roboflow_low_lr",
        filename="best-{epoch:02d}-{val_exact_match:.4f}",
        monitor="val_exact_match",
        mode="max",
        save_top_k=1,
        verbose=True,
    )
    
    early_stop_callback = EarlyStopping(
        monitor="val_exact_match",
        patience=30,  # Больше терпения
        mode="max",
        verbose=True,
    )
    
    logger = CSVLogger("lpr-research/results/roboflow_low_lr", name="logs")
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=100,
        accelerator="auto",
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback],
        logger=logger,
        log_every_n_steps=10,
        val_check_interval=1.0,  # Проверка после каждой эпохи
        precision="32",
    )
    
    print("\n[НАЧАЛО ОБУЧЕНИЯ]")
    print(f"  Ожидаемое время: ~40 минут")
    print("=" * 60)
    
    # Обучение
    trainer.fit(model, datamodule=datamodule)
    
    # Результаты
    best_model_path = checkpoint_callback.best_model_path
    best_score = checkpoint_callback.best_model_score
    
    print("\n" + "=" * 60)
    print("[ОБУЧЕНИЕ ЗАВЕРШЕНО]")
    print(f"  Лучшая модель: {best_model_path}")
    print(f"  Best val_exact_match: {best_score:.4f}")
    
    # Тестирование
    print("\n[ТЕСТИРОВАНИЕ]")
    trainer.test(model, datamodule=datamodule, ckpt_path=best_model_path)
    print("=" * 60)


if __name__ == "__main__":
    main()
