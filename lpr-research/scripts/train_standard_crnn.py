"""Обучение с стандартным размером входа CRNN (100x32)."""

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
    print("[ОБУЧЕНИЕ СО СТАНДАРТНЫМ РАЗМЕРОМ CRNN]")
    print("=" * 60)
    print("Изменения от предыдущего:")
    print("  - Image Width: 256 → 100 (стандартный CRNN)")
    print("  - Learning Rate: 1e-3 (стандартный)")
    print("  - Hidden Size: 256 (стандартный)")
    print("=" * 60)
    
    pl.seed_everything(42)
    
    # DataModule
    datamodule = SimpleLPRDataModule(
        data_dir=Path("lpr-research/data/roboflow_lp"),
        batch_size=64,  # Увеличим batch
        num_workers=0,
        img_h=32,
        img_w=100,  # Стандартный размер CRNN
        charset="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    )
    
    datamodule.setup("fit")
    print(f"\n[СТАТИСТИКА ДАТАСЕТА]")
    print(f"  Train: {len(datamodule.train_ds)} изображений")
    print(f"  Val: {len(datamodule.val_ds)} изображений")
    print(f"  Test: {len(datamodule.test_ds)} изображений")
    
    # Модель - стандартная конфигурация CRNN
    model = CRNNLightning(
        charset="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        img_h=32,
        img_w=100,  # Стандартный
        hidden_size=256,  # Станд артный
        num_layers=2,  # Стандартный
        lr=1e-3,  # Стандартный
        weight_decay=1e-4,
        scheduler="cosine",
        epochs=100,
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n[МОДЕЛЬ - СТАНДАРТНАЯ CRNN]")
    print(f"  Параметров: {total_params / 1e6:.1f}M")
    print(f"  Input: 100x32 (vs 256x32 ранее)")
    print(f"  Hidden: 256 (vs 512 ранее)")
    print(f"  LR: {model.lr:.0e}")
    
    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath="lpr-research/results/roboflow_standard",
        filename="best-{epoch:02d}-{val_exact_match:.4f}",
        monitor="val_exact_match",
        mode="max",
        save_top_k=1,
        verbose=True,
    )
    
    early_stop_callback = EarlyStopping(
        monitor="val_exact_match",
        patience=20,
        mode="max",
        verbose=True,
    )
    
    logger = CSVLogger("lpr-research/results/roboflow_standard", name="logs")
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=100,
        accelerator="auto",
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback],
        logger=logger,
        log_every_n_steps=10,
        precision="32",
    )
    
    print("\n[НАЧАЛО ОБУЧЕНИЯ]")
    print(f"  Стандартная конфигурация CRNN из оригинальной статьи")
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
