"""Обучение только на чистых Roboflow данных для проверки работоспособности."""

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
    print("[ОБУЧЕНИЕ ТОЛЬКО НА ROBOFLOW ДАННЫХ]")
    print("=" * 60)
    print("Датасет: Roboflow (чистые метки)")
    print("Модель: CRNN (512 hidden, 3 layers)")
    print("Цель: Проверка работоспособности обучения")
    print("=" * 60)
    
    pl.seed_everything(42)
    
    # DataModule
    datamodule = SimpleLPRDataModule(
        data_dir=Path("lpr-research/data/roboflow_lp"),  # CSV находятся прямо здесь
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
    print(f"  Всего: {len(datamodule.train_ds) + len(datamodule.val_ds) + len(datamodule.test_ds)} изображений")
    
    # Модель
    model = CRNNLightning(
        charset="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        img_h=32,
        img_w=256,
        hidden_size=512,
        num_layers=3,
        lr=3e-4,
        weight_decay=1e-5,
        scheduler="cosine",
        epochs=100,
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[МОДЕЛЬ]")
    print(f"  Всего параметров: {total_params:,}")
    print(f"  Обучаемых: {trainable_params:,}")
    print(f"  Размер: {total_params / 1e6:.1f}M параметров")
    
    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath="lpr-research/results/roboflow_only",
        filename="best-{epoch:02d}-{val_exact_match:.4f}",
        monitor="val_exact_match",
        mode="max",
        save_top_k=1,
        verbose=True,
    )
    
    # Увеличим patience до 25 эпох
    early_stop_callback = EarlyStopping(
        monitor="val_exact_match",
        patience=25,  # Больше терпения
        mode="max",
        verbose=True,
    )
    
    # Logger
    logger = CSVLogger("lpr-research/results/roboflow_only", name="logs")
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=100,
        accelerator="auto",
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback],
        logger=logger,
        log_every_n_steps=10,
        precision="32",  # Используем float32 для стабильности
    )
    
    print("\n[НАЧАЛО ОБУЧЕНИЯ]")
    print(f"  Результаты будут сохранены в: lpr-research/results/roboflow_only/")
    print(f"  Ожидаемое время: ~40 минут")
    print("=" * 60)
    
    # Обучение
    trainer.fit(model, datamodule=datamodule)
    
    # Лучшая модель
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
