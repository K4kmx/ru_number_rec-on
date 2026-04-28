"""Обучение модели на объединенном датасете."""

import sys
import os
from pathlib import Path

# Добавляем корень проекта в путь
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
os.chdir(project_root)  # Устанавливаем рабочую директорию

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger
import torch
from omegaconf import OmegaConf
import albumentations as A

from src.models.recognizer import CRNNLightning
from scripts.simple_datamodule import SimpleLPRDataModule

def get_train_transforms():
    """Аугментации для обучения."""
    return A.Compose([
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
    ], p=0.5)

def main():
    """Основная функция тренировки."""
    # Загрузка конфига
    config_path = project_root / "configs" / "combined.yaml"
    cfg = OmegaConf.load(config_path)
    
    print("=" * 60)
    print("[КРУПНОМАСШТАБНОЕ ОБУЧЕНИЕ]")
    print("=" * 60)
    print(f"Датасет: {cfg.dataset.root}")
    print(f"Модель: CRNN ({cfg.model.recognizer.hidden_size} hidden, {cfg.model.recognizer.num_layers} layers)")
    print(f"Параметры: {cfg.model.recognizer.img_w}x{cfg.model.recognizer.img_h} input")
    print(f"Обучение: {cfg.training.epochs} эпох, batch={cfg.dataset.batch_size}, lr={cfg.training.lr}")
    print("=" * 60)
    
    # Установка seed для воспроизводимости
    pl.seed_everything(cfg.project.seed)
    
    # Инициализация DataModule с готовыми splits
    data_dir = Path(cfg.dataset.root)
    
    data_module = SimpleLPRDataModule(
        data_dir=str(data_dir),
        charset=cfg.model.recognizer.charset,
        img_h=cfg.model.recognizer.img_h,
        img_w=cfg.model.recognizer.img_w,
        batch_size=cfg.dataset.batch_size,
        num_workers=cfg.dataset.num_workers,
        train_transform=get_train_transforms() if cfg.augmentation.enabled else None,
    )
    data_module.setup()
    
    # Статистика датасета
    train_size = len(data_module.train_ds)
    val_size = len(data_module.val_ds)
    test_size = len(data_module.test_ds) if hasattr(data_module, 'test_ds') and data_module.test_ds else 0
    
    print(f"\n[СТАТИСТИКА ДАТАСЕТА]")
    print(f"  Train: {train_size:,} изображений")
    print(f"  Val: {val_size:,} изображений")
    print(f"  Test: {test_size:,} изображений")
    print(f"  Всего: {train_size + val_size + test_size:,} изображений")
    print(f"  Charset: {len(cfg.model.recognizer.charset)} символов")
    
    # Инициализация модели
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
    
    # Подсчет параметров
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n[МОДЕЛЬ]")
    print(f"  Всего параметров: {total_params:,}")
    print(f"  Обучаемых: {trainable_params:,}")
    print(f"  Размер: {total_params / 1e6:.1f}M параметров")
    
    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=cfg.project.output_dir,
        filename='best-{epoch:02d}-{val_exact_match:.4f}',
        monitor='val_exact_match',
        mode='max',
        save_top_k=1,
        save_last=True,
        verbose=True
    )
    
    early_stop_callback = EarlyStopping(
        monitor=cfg.training.early_stopping.metric,
        patience=cfg.training.early_stopping.patience,
        mode=cfg.training.early_stopping.mode,
        verbose=True
    )
    
    # Logger
    logger = CSVLogger(
        save_dir=cfg.project.output_dir,
        name="logs"
    )
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=cfg.training.epochs,
        accelerator='auto',
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback],
        logger=logger,
        gradient_clip_val=cfg.training.gradient_clip,
        log_every_n_steps=50,
        enable_progress_bar=True,
        enable_model_summary=True
    )
    
    print(f"\n[НАЧАЛО ОБУЧЕНИЯ]")
    print(f"  Результаты будут сохранены в: {cfg.project.output_dir}")
    print(f"  Ожидаемое время: ~{train_size * cfg.training.epochs / (cfg.dataset.batch_size * 100):.0f} минут")
    print("=" * 60)
    
    # Обучение
    try:
        trainer.fit(model, data_module)
        
        print("\n" + "=" * 60)
        print("[ОБУЧЕНИЕ ЗАВЕРШЕНО]")
        print(f"  Лучшая модель: {checkpoint_callback.best_model_path}")
        print(f"  Best val_exact_match: {checkpoint_callback.best_model_score:.4f}")
        
        # Тестирование на test set
        if test_size > 0:
            print(f"\n[ТЕСТИРОВАНИЕ]")
            test_results = trainer.test(
                model=model,
                datamodule=data_module,
                ckpt_path=checkpoint_callback.best_model_path
            )
            print(f"  Test results: {test_results}")
        
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\n[ОСТАНОВЛЕНО ПОЛЬЗОВАТЕЛЕМ]")
        print(f"  Последний checkpoint: {checkpoint_callback.last_model_path}")
    
    except Exception as e:
        print(f"\n[ОШИБКА] {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
