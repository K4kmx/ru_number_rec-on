"""Оценка качества обученной модели на тестовом наборе."""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import pytorch_lightning as pl
from omegaconf import OmegaConf

from src.models.recognizer import CRNNLightning
from scripts.simple_datamodule import SimpleLPRDataModule


def main():
    """Тестирование модели."""
    # Загрузка конфига
    cfg = OmegaConf.load(project_root / "configs" / "combined.yaml")
    
    print("=" * 60)
    print("[ОЦЕНКА КАЧЕСТВА МОДЕЛИ]")
    print("=" * 60)
    
    # Поиск лучшего checkpoint
    checkpoint_dir = Path(cfg.project.output_dir)
    checkpoints = list(checkpoint_dir.glob("best-*.ckpt"))
    
    if not checkpoints:
        print("[ОШИБКА] Не найдены checkpoints!")
        print(f"  Проверьте директорию: {checkpoint_dir}")
        return
    
    # Берем последний best checkpoint
    best_ckpt = sorted(checkpoints)[-1]
    print(f"[CHECKPOINT] {best_ckpt.name}")
    
    # Загрузка модели
    print("\n[ЗАГРУЗКА] Загрузка модели...")
    model = CRNNLightning.load_from_checkpoint(
        str(best_ckpt),
        charset=cfg.model.recognizer.charset,
        img_h=cfg.model.recognizer.img_h,
        img_w=cfg.model.recognizer.img_w,
        hidden_size=cfg.model.recognizer.hidden_size,
        num_layers=cfg.model.recognizer.num_layers,
    )
    
    # Подготовка данных
    print("[DATA] Загрузка тестового набора...")
    data_module = SimpleLPRDataModule(
        data_dir=str(Path(cfg.dataset.root)),
        charset=cfg.model.recognizer.charset,
        img_h=cfg.model.recognizer.img_h,
        img_w=cfg.model.recognizer.img_w,
        batch_size=cfg.dataset.batch_size,
        num_workers=cfg.dataset.num_workers,
    )
    data_module.setup()
    
    # Тестирование
    print("\n[ТЕСТ] Запуск тестирования...")
    trainer = pl.Trainer(
        accelerator='auto',
        devices=1,
        logger=False,
    )
    
    results = trainer.test(model, datamodule=data_module)
    
    # Вывод результатов
    print("\n" + "=" * 60)
    print("[РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ]")
    print("=" * 60)
    
    if results:
        test_metrics = results[0]
        print(f"  Test Loss: {test_metrics.get('test_loss', 'N/A'):.4f}")
        print(f"  Exact Match: {test_metrics.get('test_exact_match', 0) * 100:.2f}%")
        print(f"  Character Accuracy: {test_metrics.get('test_char_accuracy', 0) * 100:.2f}%")
        print(f"  CER: {test_metrics.get('test_cer', 0):.4f}")
    
    print("=" * 60)
    
    # Статистика датасетов
    print("\n[СТАТИСТИКА ДАТАСЕТОВ]")
    print(f"  Train: {len(data_module.train_ds)} изображений")
    print(f"  Val: {len(data_module.val_ds)} изображений")
    print(f"  Test: {len(data_module.test_ds)} изображений")
    
    print("\n[ГОТОВО] Оценка завершена!")


if __name__ == "__main__":
    main()
