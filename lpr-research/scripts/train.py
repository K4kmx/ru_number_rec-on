"""Скрипт обучения CRNN распознавателя.

Usage:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/default.yaml training.epochs=20 project.seed=123
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import click
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from omegaconf import OmegaConf

from src.utils import set_seed, load_and_merge, save_config, setup_logger, get_device
from src.data.dataset import LPRDataModule
from src.degradations.catalog import load_catalog
from src.models.recognizer import CRNNLightning


@click.command()
@click.option("--config", "config_path", default="configs/default.yaml", help="Путь к конфигу YAML")
@click.option("--override", "overrides", multiple=True, help="Dotlist переопределения: key=value")
@click.option("--experiment-id", default="baseline", help="ID эксперимента для логирования")
def train(config_path: str, overrides: tuple, experiment_id: str):
    """Обучение CRNN распознавателя."""
    # Load config
    cfg = load_and_merge(config_path, list(overrides) if overrides else None)
    logger = setup_logger("train", cfg.project.log_level)
    logger.info(f"Experiment: {experiment_id}")
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    seed = cfg.project.seed
    set_seed(seed)

    # Output directory
    output_dir = os.path.join(cfg.project.output_dir, experiment_id, f"seed_{seed}")
    os.makedirs(output_dir, exist_ok=True)
    save_config(cfg, os.path.join(output_dir, "config.yaml"))

    # Build augmentation transform
    train_transform = None
    if cfg.augmentation.get("enabled", False):
        catalog = load_catalog("configs/degradations/catalog.yaml")
        aug_mode = cfg.augmentation.get("mode", "full")
        train_transform = catalog.build_augmentation_pipeline(mode=aug_mode, seed=seed)
        logger.info(f"Augmentation enabled: mode={aug_mode}")

    # DataModule
    data_dir = cfg.dataset.root
    csv_path = os.path.join(data_dir, "annotations.csv")
    if not os.path.exists(csv_path):
        logger.warning(f"Dataset not found at {csv_path}. Run prepare_dataset.py first.")
        logger.info("Generating synthetic dataset...")
        from src.data.synthetic import generate_synthetic_dataset
        generate_synthetic_dataset(data_dir, num_samples=1000, seed=seed)

    rec_cfg = cfg.model.recognizer
    dm = LPRDataModule(
        data_dir=data_dir,
        csv_path=csv_path,
        charset=rec_cfg.charset,
        img_h=rec_cfg.img_h,
        img_w=rec_cfg.img_w,
        batch_size=cfg.dataset.batch_size,
        num_workers=cfg.dataset.num_workers,
        split_ratios=tuple(cfg.dataset.split_ratios),
        seed=seed,
        train_transform=train_transform,
    )

    # Model
    model = CRNNLightning(
        charset=rec_cfg.charset,
        img_h=rec_cfg.img_h,
        img_w=rec_cfg.img_w,
        hidden_size=rec_cfg.hidden_size,
        num_layers=rec_cfg.num_layers,
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
        scheduler=cfg.training.scheduler,
        epochs=cfg.training.epochs,
    )

    # Callbacks
    checkpoint_cb = ModelCheckpoint(
        dirpath=os.path.join(output_dir, "checkpoints"),
        filename="best-{epoch}-{val_exact_match:.4f}",
        monitor="val_exact_match",
        mode="max",
        save_top_k=1,
        save_last=True,
    )

    es_cfg = cfg.training.early_stopping
    early_stop_cb = EarlyStopping(
        monitor=es_cfg.metric,
        patience=es_cfg.patience,
        mode=es_cfg.mode,
    )

    # Trainer
    device_str = str(cfg.project.device)
    accelerator = "gpu" if device_str == "auto" and get_device("auto").type == "cuda" else "cpu"
    if device_str == "cpu":
        accelerator = "cpu"

    trainer = pl.Trainer(
        max_epochs=cfg.training.epochs,
        accelerator=accelerator,
        devices=1,
        callbacks=[checkpoint_cb, early_stop_cb],
        gradient_clip_val=cfg.training.gradient_clip,
        default_root_dir=output_dir,
        log_every_n_steps=10,
        deterministic="warn",
    )

    # Train
    logger.info("Starting training...")
    trainer.fit(model, dm)

    # Test
    logger.info("Running test...")
    trainer.test(model, dm, ckpt_path="best")

    logger.info(f"Training complete. Artifacts saved to {output_dir}")
    logger.info(f"Best checkpoint: {checkpoint_cb.best_model_path}")

    return checkpoint_cb.best_model_path


if __name__ == "__main__":
    train()
