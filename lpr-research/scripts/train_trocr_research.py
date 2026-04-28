"""Скрипт обучения TrOCR с поддержкой deградаций, pre/post-обработки.

Usage:
    python scripts/train.py --config configs/train.yaml
    python scripts/train.py --config configs/train.yaml --override training.epochs=20
    python scripts/train.py --config configs/train.yaml --experiment-id aug_only --override augmentation.enabled=true
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import click
import torch
import numpy as np
from omegaconf import OmegaConf
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    GenerationConfig,
)

from src.utils import set_seed, load_and_merge, save_config, setup_logger, get_device
from src.degradations.catalog import load_catalog
from src.preprocess.methods import build_preprocessor
from src.data.trocr_dataset import TrOCRDataset
from src.eval.metrics import exact_match_accuracy, character_error_rate


def build_compute_metrics(processor):
    """Фабрика compute_metrics для Seq2SeqTrainer."""

    def compute_metrics(pred):
        labels_ids = pred.label_ids
        pred_ids = pred.predictions

        # Replace -100 с pad_token_id
        labels_ids[labels_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(labels_ids, skip_special_tokens=True)

        em = exact_match_accuracy(pred_str, label_str)
        cer = character_error_rate(pred_str, label_str)

        return {"exact_match": em, "cer": cer}

    return compute_metrics


@click.command()
@click.option("--config", "config_path", default="configs/train.yaml", help="Путь к конфигу YAML")
@click.option("--override", "overrides", multiple=True, help="Dotlist переопределения: key=value")
@click.option("--experiment-id", default="baseline", help="ID эксперимента для логирования")
def train(config_path: str, overrides: tuple, experiment_id: str):
    """Обучение TrOCR распознавателя номерных знаков."""
    # ── Config ──
    cfg = load_and_merge(config_path, list(overrides) if overrides else None)
    logger = setup_logger("train", cfg.project.log_level)
    logger.info(f"Experiment: {experiment_id}")
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    seed = cfg.project.seed
    set_seed(seed, deterministic=cfg.project.get("deterministic", True))

    # ── Output directory ──
    output_dir = os.path.join(cfg.project.output_dir, experiment_id, f"seed_{seed}")
    os.makedirs(output_dir, exist_ok=True)
    save_config(cfg, os.path.join(output_dir, "config.yaml"))

    # ── Processor ──
    processor = TrOCRProcessor.from_pretrained(cfg.model.name)

    # ── Augmentation (train-time degradations) ──
    train_transform = None
    if cfg.augmentation.get("enabled", False):
        catalog_path = cfg.augmentation.get("catalog", "lpr-research/configs/degradations/catalog.yaml")
        catalog = load_catalog(catalog_path)
        aug_mode = cfg.augmentation.get("mode", "medium")
        train_transform = catalog.build_augmentation_pipeline(mode=aug_mode, seed=seed)
        logger.info(f"Augmentation enabled: mode={aug_mode}")

    # ── Preprocessor — только для логирования, применяется на инференсе в TrOCRWrapper ──
    # При обучении предобработка НЕ применяется: цель аблации — тестировать
    # inference-time preprocessing против degraded images.
    if cfg.preprocess.get("enabled", False):
        logger.info(f"Preprocess enabled (inference-time): {[m['name'] for m in cfg.preprocess.get('methods', [])]}")

    # ── Datasets ──
    max_length = cfg.model.get("max_length", 10)
    data_dir = cfg.dataset.data_dir

    train_ds = TrOCRDataset(
        csv_path=cfg.dataset.train_csv,
        data_dir=data_dir,
        processor=processor,
        max_target_length=max_length,
        degradation_transform=train_transform,
        preprocessor=None,  # Предобработка НЕ применяется при обучении
    )
    val_ds = TrOCRDataset(
        csv_path=cfg.dataset.val_csv,
        data_dir=data_dir,
        processor=processor,
        max_target_length=max_length,
        degradation_transform=None,   # Без деградаций на валидации
        preprocessor=None,            # Предобработка только на инференсе
    )

    logger.info(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    # ── Model ──
    model = VisionEncoderDecoderModel.from_pretrained(cfg.model.name)

    # Configure model for text generation
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    gen_cfg = cfg.model.get("generation", {})
    model.generation_config = GenerationConfig(
        max_new_tokens=max_length + 2,
        num_beams=gen_cfg.get("num_beams", 4),
        early_stopping=gen_cfg.get("early_stopping", True),
        no_repeat_ngram_size=gen_cfg.get("no_repeat_ngram_size", 3),
        length_penalty=gen_cfg.get("length_penalty", 2.0),
        decoder_start_token_id=processor.tokenizer.cls_token_id,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.sep_token_id,
    )

    # ── Training arguments ──
    tcfg = cfg.training
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        predict_with_generate=True,
        eval_strategy=tcfg.get("eval_strategy", "epoch"),
        save_strategy=tcfg.get("save_strategy", "epoch"),
        per_device_train_batch_size=tcfg.batch_size,
        per_device_eval_batch_size=tcfg.get("eval_batch_size", tcfg.batch_size),
        num_train_epochs=tcfg.epochs,
        learning_rate=tcfg.learning_rate,
        warmup_steps=tcfg.get("warmup_steps", 100),
        weight_decay=tcfg.get("weight_decay", 0.0),
        fp16=tcfg.get("fp16", True) and torch.cuda.is_available(),
        gradient_accumulation_steps=tcfg.get("gradient_accumulation_steps", 1),
        save_total_limit=tcfg.get("save_total_limit", 2),
        logging_steps=tcfg.get("logging_steps", 10),
        load_best_model_at_end=True,
        metric_for_best_model=tcfg.get("metric_for_best_model", "exact_match"),
        greater_is_better=tcfg.get("greater_is_better", True),
        dataloader_num_workers=tcfg.get("dataloader_num_workers", 0),
        seed=seed,
        report_to="none",
    )

    # ── Trainer ──
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=build_compute_metrics(processor),
    )

    # ── Train ──
    logger.info("Starting training...")
    train_result = trainer.train()
    logger.info(f"Training metrics: {train_result.metrics}")

    # ── Save best model ──
    best_dir = os.path.join(output_dir, "best_model")
    trainer.save_model(best_dir)
    processor.save_pretrained(best_dir)
    logger.info(f"Best model saved to {best_dir}")

    # ── Evaluate on val ──
    eval_metrics = trainer.evaluate()
    logger.info(f"Final eval metrics: {eval_metrics}")

    # Save training summary
    import json
    summary = {
        "experiment_id": experiment_id,
        "seed": seed,
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    with open(os.path.join(output_dir, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Training complete. Artifacts saved to {output_dir}")
    return best_dir


if __name__ == "__main__":
    train()
