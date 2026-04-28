"""Скрипт оценки: запуск пайплайна на тестовом наборе с протоколом деградаций.

Usage:
    python scripts/eval.py --config configs/default.yaml --checkpoint results/baseline/seed_42/checkpoints/best.ckpt
    python scripts/eval.py --config configs/default.yaml --checkpoint best.ckpt --protocol all
"""

import sys
import os
import csv
import json
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import click
import cv2
import numpy as np
from tqdm import tqdm
from omegaconf import OmegaConf

from src.utils import set_seed, load_and_merge, setup_logger, ResultLogger, get_device
from src.data.dataset import LPRDataset
from src.degradations.catalog import load_catalog
from src.eval.metrics import compute_all_metrics
from src.models.pipeline import build_pipeline


@click.command()
@click.option("--config", "config_path", default="configs/default.yaml")
@click.option("--checkpoint", "checkpoint_path", default=None, help="Recognizer checkpoint path")
@click.option("--override", "overrides", multiple=True)
@click.option("--experiment-id", default="baseline")
@click.option("--protocol", default="all", help="Test protocol: clean|single|mixed|all")
@click.option("--output-dir", default=None, help="Override output directory")
def evaluate(config_path, checkpoint_path, overrides, experiment_id, protocol, output_dir):
    """Evaluate LPR pipeline under degradation protocol."""
    cfg = load_and_merge(config_path, list(overrides) if overrides else None)
    logger = setup_logger("eval", cfg.project.log_level)
    seed = cfg.project.seed
    set_seed(seed)

    if output_dir is None:
        output_dir = os.path.join(cfg.project.output_dir, experiment_id, f"seed_{seed}", "eval")
    os.makedirs(output_dir, exist_ok=True)

    device = str(get_device(str(cfg.project.device)))

    # Load degradation catalog
    catalog = load_catalog("configs/degradations/catalog.yaml")
    scenarios = catalog.get_test_scenarios()

    # Filter scenarios by protocol
    if protocol != "all":
        if protocol == "clean":
            scenarios = {k: v for k, v in scenarios.items() if k == "clean"}
        elif protocol == "single":
            scenarios = {k: v for k, v in scenarios.items() if k != "clean" and "_" in k and k.split("_")[-1] in ["easy", "medium", "hard"]}
        elif protocol == "mixed":
            scenarios = {k: v for k, v in scenarios.items() if k not in ["clean"] and k.split("_")[-1] not in ["easy", "medium", "hard"]}

    # Build pipeline
    pipeline = build_pipeline(cfg, checkpoint_path=checkpoint_path, device=device)

    # Load test data
    data_dir = cfg.dataset.root
    test_csv = os.path.join(data_dir, "test.csv")
    if not os.path.exists(test_csv):
        # Use annotations.csv and split
        from src.data.dataset import LPRDataModule
        dm = LPRDataModule(
            data_dir=data_dir,
            csv_path=os.path.join(data_dir, "annotations.csv"),
            seed=seed,
            split_ratios=tuple(cfg.dataset.split_ratios),
        )
        dm.setup()
        test_csv = os.path.join(data_dir, "test.csv")

    # Load test records
    test_records = []
    with open(test_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            test_records.append(row)

    logger.info(f"Test set: {len(test_records)} samples")
    logger.info(f"Scenarios: {len(scenarios)}")

    result_logger = ResultLogger(output_dir)
    error_samples = []

    for scenario_name, scenario_spec in tqdm(scenarios.items(), desc="Scenarios"):
        # Build degradation transform for this scenario
        deg_specs = scenario_spec["degradations"]
        if deg_specs:
            deg_transform = catalog.build_composition(deg_specs)
        else:
            deg_transform = None

        # Determine level
        if deg_specs and len(deg_specs) == 1:
            level = deg_specs[0].get("level", "unknown")
            deg_name = deg_specs[0]["name"]
        elif deg_specs:
            level = "mixed"
            deg_name = scenario_name
        else:
            level = "clean"
            deg_name = "none"

        preds_list = []
        targets_list = []
        pred_bboxes = []
        gt_bboxes = []

        for rec in test_records:
            img_path = os.path.join(data_dir, rec["image_path"])
            img = cv2.imread(img_path)
            if img is None:
                continue

            gt_text = rec["plate_text"]
            gt_bbox = [int(rec["x1"]), int(rec["y1"]), int(rec["x2"]), int(rec["y2"])]

            # Apply degradation
            if deg_transform is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_rgb = deg_transform(image=img_rgb)["image"]
                img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

            # Run pipeline
            results = pipeline.predict(img, gt_bbox=gt_bbox)

            if results:
                pred_text = results[0]["text"]
                pred_bbox = results[0]["bbox"]
            else:
                pred_text = ""
                pred_bbox = [0, 0, 0, 0]

            preds_list.append(pred_text)
            targets_list.append(gt_text)
            pred_bboxes.append(pred_bbox)
            gt_bboxes.append(gt_bbox)

            # Collect errors for gallery
            if pred_text != gt_text and len(error_samples) < 100:
                error_samples.append({
                    "pred": pred_text,
                    "gt": gt_text,
                    "degradation": scenario_name,
                    "image_path": img_path,
                    "image": cv2.resize(img[gt_bbox[1]:gt_bbox[3], gt_bbox[0]:gt_bbox[2]], (128, 32))
                    if gt_bbox[0] >= 0 else None,
                })

        # Compute metrics
        metrics = compute_all_metrics(preds_list, targets_list, pred_bboxes, gt_bboxes)
        metrics["experiment_id"] = experiment_id
        metrics["degradation"] = deg_name
        metrics["level"] = level
        metrics["scenario"] = scenario_name
        metrics["seed"] = seed

        result_logger.log(metrics)
        logger.info(f"  {scenario_name}: EM={metrics['exact_match']:.4f} CA={metrics['char_accuracy']:.4f} CER={metrics['cer']:.4f}")

    # Save errors
    errors_path = os.path.join(output_dir, "errors.json")
    error_export = [{k: v for k, v in e.items() if k != "image"} for e in error_samples]
    with open(errors_path, "w", encoding="utf-8") as f:
        json.dump(error_export, f, indent=2, ensure_ascii=False)

    # Generate error gallery
    from src.eval.reporter import ReportGenerator
    reporter = ReportGenerator(output_dir)
    reporter.generate_error_gallery(error_samples)

    logger.info(f"Evaluation complete. Results saved to {output_dir}")


if __name__ == "__main__":
    evaluate()
