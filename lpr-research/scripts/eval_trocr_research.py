"""Скрипт оценки TrOCR: протокол деградаций, pre/post-обработка, сохранение результатов.

Usage:
    python scripts/eval_trocr_research.py --config configs/train.yaml --model-path results/baseline/seed_42/best_model
    python scripts/eval_trocr_research.py --config configs/train.yaml --model-path results/baseline/seed_42/best_model --protocol clean
    python scripts/eval_trocr_research.py --config configs/train.yaml --model-path results/baseline/seed_42/best_model --protocol single --experiment-id aug_only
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
import torch
from tqdm import tqdm
from omegaconf import OmegaConf
from rapidfuzz.distance import Levenshtein

from src.utils import set_seed, load_and_merge, save_config, setup_logger, ResultLogger, get_device
from src.degradations.catalog import load_catalog
from src.preprocess.methods import build_preprocessor
from src.postprocess.methods import build_postprocessor
from src.eval.metrics import compute_all_metrics
from src.models.trocr_wrapper import TrOCRWrapper


def load_test_records(csv_path: str, data_dir: str):
    """Загрузка тестовых записей из CSV."""
    records = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_path = os.path.join(data_dir, row["image_path"])
            if os.path.exists(img_path):
                records.append({
                    "image_path": img_path,
                    "plate_text": row["plate_text"],
                    "bbox": [int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])],
                })
    return records


@click.command()
@click.option("--config", "config_path", default="configs/train.yaml")
@click.option("--model-path", "model_path", default=None, help="Путь к fine-tuned модели")
@click.option("--override", "overrides", multiple=True)
@click.option("--experiment-id", default="baseline")
@click.option("--protocol", default="all", help="Протокол: clean|single|mixed|all")
@click.option("--output-dir", default=None, help="Директория для результатов")
def evaluate(config_path, model_path, overrides, experiment_id, protocol, output_dir):
    """Evaluate TrOCR under degradation protocol."""
    cfg = load_and_merge(config_path, list(overrides) if overrides else None)
    logger = setup_logger("eval", cfg.project.log_level)
    seed = cfg.project.seed
    set_seed(seed)

    if output_dir is None:
        output_dir = os.path.join(cfg.project.output_dir, experiment_id, f"seed_{seed}", "eval")
    os.makedirs(output_dir, exist_ok=True)
    save_config(cfg, os.path.join(output_dir, "eval_config.yaml"))

    # ── Model path resolution ──
    if model_path is None:
        model_path = os.path.join(cfg.project.output_dir, experiment_id, f"seed_{seed}", "best_model")
    if not os.path.exists(model_path):
        # Fallback to pre-trained baseline
        fallback = os.path.join(cfg.project.output_dir, "trocr", "best_model")
        if os.path.exists(fallback):
            model_path = fallback
            logger.warning(f"Model not found, falling back to: {model_path}")
        else:
            logger.error(f"Model not found: {model_path}")
            return

    # ── Build preprocessor / postprocessor ──
    preprocessor = build_preprocessor(cfg.preprocess)
    postprocessor = build_postprocessor(cfg.postprocess)

    if preprocessor:
        logger.info(f"Preprocessor: {[m['name'] for m in cfg.preprocess.methods]}")
    if postprocessor:
        logger.info(f"Postprocessor: {[m['name'] for m in cfg.postprocess.methods]}")

    # ── Load model ──
    gen_cfg = cfg.model.get("generation", {})
    wrapper = TrOCRWrapper(
        model_path=model_path,
        processor_name=cfg.model.name,
        device=str(get_device(str(cfg.project.device))),
        generation_kwargs={
            "max_new_tokens": cfg.model.get("max_length", 10) + 2,
            "num_beams": gen_cfg.get("num_beams", 4),
        },
        preprocessor=preprocessor,
        postprocessor=postprocessor,
    )
    logger.info(f"Model loaded from: {model_path}")

    # ── Degradation catalog + scenarios ──
    catalog_path = cfg.augmentation.get("catalog", "lpr-research/configs/degradations/catalog.yaml")
    catalog = load_catalog(catalog_path)
    scenarios = catalog.get_test_scenarios()

    # Filter by protocol
    if protocol != "all":
        if protocol == "clean":
            scenarios = {k: v for k, v in scenarios.items() if k == "clean"}
        elif protocol == "single":
            scenarios = {k: v for k, v in scenarios.items()
                         if k != "clean" and k.split("_")[-1] in ["easy", "medium", "hard"]}
        elif protocol == "mixed":
            scenarios = {k: v for k, v in scenarios.items()
                         if k not in ["clean"] and k.split("_")[-1] not in ["easy", "medium", "hard"]}

    logger.info(f"Protocol: {protocol} → {len(scenarios)} scenarios")

    # ── Load test data ──
    test_csv = cfg.dataset.test_csv
    data_dir = cfg.dataset.data_dir
    test_records = load_test_records(test_csv, data_dir)
    logger.info(f"Test set: {len(test_records)} samples")

    # ── Run evaluation ──
    # Clear stale results to avoid accumulation across re-runs
    for stale in ["results.csv", "results.json"]:
        stale_path = os.path.join(output_dir, stale)
        if os.path.exists(stale_path):
            os.remove(stale_path)
            logger.info(f"Cleared stale results: {stale_path}")
    result_logger = ResultLogger(output_dir)
    error_samples = []
    all_results = []

    for scenario_name, scenario_spec in tqdm(scenarios.items(), desc="Scenarios"):
        deg_specs = scenario_spec["degradations"]
        deg_transform = None
        if deg_specs:
            deg_transform = catalog.build_composition(deg_specs)

        # Determine level/name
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
        raw_preds_list = []

        for rec in test_records:
            # Load + crop
            img = cv2.imread(rec["image_path"])
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            x1, y1, x2, y2 = rec["bbox"]
            if x2 > x1 and y2 > y1:
                crop = img[y1:y2, x1:x2]
            else:
                crop = img

            # Skip extremely small crops
            if crop.shape[0] < 4 or crop.shape[1] < 4:
                continue

            # Apply degradation (with safety wrap)
            if deg_transform is not None:
                try:
                    crop = deg_transform(image=crop)["image"]
                except Exception as e:
                    # Skip sample if degradation fails (e.g. image too small)
                    continue

            # Ensure uint8
            if crop.dtype != np.uint8:
                crop = np.clip(crop, 0, 255).astype(np.uint8)

            # Predict (preprocessor + postprocessor applied inside wrapper)
            try:
                pred_text, raw_pred_text = wrapper.predict_image(crop, return_raw=True)
            except Exception as e:
                logger.warning(f"  predict_image failed for {rec['image_path']}: {e}")
                pred_text, raw_pred_text = "", ""
            gt_text = rec["plate_text"]

            preds_list.append(pred_text)
            targets_list.append(gt_text)
            raw_preds_list.append(raw_pred_text)

            # Collect error samples
            if pred_text != gt_text and len(error_samples) < 200:
                ed = Levenshtein.distance(pred_text, gt_text)
                error_samples.append({
                    "pred": pred_text,
                    "raw_pred": raw_pred_text,
                    "gt": gt_text,
                    "edit_distance": ed,
                    "degradation": scenario_name,
                    "image_path": rec["image_path"],
                    "image": cv2.resize(crop, (160, 40)) if crop.shape[0] > 0 and crop.shape[1] > 0 else None,
                })

        # Compute metrics
        metrics = compute_all_metrics(preds_list, targets_list)

        # post_changed_rate: % примеров где постпроцессор изменил строку
        if raw_preds_list and postprocessor is not None:
            post_changed = sum(1 for r, p in zip(raw_preds_list, preds_list) if r != p)
            metrics["post_changed_rate"] = post_changed / len(raw_preds_list) if raw_preds_list else 0.0
        else:
            metrics["post_changed_rate"] = None

        # Edit distance breakdown: распределение по числу ошибок
        ed_list = [Levenshtein.distance(p, t) for p, t in zip(preds_list, targets_list)]
        if ed_list:
            metrics["mean_edit_distance"] = float(np.mean(ed_list))
            metrics["ed_0_rate"] = sum(1 for e in ed_list if e == 0) / len(ed_list)
            metrics["ed_1_rate"] = sum(1 for e in ed_list if e == 1) / len(ed_list)
            metrics["ed_2_rate"] = sum(1 for e in ed_list if e == 2) / len(ed_list)
            metrics["ed_3plus_rate"] = sum(1 for e in ed_list if e >= 3) / len(ed_list)

        metrics.update({
            "experiment_id": experiment_id,
            "degradation": deg_name,
            "level": level,
            "scenario": scenario_name,
            "seed": seed,
            "model_path": model_path,
        })

        result_logger.log(metrics)
        all_results.append(metrics)

        logger.info(
            f"  {scenario_name}: EM={metrics['exact_match']:.4f} "
            f"CA={metrics['char_accuracy']:.4f} CER={metrics['cer']:.4f}"
        )

    # ── Save error gallery ──
    errors_path = os.path.join(output_dir, "errors.json")
    error_export = [{k: v for k, v in e.items() if k != "image"} for e in error_samples]
    with open(errors_path, "w", encoding="utf-8") as f:
        json.dump(error_export, f, indent=2, ensure_ascii=False)

    # Error gallery plot
    try:
        from src.eval.reporter import ReportGenerator
        reporter = ReportGenerator(output_dir)
        reporter.generate_error_gallery(error_samples, max_samples=50)
    except Exception as e:
        logger.warning(f"Error gallery generation failed (non-critical): {e}")

    # ── Summary ──
    import pandas as pd
    df = pd.DataFrame(all_results)
    summary_path = os.path.join(output_dir, "summary.csv")
    df.to_csv(summary_path, index=False)

    # Global edit distance analysis across ALL scenarios
    all_ed_data = {
        "experiment_id": experiment_id,
        "total_scenarios": len(all_results),
    }
    if "post_changed_rate" in df.columns and df["post_changed_rate"].notna().any():
        all_ed_data["post_changed_rate_mean"] = float(df["post_changed_rate"].mean())
        all_ed_data["post_changed_rate_nonzero_scenarios"] = int((df["post_changed_rate"] > 0).sum())
    if "mean_edit_distance" in df.columns:
        all_ed_data["mean_edit_distance"] = float(df["mean_edit_distance"].mean())
        all_ed_data["ed_0_rate_mean"] = float(df["ed_0_rate"].mean())
        all_ed_data["ed_1_rate_mean"] = float(df["ed_1_rate"].mean())
        all_ed_data["ed_2_rate_mean"] = float(df["ed_2_rate"].mean())
        all_ed_data["ed_3plus_rate_mean"] = float(df["ed_3plus_rate"].mean())
    with open(os.path.join(output_dir, "edit_distance_stats.json"), "w") as f:
        json.dump(all_ed_data, f, indent=2)

    # Print summary
    if not df.empty:
        print("\n" + "=" * 60)
        print(f"EVAL SUMMARY — {experiment_id}")
        print("=" * 60)
        for _, row in df.iterrows():
            print(f"  {row['scenario']:30s} EM={row['exact_match']:.4f}  CER={row['cer']:.4f}")
        print(f"\n  MEAN  EM={df['exact_match'].mean():.4f}  CER={df['cer'].mean():.4f}")
        if "post_changed_rate" in df.columns and df["post_changed_rate"].notna().any():
            pcr = df["post_changed_rate"].mean()
            print(f"  post_changed_rate (avg across scenarios) = {pcr:.4f} ({pcr*100:.1f}%)")
        if "mean_edit_distance" in df.columns:
            print(f"  Edit dist: mean={df['mean_edit_distance'].mean():.2f}  "
                  f"ED=0: {df['ed_0_rate'].mean()*100:.1f}%  "
                  f"ED=1: {df['ed_1_rate'].mean()*100:.1f}%  "
                  f"ED=2: {df['ed_2_rate'].mean()*100:.1f}%  "
                  f"ED≥3: {df['ed_3plus_rate'].mean()*100:.1f}%")
        print("=" * 60)

    logger.info(f"Evaluation complete. Results in {output_dir}")


if __name__ == "__main__":
    evaluate()
