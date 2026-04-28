"""Скрипт sweep: запуск сетки абляционных экспериментов.

Usage:
    python scripts/sweep.py --grid configs/grids/ablation_full.yaml --config configs/default.yaml
    python scripts/sweep.py --grid configs/grids/ablation_quick.yaml
"""

import sys
import os
import subprocess
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import click
from omegaconf import OmegaConf

from src.utils import setup_logger, load_config


@click.command()
@click.option("--grid", "grid_path", default="configs/grids/ablation_full.yaml", help="Конфиг сетки YAML")
@click.option("--config", "config_path", default="configs/default.yaml", help="Базовый конфиг")
@click.option("--skip-train", is_flag=True, help="Пропустить обучение, только eval")
@click.option("--skip-eval", is_flag=True, help="Пропустить eval, только обучение")
def sweep(grid_path, config_path, skip_train, skip_eval):
    """Запуск ablation sweep по сетке экспериментов."""
    logger = setup_logger("sweep")
    grid_cfg = load_config(grid_path)
    experiments = grid_cfg.experiments
    defaults = grid_cfg.get("defaults", {})

    logger.info(f"Loaded {len(experiments)} experiments from {grid_path}")

    seeds = defaults.get("training", {}).get("seeds", [42])
    epochs = defaults.get("training", {}).get("epochs", 50)

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    for exp in experiments:
        exp_id = exp.id
        logger.info(f"\n{'='*60}")
        logger.info(f"Experiment: {exp_id} — {exp.get('description', '')}")
        logger.info(f"{'='*60}")

        for seed in seeds:
            logger.info(f"  Seed: {seed}")

            # Build overrides
            overrides = [
                f"project.seed={seed}",
                f"training.epochs={epochs}",
                f"preprocess.enabled={exp.get('pre', False)}",
                f"augmentation.enabled={exp.get('aug', False)}",
                f"postprocess.enabled={exp.get('post', False)}",
                f"inference.use_gt_crop=true",  # Use GT crop for fair ablation
            ]
            if exp.get("aug", False) and "aug_mode" in exp:
                overrides.append(f"augmentation.mode={exp.aug_mode}")

            # ── Train ──
            if not skip_train:
                train_cmd = [
                    sys.executable, os.path.join(project_root, "scripts", "train.py"),
                    "--config", config_path,
                    "--experiment-id", exp_id,
                ]
                for ov in overrides:
                    train_cmd.extend(["--override", ov])

                logger.info(f"  Training: {' '.join(train_cmd)}")
                result = subprocess.run(train_cmd, capture_output=False)
                if result.returncode != 0:
                    logger.error(f"  Training failed for {exp_id} seed={seed}")
                    continue

            # ── Eval ──
            if not skip_eval:
                # Find best checkpoint
                ckpt_dir = os.path.join("results", exp_id, f"seed_{seed}", "checkpoints")
                ckpt_path = None
                if os.path.exists(ckpt_dir):
                    ckpts = [f for f in os.listdir(ckpt_dir) if f.startswith("best")]
                    if ckpts:
                        ckpt_path = os.path.join(ckpt_dir, ckpts[0])

                eval_cmd = [
                    sys.executable, os.path.join(project_root, "scripts", "eval.py"),
                    "--config", config_path,
                    "--experiment-id", exp_id,
                    "--protocol", "all",
                ]
                if ckpt_path:
                    eval_cmd.extend(["--checkpoint", ckpt_path])
                for ov in overrides:
                    eval_cmd.extend(["--override", ov])

                logger.info(f"  Evaluating: {' '.join(eval_cmd)}")
                result = subprocess.run(eval_cmd, capture_output=False)
                if result.returncode != 0:
                    logger.error(f"  Evaluation failed for {exp_id} seed={seed}")

    logger.info("\nSweep complete!")


if __name__ == "__main__":
    sweep()
