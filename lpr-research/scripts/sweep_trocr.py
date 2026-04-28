"""Скрипт sweep: запуск сетки абляционных экспериментов TrOCR.

Usage:
    python scripts/sweep_trocr.py --grid configs/grids/ablation_grid.yaml --config configs/train.yaml
    python scripts/sweep_trocr.py --grid configs/grids/ablation_grid.yaml --skip-train
    python scripts/sweep_trocr.py --grid configs/grids/ablation_grid.yaml --skip-eval
"""

import sys
import os
import subprocess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import click
from omegaconf import OmegaConf

from src.utils import setup_logger, load_config


@click.command()
@click.option("--grid", "grid_path", default="configs/grids/ablation_grid.yaml", help="Конфиг сетки")
@click.option("--config", "config_path", default="configs/train.yaml", help="Базовый конфиг")
@click.option("--skip-train", is_flag=True, help="Пропустить обучение (только eval)")
@click.option("--skip-eval", is_flag=True, help="Пропустить eval (только обучение)")
@click.option("--protocol", default="all", help="Протокол eval: clean|single|mixed|all")
def sweep(grid_path, config_path, skip_train, skip_eval, protocol):
    """Запуск ablation sweep по сетке экспериментов TrOCR."""
    logger = setup_logger("sweep")
    grid_cfg = load_config(grid_path)
    experiments = grid_cfg.experiments
    defaults = grid_cfg.get("defaults", {})

    logger.info(f"Loaded {len(experiments)} experiments from {grid_path}")

    seeds = defaults.get("training", {}).get("seeds", [42])
    epochs = defaults.get("training", {}).get("epochs", 15)
    eval_protocol = defaults.get("eval", {}).get("protocol", protocol)

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_script = os.path.join(project_root, "scripts", "train_trocr_research.py")
    eval_script = os.path.join(project_root, "scripts", "eval_trocr_research.py")

    total = len(experiments) * len(seeds)
    completed = 0
    failed = []

    for exp in experiments:
        exp_id = exp.id
        logger.info(f"\n{'='*60}")
        logger.info(f"Experiment: {exp_id} — {exp.get('description', '')}")
        logger.info(f"  pre={exp.get('pre', False)}  aug={exp.get('aug', False)}  post={exp.get('post', False)}")
        logger.info(f"{'='*60}")

        for seed in seeds:
            completed += 1
            logger.info(f"\n  [{completed}/{total}] Seed: {seed}")

            # Build overrides
            overrides = [
                f"project.seed={seed}",
                f"training.epochs={epochs}",
                f"preprocess.enabled={exp.get('pre', False)}",
                f"augmentation.enabled={exp.get('aug', False)}",
                f"postprocess.enabled={exp.get('post', False)}",
            ]

            # Learning rate / batch from defaults
            lr = defaults.get("training", {}).get("learning_rate", None)
            if lr:
                overrides.append(f"training.learning_rate={lr}")
            bs = defaults.get("training", {}).get("batch_size", None)
            if bs:
                overrides.append(f"training.batch_size={bs}")

            # Augmentation mode
            if exp.get("aug", False) and "aug_mode" in exp:
                overrides.append(f"augmentation.mode={exp.aug_mode}")

            # ── Train ──
            if not skip_train:
                train_cmd = [
                    sys.executable, train_script,
                    "--config", config_path,
                    "--experiment-id", exp_id,
                ]
                for ov in overrides:
                    train_cmd.extend(["--override", ov])

                logger.info(f"  CMD: {' '.join(train_cmd)}")
                result = subprocess.run(train_cmd, capture_output=False)
                if result.returncode != 0:
                    logger.error(f"  TRAIN FAILED: {exp_id} seed={seed}")
                    failed.append(f"train:{exp_id}:seed{seed}")
                    continue

            # ── Eval ──
            if not skip_eval:
                model_path = os.path.join("lpr-research", "results", exp_id, f"seed_{seed}", "best_model")

                # Fallback to pre-existing baseline model
                if not os.path.exists(model_path) and skip_train:
                    model_path = os.path.join("lpr-research", "results", "trocr", "best_model")
                    if not os.path.exists(model_path):
                        logger.error(f"  No model found for {exp_id} seed={seed}")
                        failed.append(f"eval:{exp_id}:seed{seed}:no_model")
                        continue

                eval_cmd = [
                    sys.executable, eval_script,
                    "--config", config_path,
                    "--experiment-id", exp_id,
                    "--model-path", model_path,
                    "--protocol", eval_protocol,
                ]
                for ov in overrides:
                    eval_cmd.extend(["--override", ov])

                logger.info(f"  CMD: {' '.join(eval_cmd)}")
                result = subprocess.run(eval_cmd, capture_output=False)
                if result.returncode != 0:
                    logger.error(f"  EVAL FAILED: {exp_id} seed={seed}")
                    failed.append(f"eval:{exp_id}:seed{seed}")

    # ── Summary ──
    logger.info(f"\n{'='*60}")
    logger.info(f"SWEEP COMPLETE: {total - len(failed)}/{total} succeeded")
    if failed:
        logger.error(f"FAILED: {failed}")
    logger.info(f"{'='*60}")

    # Автоматическая генерация отчёта
    if not skip_eval:
        logger.info("\nGenerating report...")
        report_cmd = [
            sys.executable,
            os.path.join(project_root, "scripts", "report.py"),
            "--results-dir", os.path.join("lpr-research", "results"),
        ]
        subprocess.run(report_cmd, capture_output=False)


if __name__ == "__main__":
    sweep()
