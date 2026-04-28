"""Скрипт генерации отчёта: агрегация результатов, построение таблиц и графиков.

Usage:
    python scripts/report.py --results-dir results/
    python scripts/report.py --results-dir results/ --output-dir results/report/
"""

import sys
import os
import glob
import json
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import click
import pandas as pd

from src.utils import setup_logger
from src.eval.reporter import ReportGenerator


@click.command()
@click.option("--results-dir", default="results/", help="Корневая директория результатов")
@click.option("--output-dir", default=None, help="Директория для отчёта (default: results/report/)")
def report(results_dir, output_dir):
    """Генерация агрегированного отчёта из всех результатов экспериментов."""
    logger = setup_logger("report")

    if output_dir is None:
        output_dir = os.path.join(results_dir, "report")
    os.makedirs(output_dir, exist_ok=True)

    # Aggregate all results.csv / results.json from experiment subdirectories
    all_records = []
    search_pattern = os.path.join(results_dir, "**", "eval", "results.json")
    for json_path in glob.glob(search_pattern, recursive=True):
        logger.info(f"Loading: {json_path}")
        with open(json_path, "r", encoding="utf-8") as f:
            records = json.load(f)
        all_records.extend(records)

    # Also check top-level results
    top_json = os.path.join(results_dir, "results.json")
    if os.path.exists(top_json):
        with open(top_json, "r", encoding="utf-8") as f:
            records = json.load(f)
        all_records.extend(records)

    if not all_records:
        logger.warning("No results found. Run experiments first.")
        return

    # Deduplicate
    df = pd.DataFrame(all_records)
    df = df.drop_duplicates(subset=["experiment_id", "scenario", "seed"], keep="last")

    logger.info(f"Total records: {len(df)}")
    logger.info(f"Experiments: {df['experiment_id'].unique().tolist() if 'experiment_id' in df.columns else 'N/A'}")

    # Save aggregated CSV
    agg_csv = os.path.join(output_dir, "results.csv")
    df.to_csv(agg_csv, index=False)
    logger.info(f"Aggregated CSV: {agg_csv}")

    # Save aggregated JSON
    agg_json = os.path.join(output_dir, "results.json")
    df.to_json(agg_json, orient="records", indent=2)

    # Generate report
    reporter = ReportGenerator(output_dir)
    artifacts = reporter.generate_all()
    report_path = reporter.generate_markdown_report(artifacts)

    logger.info(f"\nReport generated!")
    logger.info(f"  Markdown: {report_path}")
    for name, path in artifacts.items():
        logger.info(f"  {name}: {path}")

    # Print summary to console
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    summary = reporter.generate_summary_table(df)
    print(summary.to_string())
    print("=" * 60)

    # Determine best recipe
    if "experiment_id" in df.columns and "exact_match" in df.columns:
        # Best on average across all degradations
        avg_by_exp = df.groupby("experiment_id")["exact_match"].mean().sort_values(ascending=False)
        print(f"\nBest recipe (avg exact_match): {avg_by_exp.index[0]} ({avg_by_exp.iloc[0]:.4f})")

        # Best on hard degradations
        hard_df = df[df["level"] == "hard"]
        if not hard_df.empty:
            avg_hard = hard_df.groupby("experiment_id")["exact_match"].mean().sort_values(ascending=False)
            print(f"Best on HARD degradations: {avg_hard.index[0]} ({avg_hard.iloc[0]:.4f})")

        # Best on clean
        clean_df = df[df["level"] == "clean"]
        if not clean_df.empty:
            avg_clean = clean_df.groupby("experiment_id")["exact_match"].mean().sort_values(ascending=False)
            print(f"Best on CLEAN: {avg_clean.index[0]} ({avg_clean.iloc[0]:.4f})")


if __name__ == "__main__":
    report()
