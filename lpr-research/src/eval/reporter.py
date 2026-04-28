"""Генератор отчётов: таблицы, графики, галерея ошибок, отчёт markdown."""

import json
from pathlib import Path
from typing import Dict, List, Any, Optional

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


class ReportGenerator:
    """Генерация визуальных отчётов из результатов экспериментов."""

    def __init__(self, results_dir: str, output_dir: Optional[str] = None):
        self.results_dir = Path(results_dir)
        self.output_dir = Path(output_dir or results_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_results(self) -> pd.DataFrame:
        """Загрузка результатов из CSV."""
        csv_path = self.results_dir / "results.csv"
        if csv_path.exists():
            return pd.read_csv(csv_path)
        json_path = self.results_dir / "results.json"
        if json_path.exists():
            with open(json_path, "r") as f:
                data = json.load(f)
            return pd.DataFrame(data)
        raise FileNotFoundError(f"No results found in {self.results_dir}")

    def plot_metric_by_degradation(
        self,
        df: pd.DataFrame,
        metric: str = "exact_match",
        save_name: str = "metric_by_degradation.png",
    ) -> Path:
        """Столбчатая диаграмма: значение метрики по типу деградации."""
        fig, ax = plt.subplots(figsize=(14, 6))

        if "degradation" in df.columns and metric in df.columns:
            pivot = df.groupby("degradation")[metric].mean().sort_values(ascending=False)
            pivot.plot(kind="bar", ax=ax, color=sns.color_palette("viridis", len(pivot)))
            ax.set_ylabel(metric)
            ax.set_title(f"{metric} by Degradation Type")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
            plt.tight_layout()

        path = self.output_dir / save_name
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_metric_by_level(
        self,
        df: pd.DataFrame,
        metric: str = "exact_match",
        save_name: str = "metric_by_level.png",
    ) -> Path:
        """Сгруппированная диаграмма: метрика по уровням деградации (easy/medium/hard)."""
        fig, ax = plt.subplots(figsize=(14, 6))

        if "degradation" in df.columns and "level" in df.columns and metric in df.columns:
            pivot = df.pivot_table(values=metric, index="degradation", columns="level", aggfunc="mean")
            # Переупорядочивание столбцов
            level_order = [l for l in ["easy", "medium", "hard"] if l in pivot.columns]
            pivot = pivot[level_order]
            pivot.plot(kind="bar", ax=ax)
            ax.set_ylabel(metric)
            ax.set_title(f"{metric} by Degradation Type and Level")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
            ax.legend(title="Level")
            plt.tight_layout()

        path = self.output_dir / save_name
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_ablation_comparison(
        self,
        df: pd.DataFrame,
        metric: str = "exact_match",
        save_name: str = "ablation_comparison.png",
    ) -> Path:
        """Диаграмма сравнения абляционных конфигураций."""
        fig, ax = plt.subplots(figsize=(10, 6))

        if "experiment_id" in df.columns and metric in df.columns:
            # Усреднение по деградациям для каждого эксперимента
            pivot = df.groupby("experiment_id")[metric].mean().sort_values(ascending=False)
            colors = sns.color_palette("Set2", len(pivot))
            pivot.plot(kind="bar", ax=ax, color=colors)
            ax.set_ylabel(metric)
            ax.set_title(f"Ablation Comparison: {metric}")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")

            # Добавление подписей значений
            for i, v in enumerate(pivot.values):
                ax.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

            plt.tight_layout()

        path = self.output_dir / save_name
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_quality_vs_degradation_level(
        self,
        df: pd.DataFrame,
        metric: str = "exact_match",
        save_name: str = "quality_vs_level.png",
    ) -> Path:
        """Линейный график: качество vs уровень деградации (агрегированный)."""
        fig, ax = plt.subplots(figsize=(10, 6))

        if "level" in df.columns and metric in df.columns:
            level_order = {"clean": 0, "easy": 1, "medium": 2, "hard": 3}
            df_copy = df.copy()
            df_copy["level_num"] = df_copy["level"].map(level_order)
            df_copy = df_copy.dropna(subset=["level_num"])

            if "experiment_id" in df_copy.columns:
                for exp_id, group in df_copy.groupby("experiment_id"):
                    agg = group.groupby("level_num")[metric].mean()
                    ax.plot(agg.index, agg.values, marker="o", label=exp_id)
            else:
                agg = df_copy.groupby("level_num")[metric].mean()
                ax.plot(agg.index, agg.values, marker="o")

            ax.set_xticks(list(level_order.values()))
            ax.set_xticklabels(list(level_order.keys()))
            ax.set_xlabel("Degradation Level")
            ax.set_ylabel(metric)
            ax.set_title(f"{metric} vs Degradation Level")
            ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
            plt.tight_layout()

        path = self.output_dir / save_name
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def generate_summary_table(self, df: pd.DataFrame) -> pd.DataFrame:
        """Генерация сводной таблицы со всеми метриками по экспериментам."""
        metrics_cols = [c for c in df.columns if c in [
            "exact_match", "char_accuracy", "cer", "mean_edit_distance",
            "detection_iou", "detection_recall_50"
        ]]
        if "experiment_id" in df.columns:
            summary = df.groupby("experiment_id")[metrics_cols].agg(["mean", "std"])
            summary.columns = ["_".join(col) for col in summary.columns]
            summary = summary.round(4)
        else:
            summary = df[metrics_cols].describe().round(4)

        csv_path = self.output_dir / "summary_table.csv"
        summary.to_csv(csv_path)
        return summary

    def generate_error_gallery(
        self,
        errors: List[Dict[str, Any]],
        max_samples: int = 50,
        save_name: str = "error_gallery.png",
    ) -> Path:
        """Генерация галереи ошибок: изображение + предсказание + GT."""
        import cv2

        n = min(len(errors), max_samples)
        if n == 0:
            return None

        cols = 5
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 2.5))
        if rows == 1:
            axes = [axes] if cols == 1 else axes
        axes = np.array(axes).flatten()

        for i in range(len(axes)):
            axes[i].axis("off")
            if i < n:
                err = errors[i]
                if "image" in err and err["image"] is not None:
                    img = err["image"]
                    if len(img.shape) == 3 and img.shape[2] == 3:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    axes[i].imshow(img, cmap="gray" if len(img.shape) == 2 else None)
                axes[i].set_title(f"P: {err.get('pred', '?')}\nGT: {err.get('gt', '?')}", fontsize=8)

        plt.tight_layout()
        path = self.output_dir / save_name
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def generate_all(self) -> Dict[str, Path]:
        """Генерация всех артефактов отчёта."""
        df = self.load_results()
        artifacts = {}

        artifacts["summary_table"] = self.output_dir / "summary_table.csv"
        self.generate_summary_table(df)

        artifacts["metric_by_degradation"] = self.plot_metric_by_degradation(df)
        artifacts["metric_by_level"] = self.plot_metric_by_level(df)
        artifacts["ablation_comparison"] = self.plot_ablation_comparison(df)
        artifacts["quality_vs_level"] = self.plot_quality_vs_degradation_level(df)

        return artifacts

    def generate_markdown_report(self, artifacts: Dict[str, Path] = None) -> Path:
        """Генерация REPORT.md со встроенными результатами."""
        if artifacts is None:
            artifacts = self.generate_all()

        df = self.load_results()
        summary = self.generate_summary_table(df)

        md = []
        md.append("# LPR Research — Experiment Report\n")
        md.append(f"Generated automatically.\n")

        md.append("## Summary Table\n")
        md.append(summary.to_markdown() if hasattr(summary, 'to_markdown') else summary.to_string())
        md.append("\n")

        md.append("## Visualizations\n")
        for name, path in artifacts.items():
            if path and Path(path).suffix == ".png":
                rel_path = Path(path).name
                md.append(f"### {name.replace('_', ' ').title()}\n")
                md.append(f"![{name}]({rel_path})\n")

        md.append("## Best Recipe\n")
        md.append("_(To be filled based on analysis of results above.)_\n")

        report_path = self.output_dir / "REPORT_GENERATED.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md))

        return report_path
