"""CLI для подготовки датасета."""

import sys
import os
import click

# Allow running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.data.converters import CCPDConverter, CustomConverter
from src.data.synthetic import generate_synthetic_dataset


@click.command()
@click.option("--mode", type=click.Choice(["synthetic", "ccpd", "custom"]), default="synthetic",
              help="Режим датасета: synthetic (генерация), ccpd (конвертация), custom (конвертация)")
@click.option("--src-dir", type=str, default=None, help="Исходная директория датасета (для ccpd/custom)")
@click.option("--dst-dir", type=str, default="data/", help="Выходная директория")
@click.option("--num-samples", type=int, default=1000, help="Количество синтетических семплов")
@click.option("--plate-format", type=str, default="GENERIC", help="Формат номера: RU, EU, GENERIC")
@click.option("--seed", type=int, default=42, help="Random seed")
@click.option("--label-file", type=str, default="labels.csv", help="Файл разметки для custom режима")
@click.option("--ccpd-subsets", type=str, default="ccpd_base", help="CCPD подмножества через запятую")
def prepare_dataset(mode, src_dir, dst_dir, num_samples, plate_format, seed, label_file, ccpd_subsets):
    """Подготовка датасета в едином формате."""
    if mode == "synthetic":
        generate_synthetic_dataset(
            dst_dir=dst_dir,
            num_samples=num_samples,
            plate_format=plate_format,
            seed=seed,
        )
    elif mode == "ccpd":
        if src_dir is None:
            raise click.BadParameter("--src-dir required for ccpd mode")
        subsets = [s.strip() for s in ccpd_subsets.split(",")]
        converter = CCPDConverter(src_dir=src_dir, dst_dir=dst_dir, subsets=subsets)
        converter.convert()
    elif mode == "custom":
        if src_dir is None:
            raise click.BadParameter("--src-dir required for custom mode")
        converter = CustomConverter(src_dir=src_dir, dst_dir=dst_dir, label_file=label_file)
        converter.convert()

    print(f"Dataset prepared in {dst_dir}")


if __name__ == "__main__":
    prepare_dataset()
