"""Утилиты логирования — CSV + JSON сводка, опциональный вывод в консоль."""

import csv
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, Optional


def setup_logger(name: str = "lpr", level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """Создание настроенного logger."""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


class ResultLogger:
    """Добавление результатов экспериментов в CSV и JSON файлы."""

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / "results.csv"
        self.json_path = self.output_dir / "results.json"
        self._results = []
        # Загрузка существующего JSON если есть
        if self.json_path.exists():
            with open(self.json_path, "r", encoding="utf-8") as f:
                self._results = json.load(f)

    def log(self, record: Dict[str, Any]) -> None:
        """Запись результата одного эксперимента."""
        record["timestamp"] = datetime.now().isoformat()
        self._results.append(record)
        self._write_csv(record)
        self._write_json()

    def _write_csv(self, record: Dict[str, Any]) -> None:
        """Добавление одной строки в CSV."""
        file_exists = self.csv_path.exists()
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=sorted(record.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(record)

    def _write_json(self) -> None:
        """Перезапись полного JSON результатов."""
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self._results, f, indent=2, ensure_ascii=False)

    def get_all(self):
        return list(self._results)
