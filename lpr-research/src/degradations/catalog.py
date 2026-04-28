"""Загрузчик каталога деградаций и компоновщик.

Строит albumentations пайплайны из YAML конфига каталога.
"""

from pathlib import Path
from typing import Dict, List, Optional, Any
import random

import albumentations as A
from omegaconf import DictConfig, OmegaConf

from .transforms import build_degradation, DEGRADATION_REGISTRY


class DegradationCatalog:
    """Управляет полным каталогом деградаций из YAML конфига."""

    def __init__(self, config: DictConfig):
        self.catalog = config.catalog
        self.test_protocol = config.get("test_protocol", {})
        self._validate()

    def _validate(self):
        """Проверка зарегистрированности всех имён деградаций."""
        for name in self.catalog:
            if name not in DEGRADATION_REGISTRY:
                raise ValueError(f"Degradation '{name}' not found in registry. "
                                 f"Available: {list(DEGRADATION_REGISTRY.keys())}")

    def get_degradation_names(self) -> List[str]:
        return list(self.catalog.keys())

    def get_groups(self) -> Dict[str, List[str]]:
        """Возврат имён деградаций, сгруппированных по категориям."""
        groups = {}
        for name, spec in self.catalog.items():
            g = spec.group
            groups.setdefault(g, []).append(name)
        return groups

    def get_levels(self, name: str) -> Dict[str, Dict]:
        """Возврат {easy: {params}, medium: {params}, hard: {params}} для деградации."""
        return OmegaConf.to_container(self.catalog[name].levels, resolve=True)

    def build_single(self, name: str, level: str, p: float = 1.0) -> A.ImageOnlyTransform:
        """Построение одной деградации на заданном уровне."""
        levels = self.get_levels(name)
        if level not in levels:
            raise ValueError(f"Level '{level}' not found for '{name}'. Available: {list(levels.keys())}")
        params = levels[level]
        return build_degradation(name, params, p=p)

    def build_composition(self, specs: List[Dict[str, Any]], p: float = 1.0) -> A.Compose:
        """Построение составного трансформа из списка {name, level} словарей."""
        transforms = []
        for spec in specs:
            t = self.build_single(spec["name"], spec["level"])
            transforms.append(t)
        return A.Compose(transforms)

    def build_augmentation_pipeline(self, mode: str = "full", seed: int = 42) -> A.Compose:
        """Построение пайплайна аугментаций для обучения с использованием деградаций.

        Args:
            mode: "light" (только easy), "medium" (easy+medium), "full" (все уровни)
            seed: Random seed для воспроизводимости
        """
        rng = random.Random(seed)
        transforms = []

        level_map = {
            "light": ["easy"],
            "medium": ["easy", "medium"],
            "full": ["easy", "medium", "hard"],
        }
        allowed_levels = level_map.get(mode, ["easy", "medium", "hard"])

        for name, spec in self.catalog.items():
            prob = float(spec.get("probability", 0.5))
            levels = self.get_levels(name)

            # Выбор случайного уровня из разрешённых
            available = [l for l in allowed_levels if l in levels]
            if not available:
                continue
            level = rng.choice(available)
            params = levels[level]

            transforms.append(build_degradation(name, params, p=prob))

        return A.Compose(transforms)

    def get_test_scenarios(self) -> Dict[str, Any]:
        """Возврат сценариев тестового протокола."""
        scenarios = {}

        # Чистое изображение
        scenarios["clean"] = {"degradations": [], "description": "Без деградаций"}

        # Отдельные деградации на каждом уровне
        for name in self.catalog:
            for level in ["easy", "medium", "hard"]:
                levels = self.get_levels(name)
                if level in levels:
                    key = f"{name}_{level}"
                    scenarios[key] = {
                        "degradations": [{"name": name, "level": level}],
                        "description": f"{name} at {level} level",
                    }

        # Смешанные композиции из конфига
        if "mixed" in self.test_protocol:
            for comp in self.test_protocol.mixed.get("compositions", []):
                comp_dict = OmegaConf.to_container(comp, resolve=True)
                scenarios[comp_dict["name"]] = {
                    "degradations": comp_dict["degradations"],
                    "description": f"Mixed: {comp_dict['name']}",
                }

        return scenarios


def load_catalog(config_path: str) -> DegradationCatalog:
    """Загрузка каталога деградаций из YAML файла."""
    cfg = OmegaConf.load(config_path)
    return DegradationCatalog(cfg)
