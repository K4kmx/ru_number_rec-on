"""Управление конфигурацией через OmegaConf."""

from pathlib import Path
from typing import Any, Dict, Optional, List
from omegaconf import OmegaConf, DictConfig


def load_config(path: str) -> DictConfig:
    """Загрузка YAML конфигурации."""
    return OmegaConf.load(path)


def merge_configs(*configs) -> DictConfig:
    """Объединение нескольких конфигов (более поздние переопределяют ранние)."""
    return OmegaConf.merge(*configs)


def load_and_merge(base_path: str, overrides: Optional[List[str]] = None) -> DictConfig:
    """Загрузка базового конфига и применение CLI переопределений.

    Args:
        base_path: Путь к базовому YAML конфигу.
        overrides: Список переопределений в формате dotlist, например ["training.epochs=10", "project.seed=123"].

    Returns:
        Объединённый DictConfig.
    """
    cfg = load_config(base_path)
    if overrides:
        cli_cfg = OmegaConf.from_dotlist(overrides)
        cfg = merge_configs(cfg, cli_cfg)
    return cfg


def save_config(cfg: DictConfig, path: str) -> None:
    """Сохранение конфига в YAML файл."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, path)


def config_to_dict(cfg: DictConfig) -> Dict[str, Any]:
    """Преобразование DictConfig в обычный dict."""
    return OmegaConf.to_container(cfg, resolve=True)


def pretty_print(cfg: DictConfig) -> str:
    """Возврат YAML-форматированной строки конфига."""
    return OmegaConf.to_yaml(cfg)
