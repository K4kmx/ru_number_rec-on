"""Методы постобработки распознанного текста в режиме инференса."""

import re
from typing import Dict, List, Optional, Callable
from omegaconf import DictConfig


class Postprocessor:
    """Цепочка операций постобработки, применяемых к распознанному тексту."""

    def __init__(self, methods: List[Callable]):
        self.methods = methods

    def __call__(self, text: str) -> str:
        for method in self.methods:
            text = method(text)
        return text


def charset_filter(text: str, charset: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ") -> str:
    """Удаление символов, не входящих в разрешённый charset."""
    return "".join(c for c in text.upper() if c in charset)


def format_regex(text: str, patterns: List[str] = None) -> str:
    """Проверка текста на соответствие форматным паттернам. Возврат текста при совпадении, иначе возврат как есть."""
    if not patterns:
        return text
    for pattern in patterns:
        if re.match(pattern, text):
            return text
    # Нет совпадения — вернуть оригинал (можно также попытаться коррекцию)
    return text


def confusable_map(text: str, mapping: Dict[str, str] = None, direction: str = "digit_to_letter") -> str:
    """Отображение путающихся символов.

    direction:
        "digit_to_letter": замена 0->O, 1->I и т.д. на позициях букв
        "letter_to_digit": замена O->0, I->1 и т.д. на позициях цифр
    """
    if not mapping:
        mapping = {"0": "O", "1": "I", "8": "B", "5": "S", "2": "Z"}

    # Простая глобальная замена на основе mapping
    result = list(text)
    for i, c in enumerate(result):
        if c in mapping:
            result[i] = mapping[c]
    return "".join(result)


def upper_strip(text: str) -> str:
    """Приведение к верхнему регистру и удаление пробелов."""
    return text.upper().strip()


def remove_spaces(text: str) -> str:
    """Удаление всех пробелов и распространённых разделителей."""
    return re.sub(r"[\s\-_.]", "", text)


# ── Реестр ──
POSTPROCESS_REGISTRY = {
    "charset_filter": charset_filter,
    "format_regex": format_regex,
    "confusable_map": confusable_map,
    "upper_strip": upper_strip,
    "remove_spaces": remove_spaces,
}


def build_postprocessor(cfg: DictConfig) -> Optional[Postprocessor]:
    """Создание postprocessor из конфига."""
    if not cfg.get("enabled", False):
        return None

    methods = []
    for method_cfg in cfg.get("methods", []):
        name = method_cfg["name"]
        if name not in POSTPROCESS_REGISTRY:
            raise ValueError(f"Unknown postprocess method: {name}. Available: {list(POSTPROCESS_REGISTRY.keys())}")

        func = POSTPROCESS_REGISTRY[name]
        params = {k: v for k, v in method_cfg.items() if k != "name"}

        import functools
        methods.append(functools.partial(func, **params))

    return Postprocessor(methods) if methods else None
