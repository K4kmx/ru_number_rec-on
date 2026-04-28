"""Метрики оценки LPR."""

from typing import List, Dict, Tuple
from rapidfuzz.distance import Levenshtein
import numpy as np


def exact_match_accuracy(preds: List[str], targets: List[str]) -> float:
    """Точное совпадение строк (plate-level)."""
    if not targets:
        return 0.0
    return sum(1 for p, t in zip(preds, targets) if p == t) / len(targets)


def character_accuracy(preds: List[str], targets: List[str]) -> float:
    """Точность посимвольно (усреднённая по семплам)."""
    if not targets:
        return 0.0
    total_correct = 0
    total_chars = 0
    for p, t in zip(preds, targets):
        max_len = max(len(p), len(t))
        for i in range(max_len):
            total_chars += 1
            if i < len(p) and i < len(t) and p[i] == t[i]:
                total_correct += 1
    return total_correct / max(total_chars, 1)


def character_error_rate(preds: List[str], targets: List[str]) -> float:
    """Частота символьных ошибок (CER) = edit_distance / target_length."""
    if not targets:
        return 0.0
    total_dist = 0
    total_len = 0
    for p, t in zip(preds, targets):
        total_dist += Levenshtein.distance(p, t)
        total_len += len(t)
    return total_dist / max(total_len, 1)


def mean_edit_distance(preds: List[str], targets: List[str]) -> float:
    """Среднее нормализованное расстояние редактирования."""
    if not targets:
        return 0.0
    distances = []
    for p, t in zip(preds, targets):
        d = Levenshtein.distance(p, t)
        norm = d / max(len(t), 1)
        distances.append(norm)
    return np.mean(distances)


def detection_iou(pred_bboxes: List[List[int]], gt_bboxes: List[List[int]]) -> float:
    """Средний IoU между предсказанными и ground-truth bbox."""
    if not gt_bboxes:
        return 0.0
    ious = []
    for pred, gt in zip(pred_bboxes, gt_bboxes):
        iou = _compute_iou(pred, gt)
        ious.append(iou)
    return np.mean(ious) if ious else 0.0


def detection_recall(pred_bboxes: List[List[int]], gt_bboxes: List[List[int]], iou_threshold: float = 0.5) -> float:
    """Полнота детекции при заданном IoU threshold."""
    if not gt_bboxes:
        return 0.0
    hits = 0
    for pred, gt in zip(pred_bboxes, gt_bboxes):
        if _compute_iou(pred, gt) >= iou_threshold:
            hits += 1
    return hits / len(gt_bboxes)


def _compute_iou(box1: List[int], box2: List[int]) -> float:
    """Вычисление IoU между двумя bbox [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / max(union, 1e-8)


def compute_all_metrics(
    preds: List[str],
    targets: List[str],
    pred_bboxes: List[List[int]] = None,
    gt_bboxes: List[List[int]] = None,
) -> Dict[str, float]:
    """Вычисление всех метрик одновременно."""
    metrics = {
        "exact_match": exact_match_accuracy(preds, targets),
        "char_accuracy": character_accuracy(preds, targets),
        "cer": character_error_rate(preds, targets),
        "mean_edit_distance": mean_edit_distance(preds, targets),
        "num_samples": len(targets),
    }

    if pred_bboxes and gt_bboxes:
        metrics["detection_iou"] = detection_iou(pred_bboxes, gt_bboxes)
        metrics["detection_recall_50"] = detection_recall(pred_bboxes, gt_bboxes, 0.5)
        metrics["detection_recall_75"] = detection_recall(pred_bboxes, gt_bboxes, 0.75)

    return metrics
