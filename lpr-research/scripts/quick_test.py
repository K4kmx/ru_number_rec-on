"""Быстрая оценка обученной модели на нескольких примерах."""

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import torch
import random
from omegaconf import OmegaConf

from src.utils.config import load_config
from src.models.recognizer import CRNNLightning
from src.degradations.catalog import DegradationCatalog


def quick_test(checkpoint_path: str, num_samples: int = 10):
    """Быстрый тест модели на случайных примерах."""
    
    # Загрузка конфига
    cfg = load_config('configs/roboflow_ru.yaml')
    
    # Загрузка модели
    print(f"🧠 Загрузка модели: {checkpoint_path}")
    model = CRNNLightning.load_from_checkpoint(checkpoint_path)
    model.eval()
    
    # Загрузка тестовых данных
    import csv
    test_csv = Path(cfg.dataset.root) / 'test.csv'
    test_records = []
    with open(test_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        test_records = list(reader)
    
    # Случайная выборка
    samples = random.sample(test_records, min(num_samples, len(test_records)))
    
    img_h = cfg.model.recognizer.img_h
    img_w = cfg.model.recognizer.img_w
    
    print(f"\n📊 Тестирование на {len(samples)} примерах:\n")
    
    correct = 0
    for i, rec in enumerate(samples, 1):
        # Загрузка и обработка изображения
        img_path = Path(cfg.dataset.root) / rec['image_path']
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # GT crop
        x1, y1, x2, y2 = int(rec['x1']), int(rec['y1']), int(rec['x2']), int(rec['y2'])
        if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
            crop = img[y1:y2, x1:x2]
        else:
            crop = img
        
        # Предобработка
        crop = cv2.resize(crop, (img_w, img_h))
        crop = crop.astype('float32') / 255.0
        crop = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0)
        
        # Предсказание
        with torch.no_grad():
            log_probs = model(crop)
            pred_text = model._decode_predictions(log_probs)[0]
        
        gt_text = rec['plate_text']
        match = "✅" if pred_text == gt_text else "❌"
        if pred_text == gt_text:
            correct += 1
        
        print(f"{i:2d}. {match} GT: {gt_text:8s} | Pred: {pred_text:8s}")
    
    accuracy = correct / len(samples)
    print(f"\n📈 Accuracy: {correct}/{len(samples)} = {accuracy:.2%}")


def main():
    """Главная функция."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Быстрая оценка модели')
    parser.add_argument('--checkpoint', type=str, required=True, help='Путь к чекпоинту')
    parser.add_argument('--num-samples', type=int, default=10, help='Количество примеров')
    
    args = parser.parse_args()
    
    quick_test(args.checkpoint, args.num_samples)


if __name__ == "__main__":
    main()
