"""Оценка обученной модели на тестовом наборе с деградациями."""

import sys
import os
from pathlib import Path
import json
import csv

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
import torch
from tqdm import tqdm
from omegaconf import OmegaConf

from src.utils.seed import set_seed, get_device
from src.utils.config import load_config
from src.utils.logging import setup_logger
from src.degradations.catalog import DegradationCatalog
from src.models.recognizer import CRNNLightning
from src.eval.metrics import compute_all_metrics


def evaluate_on_degradations(
    model: CRNNLightning,
    test_csv: str,
    data_dir: str,
    catalog: DegradationCatalog,
    device: str,
    img_h: int = 32,
    img_w: int = 128,
) -> dict:
    """Оценка модели на всех сценариях деградаций."""
    
    model.eval()
    model.to(device)
    
    # Загрузка тестовых данных
    test_records = []
    with open(test_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        test_records = list(reader)
    
    print(f"\n📊 Тестовый набор: {len(test_records)} изображений")
    
    # Получение всех тестовых сценариев
    scenarios = catalog.get_test_scenarios()
    
    results = {}
    
    for scenario_name, scenario_config in tqdm(scenarios.items(), desc="Сценарии"):
        preds = []
        targets = []
        
        for rec in tqdm(test_records, desc=f"  {scenario_name}", leave=False):
            # Загрузка изображения
            img_path = Path(data_dir) / rec['image_path']
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Применение деградации
            if scenario_config.get('degradations'):
                transform = catalog.build_composition(scenario_config['degradations'])
                img = transform(image=img)['image']
            
            # Вырезка области номера (GT bbox)
            x1, y1, x2, y2 = int(rec['x1']), int(rec['y1']), int(rec['x2']), int(rec['y2'])
            if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
                crop = img[y1:y2, x1:x2]
            else:
                crop = img
            
            # Предобработка для модели
            crop = cv2.resize(crop, (img_w, img_h))
            crop = crop.astype(np.float32) / 255.0
            crop = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]
            crop = crop.to(device)
            
            # Предсказание
            with torch.no_grad():
                log_probs = model(crop)  # [T, 1, C]
                pred_text = model._decode_predictions(log_probs)[0]
            
            preds.append(pred_text)
            targets.append(rec['plate_text'])
        
        # Вычисление метрик
        metrics = compute_all_metrics(preds, targets)
        results[scenario_name] = {
            'exact_match': metrics['exact_match'],
            'char_accuracy': metrics['char_accuracy'],
            'cer': metrics['cer'],
            'num_samples': len(preds),
        }
        
        print(f"  {scenario_name}: EM={metrics['exact_match']:.3f}, CharAcc={metrics['char_accuracy']:.3f}")
    
    return results


def main():
    """Главная функция оценки."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Оценка модели на деградациях')
    parser.add_argument('--checkpoint', type=str, required=True, help='Путь к чекпоинту модели')
    parser.add_argument('--config', type=str, default='configs/roboflow_ru.yaml', help='Конфиг')
    parser.add_argument('--output', type=str, default='results/eval_degradations.json', help='Файл результатов')
    
    args = parser.parse_args()
    
    print(f"🔧 Загрузка конфига: {args.config}")
    cfg = load_config(args.config)
    set_seed(cfg.project.seed)
    device = get_device(cfg.project.device)
    
    # Загрузка модели
    print(f"\n🧠 Загрузка модели из {args.checkpoint}")
    model = CRNNLightning.load_from_checkpoint(
        args.checkpoint,
        map_location=device
    )
    
    # Загрузка каталога деградаций
    print("\n🎨 Загрузка каталога деградаций...")
    deg_config = OmegaConf.load('configs/degradations/catalog.yaml')
    catalog = DegradationCatalog(config=deg_config)
    
    # Оценка
    test_csv = Path(cfg.dataset.root) / 'test.csv'
    results = evaluate_on_degradations(
        model=model,
        test_csv=str(test_csv),
        data_dir=cfg.dataset.root,
        catalog=catalog,
        device=device,
        img_h=cfg.model.recognizer.img_h,
        img_w=cfg.model.recognizer.img_w,
    )
    
    # Сохранение результатов
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Результаты сохранены в {output_path}")
    
    # Сводная статистика
    print("\n📈 Сводная статистика:")
    clean_em = results.get('clean', {}).get('exact_match', 0)
    print(f"   Clean (baseline): EM = {clean_em:.3f}")
    
    # Средние по уровням сложности
    easy_scores = [v['exact_match'] for k, v in results.items() if 'easy' in k]
    medium_scores = [v['exact_match'] for k, v in results.items() if 'medium' in k]
    hard_scores = [v['exact_match'] for k, v in results.items() if 'hard' in k]
    
    if easy_scores:
        print(f"   Easy degradations: EM = {np.mean(easy_scores):.3f}")
    if medium_scores:
        print(f"   Medium degradations: EM = {np.mean(medium_scores):.3f}")
    if hard_scores:
        print(f"   Hard degradations: EM = {np.mean(hard_scores):.3f}")


if __name__ == "__main__":
    main()
