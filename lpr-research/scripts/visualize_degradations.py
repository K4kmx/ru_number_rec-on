"""Визуализация примеров с деградациями."""

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
import matplotlib.pyplot as plt
from omegaconf import OmegaConf

from src.degradations.catalog import DegradationCatalog


def visualize_degradations(image_path: str, output_dir: str):
    """Создание визуализации всех деградаций для одного изображения."""
    
    # Загрузка каталога
    catalog = DegradationCatalog(config_path='configs/degradations/catalog.yaml')
    
    # Загрузка изображения
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Получение всех деградаций
    groups = catalog.get_groups()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Создание визуализации для каждой группы
    for group_name, deg_names in groups.items():
        print(f"📊 Группа: {group_name}")
        
        n_degs = len(deg_names)
        n_levels = 3  # easy, medium, hard
        
        fig, axes = plt.subplots(n_degs, n_levels + 1, figsize=(15, 4 * n_degs))
        if n_degs == 1:
            axes = axes.reshape(1, -1)
        
        for i, deg_name in enumerate(deg_names):
            # Оригинал
            axes[i, 0].imshow(img)
            axes[i, 0].set_title(f'{deg_name}\nОригинал', fontsize=10)
            axes[i, 0].axis('off')
            
            # Каждый уровень
            for j, level in enumerate(['easy', 'medium', 'hard']):
                transform = catalog.build_single(deg_name, level)
                degraded = transform(image=img)['image']
                
                axes[i, j + 1].imshow(degraded)
                axes[i, j + 1].set_title(f'{level}', fontsize=10)
                axes[i, j + 1].axis('off')
        
        plt.tight_layout()
        save_path = output_path / f'degradations_{group_name}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Сохранено: {save_path}")


def main():
    """Главная функция."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Визуализация деградаций')
    parser.add_argument('--image', type=str, required=True, help='Путь к изображению')
    parser.add_argument('--output-dir', type=str, default='results/degradations_viz', help='Папка для визуализаций')
    
    args = parser.parse_args()
    
    print(f"🎨 Визуализация деградаций для: {args.image}")
    visualize_degradations(args.image, args.output_dir)
    print(f"\n✅ Готово! Визуализации сохранены в {args.output_dir}")


if __name__ == "__main__":
    main()
