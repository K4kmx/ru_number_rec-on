"""Генерация финального отчёта с результатами экспериментов."""

import sys
import os
from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def generate_report(results_file: str, output_dir: str):
    """Генерация финального отчёта."""
    
    # Загрузка результатов
    with open(results_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 1. Подготовка данных для визуализации
    data = []
    for scenario_name, metrics in results.items():
        # Определение типа и уровня
        if scenario_name == 'clean':
            deg_type = 'clean'
            level = 'clean'
        else:
            parts = scenario_name.rsplit('_', 1)
            if len(parts) == 2 and parts[1] in ['easy', 'medium', 'hard']:
                deg_type = parts[0]
                level = parts[1]
            else:
                deg_type = scenario_name
                level = 'mixed'
        
        data.append({
            'scenario': scenario_name,
            'type': deg_type,
            'level': level,
            'exact_match': metrics['exact_match'],
            'char_accuracy': metrics['char_accuracy'],
            'cer': metrics['cer'],
        })
    
    df = pd.DataFrame(data)
    
    # 2. График: Exact Match по типам деградаций
    plt.figure(figsize=(14, 6))
    
    # Фильтрация по уровням
    df_levels = df[df['level'].isin(['easy', 'medium', 'hard'])]
    
    if not df_levels.empty:
        pivot = df_levels.pivot_table(
            values='exact_match',
            index='type',
            columns='level',
            aggfunc='mean'
        )
        
        # Упорядочивание колонок
        level_order = ['easy', 'medium', 'hard']
        pivot = pivot[[col for col in level_order if col in pivot.columns]]
        
        pivot.plot(kind='bar', ax=plt.gca(), width=0.8)
        plt.title('Exact Match по типам деградаций и уровням сложности', fontsize=14)
        plt.xlabel('Тип деградации', fontsize=12)
        plt.ylabel('Exact Match', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.legend(title='Уровень', loc='upper right')
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(output_path / 'exact_match_by_degradation.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print("✅ График 1: exact_match_by_degradation.png")
    
    # 3. График: Character Accuracy vs уровень сложности
    plt.figure(figsize=(10, 6))
    
    level_order_map = {'clean': 0, 'easy': 1, 'medium': 2, 'hard': 3}
    df['level_num'] = df['level'].map(level_order_map)
    df_sorted = df[df['level_num'].notna()].sort_values('level_num')
    
    grouped = df_sorted.groupby('level').agg({
        'char_accuracy': ['mean', 'std'],
        'exact_match': ['mean', 'std']
    }).reset_index()
    
    x = range(len(grouped))
    
    plt.errorbar(x, grouped['char_accuracy']['mean'], 
                 yerr=grouped['char_accuracy']['std'],
                 marker='o', capsize=5, label='Character Accuracy', linewidth=2)
    plt.errorbar(x, grouped['exact_match']['mean'],
                 yerr=grouped['exact_match']['std'],
                 marker='s', capsize=5, label='Exact Match', linewidth=2)
    
    plt.xticks(x, grouped['level'])
    plt.xlabel('Уровень деградации', fontsize=12)
    plt.ylabel('Метрика', fontsize=12)
    plt.title('Качество распознавания vs уровень деградации', fontsize=14)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(output_path / 'quality_vs_degradation_level.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("✅ График 2: quality_vs_degradation_level.png")
    
    # 4. Топ-5 лучших и худших сценариев
    df_sorted_em = df.sort_values('exact_match', ascending=False)
    
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    top5 = df_sorted_em.head(10)
    plt.barh(range(len(top5)), top5['exact_match'], color='green', alpha=0.7)
    plt.yticks(range(len(top5)), top5['scenario'])
    plt.xlabel('Exact Match', fontsize=12)
    plt.title('Топ-10 лучших сценариев', fontsize=12)
    plt.grid(axis='x', alpha=0.3)
    
    plt.subplot(2, 1, 2)
    bottom5 = df_sorted_em.tail(10)
    plt.barh(range(len(bottom5)), bottom5['exact_match'], color='red', alpha=0.7)
    plt.yticks(range(len(bottom5)), bottom5['scenario'])
    plt.xlabel('Exact Match', fontsize=12)
    plt.title('Топ-10 худших сценариев', fontsize=12)
    plt.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path / 'best_worst_scenarios.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("✅ График 3: best_worst_scenarios.png")
    
    # 5. Генерация Markdown отчёта
    markdown = []
    markdown.append("# Отчёт о результатах распознавания номеров\n")
    markdown.append(f"## Дата: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n")
    
    markdown.append("## Сводная статистика\n")
    
    clean_results = df[df['scenario'] == 'clean'].iloc[0] if 'clean' in df['scenario'].values else None
    if clean_results is not None:
        markdown.append(f"**Baseline (clean images):**\n")
        markdown.append(f"- Exact Match: {clean_results['exact_match']:.3f}\n")
        markdown.append(f"- Character Accuracy: {clean_results['char_accuracy']:.3f}\n")
        markdown.append(f"- CER: {clean_results['cer']:.3f}\n\n")
    
    markdown.append("**По уровням деградации:**\n\n")
    for level in ['easy', 'medium', 'hard']:
        level_df = df[df['level'] == level]
        if not level_df.empty:
            em_mean = level_df['exact_match'].mean()
            em_std = level_df['exact_match'].std()
            ca_mean = level_df['char_accuracy'].mean()
            markdown.append(f"- **{level.capitalize()}**: EM = {em_mean:.3f} ± {em_std:.3f}, CharAcc = {ca_mean:.3f}\n")
    
    markdown.append("\n## Визуализации\n\n")
    markdown.append("### 1. Exact Match по типам деградаций\n")
    markdown.append("![Exact Match](exact_match_by_degradation.png)\n\n")
    markdown.append("### 2. Качество vs уровень деградации\n")
    markdown.append("![Quality vs Level](quality_vs_degradation_level.png)\n\n")
    markdown.append("### 3. Лучшие и худшие сценарии\n")
    markdown.append("![Best/Worst](best_worst_scenarios.png)\n\n")
    
    markdown.append("## Детальные результаты\n\n")
    markdown.append(df[['scenario', 'exact_match', 'char_accuracy', 'cer']].to_markdown(index=False))
    markdown.append("\n")
    
    # Сохранение markdown
    report_path = output_path / 'REPORT_FINAL.md'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.writelines(markdown)
    
    print(f"✅ Отчёт: {report_path}")
    
    # Сохранение CSV
    csv_path = output_path / 'results_detailed.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8')
    print(f"✅ CSV: {csv_path}")


def main():
    """Главная функция."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Генерация финального отчёта')
    parser.add_argument('--results', type=str, default='results/eval_degradations.json', help='Файл с результатами')
    parser.add_argument('--output-dir', type=str, default='results/report', help='Папка для отчёта')
    
    args = parser.parse_args()
    
    print(f"📊 Генерация отчёта из {args.results}")
    generate_report(args.results, args.output_dir)
    print(f"\n✅ Отчёт готов: {args.output_dir}")


if __name__ == "__main__":
    main()
