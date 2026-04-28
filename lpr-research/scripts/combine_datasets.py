"""Объединение старого датасета (Roboflow) с новым (обработанным через OCR)."""

import pandas as pd
from pathlib import Path

def main():
    """Объединение датасетов."""
    print("[INFO] Объединение датасетов...")
    
    # Пути
    old_data_dir = Path("c:/work/17.02/lpr-research/data/roboflow_lp")
    new_data_dir = Path("c:/work/17.02/lpr-research/data/new_dataset_processed")
    output_dir = Path("c:/work/17.02/lpr-research/data/combined")
    output_dir.mkdir(exist_ok=True)
    
    # Загрузка датасетов
    combined = {}
    
    for split in ['train', 'val', 'test']:
        dfs = []
        
        # Старый датасет (Roboflow)
        old_csv = old_data_dir / f"{split}.csv"
        if old_csv.exists():
            df_old = pd.read_csv(old_csv)
            # Проверка наличия необходимых колонок
            if 'image_path' in df_old.columns and 'plate_text' in df_old.columns:
                # Обновляем пути к изображениям - сохраняем полный путь от data/
                df_old['image_path'] = df_old['image_path'].apply(
                    lambda x: str(Path("roboflow_lp") / x) if not str(x).startswith('roboflow_lp') else x
                )
                dfs.append(df_old)
                print(f"[OK] {split} - Roboflow: {len(df_old)} изображений")
        
        # Новый датасет (обработанный)
        new_csv = new_data_dir / f"{split}.csv"
        if new_csv.exists():
            df_new = pd.read_csv(new_csv)
            if len(df_new) > 0:
                # Обновляем пути от data/
                df_new['image_path'] = df_new['image_path'].apply(
                    lambda x: str(Path("new_dataset_processed") / Path(x))
                )
                dfs.append(df_new)
                print(f"[OK] {split} - Новый (OCR): {len(df_new)} изображений")
        
        # Объединение
        if dfs:
            combined[split] = pd.concat(dfs, ignore_index=True)
            
            # Сохранение
            output_csv = output_dir / f"{split}.csv"
            combined[split].to_csv(output_csv, index=False)
            
            print(f"[COMBINED] {split}: {len(combined[split])} изображений")
            print(f"  Сохранено: {output_csv}\n")
    
    # Итоговая статистика
    print("=" * 60)
    print("[ИТОГОВАЯ СТАТИСТИКА]")
    for split, df in combined.items():
        print(f"\n{split.upper()}:")
        print(f"  Всего: {len(df)}")
        if 'source' in df.columns:
            print(f"  Roboflow: {(df['source'] == 'roboflow').sum()}")
            print(f"  OCR: {(df['source'] == 'ocr_generated').sum()}")
        print(f"  Уникальных номеров: {df['plate_text'].nunique()}")
        print(f"  Средняя длина номера: {df['plate_text'].str.len().mean():.1f}")
    
    total = sum(len(df) for df in combined.values())
    print(f"\n[ИТОГО] {total} изображений в объединенном датасете")
    print(f"[ГОТОВО] Датасет сохранен в: {output_dir}/")

if __name__ == "__main__":
    main()
