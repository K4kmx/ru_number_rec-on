"""Скачивание большого датасета RuCars с российскими номерами."""

import os
import urllib.request
import zipfile
from pathlib import Path
import shutil


def download_file(url, destination):
    """Скачивание файла с прогресс-баром."""
    print(f"📥 Скачивание: {url}")
    print(f"➡️  В: {destination}")
    
    def reporthook(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        print(f"\r   Прогресс: {percent}%", end='')
    
    urllib.request.urlretrieve(url, destination, reporthook)
    print()  # Новая строка после завершения


def download_rucars_dataset():
    """Скачивание датасета RuCars."""
    print("🚗 Скачивание датасета RuCars (российские номера)")
    print("=" * 60)
    
    data_dir = Path('data/rucars')
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # URL датасета (Google Drive link)
    # Это публичный датасет с Kaggle
    dataset_urls = [
        # Вариант 1: прямая ссылка на GitHub release
        "https://github.com/ria-com/nomeroff-net/releases/download/v3.3.0/dataset_ru_numberplate_800k.zip",
    ]
    
    zip_path = data_dir / "dataset.zip"
    
    for url in dataset_urls:
        try:
            download_file(url, zip_path)
            print("✅ Скачивание завершено!")
            
            # Распаковка
            print("📦 Распаковка...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(data_dir)
            
            print(f"✅ Датасет распакован в: {data_dir}")
            
            # Удаление zip
            zip_path.unlink()
            print("🗑️  Архив удален")
            
            return True
            
        except Exception as e:
            print(f"❌ Ошибка при скачивании с {url}: {e}")
            continue
    
    print("❌ Не удалось скачать датасет ни с одного источника")
    print("\n💡 Альтернативные варианты:")
    print("   1. Скачайте вручную с https://www.kaggle.com/")
    print("   2. Или используем текущий датасет с улучшенной конфигурацией")
    return False


def download_publaynet_synthetic():
    """Альтернатива: скачивание синтетического датасета."""
    print("\n🎨 Альтернатива: создадим синтетический датасет")
    print("=" * 60)
    
    # Для синтетического датасета нужно установить дополнительные пакеты
    print("📦 Для генерации синтетических номеров нужны пакеты:")
    print("   pip install pillow numpy")
    
    return False


if __name__ == "__main__":
    print("🔍 Поиск большого датасета для обучения...")
    
    if not download_rucars_dataset():
        print("\n⚠️  Не удалось скачать большой датасет")
        print("📊 Продолжим с текущим датасетом + улучшенной конфигурацией")
        print("   В текущем датасете 862 образца - этого может быть достаточно")
        print("   с правильными аугментациями")
