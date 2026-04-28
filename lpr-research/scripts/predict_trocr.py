"""
Скрипт для распознавания текста с автомобильных номеров
с использованием обученной TrOCR модели

Использование:
    python predict_trocr.py --image path/to/plate.jpg
    python predict_trocr.py --image path/to/plate.jpg --model_path lpr-research/results/trocr/best_model
"""

import argparse
from pathlib import Path
from PIL import Image
import torch
from transformers import VisionEncoderDecoderModel, TrOCRProcessor


def predict_plate(image_path: str, model_path: str = "lpr-research/results/trocr/best_model") -> str:
    """
    Распознает текст номера на изображении
    
    Args:
        image_path: Путь к изображению номера
        model_path: Путь к обученной модели
        
    Returns:
        Распознанный текст номера
    """
    # Проверка существования файлов
    image_path = Path(image_path)
    model_path = Path(model_path)
    
    if not image_path.exists():
        raise FileNotFoundError(f"Изображение не найдено: {image_path}")
    
    if not model_path.exists():
        raise FileNotFoundError(f"Модель не найдена: {model_path}")
    
    print(f"Загрузка модели из {model_path}...")
    
    # Загрузка модели и процессора
    model = VisionEncoderDecoderModel.from_pretrained(str(model_path))
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    
    # Перемещение модели на GPU если доступен
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"Используется устройство: {device}")
    
    # Загрузка изображения
    print(f"Загрузка изображения: {image_path}")
    image = Image.open(image_path).convert("RGB")
    
    # Обработка изображения
    pixel_values = processor(image, return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device)
    
    # Генерация текста
    print("Распознавание номера...")
    with torch.no_grad():
        generated_ids = model.generate(pixel_values)
    
    # Декодирование
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    return text


def batch_predict(image_dir: str, model_path: str = "lpr-research/results/trocr/best_model") -> dict:
    """
    Распознает текст на всех изображениях в папке
    
    Args:
        image_dir: Путь к папке с изображениями
        model_path: Путь к обученной модели
        
    Returns:
        Словарь {имя_файла: распознанный_текст}
    """
    image_dir = Path(image_dir)
    
    if not image_dir.is_dir():
        raise NotADirectoryError(f"Папка не найдена: {image_dir}")
    
    # Поиск всех изображений
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(image_dir.glob(f"*{ext}"))
        image_files.extend(image_dir.glob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"Изображения не найдены в {image_dir}")
        return {}
    
    print(f"Найдено {len(image_files)} изображений")
    print("-" * 60)
    
    results = {}
    for i, img_path in enumerate(image_files, 1):
        try:
            text = predict_plate(str(img_path), model_path)
            results[img_path.name] = text
            print(f"[{i}/{len(image_files)}] {img_path.name}: {text}")
        except Exception as e:
            print(f"[{i}/{len(image_files)}] Ошибка обработки {img_path.name}: {e}")
            results[img_path.name] = f"ERROR: {e}"
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Распознавание российских автомобильных номеров с TrOCR"
    )
    parser.add_argument(
        "--image",
        type=str,
        help="Путь к изображению номера"
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        help="Путь к папке с изображениями (для batch обработки)"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="lpr-research/results/trocr/best_model",
        help="Путь к обученной модели (по умолчанию: lpr-research/results/trocr/best_model)"
    )
    
    args = parser.parse_args()
    
    if not args.image and not args.image_dir:
        parser.error("Укажите --image или --image_dir")
    
    if args.image and args.image_dir:
        parser.error("Укажите только один из параметров: --image или --image_dir")
    
    print("=" * 60)
    print("РАСПОЗНАВАНИЕ АВТОМОБИЛЬНЫХ НОМЕРОВ - TrOCR")
    print("=" * 60)
    
    try:
        if args.image:
            # Одно изображение
            text = predict_plate(args.image, args.model_path)
            print("\n" + "=" * 60)
            print(f"РЕЗУЛЬТАТ: {text}")
            print("=" * 60)
        else:
            # Batch обработка
            results = batch_predict(args.image_dir, args.model_path)
            
            print("\n" + "=" * 60)
            print(f"ОБРАБОТАНО: {len(results)} изображений")
            print("=" * 60)
            
            # Подсчет успешных
            successful = sum(1 for v in results.values() if not v.startswith("ERROR"))
            print(f"Успешно: {successful}/{len(results)} ({successful/len(results)*100:.1f}%)")
    
    except Exception as e:
        print(f"\n❌ ОШИБКА: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
