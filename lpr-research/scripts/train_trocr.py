"""Fine-tuning TrOCR для распознавания автомобильных номеров."""

import sys
from pathlib import Path
import csv
from typing import Dict, List
import numpy as np
from PIL import Image
import cv2

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
from torch.utils.data import Dataset
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    default_data_collator,
)
import evaluate


class LPRTrOCRDataset(Dataset):
    """Dataset для TrOCR с автомобильными номерами."""
    
    def __init__(
        self,
        csv_path: str,
        data_dir: Path,
        processor: TrOCRProcessor,
        max_target_length: int = 10,
    ):
        self.data_dir = data_dir
        self.processor = processor
        self.max_target_length = max_target_length
        self.records = self._load_csv(csv_path)
        
    def _load_csv(self, csv_path: str) -> List[Dict]:
        """Загрузка CSV с путями к изображениям и метками."""
        records = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Полный путь к изображению
                img_path = self.data_dir / row["image_path"]
                if img_path.exists():
                    records.append({
                        "image_path": str(img_path),
                        "text": row["plate_text"],
                        "bbox": [int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])],
                    })
        return records
    
    def __len__(self):
        return len(self.records)
    
    def __getitem__(self, idx):
        rec = self.records[idx]
        
        # Загрузка и обрезка изображения по bbox
        image = cv2.imread(rec["image_path"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        x1, y1, x2, y2 = rec["bbox"]
        if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
            image = image[y1:y2, x1:x2]
        
        # Конвертация в PIL
        image = Image.fromarray(image)
        
        # Обработка изображения через processor
        pixel_values = self.processor(image, return_tensors="pt").pixel_values
        
        # Кодирование текста
        labels = self.processor.tokenizer(
            rec["text"],
            padding="max_length",
            max_length=self.max_target_length,
            truncation=True,
        ).input_ids
        
        # Замена padding token на -100 (игнорируется в loss)
        labels = [label if label != self.processor.tokenizer.pad_token_id else -100 for label in labels]
        
        encoding = {
            "pixel_values": pixel_values.squeeze(),
            "labels": torch.tensor(labels),
        }
        
        return encoding


def compute_metrics(pred):
    """Вычисление метрик: CER и exact match."""
    cer_metric = evaluate.load("cer")
    
    labels_ids = pred.label_ids
    pred_ids = pred.predictions
    
    # Декодирование предсказаний и меток
    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
    labels_ids[labels_ids == -100] = processor.tokenizer.pad_token_id
    label_str = processor.batch_decode(labels_ids, skip_special_tokens=True)
    
    # CER
    cer = cer_metric.compute(predictions=pred_str, references=label_str)
    
    # Exact Match
    exact_match = sum(1 for p, l in zip(pred_str, label_str) if p.strip() == l.strip()) / len(pred_str)
    
    return {
        "cer": cer,
        "exact_match": exact_match,
    }


def main():
    print("=" * 60)
    print("[FINE-TUNING TrOCR]")
    print("=" * 60)
    
    # Инициализация processor и модели
    model_name = "microsoft/trocr-base-handwritten"
    print(f"\n[ЗАГРУЗКА МОДЕЛИ]")
    print(f"  Базовая модель: {model_name}")
    
    global processor  # Для use в compute_metrics
    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    
    # Настройка модели для генерации (новый API)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    
    # Настройка generation_config
    from transformers import GenerationConfig
    model.generation_config = GenerationConfig(
        max_length=10,
        early_stopping=True,
        no_repeat_ngram_size=3,
        length_penalty=2.0,
        num_beams=4,
        decoder_start_token_id=processor.tokenizer.cls_token_id,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.sep_token_id,
    )
    
    print(f"  Vocab size: {model.config.decoder.vocab_size}")
    print(f"  Max length: {model.generation_config.max_length}")
    
    # Загрузка датасетов
    data_dir = Path("lpr-research/data/roboflow_lp")  # Базовая директория для roboflow_lp
    
    train_dataset = LPRTrOCRDataset(
        csv_path="lpr-research/data/roboflow_lp/train.csv",
        data_dir=data_dir,
        processor=processor,
        max_target_length=10,
    )
    
    val_dataset = LPRTrOCRDataset(
        csv_path="lpr-research/data/roboflow_lp/val.csv",
        data_dir=data_dir,
        processor=processor,
        max_target_length=10,
    )
    
    test_dataset = LPRTrOCRDataset(
        csv_path="lpr-research/data/roboflow_lp/test.csv",
        data_dir=data_dir,
        processor=processor,
        max_target_length=10,
    )
    
    print(f"\n[СТАТИСТИКА ДАТАСЕТА]")
    print(f"  Train: {len(train_dataset)} изображений")
    print(f"  Val: {len(val_dataset)} изображений")
    print(f"  Test: {len(test_dataset)} изображений")
    print(f"  Всего: {len(train_dataset) + len(val_dataset) + len(test_dataset)}")
    
    # Training arguments с явным указанием GPU
    training_args = Seq2SeqTrainingArguments(
        output_dir="lpr-research/results/trocr",
        per_device_train_batch_size=8,  # Оптимально для GPU с seq2seq
        per_device_eval_batch_size=8,
        predict_with_generate=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=10,
        num_train_epochs=15,  # Уменьшено для скорости
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="exact_match",
        greater_is_better=True,
        learning_rate=5e-5,
        warmup_steps=100,
        fp16=True,  # Mixed precision для GPU
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )
    
    # Проверка доступности GPU
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[УСТРОЙСТВО]")
    print(f"  PyTorch CUDA доступна: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"  Используемое устройство: {device}")
    
    # Перемещение модели на GPU явно
    if torch.cuda.is_available():
        model = model.to("cuda")
    
    print(f"\n[ПАРАМЕТРЫ ОБУЧЕНИЯ]")
    print(f"  Epochs: {training_args.num_train_epochs}")
    print(f"  Batch size: {training_args.per_device_train_batch_size}")
    print(f"  Learning rate: {training_args.learning_rate}")
    print(f"  Mixed precision (FP16): {training_args.fp16}")
    
    # Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
    )
    
    print("\n[НАЧАЛО ОБУЧЕНИЯ]")
    print(f"  Результаты будут сохранены в: lpr-research/results/trocr/")
    print(f"  Ожидаемое время: ~20-30 минут")
    print("=" * 60)
    
    # Fine-tuning
    trainer.train()
    
    print("\n" + "=" * 60)
    print("[ОБУЧЕНИЕ ЗАВЕРШЕНО]")
    
    # Сохранение лучшей модели
    best_model_path = Path("lpr-research/results/trocr/best_model")
    trainer.save_model(best_model_path)
    processor.save_pretrained(best_model_path)
    
    print(f"  Модель сохранена в: {best_model_path}")
    
    # Evaluation на test set
    print("\n[ТЕСТИРОВАНИЕ]")
    test_results = trainer.predict(test_dataset)
    
    print(f"\n[РЕЗУЛЬТАТЫ НА TEST SET]")
    print(f"  Exact Match: {test_results.metrics['test_exact_match'] * 100:.2f}%")
    print(f"  CER: {test_results.metrics['test_cer']:.4f}")
    
    # Примеры предсказаний
    print(f"\n[ПРИМЕРЫ ПРЕДСКАЗАНИЙ]")
    pred_ids = test_results.predictions[:5]
    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
    
    for i, (pred, sample) in enumerate(zip(pred_str, test_dataset.records[:5])):
        true_text = sample["text"]
        match = "✅" if pred.strip() == true_text else "❌"
        print(f"  {match} {i+1}. Предсказано: '{pred.strip()}' | Истина: '{true_text}'")
    
    print("=" * 60)


if __name__ == "__main__":
    main()
