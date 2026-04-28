"""Диагностика предсказаний модели для выявления проблем."""

import sys
from pathlib import Path
import torch
from PIL import Image
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.recognizer import CRNNLightning


def load_model(checkpoint_path: str = "lpr-research/results/combined/best-epoch=00-val_exact_match=0.0000-v1.ckpt"):
    """Загрузка обученной модели."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        print(f"[ОШИБКА] Checkpoint не найден: {ckpt_path}")
        return None
    
    print(f"[ЗАГРУЗКА] Checkpoint: {ckpt_path.name}")
    model = CRNNLightning.load_from_checkpoint(ckpt_path)
    model.eval()
    return model


def prepare_image(image_path: str, img_h: int = 32, img_w: int = 256):
    """Подготовка изображения для инференса."""
    transform = A.Compose([
        A.Resize(img_h, img_w),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    image = Image.open(image_path).convert("RGB")
    image = np.array(image)  # Конвертация в numpy array
    image = transform(image=image)["image"]
    return image.unsqueeze(0)  # Add batch dimension


def predict(model, image_tensor):
    """Получение предсказания модели."""
    # Перенос на устройство модели
    device = next(model.parameters()).device
    image_tensor = image_tensor.to(device)
    
    with torch.no_grad():
        logits = model.model(image_tensor)  # [T, B, num_classes]
        
        # Greedy CTC декодирование
        log_probs = torch.nn.functional.log_softmax(logits, dim=2)
        preds = torch.argmax(log_probs, dim=2)  # [T, B]
        preds = preds.squeeze(1)  # [T]
        
        # Убираем повторы и blank (0)
        decoded = []
        prev = -1
        for p in preds.tolist():
            if p != prev and p != 0:  # blank_idx = 0
                decoded.append(p)
            prev = p
        
        # Декодируем в строку через idx2char
        text = ''.join([model.idx2char.get(i, '?') for i in decoded])
        
        return {
            'text': text,
            'logits_shape': logits.shape,
            'raw_preds': preds.tolist(),
            'decoded_ids': decoded
        }


def test_on_samples():
    """Тестирование на примерах из датасета."""
    print("=" * 60)
    print("[ДИАГНОСТИКА ПРЕДСКАЗАНИЙ]")
    print("=" * 60)
    
    # Загрузка модели
    model = load_model()
    if model is None:
        return
    
    # Проверка charset
    print("\n[CHARSET]")
    print(f"  Размер: {len(model.charset)}")
    print(f"  Символы: {model.charset}")
    print(f"  Blank idx: 0")
    print(f"  Всего классов: {model.num_classes}")
    
    # Тестовые изображения  
    test_samples = [
        ("lpr-research/data/roboflow_lp/images/train/A000AA-17_bmp.rf.b678a2c76397aff99ed3f25a8a4c37c8.jpg", "A000AA17"),
        ("lpr-research/data/roboflow_lp/images/train/A000AA-77_bmp.rf.424741a1d1be62642b947282f7de9172.jpg", "A000AA77"),
        ("lpr-research/data/roboflow_lp/images/train/A001AA-36_bmp.rf.3c2867fe49095d1d3eedc73f5134914c.jpg", "A001AA36"),
    ]
    
    print("\n[ТЕСТИРОВАНИЕ]")
    for img_path, expected in test_samples:
        full_path = Path(img_path)
        if not full_path.exists():
            print(f"\n  ❌ Файл не найден: {img_path}")
            continue
        
        # Предсказание
        image_tensor = prepare_image(str(full_path))
        result = predict(model, image_tensor)
        
        # Вывод
        print(f"\n  📷 {full_path.name}")
        print(f"     Ожидаемое: '{expected}'")
        print(f"     Предсказано: '{result['text']}'")
        print(f"     Logits shape: {result['logits_shape']}")
        print(f"     Raw predictions (first 20): {result['raw_preds'][:20]}")
        print(f"     Decoded IDs: {result['decoded_ids']}")
        
        if result['text'] == expected:
            print(f"     ✅ СОВПАДЕНИЕ!")
        else:
            print(f"     ❌ НЕСОВПАДЕНИЕ")
    
    # Проверка на одном изображении с подробностями
    print("\n" + "=" * 60)
    print("[ДЕТАЛЬНЫЙ АНАЛИЗ ПЕРВОГО ПРИМЕРА]")
    print("=" * 60)
    
    first_img = test_samples[0][0]
    if Path(first_img).exists():
        image_tensor = prepare_image(first_img)
        
        with torch.no_grad():
            logits = model.model(image_tensor)  # [T, B, num_classes]
            log_probs = torch.nn.functional.log_softmax(logits, dim=2)
            probs = torch.exp(log_probs)
            
            print(f"\nLogits: {logits.shape}")
            print(f"  T (sequence length): {logits.shape[0]}")
            print(f"  B (batch size): {logits.shape[1]}")
            print(f"  num_classes: {logits.shape[2]}")
            
            # Топ-3 предсказания на каждом шаге
            print(f"\nТоп-3 предсказания на каждом временном шаге:")
            top_k = 3
            for t in range(min(10, logits.shape[0])):  # Первые 10 шагов
                probs_t = probs[t, 0]  # [num_classes]
                top_probs, top_indices = torch.topk(probs_t, top_k)
                
                chars = []
                for idx, prob in zip(top_indices, top_probs):
                    idx_val = idx.item()
                    if idx_val == 0:
                        char = "BLANK"
                    else:
                        char = model.idx2char.get(idx_val, '?')
                    chars.append(f"{char}({prob.item():.3f})")
                
                print(f"  t={t:2d}: {' | '.join(chars)}")
            
            # Проверка на blank предсказания
            blank_count = (torch.argmax(log_probs, dim=2) == 0).sum().item()
            total = logits.shape[0] * logits.shape[1]
            print(f"\nБланк предсказаний: {blank_count}/{total} ({blank_count/total*100:.1f}%)")


if __name__ == "__main__":
    test_on_samples()
