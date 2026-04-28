"""Тест CTC loss с реальными данными."""

import sys
from pathlib import Path
import torch

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.simple_datamodule import SimpleLPRDataModule
from src.models.recognizer import CRNNLightning


def test_ctc_loss():
    """Тестирование CTC loss на одном батче."""
    print("=" * 60)
    print("[ТЕСТ CTC LOSS]")
    print("=" * 60)
    
    # DataModule
    datamodule = SimpleLPRDataModule(
        data_dir=Path("lpr-research/data/roboflow_lp"),
        batch_size=4,
        num_workers=0,
        img_h=32,
        img_w=256,
        charset="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    )
    
    datamodule.setup("fit")
    train_loader = datamodule.train_dataloader()
    
    # Получение одного батча
    batch = next(iter(train_loader))
    
    print("\n[БАТЧ]")
    print(f"  crop shape: {batch['crop'].shape}")
    print(f"  label shape: {batch['label'].shape}")
    print(f"  label_length shape: {batch['label_length'].shape}")
    print(f"  plate_text: {batch['plate_text']}")
    
    # Модель
    model = CRNNLightning(
        charset="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        img_h=32,
        img_w=256,
        hidden_size=512,
        num_layers=3,
    )
    model.eval()
    
    # Forward pass
    with torch.no_grad():
        log_probs = model(batch['crop'])
    
    print(f"\n[FORWARD PASS]")
    print(f"  log_probs shape: {log_probs.shape}")  # [T, B, C]
    
    T, B, C = log_probs.shape
    print(f"  T (sequence length): {T}")
    print(f"  B (batch size): {B}")
    print(f"  C (num classes): {C}")
    
    # Input lengths
    input_lengths = torch.full((B,), T, dtype=torch.long)
    print(f"\n[CTC LOSS INPUTS]")
    print(f"  input_lengths: {input_lengths.tolist()}")
    print(f"  label_lengths: {batch['label_length'].tolist()}")
    print(f"  labels: {batch['label'].tolist()}")
    
    # Декодирование labels для проверки
    print(f"\n[ДЕКОДИРОВАНИЕ LABELS]")
    start = 0
    for i, length in enumerate(batch['label_length']):
        label_ids = batch['label'][start:start+length].tolist()
        chars = [model.idx2char.get(idx, '?') for idx in label_ids]
        text = ''.join(chars)
        print(f"  Образец {i}: {batch['plate_text'][i]} -> IDs: {label_ids} -> Decoded: {text}")
        start += length
    
    # CTC Loss
    try:
        loss = model.ctc_loss(log_probs, batch['label'], input_lengths, batch['label_length'])
        print(f"\n[CTC LOSS]")
        print(f"  Loss: {loss.item():.4f}")
        print(f"  ✅ CTC loss вычислен успешно!")
    except Exception as e:
        print(f"\n[ОШИБКА CTC LOSS]")
        print(f"  ❌ {type(e).__name__}: {e}")
    
    # Декодирование предсказаний
    print(f"\n[ПРЕДСКАЗАНИЯ]")
    preds = model._decode_predictions(log_probs)
    for i, (pred, target) in enumerate(zip(preds, batch['plate_text'])):
        match = "✅" if pred == target else "❌"
        print(f"  {match} Предсказано: '{pred}' | Ожидаемое: '{target}'")
    
    # Проверка на blank-only predictions
    _, pred_indices = log_probs.max(2)  # [T, B]
    blank_ratio = (pred_indices == 0).float().mean().item()
    print(f"\n[BLANK RATIO]")
    print(f"  {blank_ratio*100:.1f}% предсказаний = BLANK")
    if blank_ratio > 0.8:
        print(f"  ⚠️ ВНИМАНИЕ: Модель предсказывает преимущественно blank!")


if __name__ == "__main__":
    test_ctc_loss()
