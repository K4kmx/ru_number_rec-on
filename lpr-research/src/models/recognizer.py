"""Распознаватель CRNN для текста номерных знаков (на основе CTC)."""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import numpy as np
import cv2


class BidirectionalLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_size * 2, output_size)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.fc(out)
        return out


class CRNN(nn.Module):
    """Свёрточная рекуррентная нейросеть для распознавания текста.

    Архитектура: CNN backbone → BiLSTM → CTC output.
    """

    def __init__(
        self,
        img_h: int = 32,
        img_w: int = 128,
        num_channels: int = 3,
        num_classes: int = 37,  # 36 chars + blank
        hidden_size: int = 256,
        num_layers: int = 2,
    ):
        super().__init__()
        self.img_h = img_h
        self.img_w = img_w
        self.num_classes = num_classes

        # CNN backbone (упрощённый ResNet-like)
        self.cnn = nn.Sequential(
            # Block 1: 32 -> 16
            nn.Conv2d(num_channels, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 2: 16 -> 8
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3: 8 -> 4
            nn.Conv2d(128, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),

            # Block 4: 4 -> 2
            nn.Conv2d(256, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),

            # Block 5: 2 -> 1
            nn.Conv2d(512, 512, 2, 1, 0),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        # Последовательностное моделирование
        self.rnn = nn.Sequential(
            BidirectionalLSTM(512, hidden_size, hidden_size),
            BidirectionalLSTM(hidden_size, hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Прямой проход.

        Args:
            x: [B, C, H, W] входные изображения (H=32, W=128)

        Returns:
            [T, B, num_classes] log-вероятности для CTC
        """
        conv = self.cnn(x)  # [B, 512, 1, W']
        b, c, h, w = conv.shape
        assert h == 1, f"CNN output height must be 1, got {h}"
        conv = conv.squeeze(2)   # [B, 512, W']
        conv = conv.permute(0, 2, 1)  # [B, W', 512]
        output = self.rnn(conv)  # [B, W', num_classes]
        output = output.permute(1, 0, 2)  # [T, B, num_classes]
        output = F.log_softmax(output, dim=2)
        return output


class CRNNLightning(pl.LightningModule):
    """Обёртка Lightning для обучения CRNN."""

    def __init__(
        self,
        charset: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        img_h: int = 32,
        img_w: int = 128,
        hidden_size: int = 256,
        num_layers: int = 2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        scheduler: str = "cosine",
        epochs: int = 50,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.charset = charset
        self.num_classes = len(charset) + 1  # +1 for CTC blank
        self.idx2char = {i + 1: c for i, c in enumerate(charset)}

        self.model = CRNN(
            img_h=img_h,
            img_w=img_w,
            num_classes=self.num_classes,
            hidden_size=hidden_size,
            num_layers=num_layers,
        )
        self.ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
        self.lr = lr
        self.weight_decay = weight_decay
        self.scheduler_type = scheduler
        self.epochs = epochs

    def forward(self, x):
        return self.model(x)

    def _decode_predictions(self, log_probs: torch.Tensor) -> List[str]:
        """Жадное CTC-декодирование."""
        # log_probs: [T, B, C]
        _, preds = log_probs.max(2)  # [T, B]
        preds = preds.permute(1, 0)  # [B, T]
        texts = []
        for pred in preds:
            chars = []
            prev = -1
            for idx in pred:
                idx = idx.item()
                if idx != 0 and idx != prev:
                    if idx in self.idx2char:
                        chars.append(self.idx2char[idx])
                prev = idx
            texts.append("".join(chars))
        return texts

    def _compute_metrics(self, preds: List[str], targets: List[str]) -> dict:
        """Вычисление exact match и character accuracy."""
        exact = sum(1 for p, t in zip(preds, targets) if p == t) / len(targets)
        total_chars = 0
        correct_chars = 0
        for p, t in zip(preds, targets):
            for i in range(max(len(p), len(t))):
                total_chars += 1
                if i < len(p) and i < len(t) and p[i] == t[i]:
                    correct_chars += 1
        char_acc = correct_chars / max(total_chars, 1)
        return {"exact_match": exact, "char_accuracy": char_acc}

    def training_step(self, batch, batch_idx):
        crops = batch["crop"]
        labels = batch["label"]
        label_lengths = batch["label_length"]

        log_probs = self(crops)  # [T, B, C]
        T, B, _ = log_probs.shape
        input_lengths = torch.full((B,), T, dtype=torch.long, device=self.device)

        loss = self.ctc_loss(log_probs, labels, input_lengths, label_lengths)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        crops = batch["crop"]
        labels = batch["label"]
        label_lengths = batch["label_length"]
        plate_texts = batch["plate_text"]

        log_probs = self(crops)
        T, B, _ = log_probs.shape
        input_lengths = torch.full((B,), T, dtype=torch.long, device=self.device)

        loss = self.ctc_loss(log_probs, labels, input_lengths, label_lengths)
        preds = self._decode_predictions(log_probs)
        metrics = self._compute_metrics(preds, plate_texts)

        self.log("val_loss", loss, prog_bar=True)
        self.log("val_exact_match", metrics["exact_match"], prog_bar=True)
        self.log("val_char_accuracy", metrics["char_accuracy"], prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        crops = batch["crop"]
        plate_texts = batch["plate_text"]

        log_probs = self(crops)
        preds = self._decode_predictions(log_probs)
        metrics = self._compute_metrics(preds, plate_texts)

        self.log("test_exact_match", metrics["exact_match"])
        self.log("test_char_accuracy", metrics["char_accuracy"])
        return {"preds": preds, "targets": plate_texts}

    def predict_step(self, batch, batch_idx):
        crops = batch["crop"]
        log_probs = self(crops)
        return self._decode_predictions(log_probs)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        if self.scheduler_type == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.epochs
            )
            return [optimizer], [scheduler]
        return optimizer


class EasyOCRRecognizer:
    """Обёртка над EasyOCR для бейзлайн-сравнения."""

    def __init__(self, lang: List[str] = None, gpu: bool = True):
        self.lang = lang or ["en"]
        self.gpu = gpu
        self._reader = None

    def _load(self):
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(self.lang, gpu=self.gpu)

    def recognize(self, crop: np.ndarray) -> str:
        """Распознать текст с вырезки номера (BGR или RGB numpy array)."""
        self._load()
        results = self._reader.readtext(crop, detail=0)
        return "".join(results).upper().strip() if results else ""

    def recognize_batch(self, crops: List[np.ndarray]) -> List[str]:
        """Распознать пакет вырезок."""
        return [self.recognize(c) for c in crops]
