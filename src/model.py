"""PyTorch deep learning architectures (CNN and CNN+BiLSTM with Attention) for SER."""

from __future__ import annotations

import torch
import torch.nn as nn


class TemporalAttention(nn.Module):
    """Additive attention pooling over temporal hidden states."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, time, hidden_dim)
        weights = torch.softmax(self.proj(x), dim=1)
        return torch.sum(weights * x, dim=1)


class SpeechEmotionCNNBiLSTM(nn.Module):
    """Hybrid 1D-CNN + Bidirectional LSTM with Attention over MFCC sequences."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 120,
        lstm_hidden: int = 128,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.conv_blocks = nn.Sequential(
            nn.Conv1d(in_channels, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout * 0.6),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout * 0.7),
        )
        self.bilstm = nn.LSTM(
            input_size=256,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.attention = TemporalAttention(lstm_hidden * 2)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, time_frames)
        features = self.conv_blocks(x)  # (batch, 256, time/4)
        features = features.transpose(1, 2)  # (batch, time/4, 256)
        seq_out, _ = self.bilstm(features)  # (batch, time/4, 2*lstm_hidden)
        pooled = self.attention(seq_out)  # (batch, 2*lstm_hidden)
        return self.classifier(pooled)


class SpeechEmotionCNN(nn.Module):
    """Lightweight 1D-CNN architecture over MFCC sequences."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 120,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout * 0.6),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout * 0.7),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(x))


def build_model(arch: str, num_classes: int, in_channels: int = 120, dropout: float = 0.35) -> nn.Module:
    """Factory returning the requested SER model architecture."""
    arch = arch.lower()
    if arch == "cnn_bilstm":
        return SpeechEmotionCNNBiLSTM(num_classes=num_classes, in_channels=in_channels, dropout=dropout)
    if arch == "cnn":
        return SpeechEmotionCNN(num_classes=num_classes, in_channels=in_channels, dropout=dropout)
    raise ValueError(f"Unknown architecture '{arch}'. Choose 'cnn_bilstm' or 'cnn'.")
