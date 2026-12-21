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


class ResidualConvBlock1D(nn.Module):
    """1D Residual Convolutional Block with Squeeze-and-Excitation channel attention."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(out_ch),
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(out_ch, max(out_ch // 8, 8), kernel_size=1),
            nn.GELU(),
            nn.Conv1d(max(out_ch // 8, 8), out_ch, kernel_size=1),
            nn.Sigmoid(),
        )
        self.shortcut = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        out = out * self.se(out)
        return self.act(out + self.shortcut(x))


class SpeechEmotionTransformer(nn.Module):
    """Compact SE-ResNet + BiLSTM + Multi-Head Self-Attention SER architecture."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 120,
        d_model: int = 128,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ResidualConvBlock1D(in_channels, 96, kernel_size=5, dropout=dropout * 0.4),
            nn.MaxPool1d(2),
            ResidualConvBlock1D(96, d_model, kernel_size=3, dropout=dropout * 0.5),
            nn.MaxPool1d(2),
        )
        self.bilstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=dropout * 0.5,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.attn_pool = TemporalAttention(d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x).transpose(1, 2)  # (batch, time/4, d_model)
        seq, _ = self.bilstm(feat)
        seq = self.transformer(seq)
        pooled = torch.cat([self.attn_pool(seq), seq.mean(dim=1)], dim=1)
        return self.head(pooled)


def build_model(arch: str, num_classes: int, in_channels: int = 120, dropout: float = 0.35) -> nn.Module:
    """Factory returning the requested SER model architecture."""
    arch = arch.lower()
    if arch == "ser_transformer":
        return SpeechEmotionTransformer(num_classes=num_classes, in_channels=in_channels, dropout=dropout)
    if arch == "cnn_bilstm":
        return SpeechEmotionCNNBiLSTM(num_classes=num_classes, in_channels=in_channels, dropout=dropout)
    if arch == "cnn":
        return SpeechEmotionCNN(num_classes=num_classes, in_channels=in_channels, dropout=dropout)
    raise ValueError(f"Unknown architecture '{arch}'. Choose 'ser_transformer', 'cnn_bilstm', or 'cnn'.")
