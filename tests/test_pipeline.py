"""Unit tests for speech feature extraction and PyTorch SER models."""

import numpy as np
import torch

from src.config import IN_CHANNELS, MAX_TIME_FRAMES, SAMPLE_RATE, TARGET_SAMPLES
from src.features import extract_mel_spectrogram, extract_mfcc_sequence
from src.model import build_model


def test_mfcc_sequence_shape() -> None:
    t = np.linspace(0, 3.0, TARGET_SAMPLES, endpoint=False, dtype=np.float32)
    synthetic_wave = 0.5 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)
    seq = extract_mfcc_sequence(synthetic_wave, sr=SAMPLE_RATE)
    assert seq.shape == (IN_CHANNELS, MAX_TIME_FRAMES)
    assert seq.dtype == np.float32
    assert np.isfinite(seq).all()


def test_mel_spectrogram_shape() -> None:
    synthetic_wave = np.zeros(TARGET_SAMPLES, dtype=np.float32)
    mel = extract_mel_spectrogram(synthetic_wave, sr=SAMPLE_RATE)
    assert mel.shape[0] == 128
    assert np.isfinite(mel).all()


def test_cnn_bilstm_forward() -> None:
    model = build_model("cnn_bilstm", num_classes=8, in_channels=IN_CHANNELS)
    batch = torch.randn(4, IN_CHANNELS, MAX_TIME_FRAMES)
    logits = model(batch)
    assert logits.shape == (4, 8)


def test_cnn_forward() -> None:
    model = build_model("cnn", num_classes=7, in_channels=IN_CHANNELS)
    batch = torch.randn(2, IN_CHANNELS, MAX_TIME_FRAMES)
    logits = model(batch)
    assert logits.shape == (2, 7)


def test_predictor_on_sample() -> None:
    from src.config import MODELS_DIR, SAMPLES_DIR
    from src.predict import EmotionPredictor

    sample_wav = SAMPLES_DIR / "sample_angry.wav"
    if not (MODELS_DIR / "best_model.pt").exists() or not sample_wav.exists():
        return

    predictor = EmotionPredictor(MODELS_DIR)
    result = predictor.predict(sample_wav)
    assert result["emotion"] in predictor.classes
    assert 0.0 <= float(result["confidence"]) <= 1.0
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-4
