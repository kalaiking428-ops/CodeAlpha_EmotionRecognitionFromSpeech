"""Speech signal processing and MFCC feature extraction utilities."""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO

import librosa
import numpy as np
import soundfile as sf

from src.config import (
    DURATION,
    HOP_LENGTH,
    MAX_TIME_FRAMES,
    N_FFT,
    N_MFCC,
    SAMPLE_RATE,
    TARGET_SAMPLES,
)


def load_audio(
    source: str | Path | bytes | BinaryIO,
    sr: int = SAMPLE_RATE,
    duration: float = DURATION,
    trim_silence: bool = True,
) -> np.ndarray:
    """Load an audio file or byte stream, trim silence, normalize, and fix duration."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)

    if isinstance(source, (str, Path)):
        audio, orig_sr = librosa.load(str(source), sr=sr, mono=True)
    else:
        # Read via soundfile for BytesIO / Streamlit UploadedFile, then resample if needed
        data, orig_sr = sf.read(source, always_2d=False)
        audio = np.asarray(data, dtype=np.float32)
        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)
        if orig_sr != sr:
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sr)

    audio = audio.astype(np.float32)
    if trim_silence and audio.size > 0:
        trimmed, _ = librosa.effects.trim(audio, top_db=25)
        # Guard against overly aggressive trimming on quiet recordings
        if trimmed.size >= int(0.2 * sr):
            audio = trimmed

    peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
    if peak > 1e-6:
        audio = audio / peak

    target_len = int(sr * duration)
    if audio.size < target_len:
        audio = np.pad(audio, (0, target_len - audio.size), mode="constant")
    elif audio.size > target_len:
        # Center-crop to preserve the main vocal segment
        start = (audio.size - target_len) // 2
        audio = audio[start : start + target_len]

    return audio


def extract_mfcc_sequence(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    max_frames: int = MAX_TIME_FRAMES,
) -> np.ndarray:
    """Extract stacked MFCC, Delta, and Delta-Delta sequence of shape (3*n_mfcc, max_frames)."""
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    stacked = np.vstack([mfcc, delta, delta2]).astype(np.float32)

    current_frames = stacked.shape[1]
    if current_frames < max_frames:
        stacked = np.pad(stacked, ((0, 0), (0, max_frames - current_frames)), mode="edge")
    elif current_frames > max_frames:
        stacked = stacked[:, :max_frames]

    return stacked


def extract_mel_spectrogram(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    n_mels: int = 128,
) -> np.ndarray:
    """Compute log-Mel spectrogram in dB for visualization."""
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def extract_acoustic_telemetry(audio: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, float]:
    """Compute interpretable speech prosody metrics for UI telemetry."""
    rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size > 0 else 0.0
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=audio))) if audio.size > 0 else 0.0
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))) if audio.size > 0 else 0.0
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=audio, sr=sr))) if audio.size > 0 else 0.0
    return {
        "rms_energy": round(rms, 4),
        "zero_crossing_rate": round(zcr, 4),
        "spectral_centroid_hz": round(centroid, 1),
        "spectral_bandwidth_hz": round(bandwidth, 1),
    }


def augment_audio(audio: np.ndarray, sr: int = SAMPLE_RATE, rng: np.random.Generator | None = None) -> list[np.ndarray]:
    """Generate light acoustic augmentations (noise + time shift + pitch shift) for training."""
    rng = rng or np.random.default_rng(42)
    augmented: list[np.ndarray] = []

    # 1. Subtle Gaussian noise
    noise_amp = 0.015 * float(np.max(np.abs(audio)) or 1.0)
    noisy = audio + noise_amp * rng.normal(size=audio.shape).astype(np.float32)
    augmented.append(noisy.astype(np.float32))

    # 2. Time shift
    shift = int(rng.uniform(-0.12, 0.12) * TARGET_SAMPLES)
    shifted = np.roll(audio, shift)
    augmented.append(shifted.astype(np.float32))

    # 3. Slight pitch shift
    n_steps = float(rng.choice([-1.5, -1.0, 1.0, 1.5]))
    pitched = librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)
    if pitched.size != TARGET_SAMPLES:
        pitched = librosa.util.fix_length(pitched, size=TARGET_SAMPLES)
    augmented.append(pitched.astype(np.float32))

    return augmented
