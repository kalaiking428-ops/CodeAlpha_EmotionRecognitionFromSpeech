"""Inference helper and CLI for predicting emotion from speech audio."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import BinaryIO

import joblib
import numpy as np
import torch

from src.config import MODELS_DIR
from src.features import extract_acoustic_telemetry, extract_mel_spectrogram, extract_mfcc_sequence, load_audio
from src.model import build_model


class EmotionPredictor:
    """Load trained PyTorch SER checkpoint and predict emotions on new audio."""

    def __init__(self, model_dir: Path = MODELS_DIR) -> None:
        checkpoint_path = model_dir / "best_model.pt"
        artifacts_path = model_dir / "artifacts.joblib"
        if not checkpoint_path.exists() or not artifacts_path.exists():
            raise FileNotFoundError(
                f"Trained model artifacts not found in {model_dir}. Run `python -m src.train` first."
            )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        artifacts = joblib.load(artifacts_path)
        self.mean: np.ndarray = artifacts["mean"]
        self.std: np.ndarray = artifacts["std"]
        self.classes: list[str] = artifacts["classes"]
        self.arch: str = artifacts["arch"]
        self.dataset: str = artifacts["dataset"]

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.model = build_model(
            arch=ckpt.get("arch", self.arch),
            num_classes=len(self.classes),
            in_channels=ckpt.get("in_channels", self.mean.shape[1]),
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    def predict(self, source: str | Path | bytes | BinaryIO) -> dict[str, object]:
        """Return predicted emotion, probabilities, waveform, MFCCs, and Mel-spectrogram."""
        audio = load_audio(source)
        mfcc_seq = extract_mfcc_sequence(audio)
        mel_spec = extract_mel_spectrogram(audio)
        telemetry = extract_acoustic_telemetry(audio)

        norm_seq = (mfcc_seq[np.newaxis, :, :] - self.mean) / self.std
        tensor = torch.tensor(norm_seq, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        best_idx = int(np.argmax(probs))
        probabilities = {cls: float(probs[i]) for i, cls in enumerate(self.classes)}

        return {
            "emotion": self.classes[best_idx],
            "confidence": float(probs[best_idx]),
            "probabilities": probabilities,
            "telemetry": telemetry,
            "model_arch": self.arch,
            "audio": audio,
            "mfcc": mfcc_seq[:40],  # Base 40 MFCC coefficients for visualization
            "mel_spec": mel_spec,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict speech emotion from an audio file.")
    parser.add_argument("--audio", required=True, help="Path to a .wav/.mp3/.ogg speech file.")
    args = parser.parse_args()

    predictor = EmotionPredictor()
    result = predictor.predict(args.audio)
    print(f"Predicted Emotion: {result['emotion'].upper()} ({result['confidence'] * 100:.2f}% confidence)")
    print("Class Probabilities:")
    for cls, prob in sorted(result["probabilities"].items(), key=lambda x: x[1], reverse=True):
        print(f"  {cls:<12} {prob * 100:6.2f}%")


if __name__ == "__main__":
    main()
