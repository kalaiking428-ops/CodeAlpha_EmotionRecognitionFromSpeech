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


def test_ser_transformer_forward() -> None:
    model = build_model("ser_transformer", num_classes=7, in_channels=IN_CHANNELS)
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


def test_webapp_auth_user_and_admin_flows(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from src.config import MODELS_DIR, SAMPLES_DIR
    from web.server import app

    db_file = tmp_path / "test_ser.db"
    monkeypatch.setenv("SER_DB_PATH", str(db_file))
    monkeypatch.setenv("SER_SECRET_KEY", "test-secret-key-for-pytest-only")

    with TestClient(app) as client:
        # Unauthenticated requests to protected APIs must return 401
        assert client.get("/api/history").status_code == 401
        assert client.get("/api/admin/overview").status_code == 401

        # User login works and blocks admin APIs with 403
        res_user = client.post("/api/auth/login", json={"username": "user", "password": "User@123"})
        assert res_user.status_code == 200
        assert res_user.json()["redirect_to"] == "/dashboard"
        assert client.get("/api/admin/overview").status_code == 403

        # Predict sample clip as user if trained checkpoint exists
        if (MODELS_DIR / "best_model.pt").exists() and (SAMPLES_DIR / "sample_angry.wav").exists():
            pred_res = client.post("/api/predict", data={"sample_name": "sample_angry.wav", "source_type": "sample"})
            assert pred_res.status_code == 200
            payload = pred_res.json()
            assert payload["emotion"]
            assert len(client.get("/api/history").json()["predictions"]) == 1

        # Logout and login as Admin
        assert client.post("/api/auth/logout").status_code == 200
        res_admin = client.post("/api/auth/login", json={"username": "admin", "password": "Admin@123"})
        assert res_admin.status_code == 200
        assert res_admin.json()["redirect_to"] == "/admin"

        overview = client.get("/api/admin/overview")
        assert overview.status_code == 200
        assert overview.json()["stats"]["total_users"] >= 2
