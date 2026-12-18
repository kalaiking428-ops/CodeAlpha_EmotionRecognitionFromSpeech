"""Central configuration and emotion label mappings for Speech Emotion Recognition."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
SAMPLES_DIR = PROJECT_ROOT / "samples"

# Audio & MFCC hyperparameters
SAMPLE_RATE = 22050
DURATION = 3.0  # seconds
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)
N_MFCC = 40
N_FFT = 2048
HOP_LENGTH = 512
MAX_TIME_FRAMES = 130  # 1 + floor(66150 / 512) = 130 frames
IN_CHANNELS = N_MFCC * 3  # MFCC + Delta + Delta-Delta = 120 channels

# Dataset URLs
RAVDESS_URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
EMODB_URL = "http://emodb.bilderbar.info/download/download.zip"

# Emotion code mappings
RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

EMODB_EMOTIONS = {
    "W": "angry",
    "L": "boredom",
    "E": "disgust",
    "A": "fearful",
    "F": "happy",
    "T": "sad",
    "N": "neutral",
}

EMOTION_COLORS = {
    "neutral": "#64748b",
    "calm": "#0ea5e9",
    "happy": "#22c55e",
    "sad": "#3b82f6",
    "angry": "#ef4444",
    "fearful": "#a855f7",
    "disgust": "#84cc16",
    "surprised": "#f59e0b",
    "boredom": "#94a3b8",
}
