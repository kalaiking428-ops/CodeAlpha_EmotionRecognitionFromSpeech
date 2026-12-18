"""Dataset scanning, stratified splitting, augmentation, and MFCC caching."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.config import EMODB_EMOTIONS, PROCESSED_DATA_DIR, RAVDESS_EMOTIONS, RAW_DATA_DIR, SAMPLES_DIR
from src.features import augment_audio, extract_mfcc_sequence, load_audio


def parse_ravdess_file(path: Path) -> tuple[str, str] | None:
    """Return (emotion, speaker_id) for a RAVDESS speech wav filename."""
    parts = path.stem.split("-")
    if len(parts) != 7:
        return None
    emotion = RAVDESS_EMOTIONS.get(parts[2])
    if emotion is None:
        return None
    return emotion, f"actor_{parts[6]}"


def parse_emodb_file(path: Path) -> tuple[str, str] | None:
    """Return (emotion, speaker_id) for an EMO-DB wav filename (e.g. 03a01Fa.wav)."""
    stem = path.stem
    if len(stem) < 6:
        return None
    emotion = EMODB_EMOTIONS.get(stem[5].upper())
    if emotion is None:
        return None
    return emotion, f"spk_{stem[:2]}"


def scan_dataset(dataset: str, data_dir: Path | None = None) -> tuple[list[Path], list[str], list[str]]:
    """Scan dataset directory and return sorted (paths, labels, speaker_ids)."""
    dataset = dataset.lower()
    root = data_dir or (RAW_DATA_DIR / dataset)
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {root}. Run `python -m src.download_dataset --dataset {dataset}` first."
        )

    parser = parse_ravdess_file if dataset == "ravdess" else parse_emodb_file
    paths: list[Path] = []
    labels: list[str] = []
    speakers: list[str] = []

    for wav_path in sorted(root.rglob("*.wav")):
        parsed = parser(wav_path)
        if parsed is None:
            continue
        emotion, speaker = parsed
        paths.append(wav_path)
        labels.append(emotion)
        speakers.append(speaker)

    if not paths:
        raise RuntimeError(f"No valid {dataset.upper()} .wav files found in {root}")

    return paths, labels, speakers


def _extract_batch(
    paths: list[Path],
    encoded_labels: np.ndarray,
    augment: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract MFCC sequences (and optional augmentations) for a list of audio files."""
    rng = np.random.default_rng(seed)
    features: list[np.ndarray] = []
    targets: list[int] = []

    for idx, (wav_path, label_idx) in enumerate(zip(paths, encoded_labels)):
        audio = load_audio(wav_path)
        features.append(extract_mfcc_sequence(audio))
        targets.append(int(label_idx))

        if augment:
            for aug_audio in augment_audio(audio, rng=rng):
                features.append(extract_mfcc_sequence(aug_audio))
                targets.append(int(label_idx))

        if (idx + 1) % 200 == 0 or (idx + 1) == len(paths):
            print(f"  Processed {idx + 1}/{len(paths)} files...")

    return np.stack(features, axis=0), np.asarray(targets, dtype=np.int64)


def export_sample_clips(test_paths: list[Path], test_labels: list[str], samples_dir: Path = SAMPLES_DIR) -> None:
    """Save one representative test-set .wav clip per emotion for Streamlit demo."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    for wav_path, emotion in zip(test_paths, test_labels):
        if emotion in seen:
            continue
        dest = samples_dir / f"sample_{emotion}.wav"
        shutil.copy2(wav_path, dest)
        seen.add(emotion)


def prepare_dataset(
    dataset: str,
    augment_train: bool = True,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
    use_cache: bool = True,
) -> dict[str, object]:
    """Load, split, extract MFCC sequences, standardize, and optionally cache features."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = PROCESSED_DATA_DIR / f"{dataset}_aug{int(augment_train)}.npz"

    if use_cache and cache_path.exists():
        print(f"Loading cached MFCC features from {cache_path} ...")
        cached = np.load(cache_path, allow_pickle=False)
        return {
            "X_train": cached["X_train"],
            "y_train": cached["y_train"],
            "X_val": cached["X_val"],
            "y_val": cached["y_val"],
            "X_test": cached["X_test"],
            "y_test": cached["y_test"],
            "mean": cached["mean"],
            "std": cached["std"],
            "classes": cached["classes"].tolist(),
        }

    paths, str_labels, _ = scan_dataset(dataset)
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(str_labels)
    classes = encoder.classes_.tolist()

    indices = np.arange(len(paths))
    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        stratify=encoded,
        random_state=random_state,
    )
    relative_val = val_size / (1.0 - test_size)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=relative_val,
        stratify=encoded[train_val_idx],
        random_state=random_state,
    )

    train_paths = [paths[i] for i in train_idx]
    val_paths = [paths[i] for i in val_idx]
    test_paths = [paths[i] for i in test_idx]

    print(f"Split sizes -> Train: {len(train_paths)}, Val: {len(val_paths)}, Test: {len(test_paths)}")
    print("Extracting training MFCC sequences...")
    X_train, y_train = _extract_batch(train_paths, encoded[train_idx], augment=augment_train, seed=random_state)
    print("Extracting validation MFCC sequences...")
    X_val, y_val = _extract_batch(val_paths, encoded[val_idx], augment=False)
    print("Extracting test MFCC sequences...")
    X_test, y_test = _extract_batch(test_paths, encoded[test_idx], augment=False)

    # Export clean test-set sample clips for Streamlit UI demonstration
    export_sample_clips(test_paths, [str_labels[i] for i in test_idx])

    # Channel-wise standardization fitted strictly on the training split
    mean = X_train.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    std = (X_train.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32)

    X_train = ((X_train - mean) / std).astype(np.float32)
    X_val = ((X_val - mean) / std).astype(np.float32)
    X_test = ((X_test - mean) / std).astype(np.float32)

    np.savez_compressed(
        cache_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        mean=mean,
        std=std,
        classes=np.asarray(classes),
    )
    print(f"Saved processed feature cache to {cache_path}")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "mean": mean,
        "std": std,
        "classes": classes,
    }
