"""Training and evaluation pipeline for Speech Emotion Recognition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from src.config import IN_CHANNELS, MODELS_DIR, REPORTS_DIR
from src.dataset import prepare_dataset
from src.download_dataset import download_and_extract
from src.model import build_model


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute average loss, true labels, and predicted labels over a DataLoader."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * xb.size(0)
            total_samples += xb.size(0)
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_targets.append(yb.cpu().numpy())

    avg_loss = total_loss / max(total_samples, 1)
    return avg_loss, np.concatenate(all_targets), np.concatenate(all_preds)


def save_training_plots(
    history: dict[str, list[float]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    reports_dir: Path,
) -> None:
    """Save training accuracy/loss curves and test confusion matrix."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, history["train_acc"], label="Train Accuracy", linewidth=2)
    axes[1].plot(epochs, history["val_acc"], label="Val Accuracy", linewidth=2)
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(reports_dir / "training_curves.png", dpi=160)
    plt.close(fig)

    cm = confusion_matrix(y_true, y_pred)
    fig_cm, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
    )
    ax.set_title("Test Set Confusion Matrix")
    ax.set_xlabel("Predicted Emotion")
    ax.set_ylabel("True Emotion")
    plt.tight_layout()
    plt.savefig(reports_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig_cm)


def _apply_spec_augment(xb: torch.Tensor, freq_mask: int = 6, time_mask: int = 8) -> torch.Tensor:
    """Apply SpecAugment frequency and time masking on a training batch (batch, channels, time)."""
    out = xb.clone()
    bsz, ch, t_len = out.shape
    for i in range(bsz):
        f = int(torch.randint(0, freq_mask + 1, (1,)).item())
        if f > 0 and f < ch:
            f0 = int(torch.randint(0, ch - f + 1, (1,)).item())
            out[i, f0 : f0 + f, :] = 0.0
        t = int(torch.randint(0, time_mask + 1, (1,)).item())
        if t > 0 and t < t_len:
            t0 = int(torch.randint(0, t_len - t + 1, (1,)).item())
            out[i, :, t0 : t0 + t] = 0.0
    return out


def train_pipeline(
    dataset: str = "ravdess",
    arch: str = "ser_transformer",
    epochs: int = 45,
    batch_size: int = 32,
    lr: float = 1e-3,
    augment_train: bool = True,
    patience: int = 10,
    seed: int = 42,
) -> dict[str, object]:
    """End-to-end download, MFCC extraction, training, evaluation, and saving."""
    set_seed(seed)
    download_and_extract(dataset)

    data = prepare_dataset(
        dataset=dataset,
        augment_train=augment_train,
        random_state=seed,
    )
    classes: list[str] = data["classes"]  # type: ignore[assignment]

    X_train = torch.tensor(data["X_train"], dtype=torch.float32)
    y_train = torch.tensor(data["y_train"], dtype=torch.long)
    X_val = torch.tensor(data["X_val"], dtype=torch.float32)
    y_val = torch.tensor(data["y_val"], dtype=torch.long)
    X_test = torch.tensor(data["X_test"], dtype=torch.float32)
    y_test = torch.tensor(data["y_test"], dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {arch.upper()} on {device} | Classes ({len(classes)}): {classes}")

    model = build_model(arch=arch, num_classes=len(classes), in_channels=IN_CHANNELS).to(device)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(classes)),
        y=data["y_train"],
    )
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    epochs_no_improve = 0

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = MODELS_DIR / "best_model.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in train_loader:
            xb, yb = _apply_spec_augment(xb).to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item()) * xb.size(0)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += xb.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        val_loss, val_true, val_pred = evaluate_model(model, val_loader, criterion, device)
        val_acc = float(accuracy_score(val_true, val_pred))
        scheduler.step(val_acc)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "arch": arch,
                    "dataset": dataset,
                    "classes": classes,
                    "in_channels": IN_CHANNELS,
                },
                checkpoint_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch} (best val acc: {best_val_acc:.4f}).")
                break

    # Load best weights for final test evaluation
    best_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])

    test_loss, test_true, test_pred = evaluate_model(model, test_loader, criterion, device)
    test_acc = float(accuracy_score(test_true, test_pred))
    macro_f1 = float(f1_score(test_true, test_pred, average="macro"))
    weighted_f1 = float(f1_score(test_true, test_pred, average="weighted"))
    report_str = classification_report(test_true, test_pred, target_names=classes, digits=4)

    print("\n=== Test Set Evaluation ===")
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f} | Macro F1: {macro_f1:.4f}")
    print(report_str)

    # Save preprocessing artifacts, history, and reports
    joblib.dump(
        {
            "mean": data["mean"],
            "std": data["std"],
            "classes": classes,
            "arch": arch,
            "dataset": dataset,
        },
        MODELS_DIR / "artifacts.joblib",
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (REPORTS_DIR / "classification_report.txt").write_text(report_str, encoding="utf-8")

    metrics = {
        "dataset": dataset,
        "architecture": arch,
        "num_classes": len(classes),
        "classes": classes,
        "best_val_accuracy": round(best_val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(macro_f1, 4),
        "test_weighted_f1": round(weighted_f1, 4),
        "test_loss": round(test_loss, 4),
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "test_samples": int(len(y_test)),
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_training_plots(history, test_true, test_pred, classes, REPORTS_DIR)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Speech Emotion Recognition model.")
    parser.add_argument("--dataset", choices=["ravdess", "emodb"], default="ravdess")
    parser.add_argument("--arch", choices=["ser_transformer", "cnn_bilstm", "cnn"], default="ser_transformer")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()

    train_pipeline(
        dataset=args.dataset,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        augment_train=not args.no_augment,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
