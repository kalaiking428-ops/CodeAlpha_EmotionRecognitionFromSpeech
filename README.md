# CodeAlpha — Emotion Recognition from Speech

Machine Learning Internship **Task 2: Emotion Recognition from Speech** for **CodeAlpha**.  
Recognizes human emotions from speech audio using **MFCC + Delta + Delta-Delta** acoustic features and a PyTorch **1D-CNN + Bidirectional LSTM with Temporal Attention** network.

## Project Highlights

- **Speech Signal Processing (`src/features.py`)**: Silence trimming (`librosa.effects.trim`), peak normalization, fixed 3.0s windowing at `22,050 Hz`, and 120-channel sequential acoustic representation (`40 MFCCs + 40 Δ + 40 ΔΔ`).
- **Deep Learning Architectures (`src/model.py`)**:
  - `cnn_bilstm`: 1D Convolutional blocks (`Conv1d + BatchNorm1d + GELU + MaxPool1d`) + 2-layer Bidirectional LSTM + Temporal Attention pooling.
  - `cnn`: Lightweight 1D-CNN baseline.
- **Data Augmentation & Leakage-Free Preprocessing (`src/dataset.py`)**: Stratified Train/Validation/Test split (`70% / 15% / 15%`), training-only augmentation (Gaussian noise, time shift, pitch shift), and channel-wise standardization fitted strictly on the training split.
- **Interactive Streamlit Web App (`app.py`)**: Test with held-out sample clips, upload `.wav`/`.mp3`/`.ogg` files, or record live speech via microphone, with real-time probability charts, waveform, MFCC heatmap, and Log-Mel spectrogram.
- **Notebook & VS Code Support**: Ready-to-run `.vscode/launch.json` configurations and `notebooks/Speech_Emotion_Recognition.ipynb`.

## Benchmark Results (EMO-DB, 535 Audio Clips, 7 Emotions)

| Metric | Score |
|---|---|
| **Best Validation Accuracy** | `87.65%` |
| **Test Accuracy** | `80.25%` |
| **Test Macro F1-Score** | `79.54%` |
| **Test Weighted F1-Score** | `80.06%` |

Emotion classes (`7`): `angry`, `boredom`, `disgust`, `fearful`, `happy`, `neutral`, `sad`.  
Training plots (`reports/training_curves.png`) and confusion matrix (`reports/confusion_matrix.png`) are included in `reports/`.

## Folder Structure

```text
CodeAlpha_EmotionRecognitionFromSpeech/
├── .streamlit/config.toml
├── .vscode/
│   ├── launch.json
│   └── settings.json
├── models/
│   ├── artifacts.joblib
│   ├── best_model.pt
│   └── history.json
├── notebooks/
│   └── Speech_Emotion_Recognition.ipynb
├── reports/
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── metrics.json
│   └── training_curves.png
├── samples/                  # Held-out test WAV clips for demo
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── download_dataset.py
│   ├── features.py
│   ├── model.py
│   ├── predict.py
│   └── train.py
├── tests/
│   └── test_pipeline.py
├── app.py
├── requirements.txt
└── README.md
```

## Quick Start in VS Code

1. Open `CodeAlpha_EmotionRecognitionFromSpeech` in **VS Code**.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. *(Optional)* Re-download dataset and re-train (`emodb` or `ravdess`):
   ```bash
   python -m src.train --dataset emodb --arch cnn_bilstm --epochs 50
   ```
4. Predict emotion from an audio file via CLI:
   ```bash
   python -m src.predict --audio samples/sample_angry.wav
   ```
5. Launch the interactive Streamlit web app:
   ```bash
   streamlit run app.py
   ```
6. Run unit tests:
   ```bash
   python -m pytest -v
   ```

## Push to GitHub (CodeAlpha Submission)

Create a new empty repository on GitHub named **`CodeAlpha_EmotionRecognitionFromSpeech`**, then run:

```bash
git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/CodeAlpha_EmotionRecognitionFromSpeech.git
git branch -M main
git push -u origin main
```
