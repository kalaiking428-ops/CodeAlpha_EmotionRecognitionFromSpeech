# CodeAlpha — VoxSense AI: Emotion Recognition from Speech (v2.0 Web Platform)

Machine Learning Internship **Task 2: Emotion Recognition from Speech** for **CodeAlpha**, upgraded into a **full-stack FastAPI + PyTorch web application** with **User Login**, **Admin Command Center**, **SQLite persistence**, and an advanced **SE-ResNet + BiLSTM + Multi-Head Transformer** acoustic model.

## What's New in v2.0

- **Advanced Deep Learning Model (`ser_transformer` in `src/model.py`)**: Squeeze-and-Excitation Residual 1D-CNN blocks (`ResidualConvBlock1D`) + Bidirectional LSTM + Multi-Head Self-Attention (`nn.TransformerEncoder`) + Temporal Attention Pooling, trained with **SpecAugment** frequency/time masking.
- **Role-Based Authentication (`web/auth.py`, `web/db.py`)**:
  - **User Login & Registration** (`/login`): PBKDF2-HMAC-SHA256 salted password hashing + signed HTTP-only session cookies (`itsdangerous`).
  - **User Speech Studio (`/dashboard`)**: Test held-out samples, drag-and-drop audio uploads (`.wav`/`.mp3`/`.ogg`/`.flac`), or record live speech directly in the browser (pure-JS PCM `.wav` encoder), with interactive Canvas Waveform, Log-Mel Spectrogram, class probabilities, acoustic prosody telemetry, and personal history.
  - **Admin Command Center (`/admin`)**: Global KPI cards, all-user prediction logs with search & CSV export (`/api/admin/export-csv`), user/role management (create, enable/disable, promote/demote, delete), model benchmark reports, and security audit trail.

### Default Demo Accounts (Pre-Seeded on First Launch)
| Role | Username | Password | Portal |
|---|---|---|---|
| **User** | `user` | `User@123` | `/dashboard` |
| **Admin** | `admin` | `Admin@123` | `/admin` |

## Benchmark Results (EMO-DB, 535 Audio Clips, 7 Emotions)

- **Active Model (`ser_transformer`)**: Best Validation Accuracy **`82.72%`**, Test Accuracy **`77.78%`**, Macro F1 **`75.69%`**, Weighted F1 **`77.00%`** *(baseline `cnn_bilstm` also supported in `src/model.py`)*.
- **Emotion Classes (`7`)**: `angry`, `boredom`, `disgust`, `fearful`, `happy`, `neutral`, `sad`.

## Quick Start in VS Code

1. Open `CodeAlpha_EmotionRecognitionFromSpeech` in **VS Code**.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. **Launch the Full-Stack Website (FastAPI):**
   ```bash
   python webapp.py
   ```
   Open **http://127.0.0.1:8000** in your browser.
4. *(Alternative)* Launch the legacy Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```
5. *(Optional)* Re-train the model (`ser_transformer`, `cnn_bilstm`, or `cnn`):
   ```bash
   python -m src.train --dataset emodb --arch ser_transformer --epochs 45
   ```
6. Run unit & integration tests:
   ```bash
   python -m pytest -v
   ```
