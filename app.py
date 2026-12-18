"""Interactive Streamlit dashboard for Speech Emotion Recognition (CodeAlpha Task 2)."""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import EMOTION_COLORS, MODELS_DIR, REPORTS_DIR, SAMPLE_RATE, SAMPLES_DIR
from src.predict import EmotionPredictor

st.set_page_config(
    page_title="Speech Emotion Recognition — CodeAlpha",
    page_icon=":material/graphic_eq:",
    layout="wide",
)


@st.cache_resource
def get_predictor() -> EmotionPredictor | None:
    """Load trained SER model once across reruns."""
    if not (MODELS_DIR / "best_model.pt").exists():
        return None
    return EmotionPredictor(MODELS_DIR)


@st.cache_data(ttl="5m")
def load_metrics() -> dict | None:
    metrics_path = REPORTS_DIR / "metrics.json"
    if not metrics_path.exists():
        return None
    return json.loads(metrics_path.read_text(encoding="utf-8"))


@st.cache_data(ttl="5m")
def load_history() -> dict | None:
    history_path = MODELS_DIR / "history.json"
    if not history_path.exists():
        return None
    return json.loads(history_path.read_text(encoding="utf-8"))


def plot_audio_diagnostics(audio: np.ndarray, mfcc: np.ndarray, mel_spec: np.ndarray) -> plt.Figure:
    """Render waveform, MFCC heatmap, and log-Mel spectrogram."""
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5))

    times = np.linspace(0, len(audio) / SAMPLE_RATE, num=len(audio))
    axes[0].plot(times, audio, color="#2563eb", linewidth=0.9)
    axes[0].set_title("Normalized Speech Waveform (3.0s window)")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(alpha=0.25)

    img_mfcc = librosa.display.specshow(mfcc, sr=SAMPLE_RATE, x_axis="time", ax=axes[1], cmap="coolwarm")
    axes[1].set_title("MFCC Coefficients (40 bands)")
    axes[1].set_ylabel("MFCC Index")
    fig.colorbar(img_mfcc, ax=axes[1], format="%+2.0f")

    img_mel = librosa.display.specshow(
        mel_spec, sr=SAMPLE_RATE, x_axis="time", y_axis="mel", ax=axes[2], cmap="magma"
    )
    axes[2].set_title("Log-Mel Spectrogram (dB)")
    fig.colorbar(img_mel, ax=axes[2], format="%+2.0f dB")

    plt.tight_layout()
    return fig


st.title("Emotion recognition from speech")
st.caption("CodeAlpha Machine Learning Internship — Task 2 | MFCC + CNN-BiLSTM with Temporal Attention")

predictor = get_predictor()
metrics = load_metrics()

if predictor is None:
    st.error(
        "Trained model not found in `models/`. Run `python -m src.train --dataset ravdess` first.",
        icon=":material/error:",
    )
    st.stop()

with st.sidebar:
    st.subheader("Model summary", anchor=False)
    if metrics:
        st.metric("Test accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
        st.metric("Macro F1-score", f"{metrics['test_macro_f1'] * 100:.2f}%")
        st.caption(
            f"Dataset: **{metrics['dataset'].upper()}** · Architecture: **{metrics['architecture'].upper()}** "
            f"· Classes: **{metrics['num_classes']}**"
        )
    st.divider()
    st.markdown(
        "**Pipeline**\n"
        "- Audio resampling (`22,050 Hz`, `3.0 s`)\n"
        "- Silence trimming & normalization\n"
        "- 40 MFCCs + Delta + Delta-Delta (`120` channels)\n"
        "- 1D CNN + Bidirectional LSTM + Attention"
    )

view = st.segmented_control(
    "Workspace view",
    ["Predict emotion", "Model performance"],
    default="Predict emotion",
    label_visibility="collapsed",
)

if view == "Predict emotion":
    input_mode = st.segmented_control(
        "Audio input source",
        ["Sample test clips", "Upload audio file", "Record microphone"],
        default="Sample test clips",
    )

    audio_source: Path | bytes | None = None
    source_label: str = ""

    with st.container(border=True):
        if input_mode == "Sample test clips":
            sample_files = sorted(SAMPLES_DIR.glob("*.wav")) if SAMPLES_DIR.exists() else []
            if not sample_files:
                st.info("No sample clips found in `samples/`. Upload an audio file or record via microphone.")
            else:
                selected_name = st.selectbox(
                    "Choose a held-out test clip",
                    options=[f.name for f in sample_files],
                )
                selected_path = SAMPLES_DIR / selected_name
                audio_source = selected_path
                source_label = selected_name
                st.audio(selected_path.read_bytes(), format="audio/wav")

        elif input_mode == "Upload audio file":
            uploaded = st.file_uploader(
                "Upload a speech recording",
                type=["wav", "mp3", "ogg", "flac"],
            )
            if uploaded is not None:
                audio_bytes = uploaded.read()
                audio_source = audio_bytes
                source_label = uploaded.name
                st.audio(audio_bytes)

        else:
            recorded = st.audio_input("Record a 2-3 second speech sample")
            if recorded is not None:
                audio_bytes = recorded.read()
                audio_source = audio_bytes
                source_label = "microphone_recording.wav"
                st.audio(audio_bytes, format="audio/wav")

    if audio_source is not None:
        result_slot = st.container()
        with result_slot.skeleton():
            result = predictor.predict(audio_source)

        emotion = str(result["emotion"])
        confidence = float(result["confidence"])
        probs: dict[str, float] = result["probabilities"]  # type: ignore[assignment]

        with result_slot:
            with st.container(horizontal=True):
                with st.container(border=True):
                    st.metric("Predicted emotion", emotion.capitalize())
                with st.container(border=True):
                    st.metric("Confidence", f"{confidence * 100:.2f}%")
                with st.container(border=True):
                    st.metric("Input clip", source_label or "Audio")

            col_chart, col_plots = st.columns([1, 1.35], gap="large")

            with col_chart:
                with st.container(border=True):
                    st.subheader("Emotion probability distribution", anchor=False)
                    prob_df = pd.DataFrame(
                        [
                            {
                                "Emotion": cls.capitalize(),
                                "Probability": round(prob * 100, 2),
                                "Color": EMOTION_COLORS.get(cls, "#2563eb"),
                            }
                            for cls, prob in sorted(probs.items(), key=lambda item: item[1], reverse=True)
                        ]
                    )
                    chart = (
                        alt.Chart(prob_df)
                        .mark_bar(cornerRadiusEnd=4)
                        .encode(
                            x=alt.X("Probability:Q", title="Confidence (%)", scale=alt.Scale(domain=[0, 100])),
                            y=alt.Y("Emotion:N", sort="-x", title=None),
                            color=alt.Color("Color:N", scale=None, legend=None),
                            tooltip=["Emotion", alt.Tooltip("Probability:Q", format=".2f")],
                        )
                        .properties(height=300)
                    )
                    st.altair_chart(chart)
                    st.dataframe(prob_df[["Emotion", "Probability"]], hide_index=True)

            with col_plots:
                with st.container(border=True):
                    st.subheader("Speech signal & MFCC features", anchor=False)
                    fig = plot_audio_diagnostics(
                        result["audio"],  # type: ignore[arg-type]
                        result["mfcc"],  # type: ignore[arg-type]
                        result["mel_spec"],  # type: ignore[arg-type]
                    )
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)

else:
    if metrics is None:
        st.info("Training metrics are not available yet. Run `python -m src.train` to generate reports.")
    else:
        with st.container(horizontal=True):
            with st.container(border=True):
                st.metric("Test accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
            with st.container(border=True):
                st.metric("Best validation accuracy", f"{metrics['best_val_accuracy'] * 100:.2f}%")
            with st.container(border=True):
                st.metric("Macro F1-score", f"{metrics['test_macro_f1'] * 100:.2f}%")
            with st.container(border=True):
                st.metric("Weighted F1-score", f"{metrics['test_weighted_f1'] * 100:.2f}%")

        history = load_history()
        if history:
            with st.container(border=True):
                st.subheader("Training history", anchor=False)
                hist_df = pd.DataFrame(
                    {
                        "Epoch": list(range(1, len(history["train_acc"]) + 1)),
                        "Train accuracy": [round(v * 100, 2) for v in history["train_acc"]],
                        "Validation accuracy": [round(v * 100, 2) for v in history["val_acc"]],
                    }
                ).melt(id_vars="Epoch", var_name="Split", value_name="Accuracy (%)")
                line = (
                    alt.Chart(hist_df)
                    .mark_line(strokeWidth=2.5)
                    .encode(
                        x=alt.X("Epoch:Q"),
                        y=alt.Y("Accuracy (%):Q", scale=alt.Scale(domain=[0, 100])),
                        color=alt.Color("Split:N"),
                        tooltip=["Epoch", "Split", "Accuracy (%)"],
                    )
                    .properties(height=280)
                )
                st.altair_chart(line)

        cm_path = REPORTS_DIR / "confusion_matrix.png"
        curves_path = REPORTS_DIR / "training_curves.png"
        col1, col2 = st.columns(2)
        if cm_path.exists():
            with col1:
                with st.container(border=True):
                    st.subheader("Confusion matrix", anchor=False)
                    st.image(str(cm_path), width="stretch")
        if curves_path.exists():
            with col2:
                with st.container(border=True):
                    st.subheader("Loss & accuracy curves", anchor=False)
                    st.image(str(curves_path), width="stretch")

        report_txt = REPORTS_DIR / "classification_report.txt"
        if report_txt.exists():
            with st.expander("Detailed classification report"):
                st.code(report_txt.read_text(encoding="utf-8"), language="text")
