"""
Streamlit GUI for Task 3: Emotion Detection through Voice (Female Voices Only).
Supports both uploading voice notes (.wav, .mp3, .ogg, .flac) and recording live audio.
"""

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from emotion_detector import EmotionDetector, load_audio

st.set_page_config(
    page_title="Emotion Detection through Voice",
    page_icon="🎙️",
    layout="centered",
)

EMOTION_EMOJI = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😠",
    "neutral": "😐",
    "fear": "😨",
    "surprise": "😲",
}


@st.cache_resource
def get_detector() -> EmotionDetector:
    return EmotionDetector("models/emotion_model.joblib")


def plot_waveform(y: np.ndarray, sr: int):
    fig, ax = plt.subplots(figsize=(7, 2.2))
    times = np.linspace(0, len(y) / sr, num=len(y))
    ax.plot(times, y, color="#4A90E2", linewidth=0.8)
    ax.set_title("Audio Waveform")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def display_result(audio_bytes: bytes, source_label: str):
    detector = get_detector()
    with st.spinner("Analyzing voice and detecting emotion..."):
        result = detector.predict(audio_bytes)

    st.subheader(f"Results ({source_label})")

    if result["status"] == "error":
        st.error(result["message"])
        return

    if result["status"] == "rejected":
        st.warning(result["message"])
        info = result["voice_info"]
        st.info(
            f"Estimated fundamental pitch (F0): **{info['median_f0_hz']} Hz** "
            f"(typical female voice threshold: 155–350 Hz)."
        )
        return

    emotion = result["emotion"]
    emoji = EMOTION_EMOJI.get(emotion, "🎙️")
    conf_pct = result["confidence"] * 100

    st.success(f"Detected Emotion: **{emoji} {emotion.upper()}** ({conf_pct:.1f}% confidence)")

    col1, col2, col3 = st.columns(3)
    col1.metric("Estimated Pitch (F0)", f"{result['voice_info']['median_f0_hz']} Hz")
    col2.metric("Duration", f"{result['duration_sec']} s")
    col3.metric(
        "Inference Mode",
        "Trained ML" if result["mode"] == "ml_model" else "Heuristic Demo",
    )

    if result["mode"] == "heuristic_demo":
        st.caption(
            "Running in heuristic demo mode because `models/emotion_model.joblib` was not found. "
            "Run `python train_model.py --dataset dataset` to train the full ML model."
        )

    st.write("**Emotion Probability Breakdown**")
    st.bar_chart(result["probabilities"])

    y, sr = load_audio(audio_bytes)
    st.pyplot(plot_waveform(y, sr))


def main():
    st.title("🎙️ Emotion Detection through Voice")
    st.write(
        "Upload a voice note or record your voice to detect the speaker's emotion. "
        "**Note:** This system is designed exclusively for **female voices**."
    )

    tab_upload, tab_record = st.tabs(["📁 Upload Voice Note", "🎤 Record Voice"])

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Choose an audio file (.wav, .mp3, .ogg, .flac)",
            type=["wav", "mp3", "ogg", "flac"],
        )
        if uploaded_file is not None:
            audio_bytes = uploaded_file.read()
            st.audio(audio_bytes)
            if st.button("Analyze Uploaded Audio", type="primary"):
                display_result(audio_bytes, uploaded_file.name)

    with tab_record:
        recorded_audio = st.audio_input("Click the microphone to record a voice note")
        if recorded_audio is not None:
            audio_bytes = recorded_audio.getvalue()
            if st.button("Analyze Recorded Audio", type="primary"):
                display_result(audio_bytes, "Recorded Voice")


if __name__ == "__main__":
    main()
