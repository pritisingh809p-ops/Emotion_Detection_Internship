# Project Report: Emotion Detection through Voice

## 1. Objective

Build a machine learning system with a graphical user interface (GUI) capable of:
1. Accepting both **recorded voice** and **uploaded voice notes**.
2. Verifying that the speaker is **female** and rejecting non-female voices with a clear user prompt.
3. Classifying the speaker's emotion (e.g., *happy*, *sad*, *angry*, *neutral*, *fear*, *surprise*).

## 2. System Design

- **Frontend (`app.py`):** Streamlit web GUI featuring separate tabs for file upload and live microphone recording (`st.audio_input`), audio playback, waveform visualization, and emotion probability bar charts.
- **Core Engine (`emotion_detector.py`):** Handles audio decoding, silence trimming, pitch/gender verification, MFCC/Chroma/ZCR/RMS/Spectral Centroid feature extraction, and inference.
- **Training Pipeline (`train_model.py`):** End-to-end training script that reads emotion-labeled folders, scales features, trains an `MLPClassifier`, prints a classification report, and saves the bundle to `models/emotion_model.joblib`.
- **Automation (`setup.bat`, `run_app.bat`):** One-click Windows scripts for environment setup and app launch.

## 3. Testing & Verification

Unit tests in `tests/test_emotion_detector.py` verify feature vector dimensionality, pitch estimation accuracy for synthetic female vs. male frequencies, female-voice gating logic, and fallback prediction output validity.
