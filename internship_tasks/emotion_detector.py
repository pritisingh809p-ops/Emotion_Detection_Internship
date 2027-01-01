"""
Core audio processing, female voice verification, feature extraction,
and emotion detection logic for Task 3: Emotion Detection through Voice.
"""

from __future__ import annotations

import os
from typing import Dict, Tuple, Union

import io
import joblib
import librosa
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Standard emotions supported by the model
EMOTION_LABELS = ["happy", "sad", "angry", "neutral", "fear", "surprise"]

# Fundamental frequency (F0) thresholds in Hz for heuristic female voice screening.
# Typical adult female fundamental frequency averages ~165-255 Hz (speech range ~155-320 Hz).
# Typical adult male fundamental frequency averages ~85-155 Hz.
FEMALE_F0_MIN_HZ = 155.0
FEMALE_F0_MAX_HZ = 350.0


def load_audio(audio_source: Union[str, bytes, io.BytesIO], sr: int = 22050) -> Tuple[np.ndarray, int]:
    """Load an audio file path or byte stream into a mono numpy array."""
    if isinstance(audio_source, bytes):
        audio_source = io.BytesIO(audio_source)
    y, sample_rate = librosa.load(audio_source, sr=sr, mono=True)
    # Trim leading and trailing silence
    y_trimmed, _ = librosa.effects.trim(y, top_db=25)
    if len(y_trimmed) < int(sr * 0.2):
        return y, sample_rate
    return y_trimmed, sample_rate


def estimate_pitch_hz(y: np.ndarray, sr: int) -> Tuple[float, float]:
    """
    Estimate median fundamental frequency (F0) in Hz using librosa.yin.
    Returns (median_f0_hz, voiced_ratio).
    """
    if len(y) == 0:
        return 0.0, 0.0

    f0 = librosa.yin(y, fmin=60, fmax=400, sr=sr)
    # Filter out extreme/unvoiced frame artifacts
    rms = librosa.feature.rms(y=y)[0]
    min_len = min(len(f0), len(rms))
    f0 = f0[:min_len]
    rms = rms[:min_len]

    energy_threshold = np.percentile(rms, 30) if len(rms) > 0 else 0.0
    voiced_mask = (rms >= energy_threshold) & (f0 > 65.0) & (f0 < 395.0)
    voiced_f0 = f0[voiced_mask]

    if len(voiced_f0) == 0:
        return 0.0, 0.0

    median_f0 = float(np.median(voiced_f0))
    voiced_ratio = float(len(voiced_f0) / len(f0))
    return median_f0, voiced_ratio


def is_female_voice(
    y: np.ndarray,
    sr: int,
    gender_model_path: str = "models/gender_model.joblib",
) -> Tuple[bool, Dict[str, float]]:
    """
    Verify whether the audio likely belongs to a female speaker.
    Uses a trained gender classifier if available, otherwise falls back
    to fundamental frequency (pitch/F0) screening.
    """
    median_f0, voiced_ratio = estimate_pitch_hz(y, sr)

    if os.path.exists(gender_model_path):
        bundle = joblib.load(gender_model_path)
        scaler: StandardScaler = bundle["scaler"]
        clf = bundle["model"]
        feats = extract_features(y, sr).reshape(1, -1)
        feats_scaled = scaler.transform(feats)
        pred = clf.predict(feats_scaled)[0]
        proba = clf.predict_proba(feats_scaled)[0]
        classes = list(clf.classes_)
        female_prob = float(proba[classes.index("female")]) if "female" in classes else 0.0
        return pred == "female", {
            "median_f0_hz": round(median_f0, 2),
            "voiced_ratio": round(voiced_ratio, 3),
            "female_confidence": round(female_prob, 3),
            "method": 1.0,  # ML model
        }

    # Heuristic fallback using fundamental frequency (F0)
    is_female = FEMALE_F0_MIN_HZ <= median_f0 <= FEMALE_F0_MAX_HZ
    confidence = 0.0
    if median_f0 > 0:
        if is_female:
            # Higher confidence closer to the center of the typical female range (~210 Hz)
            dist = abs(median_f0 - 210.0)
            confidence = max(0.55, min(0.95, 1.0 - (dist / 250.0)))
        else:
            confidence = max(0.05, min(0.45, median_f0 / (FEMALE_F0_MIN_HZ * 2.5)))

    return is_female, {
        "median_f0_hz": round(median_f0, 2),
        "voiced_ratio": round(voiced_ratio, 3),
        "female_confidence": round(confidence, 3),
        "method": 0.0,  # Pitch heuristic
    }


def extract_features(y: np.ndarray, sr: int = 22050, n_mfcc: int = 40) -> np.ndarray:
    """
    Extract a fixed-length acoustic feature vector for emotion classification:
    - Mean MFCCs (n_mfcc)
    - Delta MFCCs (n_mfcc)
    - Chroma STFT mean (12)
    - Zero-Crossing Rate mean (1)
    - RMS Energy mean (1)
    - Spectral Centroid mean (1)
    Total length = 2 * n_mfcc + 15 (95 features for n_mfcc=40)
    """
    if len(y) == 0:
        return np.zeros(2 * n_mfcc + 15, dtype=np.float32)

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfccs_mean = np.mean(mfccs, axis=1)
    mfccs_delta = np.mean(librosa.feature.delta(mfccs), axis=1)

    stft = np.abs(librosa.stft(y))
    chroma_mean = np.mean(librosa.feature.chroma_stft(S=stft, sr=sr), axis=1)

    zcr_mean = np.mean(librosa.feature.zero_crossing_rate(y), axis=1)
    rms_mean = np.mean(librosa.feature.rms(y=y), axis=1)
    centroid_mean = np.mean(librosa.feature.spectral_centroid(S=stft, sr=sr), axis=1)

    feature_vector = np.hstack(
        [mfccs_mean, mfccs_delta, chroma_mean, zcr_mean, rms_mean, centroid_mean]
    )
    return feature_vector.astype(np.float32)


class EmotionDetector:
    """Wrapper for loading a trained emotion model and running inference."""

    def __init__(self, model_path: str = "models/emotion_model.joblib") -> None:
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.labels = EMOTION_LABELS
        self.load_model()

    def load_model(self) -> None:
        if os.path.exists(self.model_path):
            bundle = joblib.load(self.model_path)
            self.model = bundle["model"]
            self.scaler = bundle["scaler"]
            self.labels = bundle.get("labels", EMOTION_LABELS)
        else:
            # Create a lightweight demo fallback classifier so the GUI runs out-of-the-box
            self.scaler = StandardScaler()
            self.model = None

    def _acoustic_fallback_predict(self, y: np.ndarray, sr: int) -> Tuple[str, Dict[str, float]]:
        """
        Lightweight acoustic heuristic fallback when no trained .joblib model is present.
        Encourages the user to run train_model.py for full ML accuracy.
        """
        rms = float(np.mean(librosa.feature.rms(y=y)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
        f0, _ = estimate_pitch_hz(y, sr)

        scores = {label: 0.1 for label in EMOTION_LABELS}
        if rms > 0.06 and f0 > 220:
            scores["happy"] += 0.45
            scores["surprise"] += 0.25
        elif rms > 0.07 and zcr > 0.10:
            scores["angry"] += 0.50
            scores["fear"] += 0.20
        elif rms < 0.03 and f0 < 200:
            scores["sad"] += 0.50
            scores["neutral"] += 0.20
        elif zcr > 0.11:
            scores["fear"] += 0.40
            scores["surprise"] += 0.20
        else:
            scores["neutral"] += 0.45
            scores["happy"] += 0.15

        total = sum(scores.values())
        probs = {k: round(v / total, 4) for k, v in scores.items()}
        predicted_label = max(probs, key=probs.get)
        return predicted_label, probs

    def predict(
        self, audio_source: Union[str, bytes, io.BytesIO], sr: int = 22050
    ) -> Dict[str, object]:
        """
        Full pipeline:
        1. Load & trim audio
        2. Verify female voice (reject non-female voices)
        3. Extract acoustic features
        4. Predict emotion label and probability distribution
        """
        y, sample_rate = load_audio(audio_source, sr=sr)
        if len(y) == 0:
            return {
                "status": "error",
                "message": "The audio clip appears to be empty. Please upload or record a valid voice note.",
            }

        female_ok, voice_info = is_female_voice(y, sample_rate)
        if not female_ok:
            return {
                "status": "rejected",
                "message": "Non-female voice detected. This model is designed exclusively for female voices — please upload or record a female voice instead.",
                "voice_info": voice_info,
            }

        if self.model is not None and self.scaler is not None:
            features = extract_features(y, sample_rate).reshape(1, -1)
            features_scaled = self.scaler.transform(features)
            proba = self.model.predict_proba(features_scaled)[0]
            probs = {
                str(label): round(float(p), 4)
                for label, p in zip(self.labels, proba)
            }
            emotion = max(probs, key=probs.get)
            mode = "ml_model"
        else:
            emotion, probs = self._acoustic_fallback_predict(y, sample_rate)
            mode = "heuristic_demo"

        return {
            "status": "success",
            "emotion": emotion,
            "confidence": probs[emotion],
            "probabilities": probs,
            "voice_info": voice_info,
            "mode": mode,
            "sample_rate": sample_rate,
            "duration_sec": round(len(y) / sample_rate, 2),
        }
