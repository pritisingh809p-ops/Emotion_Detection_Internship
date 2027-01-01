"""
Training script for the Emotion Detection model (female voices only)
and optional Gender Verification model.

Supports datasets structured like RAVDESS or custom folders organized by emotion:
    dataset/
      happy/*.wav
      sad/*.wav
      angry/*.wav
      neutral/*.wav
      fear/*.wav
      surprise/*.wav
"""

from __future__ import annotations

import argparse
import glob
import os

import joblib
import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from emotion_detector import EMOTION_LABELS, extract_features, load_audio


def load_dataset_from_folders(dataset_dir: str):
    """Load audio files from dataset_dir/<emotion_label>/*.wav."""
    X, y = [], []
    for label in EMOTION_LABELS:
        folder = os.path.join(dataset_dir, label)
        if not os.path.isdir(folder):
            continue
        for wav_path in glob.glob(os.path.join(folder, "*.wav")):
            audio, sr = load_audio(wav_path)
            X.append(extract_features(audio, sr))
            y.append(label)
    return np.array(X), np.array(y)


def train_emotion_model(dataset_dir: str, output_path: str = "models/emotion_model.joblib"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    X, y = load_dataset_from_folders(dataset_dir)
    if len(X) == 0:
        raise ValueError(
            f"No .wav files found in {dataset_dir}. "
            f"Expected subfolders named: {', '.join(EMOTION_LABELS)}"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(set(y)) > 1 else None
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        alpha=0.001,
        max_iter=500,
        random_state=42,
    )
    clf.fit(X_train_scaled, y_train)

    y_pred = clf.predict(X_test_scaled)
    print("=== Emotion Model Evaluation ===")
    print(classification_report(y_test, y_pred))

    joblib.dump(
        {"model": clf, "scaler": scaler, "labels": list(clf.classes_)},
        output_path,
    )
    print(f"Saved trained emotion model to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the female-voice emotion detector.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset",
        help="Path to emotion-labeled audio folders.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/emotion_model.joblib",
        help="Destination path for the trained model bundle.",
    )
    args = parser.parse_args()
    train_emotion_model(args.dataset, args.output)
