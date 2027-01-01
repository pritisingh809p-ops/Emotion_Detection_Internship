# Dataset & Model Documentation

## Recommended Datasets (Female Voices)

- **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song):** Contains 24 actors (12 female, 12 male) speaking/singing with 8 emotions. Filter for even actor IDs (`02`, `04`, ..., `24`) to train exclusively on female voices.
- **TESS (Toronto Emotional Speech Set):** 2,800 audio recordings spoken by two female actresses across 7 emotions (`angry`, `disgust`, `fear`, `happy`, `pleasant surprise`, `sad`, `neutral`).
- **CREMA-D:** Crowd-sourced emotional multimodal actors dataset; filter by female speaker metadata.

## Acoustic Feature Pipeline

1. **Preprocessing:** Mono conversion at `22,050 Hz` and silence trimming (`top_db=25`).
2. **Female Voice Screening:** Fundamental frequency ($F_0$) estimation via `librosa.yin`. Voices outside `155–350 Hz` (or classified as non-female by an optional `models/gender_model.joblib`) are rejected with a prompt to provide a female voice.
3. **Feature Extraction (95 dimensions):**
   - 40 mean MFCCs
   - 40 delta MFCCs
   - 12 Chroma STFT means
   - Zero-Crossing Rate (ZCR) mean
   - RMS Energy mean
   - Spectral Centroid mean

## Model Architecture

- **Classifier:** `scikit-learn` `MLPClassifier` with two hidden layers `(256, 128)`, ReLU activation, and L2 regularization (`alpha=0.001`), paired with `StandardScaler`.
- **Output:** Probability distribution across `happy`, `sad`, `angry`, `neutral`, `fear`, and `surprise`.
- **Fallback:** If `models/emotion_model.joblib` has not been trained yet, the GUI runs in a transparent heuristic demo mode so the interface can be tested immediately.
