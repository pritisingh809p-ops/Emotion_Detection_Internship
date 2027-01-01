# Task 3: Emotion Detection through Voice

A Python & Streamlit application that detects emotions from **female voices** via either **uploaded voice notes** or **live microphone recording**. If a non-female voice is detected, the app prompts the user to upload or record a female voice instead.

## Project Structure

```text
task3_emotion_detection_voice/
├── tests/
│   └── test_emotion_detector.py   # Unit tests for pitch, features & prediction
├── models/                        # Saved trained ML model (.joblib)
├── .gitignore
├── app.py                         # Streamlit GUI (upload + record)
├── emotion_detector.py            # Audio loading, female-voice filter & inference
├── train_model.py                 # Script to train the emotion classifier
├── DATASET_AND_MODEL.md           # Dataset & model architecture guide
├── PROJECT_REPORT.md              # Project overview, methodology & results
├── README.md                      # Quick-start instructions
├── requirements.txt               # Python dependencies
├── run_app.bat                    # Windows launcher for the GUI
└── setup.bat                      # Windows virtual environment setup script
```

## Quick Start (Windows)

1. Double-click `setup.bat` (creates a `venv` and installs all dependencies).
2. Double-click `run_app.bat` to open the Streamlit GUI in your browser.
3. Upload a `.wav/.mp3/.ogg/.flac` voice note or click the microphone to record live audio.

## Training Your Own Model

Organize female voice samples into subfolders under `dataset/`:

```text
dataset/
├── happy/
├── sad/
├── angry/
├── neutral/
├── fear/
└── surprise/
```

Then run:

```bash
python train_model.py --dataset dataset --output models/emotion_model.joblib
```

## Running Tests

```bash
pytest
```
