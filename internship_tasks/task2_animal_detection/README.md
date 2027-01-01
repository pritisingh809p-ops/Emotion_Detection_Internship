# Animal Detection Model — Internship Task 2

A Streamlit application for detecting supported animal categories in images and videos. It detects multiple animals per frame, labels the species, draws **red boxes around the project's carnivore categories** and displays a count summary.

## Important project/submission note

This folder is intended to be placed inside the existing internship training repository, under `internship_tasks/`, as `task2_animal_detection/`. Do not submit it as an unrelated standalone project if the internship requires the task to extend the original training project. Keep the original Emotion Detection training code and connect this task through the same repository/application structure where appropriate.

This implementation uses the pretrained YOLOv8 nano model with COCO classes (`yolov8n.pt`). It is a working baseline, **not a newly trained custom animal model**. The first run downloads the weights. It supports the COCO animal labels listed below; it cannot identify every species. Predictions depend on image quality, angle, lighting, object size and confidence threshold.

## Features

- Image upload and original-image preview.
- Video upload and original-video preview.
- Multiple supported animals detected in one image/frame.
- Species name and confidence score.
- Red boxes for the configured carnivore labels (`cat`, `dog`, `bear`); green boxes for other supported animal labels.
- Summary of animal and carnivore detections.
- Annotated image/video preview and download.
- Adjustable confidence threshold.

## Supported COCO animal labels

`bird`, `cat`, `dog`, `horse`, `sheep`, `cow`, `elephant`, `bear`, `zebra`, `giraffe`.

The carnivore grouping is a simplified project rule, not a complete biological taxonomy. Review or change `CARNIVORE_CLASSES` in `class_names.py` with your mentor's guidance.

## Requirements

- Windows 10/11, macOS or Linux
- Python 3.10 or 3.11 recommended
- Internet connection on first launch to download YOLO weights

## Setup (Windows / VS Code)

```bash
cd task2_animal_detection
py -3.11 -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If `py -3.11` is not available, install Python 3.11 first. Do not use Python 3.13 for this project unless you have verified all ML packages install and run correctly.

## Project structure

```text
task2_animal_detection/
├── app.py
├── animal_detection.py
├── carnivore_counter.py
├── class_names.py
├── video_detection.py
├── utils.py
├── requirements.txt
└── README.md
```

## How it works

1. Streamlit receives an image or video from the user.
2. YOLOv8 runs object detection on the image or each video frame.
3. Detections outside the supported animal label list are ignored.
4. The app draws bounding boxes and labels. Carnivore labels are red; other supported animal labels are green.
5. The app displays the detection summary and provides an annotated output for preview/download.

## Testing checklist

- Test with a clear image containing one supported animal.
- Test with an image containing several supported animals.
- Test with a cat/dog/bear image to verify the red-box and carnivore count behavior.
- Test a short MP4 video with visible supported animals.
- Test an image with no animals; the app should report zero detections.
- Try multiple confidence thresholds and record false positives/false negatives.

Do not claim that all animals or all species are detected. Check the results manually before final submission.

## Training-project integration

The task specification says to build on the original training project. This folder supplies the Animal Detection feature as an additional task module. The original training project files are not included or modified here because they were not supplied with this ZIP. Integrate this folder into the existing repository and update the main README/navigation so the relationship is clear. If your mentor requires actual shared model/data/code integration, connect it to the original project before submitting.

## Limitations and responsible use

- This is a baseline detector, not a safety-critical wildlife or vehicle-monitoring system.
- COCO contains a limited set of animal classes.
- Small, blurry, partially hidden or unusual animals may be missed or misclassified.
- The carnivore grouping is simplified and should be checked against the project's exact requirements.
- Video summary values are detection counts across processed frames, not unique-animal counts. One animal visible in many frames may be counted repeatedly.
