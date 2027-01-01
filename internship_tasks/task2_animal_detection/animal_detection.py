from collections import Counter
from PIL import Image
import numpy as np
from ultralytics import YOLO

from class_names import ANIMAL_CLASSES, CARNIVORE_CLASSES

class AnimalDetector:
    def __init__(self, weights="yolov8n.pt"):
        self.model = YOLO(weights)

    def detect_image(self, image, confidence=0.35):
        if isinstance(image, Image.Image):
            rgb = np.array(image.convert("RGB"))
        else:
            rgb = np.asarray(image)
        result = self.model.predict(source=rgb, conf=confidence, verbose=False)[0]
        detections = []
        annotated = rgb.copy()

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                name = self.model.names.get(class_id, str(class_id))
                if name not in ANIMAL_CLASSES:
                    continue
                score = float(box.conf.item())
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                is_carnivore = name in CARNIVORE_CLASSES
                color = (235, 45, 45) if is_carnivore else (30, 180, 70)
                label = f"{name} {score:.0%}"
                # Draw directly with OpenCV for consistent rendering.
                import cv2
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
                cv2.putText(annotated, label, (x1, max(22, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
                detections.append({
                    "name": name, "confidence": score,
                    "type": "Carnivore" if is_carnivore else "Other animal",
                    "box": (x1, y1, x2, y2)
                })
        return Image.fromarray(annotated), detections

    @staticmethod
    def summarize(detections):
        carnivores = [d for d in detections if d["type"] == "Carnivore"]
        return {
            "total": len(detections),
            "carnivores": len(carnivores),
            "other": len(detections) - len(carnivores),
            "carnivore_names": sorted(set(d["name"] for d in carnivores))
        }
