import cv2
from collections import Counter

def process_video(detector, input_path, output_path, confidence=0.35, progress_callback=None):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("The uploaded video could not be opened.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 120:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("The video has invalid dimensions.")

    writer = cv2.VideoWriter(
        output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create the output video.")

    total_detections = 0
    carnivore_detections = 0
    species_counts = Counter()
    frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # OpenCV frames are BGR; convert to RGB for the detector.
            from PIL import Image
            annotated, detections = detector.detect_image(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), confidence)
            out_bgr = cv2.cvtColor(__import__("numpy").array(annotated), cv2.COLOR_RGB2BGR)
            writer.write(out_bgr)
            frames += 1
            total_detections += len(detections)
            for item in detections:
                species_counts[item["name"]] += 1
                if item["type"] == "Carnivore":
                    carnivore_detections += 1
            if progress_callback and total_frames > 0:
                progress_callback(min(frames / total_frames, 1.0), f"Processed {frames}/{total_frames} frames")
    finally:
        cap.release()
        writer.release()

    if frames == 0:
        raise RuntimeError("No readable frames were found in the video.")
    if progress_callback:
        progress_callback(1.0, "Video processing completed.")
    return {
        "total": total_detections,
        "carnivores": carnivore_detections,
        "frames": frames,
        "species_counts": dict(species_counts)
    }
