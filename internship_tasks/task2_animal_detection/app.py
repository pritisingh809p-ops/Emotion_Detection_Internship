import streamlit as st
from PIL import Image
import tempfile
import os
from pathlib import Path
import cv2

from animal_detection import AnimalDetector
from video_detection import process_video

st.set_page_config(page_title="Animal Detection", page_icon="🐾", layout="wide")
st.title("🐾 Animal Detection Model")
st.caption("Detect multiple animals in images and videos, classify species, and highlight carnivores.")

@st.cache_resource
def load_detector():
    # Uses YOLOv8 nano COCO weights. The first run downloads yolov8n.pt.
    return AnimalDetector()

try:
    detector = load_detector()
except Exception as exc:
    st.error(f"Could not load the detection model: {exc}")
    st.info("Check your internet connection on the first run and install requirements.txt.")
    st.stop()

st.sidebar.header("Detection settings")
conf = st.sidebar.slider("Confidence threshold", 0.10, 0.90, 0.35, 0.05)
st.sidebar.caption("Higher confidence reduces weak detections but may miss some animals.")

mode = st.radio("Choose input type", ["Image", "Video"], horizontal=True)

if mode == "Image":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        left, right = st.columns(2)
        with left:
            st.subheader("Input preview")
            st.image(image, use_container_width=True)
        with st.spinner("Detecting animals..."):
            annotated, detections = detector.detect_image(image, conf)
        with right:
            st.subheader("Detection preview")
            st.image(annotated, use_container_width=True)
        summary = detector.summarize(detections)
        st.subheader("Detection summary")
        a, b, c = st.columns(3)
        a.metric("Animals detected", summary["total"])
        b.metric("Carnivores detected", summary["carnivores"])
        c.metric("Other animals", summary["other"])
        if summary["carnivores"]:
            st.warning(f"⚠️ {summary['carnivores']} carnivorous animal(s) detected: {', '.join(summary['carnivore_names'])}")
        else:
            st.success("No carnivorous animals detected in this image.")
        if detections:
            st.dataframe(
                [{"Species": d["name"], "Type": d["type"], "Confidence": f'{d["confidence"]:.1%}'}
                 for d in detections],
                use_container_width=True, hide_index=True
            )
        else:
            st.info("No supported animals were detected. Try another image or lower the confidence threshold.")
        from utils import image_to_bytes
        st.download_button("Download annotated image", image_to_bytes(annotated), "animal_detection_result.jpg", "image/jpeg")

else:
    uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    if uploaded:
        st.subheader("Input video preview")
        st.video(uploaded.getvalue())
        if st.button("▶ Detect animals in video", type="primary"):
            suffix = Path(uploaded.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as in_file:
                in_file.write(uploaded.getvalue())
                input_path = in_file.name
            output_path = str(Path(tempfile.gettempdir()) / f"animal_result_{Path(uploaded.name).stem}.mp4")
            progress = st.progress(0)
            status = st.empty()
            try:
                result = process_video(
                    detector, input_path, output_path, conf,
                    progress_callback=lambda value, message: (progress.progress(value), status.info(message))
                )
                st.subheader("Detection preview")
                with open(output_path, "rb") as f:
                    video_bytes = f.read()
                st.video(video_bytes)
                st.download_button("Download annotated video", video_bytes, "animal_detection_result.mp4", "video/mp4")
                st.subheader("Video summary")
                x, y, z = st.columns(3)
                x.metric("Total animal detections", result["total"])
                y.metric("Carnivore detections", result["carnivores"])
                z.metric("Frames processed", result["frames"])
                if result["carnivores"]:
                    st.warning(f"⚠️ Carnivores detected in the video: {result['carnivores']} detection(s).")
                else:
                    st.success("No carnivorous animals were detected in the processed video.")
                if result["species_counts"]:
                    st.write("Species detections:", result["species_counts"])
            except Exception as exc:
                st.error(f"Video processing failed: {exc}")
            finally:
                for path in (input_path,):
                    try:
                        os.remove(path)
                    except OSError:
                        pass

st.divider()
st.caption("Note: This starter implementation uses pretrained COCO classes. It detects supported animal categories, not every animal species. Model predictions can be incorrect; review results before using them.")
