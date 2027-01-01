ANIMAL DETECTION MODEL
Internship Project Report – Task 2

1. Abstract
The Animal Detection Model is a computer vision-based application developed using Python and YOLOv8. It detects and classifies supported animals in images and videos. The system identifies multiple animals, highlights configured carnivorous animals using red bounding boxes and displays their detection count. A Streamlit GUI allows users to upload images and videos and preview the detection results.

2. Introduction
Animal detection is an important application of Artificial Intelligence and Computer Vision. This project automates animal identification using a deep learning-based object detection model. It helps detect animals, identify their categories and display results through a user-friendly interface.

3. Objectives
Detect multiple animals in images and videos.

Identify supported animal categories.

Highlight configured carnivores using red boxes.

Display animal and carnivore counts.

Provide an interactive GUI.

Preview and download detection results.

4. Technologies Used
Technology

Purpose

Python

Programming

YOLOv8

Object detection

OpenCV

Image and video processing

Streamlit

GUI development

NumPy

Image array processing

Pillow

Image handling

5. System Requirements
Hardware:

Computer or laptop

Minimum 8 GB RAM recommended

Internet connection

Software:

Windows 10/11

Python 3.10 or 3.11

Visual Studio Code

Required Python libraries

6. Methodology
The system works through the following steps:

User uploads an image or video.

The application processes the input.

YOLOv8 detects supported animals.

Detected animals are classified by species.

Configured carnivores are highlighted in red.

Other supported animals are highlighted in green.

Detection results and counts are displayed.

7. Model Description
The project uses the pretrained YOLOv8 object detection model to identify animals.

Currently supported categories include:

Bird

Cat

Dog

Horse

Sheep

Cow

Elephant

Bear

Zebra

Giraffe

The model predicts animal locations, species labels and confidence scores.

8. GUI Features
The Streamlit application provides:

Image upload and preview.

Video upload and preview.

Multiple animal detection.

Species classification.

Red bounding boxes for configured carnivores.

Green bounding boxes for other animals.

Detection summary and download options.

9. Results and Output
The application displays detected animals with bounding boxes, species names and confidence scores. It also displays the total animal count and configured carnivore count.

Add your project screenshots here:

Application home screen.

Image detection result.

Carnivore detection result.

Video detection result.

10. Applications
Wildlife monitoring.

Farm animal monitoring.

Animal research.

Wildlife photography.

Educational purposes.

11. Limitations
The current pretrained model supports limited animal categories.

Some animals may be incorrectly detected.

Small or hidden animals may be missed.

Video counts represent detections across frames, not unique animals.

12. Future Scope
Train a custom model with more animal species.

Improve detection accuracy.

Add real-time camera detection.

Implement animal tracking.

Expand the animal classification dataset.

13. Conclusion
The Animal Detection Model demonstrates the use of Artificial Intelligence and Computer Vision for detecting and classifying animals in images and videos. Using YOLOv8 and Streamlit, the system provides an interactive platform for animal detection, carnivore identification and result visualization.

14. References
YOLOv8 – https://docs.ultralytics.com/

OpenCV – https://docs.opencv.org/

Streamlit – https://docs.streamlit.io/

Python – https://www.python.org/

15. How to Run
Run the following commands from the VS Code terminal inside the project root directory (`Emotion_Detection`):

```powershell
# 1. Navigate to the Task 2 folder
cd internship_tasks\task2_animal_detection

# 2. Install required dependencies
python -m pip install ultralytics opencv-python streamlit numpy pillow

# 3. Launch the Streamlit application
python -m streamlit run app.py
