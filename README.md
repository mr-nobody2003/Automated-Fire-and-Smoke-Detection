# 🔥 Automated Fire and Smoke Detection using Machine Learning Technique

A real-time **Fire and Smoke Detection System** built using **YOLOv8s**, **OpenCV**, and **PyTorch**. The system detects fire and smoke from a live webcam or CCTV video feed and provides instant visual and voice alerts to improve early fire detection and safety monitoring.

---

## 📌 Overview

Traditional fire detection systems such as smoke sensors and heat detectors often suffer from delayed detection, false alarms, and limited situational awareness. This project leverages Computer Vision and Deep Learning to perform real-time fire and smoke detection from live video streams.

The application is capable of:

- 🔥 Detecting fire in real-time
- 💨 Detecting smoke in real-time
- 📹 Processing live webcam/CCTV video
- 🔊 Providing voice alerts
- 🖥 Displaying an interactive detection dashboard
- ⚡ Utilizing GPU acceleration (CUDA/MPS) when available

---

## 🚀 Features

- Real-time object detection using YOLOv8s
- Automatic GPU/CPU device detection
- Voice alert system
- Live FPS monitoring
- Detection confidence display
- Fullscreen mode support
- Fire and Smoke classification
- Cross-platform support
  - Windows
  - Linux
  - macOS

---

## 🛠 Tech Stack

| Category | Technology |
|----------|------------|
| Language | Python 3.x |
| Deep Learning | YOLOv8s (Ultralytics) |
| Computer Vision | OpenCV |
| Framework | PyTorch |
| Numerical Computing | NumPy |
| Model Training | Kaggle Notebook |
| IDE | Visual Studio Code |

---

## 📂 Project Structure

```
Fire-Smoke-Detection/
|── code/
|   |── app.py              # Main application
|   └── best.pt             # Trained YOLOv8s model
└── assets/
    └── screenshots/
```

---

## 📦 Installation

### 1. Clone Repository

```bash
git clone https://github.com/mr-nobody2003/Automated-Fire-and-Smoke-Detection.git

cd fire-smoke-detection
```

### 2. Install Dependencies

```bash
pip install ultralytics opencv-python numpy torch pyttsx3
```

---

## ▶️ Run the Application

```bash
python app.py
```

The webcam will open automatically.

Controls:

| Key | Action |
|------|--------|
| F | Fullscreen |
| ESC | Exit Fullscreen |
| Q | Quit Application |

---

## ⚙️ Detection Pipeline

```
Live Camera
      │
      ▼
OpenCV Video Capture
      │
      ▼
YOLOv8s Inference
      │
      ▼
Fire / Smoke Detection
      │
      ▼
Bounding Boxes
      │
      ▼
Voice Alert + Live Dashboard
```

---

## 📊 Model Information

- Model: YOLOv8s
- Input Size: 640 × 640 x 3        (Height × Width × RGB Channels)
- Classes:
  - Fire
  - Smoke
- Confidence Threshold: 0.50

---

## 📈 Performance

### Training Performance

| Metric | Score |
|---------|------|
| mAP@0.5 | 0.953 |
| Precision | 0.95 |
| Recall | 0.91 |
| F1 Score | 0.91 |

### Test Performance

| Metric | Score |
|---------|------|
| mAP@0.5 | 0.734 |
| Precision | 0.81 |
| Recall | 0.72 |
| F1 Score | 0.72 |

---

## 💻 System Requirements

Minimum:

- Python 3.9+
- Webcam
- 8 GB RAM
- Intel i5 or equivalent

Recommended:

- NVIDIA GPU (CUDA)
- 16 GB RAM

---

## 📸 Sample Output

The application displays:

- Bounding boxes around detected fire/smoke
- Confidence score
- FPS counter
- Device information
- Live monitoring dashboard
- Voice warning alerts

---

## 🔔 Alert System

When fire or smoke is detected, the system:

- Highlights the object
- Displays warning messages
- Announces a voice alert
- Prevents repeated alerts using cooldown timing

---

## 🔮 Future Improvements

- Integration with CCTV systems
- IoT-based alarm activation
- SMS/Email emergency notifications
- Cloud monitoring dashboard
- Mobile application integration

---

## 📚 Dataset

The model was trained on a Fire and Smoke Detection dataset containing annotated images in YOLO format.

Dataset: [Fire/Smoke Detection YOLO v9 Dataset](https://www.kaggle.com/datasets/roscoekerby/firesmoke-detection-yolo-v9)

Classes:

- Fire
- Smoke

Resolution:

- 640 × 640 x 3  (Height × Width × RGB Channels)