# 🦺 PPE Compliance Detector Across Camera Viewpoints

> **BTech Final Year Project** — AI-powered real-time Personal Protective Equipment (PPE) detection and safety compliance monitoring system for construction sites using YOLOv8 and Streamlit.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20App-FF4B4B?logo=streamlit&logoColor=white)](https://ppe-compliance-detector.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)
![mAP@50](https://img.shields.io/badge/mAP%4050-91.6%25-brightgreen)
![License](https://img.shields.io/badge/Dataset-CC%20BY%204.0-lightgrey)

🌐 **Live Web App**: [https://ppe-compliance-detector.streamlit.app/](https://ppe-compliance-detector.streamlit.app/)

---

## 📌 Project Overview

Construction sites are high-risk environments where PPE compliance directly impacts worker safety. This system uses a trained deep learning model to automatically detect safety equipment (helmets, vests, boots, gloves) worn by workers across multiple camera viewpoints — frontal, side, top-down, and distant.

The dashboard provides:
- **Image-based PPE audit** with compliance status
- **Video file surveillance** with frame-by-frame processing and auto-save
- **Real-time webcam monitoring** with live bounding box overlays

---

## 🎯 Key Features

| Feature | Description |
|---|---|
| 🔍 Image Upload & Audit | Upload construction site photos for instant PPE detection |
| 🎬 Video File Surveillance | Process recorded CCTV footage with automatic output saving |
| 📹 Live Webcam Detection | Real-time monitoring via webcam with live telemetry |
| 🧠 Smart False-Positive Filter | Removes background poles/scaffolding misclassified as workers |
| 📊 Compliance Status Banner | Auto-detects COMPLIANT ✅ or VIOLATION 🚨 based on results |
| 🎨 Color KPI Dashboard | Live worker/helmet/vest count metrics with colored cards |
| ⚡ Playback Speed Control | 0.5x, 1.0x, 1.5x, 2.0x video processing speed options |
| ⬇️ Download Processed Video | One-click download of annotated output video |
| 🎛️ Adjustable Image/Video Size | Sliders to control display width for image and video tabs |

---

## 🏗️ System Architecture

```
Input (Image / Video / Webcam)
        │
        ▼
  OpenCV Frame Capture
        │
        ▼
  YOLOv8 Nano Inference
  (best_model_baseline.pt)
        │
        ▼
  Smart False-Positive Filter
  (Removes background artifacts)
        │
        ▼
  Bounding Box Annotation
  (Class Name + Confidence %)
        │
        ▼
  Streamlit Live Dashboard
  (Compliance Status + Telemetry)
```

---

## 📂 Project Structure

```
C:\Computer vision project\
│
├── app.py                        # Main Streamlit dashboard application
├── app_backup.py                 # Backup of original single-tab app.py
├── train.py                      # Model training script
├── predict.py                    # Single image inference script
├── viewpoint_test.py             # Multi-viewpoint robustness testing
│
├── best_model_baseline.pt        # ✅ Trained YOLOv8 Nano model weights (DO NOT DELETE)
├── yolov8n.pt                    # Pretrained YOLOv8 Nano base weights
│
├── new_ppe_dataset/              # Extended dataset with 16 classes (8845 images, Roboflow v2)
│   └── Construction PPE.v2i.yolov8/
├── roboflow_new_dataset/         # Worker hardhat vest dataset
├── worker_ppe_working_copy/      # Merged working dataset (9497 train images)
├── converted_ppe_dataset/        # Preprocessed/converted dataset (7483 images)
│
├── runs/                         # YOLO training and prediction outputs
│   └── detect/
│       ├── PPE_Results/          # Training runs (first_training, first_training-2)
│       ├── predict*/             # Inference results on test images
│       └── val*/                 # Validation results
│
├── test_images/                  # Sample test images
├── test_videos/                  # Input video files for testing
├── saved_videos/                 # Processed output videos (auto-saved here)
├── saved_images/                 # Saved output images
├── viewpoint_tests/              # Viewpoint robustness test images
│   ├── front/
│   ├── side/
│   ├── top/
│   └── distant/
│
└── venv/                         # Python virtual environment (DO NOT DELETE)
```

---

## 🤖 Model Details

| Property | Value |
|---|---|
| **Architecture** | YOLOv8 Nano (`yolov8n`) |
| **Weights File** | `best_model_baseline.pt` |
| **Training Epochs** | 15 |
| **Input Resolution** | 416 × 416 px |
| **Batch Size** | 4 |
| **Device** | CPU |
| **Optimizer** | AdamW |

### Detected Classes
`boots` · `gloves` · `helmet` · `human` · `vest`

### Benchmark Results (`best_model_baseline.pt`)

| Metric | Value |
|---|---|
| **mAP@50** | **91.6%** |
| **mAP@50-95** | **71.4%** |
| **Precision** | **89.5%** |
| **Recall** | **88.9%** |

### Training Loss Progression

| Epoch | Box Loss | Cls Loss | mAP@50 |
|---|---|---|---|
| 1 | 1.172 | 1.263 | 77.9% |
| 5 | 0.958 | 0.724 | 83.0% |
| 10 | 0.784 | 0.476 | 87.0% |
| 15 | 0.676 | 0.375 | **91.6%** |

---

## 🗃️ Dataset

| Dataset | Source | Classes | Images |
|---|---|---|---|
| Construction PPE Detection v1 | Roboflow Universe | 5 | ~1800 |
| Construction PPE v2 (Extended) | Roboflow Universe | 16 | 8845 |
| Worker Hardhat & Vest | Roboflow Universe | 5 | 9497 |
| Combined Working Copy | Merged | 5 | 9497 |

> Dataset sourced from [Roboflow Universe](https://universe.roboflow.com/) — annotated in YOLOv8 format.

---

## 🛠️ Setup & Installation

### Prerequisites
- Python 3.10 or 3.12
- pip
- Webcam (optional, for live detection tab)

### 1. Download / Clone the Project
```
Ensure all files are placed in: C:\Computer vision project\
```

### 2. Create Virtual Environment
```powershell
cd "C:\Computer vision project"
python -m venv venv
```

### 3. Activate Virtual Environment
```powershell
.\venv\Scripts\activate
```

### 4. Install Dependencies
```powershell
pip install streamlit ultralytics opencv-python pillow
```

---

## 🚀 Running the Application

> ⚠️ **IMPORTANT**: Always use the **venv Streamlit**, NOT the system-wide one.
> Running `streamlit run app.py` directly will cause `ModuleNotFoundError: No module named 'ultralytics'`

```powershell
cd "C:\Computer vision project"
.\venv\Scripts\streamlit.exe run app.py
```

The app will open automatically in your browser at:
```
http://localhost:8501
```

---

## 🖥️ Dashboard Usage Guide

### Tab 1: 📁 Image Inspection & Audit
1. Click **Browse files** to upload a construction site image (`.jpg`, `.png`).
2. Adjust the **Confidence Threshold** slider (default `0.35`).
3. Use the **Image Display Size** slider to control output image width (250–600px).
4. Enable/disable the **Smart False-Positive Filter** checkbox.
5. Click **🚀 Run Safety Compliance Audit**.
6. View annotated result, KPI metrics, and compliance status banner.

### Tab 2: 🎬 Video File Surveillance
1. Upload an MP4/AVI/MOV/MKV construction site video.
2. Set detection confidence and playback speed (`0.5x` to `2.0x`).
3. Use the **Video Display Size** slider to control player width.
4. Click **▶️ Process & Play Video**.
5. Watch live frame-by-frame detection with progress bar.
6. After processing, click **⬇️ Download Processed Video**.
7. Output auto-saved in `saved_videos/detected_<videoname>.mp4`.

### Tab 3: 📹 Real-Time Live Stream Surveillance
1. Set **Camera Device Index** (`0` = built-in, `1` = external USB).
2. Adjust **Confidence Threshold**.
3. Click **▶️ Start Live Stream**.
4. View real-time PPE bounding boxes and live worker/helmet/vest count badges.
5. Click **⏹️ Stop Stream** to safely release the camera.

---

## 🧪 Viewpoint Testing

Robustness of the model across camera angles was evaluated using `viewpoint_test.py`:

| Viewpoint | Test Images Location |
|---|---|
| Front | `viewpoint_tests/front/` |
| Side | `viewpoint_tests/side/` |
| Top-Down | `viewpoint_tests/top/` |
| Distant | `viewpoint_tests/distant/` |

Run viewpoint tests:
```powershell
.\venv\Scripts\python.exe viewpoint_test.py
```

---

## ⚙️ Configuration Tips

| Scenario | Recommended Confidence |
|---|---|
| Indoor close-up workers | `0.30 – 0.35` |
| Outdoor construction site | `0.35 – 0.45` |
| Distant CCTV / perimeter | `0.25 – 0.35` |
| Eliminating false poles/scaffolding | `≥ 0.40` + Smart Filter ON |

---

## 📄 Scripts Reference

| File | Purpose |
|---|---|
| `app.py` | Main Streamlit dashboard (image, video, webcam tabs) |
| `train.py` | Train YOLOv8 on custom dataset |
| `predict.py` | Single-image PPE detection from CLI |
| `viewpoint_test.py` | Multi-angle robustness evaluation |
| `app_backup.py` | Backup of original single-tab app |

---

## 🔮 Future Scope

- [ ] Retrain on expanded violation-class dataset (`no helmet`, `no vest` classes)
- [ ] Add automatic violation alert system (email/SMS notification)
- [ ] Export per-session compliance report as PDF
- [ ] Deploy on Raspberry Pi / Jetson Nano for edge-camera use
- [ ] Multi-camera simultaneous monitoring support
- [ ] Add `requirements.txt` for one-command dependency install

---

## ⚠️ Important Notes

- **Never delete** `best_model_baseline.pt` — this is the trained model file
- **Never delete** `app_backup.py` — this is the original app safety backup
- **Never delete** `venv/` — the virtual environment with all installed packages
- Always run using `.\venv\Scripts\streamlit.exe run app.py` (not bare `streamlit`)

---

## 👨‍💻 Project Information

| Field | Detail |
|---|---|
| **Project Title** | PPE Compliance Detector Across Camera Viewpoints |
| **Degree** | Bachelor of Technology (BTech) |
| **Domain** | Computer Vision / Deep Learning |
| **Framework** | Ultralytics YOLOv8 + Streamlit |
| **Language** | Python 3.12 |
| **UI** | Streamlit (multi-tab dark theme dashboard) |
| **Detection** | Real-time + Video + Image (3 modes) |

---

## 📜 License

Dataset sourced from [Roboflow Universe](https://universe.roboflow.com/) under **CC BY 4.0** license.

Model training and dashboard code developed independently for academic/research purposes.
