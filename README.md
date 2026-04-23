# 🕵️ Online Exam Cheating Detection

An AI-powered real-time cheating detection system for online exams using computer vision and audio analysis. Monitors students through webcam and microphone to detect suspicious behavior during exams.

---

## 📋 Table of Contents

- [Features](#-features)
- [How It Works](#-how-it-works)
- [Project Structure](#-project-structure)
- [Requirements](#-requirements)
- [Installation](#-installation)
- [Usage](#-usage)
- [Detection Logic](#-detection-logic)
- [Output](#-output)
- [Configuration](#-configuration)

---

## ✨ Features

| Feature | Description |
|---|---|
| 👤 Face Out of Frame | Detects when student leaves the camera view |
| 🔄 Head Pose Tracking | Monitors head yaw (left/right) and pitch (up/down) |
| 👁️ Eye Gaze Detection | Tracks iris position to detect when eyes wander off screen |
| 🗣️ Talking Detection | Uses FFT frequency analysis to detect voice (ignores fan/AC noise) |
| 📱 Mobile Phone Detection | YOLOv8 detects mobile phones in frame (COCO class 67) |
| 👥 Multiple Person Detection | Flags when more than one person is visible |
| 📸 Auto Screenshot | Saves evidence screenshots on every violation |
| 📝 Violation Log | Timestamped log file of all cheating events |
| 🌐 Web Dashboard | Flask-based browser UI for monitoring (Web version) |

---

## ⚙️ How It Works

The system uses two AI models running simultaneously:

1. **MediaPipe Face Landmarker** — Detects 478 face landmarks for head pose, eye gaze, and lip distance
2. **YOLOv8n** — Object detection for mobile phones and multiple persons

Audio is captured in real-time from the microphone, then analyzed using **FFT (Fast Fourier Transform)** to separate genuine voice frequencies (185–3000 Hz) from environmental noise (fans, AC, keyboard).

---

## 📁 Project Structure

```
onlineexamcheatingdetection/
│
├── cheating_detection.py          # CLI version — runs in OpenCV window
├── cheating_detection_gui.py      # GUI version
├── cheating_detection_web.py      # Web version — Flask + browser dashboard
├── patch_cheating_detection_web.py # Utility patch script
│
├── face_landmarker.task           # MediaPipe face landmark model (~30MB)
├── yolov8n.pt                     # YOLOv8 nano weights (~6MB)
│
├── cheating_log.txt               # Auto-generated session violation log
├── cheating_screenshots/          # Auto-saved violation screenshots
│
├── .gitignore
└── README.md
```

---

## 📦 Requirements

- Python 3.8 or higher
- Webcam
- Microphone (optional, required for talking detection)

### Python Dependencies

```
mediapipe
opencv-python
ultralytics
numpy
pyaudio
scipy
flask          # only for web version
```

---

## 🛠️ Installation

**1. Clone the repository**
```bash
git clone https://github.com/kalaibharathi2006/onlineexamcheatingdetection.git
cd onlineexamcheatingdetection
```

**2. Create a virtual environment (recommended)**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac
```

**3. Install dependencies**
```bash
pip install mediapipe opencv-python ultralytics numpy scipy flask
```

**4. Install PyAudio (for talking detection)**

On Windows, if `pip install pyaudio` fails:
```bash
pip install pipwin
pipwin install pyaudio
```

> **Note:** The `face_landmarker.task` model (~30MB) and `yolov8n.pt` (~6MB) are auto-downloaded on first run if not present.

---

## 🚀 Usage

### Option 1 — CLI Version (OpenCV Window)
```bash
python cheating_detection.py
```
- Runs in a standalone OpenCV window
- Press **ESC** to stop

### Option 2 — Web Dashboard Version
```bash
python cheating_detection_web.py
```
- Opens a Flask server at `http://localhost:5000`
- Open your browser and go to `http://localhost:5000`
- Click **Start Exam** to begin monitoring
- Click **Stop Exam** to end the session

---

## 🧠 Detection Logic

### 1. Face Out of Frame
- MediaPipe detects **0 faces** → student has left the camera
- Triggers: `"Face Out of Frame"`

### 2. Head Pose (Yaw & Pitch)
Using a 4×4 facial transformation matrix:
| Condition | Threshold | Warning |
|---|---|---|
| Yaw > 18° | Turned Left | `"Head Turned Left"` |
| Yaw < -18° | Turned Right | `"Head Turned Right"` |
| Pitch > 15° | Looking Down | `"Head Looking Down"` |
| Pitch < -15° | Looking Up | `"Head Looking Up"` |

### 3. Eye Gaze (only when head is centered)
- Iris position is tracked using MediaPipe landmarks 469–477
- If iris deviates > 20% from center: `"Eyes Looking Left/Right/Up/Down"`

### 4. Talking Detection (Voice Frequency Filter)
All three conditions must be true simultaneously:
1. **Mouth open** — lip distance ratio > 0.025
2. **Voice frequency** — FFT energy in 185–3000 Hz band > 40% of total
3. **Amplitude variation** — std deviation of 8 sub-chunks > 80 (speech has rhythm)

> This intelligently ignores fan noise, AC noise, and keyboard sounds which are low-frequency and constant.

### 5. Mobile Phone Detection
- YOLOv8 class `67` = cell phone
- Checked every 4 frames for performance

### 6. Multiple Persons
- YOLOv8 class `0` = person
- Count > 1 → `"Multiple Persons Detected"`

---

## 📊 Output

### Violation Log (`cheating_log.txt`)
```
==================================================
Session: 2024-01-15 10:30:00.123456
==================================================
20240115_103015 | Head Turned Left
20240115_103021 | Mobile Phone Detected
20240115_103045 | Talking Detected
Session ended: 2024-01-15 10:45:00.654321
```

### Screenshots (`cheating_screenshots/`)
- Auto-saved as `cheat_YYYYMMDD_HHMMSS.jpg`
- Captures the exact frame when a violation occurred
- Cooldown of **3 seconds** between screenshots to avoid duplicates

---

## 🔧 Configuration

You can adjust detection sensitivity by editing the threshold constants at the top of any detection file:

```python
HEAD_YAW_THRESHOLD   = 18     # degrees — increase to be less sensitive
HEAD_PITCH_THRESHOLD = 15     # degrees — increase to be less sensitive
EYE_GAZE_THRESHOLD   = 0.20   # 0.0–0.5 — increase to be less sensitive
LIP_DIST_THRESHOLD   = 0.025  # mouth open ratio
VOICE_ENERGY_RATIO   = 0.40   # % of audio in voice band (0.0–1.0)
VOICE_VAR_THRESHOLD  = 80     # amplitude variation for speech rhythm
VOICE_MIN_RMS        = 150    # minimum volume to even analyze audio
SCREENSHOT_COOLDOWN  = 3      # seconds between screenshots
```

**Camera index:** If the wrong camera opens, change `VideoCapture(0)` to `VideoCapture(1)` or `VideoCapture(2)`.

---

## 🛡️ Privacy Notice

This system is intended for **educational and proctoring purposes only**. Screenshots and audio analysis happen **locally on your machine** — no data is sent to any server.

---

## 📄 License

This project is open-source and available for academic and educational use.
