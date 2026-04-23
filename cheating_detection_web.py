# ============================================================
# ONLINE EXAM CHEATING DETECTION - WEB UI VERSION
# ============================================================
# INSTALL:
#   pip install mediapipe opencv-python ultralytics numpy pyaudio scipy flask
#
#   If pyaudio fails on Windows:
#       pip install pipwin
#       pipwin install pyaudio
#
# RUN:
#   python cheating_detection_web.py
#   Open http://localhost:5000 in browser
# ============================================================

import cv2
import numpy as np
import os, time, threading, urllib.request
from datetime import datetime
from ultralytics import YOLO
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import FaceLandmarkerOptions, FaceLandmarker
from flask import Flask, render_template_string, Response, jsonify

try:
    import pyaudio
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False

# ---------------------------------------------------------------
# SETUP
# ---------------------------------------------------------------
os.makedirs("cheating_screenshots", exist_ok=True)

MODEL_PATH = "face_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("[INFO] Downloading face_landmarker.task (~30MB)...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        MODEL_PATH
    )
    print("[INFO] Done!")

print("[INFO] Loading YOLO...")
yolo_model = YOLO("yolov8n.pt")

print("[INFO] Loading Face Landmarker...")
face_landmarker = FaceLandmarker.create_from_options(
    FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
)

# ---------------------------------------------------------------
# THRESHOLDS
# ---------------------------------------------------------------
HEAD_YAW_THRESHOLD   = 18    # degrees left/right
HEAD_PITCH_THRESHOLD = 15    # degrees up/down
EYE_GAZE_THRESHOLD   = 0.20  # iris deviation from center
LIP_DIST_THRESHOLD   = 0.025 # mouth open ratio

# Voice detection thresholds (match CLI)
VOICE_ENERGY_RATIO   = 0.40  # min % of audio energy in voice band (85-3000Hz)
VOICE_VAR_THRESHOLD  = 80    # min amplitude variation (speech rhythm)
VOICE_MIN_RMS        = 150   # min overall volume (ignore dead silence)
SCREENSHOT_COOLDOWN  = 3     # seconds between screenshots

# ---------------------------------------------------------------
# GLOBALS
# ---------------------------------------------------------------

voice_detected   = False
audio_rms        = 0.0
audio_voice_pct  = 0.0
running          = False
cap              = None
log_file         = None
current_warnings = []
latest_frame     = None
placeholder_frame = None
# Audio thread control
audio_thread     = None
audio_thread_stop= False

SAMPLE_RATE = 44100
CHUNK_SIZE  = 2048

# Create placeholder frame
def create_placeholder():
    global placeholder_frame
    placeholder_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(placeholder_frame, "Waiting for exam to start...", 
                (140, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)

create_placeholder()

# ---------------------------------------------------------------
# AUDIO
# ---------------------------------------------------------------
def is_voice_in_audio(samples, sample_rate):
    if len(samples) == 0:
        return False, 0.0, 0.0, 0.0

    rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
    if rms < VOICE_MIN_RMS:
        return False, 0.0, rms, 0.0

    fft_vals  = np.abs(np.fft.rfft(samples.astype(np.float32)))
    fft_freqs = np.fft.rfftfreq(len(samples), d=1.0/sample_rate)

    total_energy = np.sum(fft_vals) + 1e-6
    voice_mask       = (fft_freqs >= 185) & (fft_freqs <= 3000)
    voice_energy     = np.sum(fft_vals[voice_mask])
    voice_energy_pct = voice_energy / total_energy

    sub_size = len(samples) // 8
    if sub_size > 0:
        sub_rms = [np.sqrt(np.mean(samples[i*sub_size:(i+1)*sub_size].astype(np.float32)**2))
                   for i in range(8)]
        variation = float(np.std(sub_rms))
    else:
        variation = 0.0

    is_voice = (voice_energy_pct > VOICE_ENERGY_RATIO and variation > VOICE_VAR_THRESHOLD)
    return is_voice, voice_energy_pct, rms, variation

def audio_thread_fn():
    global voice_detected, audio_rms, audio_voice_pct
    global audio_thread_stop
    try:
        p      = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=1, rate=SAMPLE_RATE, input=True, frames_per_buffer=CHUNK_SIZE)
        print("[INFO] Microphone active (voice frequency detection ON)")
        while not audio_thread_stop:
            try:
                data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                samples = np.frombuffer(data, dtype=np.int16)
                is_v, vpct, rms, _ = is_voice_in_audio(samples, SAMPLE_RATE)
                voice_detected = is_v
                audio_rms = rms
                audio_voice_pct = vpct
                if is_v:
                    print("[DEBUG] Talking Detected (audio only)")
            except:
                voice_detected = False
        stream.stop_stream()
        stream.close()
        p.terminate()
        print("[INFO] Microphone stopped.")
    except Exception as e:
        print(f"[!] Mic error: {e}")

# ---------------------------------------------------------------
# HEAD POSE
# ---------------------------------------------------------------
def get_head_angles(matrix_data):
    R = np.array(matrix_data).reshape(4, 4)[:3, :3]
    sy = np.sqrt(R[0,0]**2 + R[1,0]**2)
    if sy > 1e-6:
        pitch = np.degrees(np.arctan2(R[2,1], R[2,2]))
        yaw   = np.degrees(np.arctan2(-R[2,0], sy))
    else:
        pitch = np.degrees(np.arctan2(-R[1,2], R[1,1]))
        yaw   = np.degrees(np.arctan2(-R[2,0], sy))
    return yaw, pitch

def get_lip_distance(lms):
    upper = lms[13]
    lower = lms[14]
    left  = lms[78]
    right = lms[308]
    vert  = abs(lower.y - upper.y)
    width = abs(right.x - left.x)
    return vert / (width + 1e-6)

def get_eye_gaze(lms, W, H):
    def pt(i):
        return np.array([lms[i].x * W, lms[i].y * H])

    L_iris = np.mean([pt(i) for i in [474,475,476,477]], axis=0)
    R_iris = np.mean([pt(i) for i in [469,470,471,472]], axis=0)

    def h_ratio(iris, outer, inner):
        w = np.linalg.norm(pt(inner) - pt(outer))
        return (iris[0] - pt(outer)[0]) / (w + 1e-6) if w > 1 else 0.5
    def v_ratio(iris, top, bot):
        h = np.linalg.norm(pt(bot) - pt(top))
        return (iris[1] - pt(top)[1]) / (h + 1e-6) if h > 1 else 0.5

    h = np.mean([h_ratio(L_iris, 33, 133), h_ratio(R_iris, 362, 263)])
    v = np.mean([v_ratio(L_iris, 159, 145), v_ratio(R_iris, 386, 374)])
    return float(h), float(v)

# ---------------------------------------------------------------
# DRAW HUD
# ---------------------------------------------------------------
def draw_hud(frame, warnings, yaw, pitch, h_ratio, v_ratio, lip_d, rms, vpct):
    H, W = frame.shape[:2]
    ov = frame.copy()
    cv2.rectangle(ov, (0,0), (W,148), (10,10,10), -1)
    cv2.addWeighted(ov, 0.70, frame, 0.30, 0, frame)

    cv2.putText(frame, "EXAM CHEATING MONITOR", (10,24), cv2.FONT_HERSHEY_DUPLEX, 0.65, (100,210,255), 1)

    if yaw is not None:
        yd = "LEFT " if yaw > HEAD_YAW_THRESHOLD else "RIGHT" if yaw < -HEAD_YAW_THRESHOLD else "  OK "
        pd = "DOWN " if pitch > HEAD_PITCH_THRESHOLD else "UP   " if pitch < -HEAD_PITCH_THRESHOLD else "  OK "
        yc = (0,50,255) if "OK" not in yd else (140,140,140)
        pc = (0,50,255) if "OK" not in pd else (140,140,140)
        cv2.putText(frame, f"Head Yaw :{yaw:+6.1f}  [{yd}]", (10,50), cv2.FONT_HERSHEY_SIMPLEX, 0.50, yc, 1)
        cv2.putText(frame, f"Head Pitch:{pitch:+6.1f}  [{pd}]", (10,70), cv2.FONT_HERSHEY_SIMPLEX, 0.50, pc, 1)
    else:
        cv2.putText(frame, "Head: NOT IN FRAME", (10,50), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0,50,255), 1)

    if h_ratio is not None:
        eh = "LEFT " if h_ratio < 0.5-EYE_GAZE_THRESHOLD else "RIGHT" if h_ratio > 0.5+EYE_GAZE_THRESHOLD else "OK"
        ev = "UP  "  if v_ratio < 0.5-EYE_GAZE_THRESHOLD else "DOWN"  if v_ratio > 0.5+EYE_GAZE_THRESHOLD else "OK"
        cv2.putText(frame, f"Eyes H:{h_ratio:.2f}[{eh}] V:{v_ratio:.2f}[{ev}]", (10,90), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (140,140,140), 1)

    talk_col = (0,50,255) if (voice_detected and lip_d > LIP_DIST_THRESHOLD) else (140,140,140)
    cv2.putText(frame, f"Lip:{lip_d:.3f}  MicRMS:{int(rms)}  Voice%:{vpct*100:.0f}%", (10,110), cv2.FONT_HERSHEY_SIMPLEX, 0.46, talk_col, 1)

    bar = min(int(rms / 12), 260)
    bc = (0,50,255) if voice_detected else (0,180,80)
    cv2.rectangle(frame, (10,118), (10+bar,132), bc, -1)
    cv2.rectangle(frame, (10,118), (270,132), (70,70,70), 1)
    cv2.putText(frame, "VOICE" if voice_detected else "noise", (275,131), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0,50,255) if voice_detected else (100,100,100), 1)

    unique = list(dict.fromkeys(warnings))
    if unique:
        cv2.rectangle(frame, (0,0), (W-1,H-1), (0,0,220), 5)
        for i, w in enumerate(unique[:5]):
            y = 180 + i*38
            tw = cv2.getTextSize(w, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)[0][0]
            cv2.rectangle(frame, (7,y-28), (tw+26,y+10), (0,0,130), -1)
            cv2.putText(frame, f"! {w}", (12,y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,70,70), 2)
    else:
        cv2.rectangle(frame, (0,0), (W-1,H-1), (0,200,0), 3)
        cv2.putText(frame, "OK - No Cheating", (10,180), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,210,0), 2)

# ---------------------------------------------------------------
# DETECTION LOOP
# ---------------------------------------------------------------
def run_detection():
    global running, cap, log_file, current_warnings, latest_frame
    
    print("\n[🚀] Starting exam monitoring...")
    print("[📹] Opening webcam...")
    
    log_file = open("cheating_log.txt", "a")
    log_file.write(f"\n{'='*50}\nSession: {datetime.now()}\n{'='*50}\n")
    
    global audio_thread, audio_thread_stop
    if AUDIO_AVAILABLE:
        print("[🎤] Starting audio detection...")
        audio_thread_stop = False
        audio_thread = threading.Thread(target=audio_thread_fn, daemon=True)
        audio_thread.start()
    else:
        print("[!] Audio not available - voice detection disabled")
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("[ERROR] Webcam not found! Try changing camera index (0, 1, 2...).")
        log_file.write(f"[ERROR] Webcam not found at index 0\n")
        log_file.flush()
        running = False
        return

    print("[✅] Webcam opened successfully!")
    print("[🔍] Detection running... Watch for violations in browser\n")
    log_file.write("[INFO] Detection started\n")
    log_file.flush()

    last_shot = 0
    frame_num = 0
    yolo_cache = []

    while running:
        try:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Failed to read frame, retrying...")
                time.sleep(0.1)
                continue
            # Check for valid frame
            if frame is None or frame.size == 0:
                print("[WARN] Empty frame, retrying...")
                time.sleep(0.1)
                continue
        except Exception as e:
            print(f"[ERROR] Frame read error: {e}")
            time.sleep(0.1)
            continue

        try:
            frame = cv2.flip(frame, 1)
        except Exception as e:
            print(f"[ERROR] Frame flip error: {e}")
            continue
        frame_num += 1
        warnings = []
        H, W = frame.shape[:2]

        yaw = pitch = None
        h_ratio = v_ratio = None
        lip_d = 0.0

        if frame_num % 4 == 0:
            yr = yolo_model(frame, verbose=False)
            yolo_cache = yr[0].boxes.cls.tolist()

        for c in yolo_cache:
            if int(c) == 67:
                warnings.append("Mobile Phone Detected")
                break
        if sum(1 for c in yolo_cache if int(c) == 0) > 1:
            warnings.append("Multiple Persons Detected")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = face_landmarker.detect(mp_img)



        # CASE 1: No face detected at all = out of frame
        # This is SEPARATE from head turned — face must be completely
        # absent from the camera view to trigger this warning
        if not result.face_landmarks:
            warnings.append("Face Out of Frame")
        else:
            lms         = result.face_landmarks[0]
            matrices    = result.facial_transformation_matrixes

            for lm in lms[::8]:
                cv2.circle(frame, (int(lm.x*W), int(lm.y*H)), 1, (0,180,80), -1)

            # CASE 2: Face IS visible but head is turned
            # These trigger even though face is in frame
            if matrices:
                yaw, pitch = get_head_angles(matrices[0].data)
                head_centered = True

                if yaw > HEAD_YAW_THRESHOLD:
                    warnings.append("Head Turned Left")
                    head_centered = False
                elif yaw < -HEAD_YAW_THRESHOLD:
                    warnings.append("Head Turned Right")
                    head_centered = False

                if pitch > HEAD_PITCH_THRESHOLD:
                    warnings.append("Head Looking Down")
                    head_centered = False
                elif pitch < -HEAD_PITCH_THRESHOLD:
                    warnings.append("Head Looking Up")
                    head_centered = False

                # CASE 3: Head centered but eyes wander
                if head_centered:
                    try:
                        h_ratio, v_ratio = get_eye_gaze(lms, W, H)
                        if h_ratio < 0.5 - EYE_GAZE_THRESHOLD:
                            warnings.append("Eyes Looking Left")
                        elif h_ratio > 0.5 + EYE_GAZE_THRESHOLD:
                            warnings.append("Eyes Looking Right")
                        if v_ratio < 0.5 - EYE_GAZE_THRESHOLD:
                            warnings.append("Eyes Looking Up")
                        elif v_ratio > 0.5 + EYE_GAZE_THRESHOLD:
                            warnings.append("Eyes Looking Down")
                    except:
                        pass

            # CASE 4: TALKING DETECTION — voice frequency filter
            # Talking = mouth physically open (lip distance)
            #           AND mic detects voice frequencies (85-3000Hz)
            #           AND amplitude is varying (not constant noise)
            # Fan / AC = low frequency + constant = NOT flagged
            # Voice    = mid frequency + varying  = FLAGGED
            lip_d = get_lip_distance(lms)

            if AUDIO_AVAILABLE:
                mouth_open = lip_d > LIP_DIST_THRESHOLD
                if mouth_open and voice_detected:
                    warnings.append("Talking Detected")
            else:
                # No mic: only flag extremely wide open mouth
                if lip_d > 0.10:
                    warnings.append("Mouth Open (install pyaudio for accuracy)")

        draw_hud(frame, warnings, yaw, pitch, h_ratio, v_ratio, lip_d, audio_rms, audio_voice_pct)
        current_warnings = warnings
        
        # Log violations to console
        if warnings:
            print(f"[⚠️] {', '.join(warnings)}")
        
        now = time.time()
        if warnings and (now - last_shot) >= SCREENSHOT_COOLDOWN:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"cheating_screenshots/cheat_{ts}.jpg"
            cv2.imwrite(path, frame)
            log_file.write(f"{ts} | {', '.join(dict.fromkeys(warnings))}\n")
            log_file.flush()
            last_shot = now

        latest_frame = frame
        time.sleep(0.03)

    if cap:
        cap.release()
    if log_file:
        log_file.write(f"Session ended: {datetime.now()}\n")
        log_file.close()

# ---------------------------------------------------------------
# FLASK APP
# ---------------------------------------------------------------
app = Flask(__name__)

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Exam Cheating Detection</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            font-family: 'Inter', sans-serif;
        }
        
        body {
            background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
            min-height: 100vh;
            color: #fff;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }
        
        header {
            text-align: center;
            padding: 30px 0;
        }
        
        header h1 {
            font-size: 2.5rem;
            font-weight: 700;
            background: linear-gradient(90deg, #00d4ff, #7c3aed);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 10px;
        }
        
        header p {
            color: #9ca3af;
            font-size: 1rem;
        }
        
        .main-content {
            display: grid;
            grid-template-columns: 1fr 350px;
            gap: 30px;
            margin-top: 20px;
        }
        
        .video-section {
            background: rgba(255,255,255,0.05);
            border-radius: 20px;
            padding: 20px;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.1);
        }
        
        .video-container {
            position: relative;
            border-radius: 15px;
            overflow: hidden;
            background: #000;
            aspect-ratio: 16/9;
        }
        
        .video-container img {
            width: 100%;
            height: 100%;
            object-fit: cover;
        }
        
        .status-badge {
            position: absolute;
            top: 15px;
            left: 15px;
            padding: 8px 16px;
            border-radius: 25px;
            font-weight: 600;
            font-size: 0.85rem;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        
        .status-badge.active {
            background: linear-gradient(135deg, #ef4444, #dc2626);
            box-shadow: 0 4px 15px rgba(239,68,68,0.4);
        }
        
        .status-badge.inactive {
            background: linear-gradient(135deg, #6b7280, #4b5563);
        }
        
        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #fff;
            animation: pulse 1.5s infinite;
        }
        
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }
        
        .controls {
            display: flex;
            gap: 15px;
            margin-top: 20px;
        }
        
        .btn {
            flex: 1;
            padding: 15px 30px;
            border: none;
            border-radius: 12px;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 10px;
        }
        
        .btn-start {
            background: linear-gradient(135deg, #10b981, #059669);
            color: white;
            box-shadow: 0 4px 15px rgba(16,185,129,0.3);
        }
        
        .btn-start:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(16,185,129,0.4);
        }
        
        .btn-start:disabled {
            background: #4b5563;
            cursor: not-allowed;
            box-shadow: none;
        }
        
        .btn-stop {
            background: linear-gradient(135deg, #ef4444, #dc2626);
            color: white;
            box-shadow: 0 4px 15px rgba(239,68,68,0.3);
        }
        
        .btn-stop:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(239,68,68,0.4);
        }
        
        .btn-stop:disabled {
            background: #4b5563;
            cursor: not-allowed;
            box-shadow: none;
        }
        
        .sidebar {
            display: flex;
            flex-direction: column;
            gap: 20px;
        }
        
        .card {
            background: rgba(255,255,255,0.05);
            border-radius: 16px;
            padding: 20px;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.1);
        }
        
        .card h3 {
            font-size: 1rem;
            font-weight: 600;
            color: #9ca3af;
            margin-bottom: 15px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        .warnings-list {
            max-height: 300px;
            overflow-y: auto;
        }
        
        .warning-item {
            background: rgba(239,68,68,0.15);
            border-left: 4px solid #ef4444;
            padding: 12px 15px;
            margin-bottom: 10px;
            border-radius: 0 8px 8px 0;
            animation: slideIn 0.3s ease;
        }
        
        @keyframes slideIn {
            from {
                opacity: 0;
                transform: translateX(-20px);
            }
            to {
                opacity: 1;
                transform: translateX(0);
            }
        }
        
        .warning-item span {
            font-size: 0.9rem;
            color: #fca5a5;
        }
        
        .no-warnings {
            text-align: center;
            padding: 30px;
            color: #6b7280;
        }
        
        .no-warnings svg {
            width: 50px;
            height: 50px;
            margin-bottom: 10px;
            opacity: 0.5;
        }
        
        .stats-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 15px;
        }
        
        .stat-item {
            background: rgba(255,255,255,0.05);
            padding: 15px;
            border-radius: 10px;
            text-align: center;
        }
        
        .stat-value {
            font-size: 1.5rem;
            font-weight: 700;
            color: #00d4ff;
        }
        
        .stat-label {
            font-size: 0.75rem;
            color: #9ca3af;
            margin-top: 5px;
        }
        
        .info-card {
            font-size: 0.85rem;
            color: #9ca3af;
            line-height: 1.6;
        }
        
        .info-card ul {
            list-style: none;
            margin-top: 10px;
        }
        
        .info-card li {
            padding: 5px 0;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        
        .info-card li::before {
            content: "✓";
            color: #10b981;
        }
        
        @media (max-width: 900px) {
            .main-content {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🕵️ Exam Monitoring System</h1>
            <p>AI-Powered Cheating Detection for Online Exams</p>
        </header>
        
        <div class="main-content">
            <div class="video-section">
                <div class="video-container">
                    <img id="videoFeed" src="/video_feed" alt="Video Feed">
                    <div class="status-badge inactive" id="statusBadge">
                        <div class="status-dot"></div>
                        <span id="statusText">Monitoring Inactive</span>
                    </div>
                </div>
                <div class="controls">
                    <button class="btn btn-start" id="startBtn" onclick="startExam()">
                        <svg width="20" height="20" fill="currentColor" viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>
                        Start Exam
                    </button>
                    <button class="btn btn-stop" id="stopBtn" onclick="stopExam()" disabled>
                        <svg width="20" height="20" fill="currentColor" viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12"/></svg>
                        Stop Exam
                    </button>
                </div>
            </div>
            
            <div class="sidebar">
                <div class="card">
                    <h3>⚠️ Detected Violations</h3>
                    <div class="warnings-list" id="warningsList">
                        <div class="no-warnings">
                            <svg fill="currentColor" viewBox="0 0 24 24"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-2 15l-5-5 1.41-1.41L10 14.17l7.59-7.59L19 8l-9 9z"/></svg>
                            <p>No violations detected</p>
                        </div>
                    </div>
                </div>
                
                <div class="card">
                    <h3>📊 Statistics</h3>
                    <div class="stats-grid">
                        <div class="stat-item">
                            <div class="stat-value" id="micLevel">0</div>
                            <div class="stat-label">Mic Level</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-value" id="voicePct">0%</div>
                            <div class="stat-label">Voice %</div>
                        </div>
                    </div>
                </div>
                
                <div class="card info-card">
                    <h3>ℹ️ Detection Features</h3>
                    <ul>
                        <li>Face out of frame detection</li>
                        <li>Head pose monitoring</li>
                        <li>Eye gaze tracking</li>
                        <li>Voice/Talking detection</li>
                        <li>Mobile phone detection</li>
                        <li>Multiple people detection</li>
                    </ul>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        let isRunning = false;
        
        function startExam() {
            fetch('/start', { method: 'POST' })
                .then(res => res.json())
                .then(data => {
                    if (data.status === 'started') {
                        isRunning = true;
                        document.getElementById('startBtn').disabled = true;
                        document.getElementById('stopBtn').disabled = false;
                        document.getElementById('statusBadge').className = 'status-badge active';
                        document.getElementById('statusText').textContent = 'Monitoring Active';
                    }
                });
        }
        
        function stopExam() {
            fetch('/stop', { method: 'POST' })
                .then(res => res.json())
                .then(data => {
                    isRunning = false;
                    document.getElementById('startBtn').disabled = false;
                    document.getElementById('stopBtn').disabled = true;
                    document.getElementById('statusBadge').className = 'status-badge inactive';
                    document.getElementById('statusText').textContent = 'Monitoring Inactive';
                });
        }
        
        function updateWarnings() {
            fetch('/warnings')
                .then(res => res.json())
                .then(data => {
                    const list = document.getElementById('warningsList');
                    if (data.warnings && data.warnings.length > 0) {
                        list.innerHTML = data.warnings.map(w => 
                            `<div class="warning-item"><span>⚠️ ${w}</span></div>`
                        ).join('');
                    } else {
                        list.innerHTML = '<div class="no-warnings"><svg fill="currentColor" viewBox="0 0 24 24"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-2 15l-5-5 1.41-1.41L10 14.17l7.59-7.59L19 8l-9 9z"/></svg><p>No violations detected</p></div>';
                    }
                });
            
            fetch('/stats')
                .then(res => res.json())
                .then(data => {
                    document.getElementById('micLevel').textContent = data.mic_level;
                    document.getElementById('voicePct').textContent = data.voice_pct + '%';
                });
        }
        
        setInterval(updateWarnings, 500);
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            if running and latest_frame is not None:
                frame = latest_frame
            else:
                frame = placeholder_frame
            ret, jpeg = cv2.imencode('.jpg', frame)
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
            time.sleep(0.1)
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start', methods=['POST'])
def start():
    global running, cap
    # Prevent multiple detection threads
    if running:
        print("[WARN] Detection already running!")
        return jsonify({'status': 'already_running'})
    
    # Release any existing capture
    if cap is not None:
        cap.release()
        cap = None
    
    running = True
    print("[INFO] Starting detection thread...")
    threading.Thread(target=run_detection, daemon=True).start()
    return jsonify({'status': 'started'})

@app.route('/stop', methods=['POST'])
def stop():
    global running, current_warnings, audio_rms, audio_voice_pct, latest_frame, cap, audio_thread_stop, audio_thread
    print("[INFO] Stop requested...")
    running = False
    # Stop audio thread
    audio_thread_stop = True
    if audio_thread is not None:
        audio_thread.join(timeout=1)
        audio_thread = None
    # Clear warnings and stats immediately
    current_warnings = []
    audio_rms = 0.0
    audio_voice_pct = 0.0
    latest_frame = placeholder_frame
    # Give threads time to stop
    time.sleep(0.5)
    # Release webcam
    if cap is not None:
        try:
            cap.release()
        except:
            pass
        cap = None
    print("[⏹] Exam monitoring stopped.")
    return jsonify({'status': 'stopped'})

@app.route('/warnings')
def warnings():
    return jsonify({'warnings': current_warnings})

@app.route('/stats')
def stats():
    return jsonify({
        'mic_level': int(audio_rms),
        'voice_pct': int(audio_voice_pct * 100)
    })

if __name__ == '__main__':
    print("\n" + "="*55)
    print("  🎯 Exam Cheating Detection - Web UI")
    print("="*55)
    print("  📍 Open http://localhost:5000 in your browser")
    print("  ▶ Click 'Start Exam' to begin monitoring")
    print("="*55 + "\n")
    app.run(debug=True, port=5000)