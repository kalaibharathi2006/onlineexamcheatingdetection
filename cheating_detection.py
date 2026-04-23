# ============================================================
# ONLINE EXAM CHEATING DETECTION - FINAL VERSION
# ============================================================
# INSTALL:
#   pip install mediapipe opencv-python ultralytics numpy pyaudio scipy
#
#   If pyaudio fails on Windows:
#       pip install pipwin
#       pipwin install pyaudio
#
# RUN:
#   python cheating_detection.py
#   Press ESC to stop.
# ============================================================
#
# DETECTION LOGIC:
#
#  1. FACE OUT OF FRAME
#     → mediapipe detects 0 faces = student left camera
#     → WARNING: "Face Out of Frame"
#
#  2. HEAD TURNED (face visible but rotated)
#     → yaw  > 18 deg  = "Head Turned Left"
#     → yaw  < -18 deg = "Head Turned Right"
#     → pitch > 15 deg = "Head Looking Down"
#     → pitch < -15 deg= "Head Looking Up"
#     Face is in frame but student is looking elsewhere = cheating
#
#  3. EYE GAZE (head centered but eyes wander)
#     → iris position ratio outside center zone = cheating
#     Only checked when head is already centered
#
#  4. TALKING — VOICE FREQUENCY FILTER (KEY FIX)
#     → Environment sounds (fan, AC, keyboard) are LOW frequency
#        and CONSTANT volume (no variation)
#     → Human voice is 85Hz–3000Hz with VARYING amplitude
#     Algorithm:
#       Step 1: FFT on mic audio chunk
#       Step 2: Check energy in human voice band (85–3000 Hz)
#       Step 3: Check amplitude variation (speech has rhythm)
#       Step 4: Check mouth is open (lip distance)
#       ALL THREE must be true = talking detected
#     This ignores fan noise, AC noise, keyboard clicks etc.
#
#  5. MOBILE PHONE  → YOLO class 67
#  6. MULTIPLE PEOPLE → YOLO class 0 count > 1
# ============================================================

import cv2
import numpy as np
import os, time, threading, urllib.request
from datetime import datetime
from ultralytics import YOLO
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import FaceLandmarkerOptions, FaceLandmarker

try:
    import pyaudio
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False
    print("[!] pyaudio not installed → talking detection disabled")
    print("    Fix: pip install pyaudio")

# ---------------------------------------------------------------
# SETUP
# ---------------------------------------------------------------
os.makedirs("cheating_screenshots", exist_ok=True)
log_file = open("cheating_log.txt", "a")
log_file.write(f"\n{'='*50}\nSession: {datetime.now()}\n{'='*50}\n")

# ---------------------------------------------------------------
# DOWNLOAD MODEL (first run only)
# ---------------------------------------------------------------
MODEL_PATH = "face_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("[INFO] Downloading face_landmarker.task (~30MB)...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        MODEL_PATH
    )
    print("[INFO] Done!")

# ---------------------------------------------------------------
# LOAD MODELS
# ---------------------------------------------------------------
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

# Voice detection thresholds
VOICE_ENERGY_RATIO   = 0.40  # min % of audio energy in voice band (85-3000Hz)
VOICE_VAR_THRESHOLD  = 80    # min amplitude variation (speech rhythm)
VOICE_MIN_RMS        = 150   # min overall volume (ignore dead silence)
SCREENSHOT_COOLDOWN  = 3     # seconds between screenshots

# ---------------------------------------------------------------
# AUDIO — VOICE FREQUENCY DETECTION
#
# Human voice: 85Hz to 3000Hz, rhythmic amplitude variation
# Environment noise: low freq (fan=50Hz), constant amplitude
#
# We use FFT to separate voice from background noise
# ---------------------------------------------------------------
voice_detected   = False   # True only when real voice found
audio_rms        = 0.0
audio_voice_pct  = 0.0     # % of energy in voice frequency band

SAMPLE_RATE = 44100
CHUNK_SIZE  = 2048         # larger chunk = better frequency resolution

def is_voice_in_audio(samples, sample_rate):
    """
    Returns (is_voice, voice_energy_percent, rms, variation)
    Uses FFT to check if audio contains human voice frequencies.
    Ignores environment noise like fan, AC, keyboard.
    """
    if len(samples) == 0:
        return False, 0.0, 0.0, 0.0

    rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))

    # Too quiet = no one talking
    if rms < VOICE_MIN_RMS:
        return False, 0.0, rms, 0.0

    # FFT: get frequency spectrum
    fft_vals  = np.abs(np.fft.rfft(samples.astype(np.float32)))
    fft_freqs = np.fft.rfftfreq(len(samples), d=1.0/sample_rate)

    total_energy = np.sum(fft_vals) + 1e-6

    # Energy in human voice band (185Hz to 3000Hz)
    # Fan/AC noise is below 185Hz so it gets ignored
    voice_mask         = (fft_freqs >= 185) & (fft_freqs <= 3000)
    voice_energy       = np.sum(fft_vals[voice_mask])
    voice_energy_pct   = voice_energy / total_energy

    # Amplitude variation = speech has rhythm (not constant like fan)
    # Split into 8 sub-chunks and check RMS variation
    sub_size = len(samples) // 8
    if sub_size > 0:
        sub_rms = [np.sqrt(np.mean(samples[i*sub_size:(i+1)*sub_size].astype(np.float32)**2))
                   for i in range(8)]
        variation = float(np.std(sub_rms))
    else:
        variation = 0.0

    # Voice = sufficient energy in voice band + rhythmic variation
    is_voice = (voice_energy_pct > VOICE_ENERGY_RATIO and
                variation > VOICE_VAR_THRESHOLD)

    return is_voice, voice_energy_pct, rms, variation

def audio_thread_fn():
    global voice_detected, audio_rms, audio_voice_pct
    try:
        p      = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=1,
                        rate=SAMPLE_RATE, input=True,
                        frames_per_buffer=CHUNK_SIZE)
        print("[INFO] Microphone active (voice frequency detection ON)")
        while True:
            try:
                data               = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                samples            = np.frombuffer(data, dtype=np.int16)
                is_v, vpct, rms, _ = is_voice_in_audio(samples, SAMPLE_RATE)
                voice_detected     = is_v
                audio_rms          = rms
                audio_voice_pct    = vpct
            except:
                voice_detected = False
    except Exception as e:
        print(f"[!] Mic error: {e}")

if AUDIO_AVAILABLE:
    threading.Thread(target=audio_thread_fn, daemon=True).start()

# ---------------------------------------------------------------
# HEAD POSE from 4x4 rotation matrix
# yaw > 0 = turned LEFT, yaw < 0 = turned RIGHT
# pitch > 0 = looking DOWN, pitch < 0 = looking UP
# ---------------------------------------------------------------
def get_head_angles(matrix_data):
    R  = np.array(matrix_data).reshape(4, 4)[:3, :3]
    sy = np.sqrt(R[0,0]**2 + R[1,0]**2)
    if sy > 1e-6:
        pitch = np.degrees(np.arctan2( R[2,1], R[2,2]))
        yaw   = np.degrees(np.arctan2(-R[2,0], sy))
    else:
        pitch = np.degrees(np.arctan2(-R[1,2], R[1,1]))
        yaw   = np.degrees(np.arctan2(-R[2,0], sy))
    return yaw, pitch

# ---------------------------------------------------------------
# LIP DISTANCE — normalized mouth open ratio
# landmark 13 = upper inner lip, 14 = lower inner lip
# normalized by mouth width (78=left corner, 308=right corner)
# ---------------------------------------------------------------
def get_lip_distance(lms):
    upper = lms[13]
    lower = lms[14]
    left  = lms[78]
    right = lms[308]
    vert  = abs(lower.y - upper.y)
    width = abs(right.x - left.x)
    return vert / (width + 1e-6)

# ---------------------------------------------------------------
# IRIS GAZE — iris center position within eye bounds
# h_ratio: 0=far left, 0.5=center, 1=far right
# v_ratio: 0=far up,   0.5=center, 1=far down
# ---------------------------------------------------------------
def get_eye_gaze(lms, W, H):
    def pt(i):
        return np.array([lms[i].x * W, lms[i].y * H])

    L_iris = np.mean([pt(i) for i in [474,475,476,477]], axis=0)
    R_iris = np.mean([pt(i) for i in [469,470,471,472]], axis=0)

    # Horizontal ratio
    def h_ratio(iris, outer, inner):
        w = np.linalg.norm(pt(inner) - pt(outer))
        return (iris[0] - pt(outer)[0]) / (w + 1e-6) if w > 1 else 0.5

    # Vertical ratio
    def v_ratio(iris, top, bot):
        h = np.linalg.norm(pt(bot) - pt(top))
        return (iris[1] - pt(top)[1]) / (h + 1e-6) if h > 1 else 0.5

    h = np.mean([h_ratio(L_iris, 33,  133),
                 h_ratio(R_iris, 362, 263)])
    v = np.mean([v_ratio(L_iris, 159, 145),
                 v_ratio(R_iris, 386, 374)])
    return float(h), float(v)

# ---------------------------------------------------------------
# DRAW HUD
# ---------------------------------------------------------------
def draw_hud(frame, warnings, yaw, pitch, h_ratio, v_ratio,
             lip_d, rms, vpct):
    H, W = frame.shape[:2]

    # Dark panel
    ov = frame.copy()
    cv2.rectangle(ov, (0,0), (W,148), (10,10,10), -1)
    cv2.addWeighted(ov, 0.70, frame, 0.30, 0, frame)

    cv2.putText(frame, "EXAM CHEATING MONITOR",
                (10,24), cv2.FONT_HERSHEY_DUPLEX, 0.65, (100,210,255), 1)

    # Head
    if yaw is not None:
        yd = ("LEFT " if yaw   >  HEAD_YAW_THRESHOLD   else
              "RIGHT" if yaw   < -HEAD_YAW_THRESHOLD   else "  OK ")
        pd = ("DOWN " if pitch >  HEAD_PITCH_THRESHOLD else
              "UP   " if pitch < -HEAD_PITCH_THRESHOLD else "  OK ")
        yc = (0,50,255) if "OK" not in yd else (140,140,140)
        pc = (0,50,255) if "OK" not in pd else (140,140,140)
        cv2.putText(frame, f"Head Yaw :{yaw:+6.1f}  [{yd}]",
                    (10,50), cv2.FONT_HERSHEY_SIMPLEX, 0.50, yc, 1)
        cv2.putText(frame, f"Head Pitch:{pitch:+6.1f}  [{pd}]",
                    (10,70), cv2.FONT_HERSHEY_SIMPLEX, 0.50, pc, 1)
    else:
        cv2.putText(frame, "Head: NOT IN FRAME",
                    (10,50), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0,50,255), 1)

    # Eyes
    if h_ratio is not None:
        eh = ("LEFT " if h_ratio < 0.5-EYE_GAZE_THRESHOLD else
              "RIGHT" if h_ratio > 0.5+EYE_GAZE_THRESHOLD else "OK")
        ev = ("UP  "  if v_ratio < 0.5-EYE_GAZE_THRESHOLD else
              "DOWN"  if v_ratio > 0.5+EYE_GAZE_THRESHOLD else "OK")
        cv2.putText(frame, f"Eyes H:{h_ratio:.2f}[{eh}] V:{v_ratio:.2f}[{ev}]",
                    (10,90), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (140,140,140), 1)
    else:
        cv2.putText(frame, "Eyes: N/A",
                    (10,90), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (140,140,140), 1)

    # Talking
    talk_col = (0,50,255) if (voice_detected and lip_d > LIP_DIST_THRESHOLD) else (140,140,140)
    cv2.putText(frame,
                f"Lip:{lip_d:.3f}  MicRMS:{int(rms)}  Voice%:{vpct*100:.0f}%",
                (10,110), cv2.FONT_HERSHEY_SIMPLEX, 0.46, talk_col, 1)

    # Mic bar (green=safe, red=voice)
    bar = min(int(rms / 12), 260)
    bc  = (0,50,255) if voice_detected else (0,180,80)
    cv2.rectangle(frame, (10,118), (10+bar,132), bc, -1)
    cv2.rectangle(frame, (10,118), (270,132), (70,70,70), 1)
    cv2.putText(frame, "VOICE" if voice_detected else "noise",
                (275,131), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (0,50,255) if voice_detected else (100,100,100), 1)

    # Warnings
    unique = list(dict.fromkeys(warnings))
    if unique:
        cv2.rectangle(frame, (0,0), (W-1,H-1), (0,0,220), 5)
        for i, w in enumerate(unique[:5]):
            y  = 180 + i*38
            tw = cv2.getTextSize(w, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)[0][0]
            cv2.rectangle(frame, (7,y-28), (tw+26,y+10), (0,0,130), -1)
            cv2.putText(frame, f"! {w}",
                        (12,y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,70,70), 2)
    else:
        cv2.rectangle(frame, (0,0), (W-1,H-1), (0,200,0), 3)
        cv2.putText(frame, "OK - No Cheating",
                    (10,180), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,210,0), 2)

# ---------------------------------------------------------------
# OPEN WEBCAM (change 0 → 1 if wrong camera opens)
# ---------------------------------------------------------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("[ERROR] Webcam not found! Try VideoCapture(1)")
    exit()

last_shot  = 0
frame_num  = 0
yolo_cache = []

print("="*55)
print("  RUNNING  |  Press ESC to stop")
print("="*55)

# ---------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame     = cv2.flip(frame, 1)
    frame_num += 1
    warnings  = []
    H, W      = frame.shape[:2]

    yaw = pitch = None
    h_ratio = v_ratio = None
    lip_d = 0.0

    # -----------------------------------------------------------
    # YOLO every 4 frames
    # -----------------------------------------------------------
    if frame_num % 4 == 0:
        yr         = yolo_model(frame, verbose=False)
        yolo_cache = yr[0].boxes.cls.tolist()

    for c in yolo_cache:
        if int(c) == 67:
            warnings.append("Mobile Phone Detected")
            break
    if sum(1 for c in yolo_cache if int(c) == 0) > 1:
        warnings.append("Multiple Persons Detected")

    # -----------------------------------------------------------
    # MEDIAPIPE
    # -----------------------------------------------------------
    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = face_landmarker.detect(mp_img)

    # -----------------------------------------------------------
    # CASE 1: No face detected at all = out of frame
    # This is SEPARATE from head turned — face must be completely
    # absent from the camera view to trigger this warning
    # -----------------------------------------------------------
    if not result.face_landmarks:
        warnings.append("Face Out of Frame")

    else:
        lms         = result.face_landmarks[0]
        blendshapes = result.face_blendshapes[0] if result.face_blendshapes else []
        matrices    = result.facial_transformation_matrixes

        # Draw dots
        for lm in lms[::8]:
            cv2.circle(frame, (int(lm.x*W), int(lm.y*H)), 1, (0,180,80), -1)

        # -------------------------------------------------------
        # CASE 2: Face IS visible but head is turned
        # These trigger even though face is in frame
        # -------------------------------------------------------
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

            # -----------------------------------------------
            # CASE 3: Head centered but eyes wander
            # -----------------------------------------------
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

        # -------------------------------------------------------
        # CASE 4: TALKING DETECTION — voice frequency filter
        #
        # Talking = mouth physically open (lip distance)
        #           AND mic detects voice frequencies (85-3000Hz)
        #           AND amplitude is varying (not constant noise)
        #
        # Fan / AC = low frequency + constant = NOT flagged
        # Voice    = mid frequency + varying  = FLAGGED
        # -------------------------------------------------------
        lip_d = get_lip_distance(lms)

        if AUDIO_AVAILABLE:
            mouth_open = lip_d > LIP_DIST_THRESHOLD
            if mouth_open and voice_detected:
                warnings.append("Talking Detected")
        # Do not show 'Mouth Open' warning at all

    # -----------------------------------------------------------
    # HUD + SCREENSHOT
    # -----------------------------------------------------------
    draw_hud(frame, warnings, yaw, pitch, h_ratio, v_ratio,
             lip_d, audio_rms, audio_voice_pct)

    now = time.time()
    if warnings and (now - last_shot) >= SCREENSHOT_COOLDOWN:
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"cheating_screenshots/cheat_{ts}.jpg"
        cv2.imwrite(path, frame)
        log_file.write(f"{ts} | {', '.join(dict.fromkeys(warnings))}\n")
        log_file.flush()
        last_shot = now

    cv2.imshow("Exam Cheating Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

# ---------------------------------------------------------------
# CLEANUP
# ---------------------------------------------------------------
cap.release()
cv2.destroyAllWindows()
face_landmarker.close()
log_file.write(f"Session ended: {datetime.now()}\n")
log_file.close()
print("Done. Screenshots → cheating_screenshots/  |  Log → cheating_log.txt")