# Patch for cheating_detection_web.py
# This patch clears warnings/stats on stop, ensures audio thread stops, and speeds up webcam activation.

from flask import Flask, render_template_string, Response, jsonify
import threading
import time
import cv2
import numpy as np

# ...existing code...

@app.route('/stop', methods=['POST'])
def stop():
    global running, current_warnings, audio_rms, audio_voice_pct, latest_frame
    running = False
    # Clear warnings and stats
    current_warnings = []
    audio_rms = 0.0
    audio_voice_pct = 0.0
    latest_frame = placeholder_frame
    print("\n[⏹] Exam monitoring stopped.")
    return jsonify({'status': 'stopped'})

# ...existing code...

def audio_thread_fn():
    global voice_detected, audio_rms, audio_voice_pct, running
    try:
        p      = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=1, rate=SAMPLE_RATE, input=True, frames_per_buffer=CHUNK_SIZE)
        while running:
            try:
                data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                samples = np.frombuffer(data, dtype=np.int16)
                is_v, vpct, rms, _ = is_voice_in_audio(samples, SAMPLE_RATE)
                voice_detected = is_v
                audio_rms = rms
                audio_voice_pct = vpct
            except:
                voice_detected = False
        stream.stop_stream()
        stream.close()
        p.terminate()
    except Exception as e:
        print(f"[!] Mic error: {e}")

# ...existing code...

def run_detection():
    global running, cap, log_file, current_warnings, latest_frame
    # Speed up webcam activation: read until valid frame
    while running:
        ret, frame = cap.read()
        if ret:
            break
        time.sleep(0.01)

    while running:
        ret, frame = cap.read()
        if not ret:
            break
        # ...existing detection code...
        latest_frame = frame
        time.sleep(0.01)

# ...existing code...
