from ultralytics import YOLO
import cv2
import time
import threading
import os
import sys
import platform
import numpy as np
from collections import deque

# ──────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────
MODEL_PATH     = "best.pt"
CAM_WIDTH      = 640
CAM_HEIGHT     = 480
INFER_SIZE     = 640
CONF_THRESH    = 0.40
ALERT_COOLDOWN = 5
FPS_HISTORY    = 20

# ──────────────────────────────────────────────
#  COLOURS (BGR)
# ──────────────────────────────────────────────
C_FIRE   = (0,   80,  255)
C_SMOKE  = (160, 160, 160)
C_OK     = (50,  220, 120)
C_WARN   = (0,   165, 255)
C_DIM    = (100, 100, 110)
C_ACCENT = (0,   200, 255)

FIRE_LABELS  = {"fire", "flame"}
SMOKE_LABELS = {"smoke"}

# ──────────────────────────────────────────────
#  AUTO DEVICE DETECTION
# ──────────────────────────────────────────────
def detect_device():
    try:
        import torch
        if torch.cuda.is_available():
            print(f"[Device] NVIDIA GPU: {torch.cuda.get_device_name(0)}")
            return "cuda"
        if torch.backends.mps.is_available():
            print("[Device] Apple MPS detected")
            return "mps"
    except Exception as e:
        print(f"[Device] Error: {e}")
    print("[Device] Using CPU")
    return "cpu"

DEVICE = detect_device()

# ──────────────────────────────────────────────
#  CROSS-PLATFORM VOICE
# ──────────────────────────────────────────────
OS = platform.system()

def _init_tts():
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", 175)
        return engine
    except Exception as e:
        print(f"[TTS] pyttsx3 unavailable: {e}")
        return None

_tts_engine = _init_tts() if OS != "Darwin" else None
_speak_lock  = threading.Lock()
speaking     = False

def speak_alert(msg):
    global speaking
    with _speak_lock:
        if speaking:
            return
        speaking = True
    try:
        if OS == "Darwin":
            os.system(f'say -v Samantha "{msg}"')
        elif OS == "Windows":
            if _tts_engine:
                _tts_engine.say(msg)
                _tts_engine.runAndWait()
            else:
                os.system(f'powershell -Command "Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak(\'{msg}\')"')
        else:
            os.system(f'espeak "{msg}" 2>/dev/null')
    except Exception as e:
        print(f"[TTS] error: {e}")
    finally:
        with _speak_lock:
            speaking = False

# ──────────────────────────────────────────────
#  MODEL
# ──────────────────────────────────────────────
print(f"[Model] Loading {MODEL_PATH} ...")
model = YOLO(MODEL_PATH)
try:
    model.to(DEVICE)
    print(f"[Model] Loaded on {DEVICE.upper()}")
except Exception as e:
    print(f"[Model] Falling back to CPU: {e}")
    DEVICE = "cpu"
    model.to("cpu")

USE_HALF = (DEVICE == "cuda")
if USE_HALF:
    model.half()
    print("[Model] FP16 enabled")

# ──────────────────────────────────────────────
#  CAMERA
# ──────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    print("[Camera] ERROR: Could not open camera.")
    sys.exit(1)

actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"[Camera] Resolution: {actual_w}x{actual_h}")

# ──────────────────────────────────────────────
#  DRAWING — detection box
# ──────────────────────────────────────────────
def label_box(img, x1, y1, x2, y2, label, conf, color):
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    clen, ct = 14, 3
    for (sx, sy, dx, dy) in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(img, (sx, sy), (sx + dx*clen, sy), color, ct)
        cv2.line(img, (sx, sy), (sx, sy + dy*clen), color, ct)
    tag = f"{label.upper()}  {conf:.0%}"
    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_DUPLEX, 0.52, 1)
    pad = 6
    lx1, ly1 = x1, y1 - th - pad*2
    lx2, ly2 = x1 + tw + pad*2, y1
    if ly1 < 0:
        ly1, ly2 = y2, y2 + th + pad*2
    cv2.rectangle(img, (lx1, ly1), (lx2, ly2), color, -1)
    cv2.putText(img, tag, (lx1+pad, ly2-pad),
                cv2.FONT_HERSHEY_DUPLEX, 0.52, (255,255,255), 1, cv2.LINE_AA)

# ──────────────────────────────────────────────
#  DRAWING — HUD (always drawn on 640x480 frame,
#  so sizes are fixed and always look correct)
# ──────────────────────────────────────────────
def draw_hud(img, fps, alert_active, fire_found, smoke_found):
    h, w = img.shape[:2]
    font  = cv2.FONT_HERSHEY_DUPLEX

    # TOP BAR
    bar_h   = 44
    tab_col = C_FIRE if alert_active else C_ACCENT
    cv2.rectangle(img, (0, 0), (w, bar_h), (18, 18, 24), -1)
    cv2.line(img, (0, bar_h), (w, bar_h), tab_col, 1)
    cv2.rectangle(img, (0, 0), (4, bar_h), tab_col, -1)
    cv2.putText(img, "FIRE & SMOKE DETECTION SYSTEM", (14, 29),
                font, 0.62, (240, 240, 240), 1, cv2.LINE_AA)

    # FPS pill
    fps_col = C_OK if fps >= 20 else C_WARN if fps >= 12 else C_FIRE
    fps_str = f"{fps:.1f} FPS"
    (ftw, fth), _ = cv2.getTextSize(fps_str, font, 0.52, 1)
    pad = 5
    fx1 = w - ftw - pad*2 - 14
    fy1 = bar_h//2 - fth//2 - pad
    fy2 = bar_h//2 + fth//2 + pad
    cv2.rectangle(img, (fx1, fy1), (w-14, fy2), fps_col, -1)
    cv2.putText(img, fps_str, (fx1+pad, fy2-pad),
                font, 0.52, (0, 0, 0), 1, cv2.LINE_AA)

    # Device badge
    dev_str = DEVICE.upper()
    (dtw, dth), _ = cv2.getTextSize(dev_str, font, 0.40, 1)
    dpad = 5
    dx2  = fx1 - 10
    dx1  = dx2 - dtw - dpad*2
    dy1  = bar_h//2 - dth//2 - dpad
    dy2  = bar_h//2 + dth//2 + dpad
    cv2.rectangle(img, (dx1, dy1), (dx2, dy2), C_DIM, 1)
    cv2.putText(img, dev_str, (dx1+dpad, dy2-dpad+1),
                font, 0.40, C_DIM, 1, cv2.LINE_AA)

    # BOTTOM BAR
    bar_bot_h = 38
    by = h - bar_bot_h
    cv2.rectangle(img, (0, by), (w, h), (18, 18, 24), -1)

    if alert_active:
        pulse    = 0.55 + 0.45 * abs(np.sin(time.time() * 5))
        line_col = tuple(int(c * pulse) for c in C_FIRE)
        cv2.line(img, (0, by), (w, by), line_col, 2)
        dot_filled = int(time.time() * 3) % 2 == 0
        cv2.circle(img, (16, by + bar_bot_h//2), 6, C_FIRE, -1 if dot_filled else 1)
        if fire_found and smoke_found:
            status = "ALERT  FIRE & SMOKE DETECTED"
        elif fire_found:
            status = "ALERT  FIRE DETECTED"
        else:
            status = "ALERT  SMOKE DETECTED"
        cv2.putText(img, status, (30, h-12), font, 0.58, C_FIRE, 1, cv2.LINE_AA)
        alpha = 0.4 + 0.4 * abs(np.sin(time.time() * 5))
        bord  = img.copy()
        cv2.rectangle(bord, (0, 0), (w-1, h-1), C_FIRE, 5)
        cv2.addWeighted(bord, alpha, img, 1-alpha, 0, img)
    else:
        cv2.line(img, (0, by), (w, by), C_DIM, 1)
        cv2.circle(img, (16, by + bar_bot_h//2), 5, C_OK, -1)
        cv2.putText(img, "ALL CLEAR  -  MONITORING",
                    (30, h-12), font, 0.58, C_OK, 1, cv2.LINE_AA)

    return img

# ──────────────────────────────────────────────
#  STATE
# ──────────────────────────────────────────────
last_alert_time = 0
fps_history     = deque(maxlen=FPS_HISTORY)
total_frames    = 0
is_fullscreen   = False

# ──────────────────────────────────────────────
#  WINDOW — WINDOW_NORMAL lets user freely resize
#  OpenCV handles the scaling automatically when
#  the window is bigger than the image
# ──────────────────────────────────────────────
print("=" * 52)
print("  Fire & Smoke Detection")
print("  F = fullscreen  |  ESC = windowed  |  Q = quit")
print(f"  OS: {OS}  |  Device: {DEVICE.upper()}  |  Infer: {INFER_SIZE}px")
print("=" * 52)

WINDOW = "Fire Detection"
cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW, actual_w, actual_h)

while True:
    t0 = time.perf_counter()

    ret, frame = cap.read()
    if not ret:
        print("[Camera] Frame read failed.")
        break

    total_frames += 1

    # Inference
    results = model(frame,
                    verbose=False,
                    conf=CONF_THRESH,
                    device=DEVICE,
                    half=USE_HALF,
                    imgsz=INFER_SIZE)

    display         = frame.copy()
    alert_triggered = False
    fire_found      = False
    smoke_found     = False

    if results is not None:
        for box in results[0].boxes:
            cls   = int(box.cls[0])
            conf  = float(box.conf[0])
            label = model.names[cls].lower()
            if conf < CONF_THRESH:
                continue
            bx1, by1, bx2, by2 = (int(v) for v in box.xyxy[0].tolist())
            if label in FIRE_LABELS:
                color = C_FIRE; fire_found = True; alert_triggered = True
            elif label in SMOKE_LABELS:
                color = C_SMOKE; smoke_found = True; alert_triggered = True
            else:
                color = C_ACCENT
            label_box(display, bx1, by1, bx2, by2, label, conf, color)

    # Voice alert
    if alert_triggered and time.time() - last_alert_time > ALERT_COOLDOWN:
        if fire_found and smoke_found:
            msg = "Warning! Fire and smoke detected!"
        elif fire_found:
            msg = "Warning! Fire detected!"
        else:
            msg = "Warning! Smoke detected!"
        threading.Thread(target=speak_alert, args=(msg,), daemon=True).start()
        last_alert_time = time.time()

    # FPS
    elapsed = time.perf_counter() - t0
    fps_history.append(1.0 / max(elapsed, 1e-6))
    fps = sum(fps_history) / len(fps_history)

    # Draw HUD on 640x480 frame — always looks sharp
    display = draw_hud(display, fps, alert_triggered, fire_found, smoke_found)

    # OpenCV scales the 640x480 frame up to fill the window automatically
    cv2.imshow(WINDOW, display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("f") or key == ord("F"):
        is_fullscreen = True
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    elif key == 27:  # ESC
        is_fullscreen = False
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, actual_w, actual_h)

cap.release()
cv2.destroyAllWindows()
print("\nDone. Total frames processed:", total_frames)
