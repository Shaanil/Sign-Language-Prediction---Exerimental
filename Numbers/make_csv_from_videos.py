import os
import re
import cv2
import csv
import numpy as np
import mediapipe as mp

# CHANGE THIS to your dataset root folder (the one that contains the digit folders)
ROOT_DIR = "/Users/shaanil/Documents/Project/SLLM2/Numbers/Numbers"

OUT_CSV = "sign_data.csv"

# Your videos: 20fps, 3 seconds (~60 frames)
# Use stride 5 => ~12 frames per video (less duplicates, cleaner)
VIDEO_STRIDE = 5

# Add small landmark noise augmentation to increase robustness (keep small)
AUG_PER_FRAME = 5
NOISE_STD = 0.01


RIGHT_HAND_ONLY = False  # set True if your dataset is strictly right-hand signing

# Debug / preprocessing
DEBUG_PREVIEW = True   # set True to visually preview detections
DEBUG_EVERY_N_FRAMES = 30
RESIZE_WIDTH = 640      # resize frames for more reliable detection (keeps aspect ratio)

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=True,      # IMPORTANT: force detection on each sampled frame
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)

def normalize_landmarks(lm_21x3: np.ndarray) -> np.ndarray:
    pts = lm_21x3.copy()
    wrist = pts[0]
    pts = pts - wrist  # translation invariance
    scale = np.linalg.norm(pts[9]) + 1e-6  # wrist -> middle MCP
    pts = pts / scale  # scale invariance
    return pts.flatten()  # 63

def augment(feat: np.ndarray, copies: int) -> list:
    out = [feat]
    for _ in range(copies):
        out.append(feat + np.random.normal(0, NOISE_STD, size=feat.shape).astype(np.float32))
    return out

def extract_digit_from_path(path: str):
    """
    Looks for a folder name starting with 0-9, like:
      .../1. one/...
      .../7. seven/...
    Returns '0'..'9' or None
    """
    parts = os.path.normpath(path).split(os.sep)
    for p in parts[::-1]:
        m = re.match(r"^([0-9])\b", p) or re.match(r"^([0-9])\.", p)
        if m:
            return m.group(1)
    return None

def process_frame(frame_bgr):
    # Some .mov files can decode as BGRA
    if frame_bgr is None:
        return None
    if len(frame_bgr.shape) == 3 and frame_bgr.shape[2] == 4:
        frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2BGR)

    # Resize for more stable detection
    h, w = frame_bgr.shape[:2]
    if RESIZE_WIDTH and w > RESIZE_WIDTH:
        new_w = RESIZE_WIDTH
        new_h = int(h * (new_w / w))
        frame_bgr = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    res = hands.process(rgb)

    if not res.multi_hand_landmarks:
        if DEBUG_PREVIEW:
            cv2.imshow("Debug", frame_bgr)
            cv2.waitKey(1)
        return None

    if RIGHT_HAND_ONLY and res.multi_handedness:
        handed = res.multi_handedness[0].classification[0].label  # "Right" / "Left"
        if handed != "Right":
            if DEBUG_PREVIEW:
                cv2.imshow("Debug", frame_bgr)
                cv2.waitKey(1)
            return None

    if DEBUG_PREVIEW:
        dbg = frame_bgr.copy()
        mp_draw.draw_landmarks(dbg, res.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)
        cv2.imshow("Debug", dbg)
        cv2.waitKey(1)

    lm = np.array([[p.x, p.y, p.z] for p in res.multi_hand_landmarks[0].landmark], dtype=np.float32)
    return normalize_landmarks(lm)

# Write CSV header
with open(OUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["label"] + [f"f{i}" for i in range(63)])

videos_found = 0
frames_seen = 0
frames_used = 0
samples_written = 0

for dirpath, _, filenames in os.walk(ROOT_DIR):
    for fname in filenames:
        ext = os.path.splitext(fname)[1].lower()
        if ext not in VIDEO_EXTS:
            continue

        full_path = os.path.join(dirpath, fname)
        label = extract_digit_from_path(full_path)
        print("FOUND", label, full_path)
        if label is None:
            continue

        cap = cv2.VideoCapture(full_path)
        if not cap.isOpened():
            continue

        videos_found += 1
        idx = 0
        used_this_video = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames_seen += 1

            if idx % VIDEO_STRIDE == 0:
                feat = process_frame(frame)
                if feat is not None:
                    frames_used += 1
                    used_this_video += 1
                    feats = augment(feat, copies=AUG_PER_FRAME)

                    with open(OUT_CSV, "a", newline="") as f:
                        writer = csv.writer(f)
                        for a in feats:
                            writer.writerow([label] + a.tolist())
                            samples_written += 1

            idx += 1

        cap.release()
        if used_this_video == 0:
            print("NO DETECTIONS in", full_path)

print("DONE ✅")
print("Root:", ROOT_DIR)
print("Videos found:", videos_found)
print("Frames seen:", frames_seen)
print("Frames used:", frames_used)
print("Samples written:", samples_written)
print("Saved:", OUT_CSV)

if DEBUG_PREVIEW:
    cv2.destroyAllWindows()