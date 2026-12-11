import cv2
import pandas as pd
import ast
import mediapipe as mp
import numpy as np

CSV_PATH = "/Users/shaanil/Documents/Project/SLLM/Dataset/Dataset - MP - CSV/Adjectives/Bad/Bad_001.csv"
VIDEO_PATH = "input.mp4"   # the video the CSV came from
OUT_VIDEO = "overlay.mp4"

# Load CSV, parse each cell string like "[0.5, 0.6, -0.1, 0.99]" into a list
df = pd.read_csv(CSV_PATH, header=None)

def parse_cell(v):
    if pd.isna(v):
        return [np.nan, np.nan, np.nan, np.nan]
    if isinstance(v, str):
        return ast.literal_eval(v)
    return v

# Shape: (num_frames, 33, 4)
data = np.array([[parse_cell(df.iloc[r, c]) for c in range(df.shape[1])]
                 for r in range(len(df))], dtype=float)

mp_pose = mp.solutions.pose
connections = list(mp_pose.POSE_CONNECTIONS)  # landmark index pairs

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUT_VIDEO, fourcc, fps, (w, h))

frame_idx = 0
while True:
    ok, frame = cap.read()
    if not ok or frame_idx >= data.shape[0]:
        break

    lm = data[frame_idx]  # (33,4) -> x,y,z,vis

    # Draw connections
    for a, b in connections:
        xa, ya, _, va = lm[a]
        xb, yb, _, vb = lm[b]
        if np.isnan(xa) or np.isnan(xb):
            continue
        # Optional visibility threshold
        if (va < 0.5) or (vb < 0.5):
            continue

        pa = (int(xa * w), int(ya * h))
        pb = (int(xb * w), int(yb * h))
        cv2.line(frame, pa, pb, (0, 255, 0), 2)

    # Draw points
    for i in range(33):
        x, y, z, v = lm[i]
        if np.isnan(x) or np.isnan(y) or v < 0.5:
            continue
        px, py = int(x * w), int(y * h)
        cv2.circle(frame, (px, py), 4, (0, 0, 255), -1)

    out.write(frame)
    frame_idx += 1

cap.release()
out.release()
print("Saved:", OUT_VIDEO)