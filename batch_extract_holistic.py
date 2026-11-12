import os
from pathlib import Path
import cv2
import pandas as pd
from tqdm import tqdm

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

POSE_LMS = 33
HAND_LMS = 21
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

def _pose_cell(lm):
    # Tasks landmarks often have x,y,z and sometimes visibility/presence.
    vis = getattr(lm, "visibility", 1.0)
    return str([float(lm.x), float(lm.y), float(lm.z), float(vis)])

def _hand_cell(lm):
    return str([float(lm.x), float(lm.y), float(lm.z)])

def extract_video_to_csv(video_path: Path, csv_path: Path,
                         pose_model_path: Path, hand_model_path: Path,
                         stride: int = 2, max_frames: int = None,
                         num_hands: int = 2):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    # Create landmarkers
    base_pose = python.BaseOptions(model_asset_path=str(pose_model_path))
    pose_opts = vision.PoseLandmarkerOptions(
        base_options=base_pose,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    pose = vision.PoseLandmarker.create_from_options(pose_opts)

    base_hand = python.BaseOptions(model_asset_path=str(hand_model_path))
    hand_opts = vision.HandLandmarkerOptions(
        base_options=base_hand,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=num_hands,
    )
    hands = vision.HandLandmarker.create_from_options(hand_opts)

    rows = []
    frame_idx = 0
    kept = 0

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps:  # NaN check
        fps = 30.0

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_idx += 1
        if stride > 1 and (frame_idx % stride != 0):
            continue

        # timestamp in ms for VIDEO mode
        ts_ms = int((frame_idx / fps) * 1000)

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        pose_res = pose.detect(mp_image)
        hand_res = hands.detect(mp_image)

        # ---- Pose ----
        if pose_res.pose_landmarks and len(pose_res.pose_landmarks) > 0:
            pose_lms = pose_res.pose_landmarks[0]  # 33 landmarks
            pose_cells = [_pose_cell(lm) for lm in pose_lms]
            if len(pose_cells) != POSE_LMS:
                pose_cells = [str([0.0, 0.0, 0.0, 0.0])] * POSE_LMS
        else:
            pose_cells = [str([0.0, 0.0, 0.0, 0.0])] * POSE_LMS

        # ---- Hands: map to Left/Right using handedness ----
        lh_cells = [str([0.0, 0.0, 0.0])] * HAND_LMS
        rh_cells = [str([0.0, 0.0, 0.0])] * HAND_LMS

        if hand_res.hand_landmarks and hand_res.handedness:
            for i, lms in enumerate(hand_res.hand_landmarks):
                if i >= len(hand_res.handedness):
                    continue
                label = hand_res.handedness[i][0].category_name  # "Left"/"Right"
                cells = [_hand_cell(lm) for lm in lms]
                if len(cells) != HAND_LMS:
                    continue
                if label.lower() == "left":
                    lh_cells = cells
                elif label.lower() == "right":
                    rh_cells = cells

        rows.append(pose_cells + lh_cells + rh_cells)
        kept += 1
        if max_frames is not None and kept >= max_frames:
            break

    cap.release()
    pose.close()
    hands.close()

    df = pd.DataFrame(rows)
    cols = [f"pose_{i}" for i in range(POSE_LMS)] + \
           [f"lh_{i}" for i in range(HAND_LMS)] + \
           [f"rh_{i}" for i in range(HAND_LMS)]
    df.columns = cols

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

def main(video_root: str, csv_root: str,
         pose_model: str = "models/pose_landmarker_lite.task",
         hand_model: str = "models/hand_landmarker.task",
         stride: int = 2, overwrite: bool = False):
    video_root = Path(video_root)
    csv_root = Path(csv_root)
    pose_model_path = Path(pose_model)
    hand_model_path = Path(hand_model)

    if not pose_model_path.exists():
        raise FileNotFoundError(f"Missing pose model: {pose_model_path}")
    if not hand_model_path.exists():
        raise FileNotFoundError(f"Missing hand model: {hand_model_path}")

    videos = [p for p in video_root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    print(f"Found {len(videos)} videos under: {video_root}")

    for vid in tqdm(videos, desc="Extracting"):
        rel = vid.relative_to(video_root)
        out_csv = (csv_root / rel).with_suffix(".csv")
        if out_csv.exists() and not overwrite:
            continue
        try:
            extract_video_to_csv(
                vid, out_csv,
                pose_model_path, hand_model_path,
                stride=stride
            )
        except Exception as e:
            print(f"\nFailed: {vid}\nReason: {e}\n")

    print("Done.")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("video_root")
    ap.add_argument("csv_root")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--pose_model", default="models/pose_landmarker_lite.task")
    ap.add_argument("--hand_model", default="models/hand_landmarker.task")
    args = ap.parse_args()

    main(args.video_root, args.csv_root,
         pose_model=args.pose_model,
         hand_model=args.hand_model,
         stride=args.stride,
         overwrite=args.overwrite)