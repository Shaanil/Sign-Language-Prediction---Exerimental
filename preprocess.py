"""Convert sign videos into 30-frame pose sequences for train.py."""

import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


DATASET_DIR = Path("Dataset/Dataset - MP - VID")
POSE_MODEL = Path("models/pose_landmarker_lite.task")
WINDOW_SIZE = 30
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def extract_pose(frame, landmarker):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(image)
    if not result.pose_landmarks:
        return None

    values = []
    for landmark in result.pose_landmarks[0]:
        values.extend([landmark.x, landmark.y, landmark.z])
    return values if len(values) == 99 else None


def main():
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_DIR}")
    if not POSE_MODEL.exists():
        raise FileNotFoundError(
            f"Pose model not found: {POSE_MODEL}. "
            "Download a compatible pose_landmarker_lite.task file and place it there."
        )

    videos = sorted(
        path for path in DATASET_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise ValueError(f"No videos found under: {DATASET_DIR}")

    labels = sorted({video.parent.name for video in videos})
    label_to_id = {label: index for index, label in enumerate(labels)}
    windows, targets = [], []

    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        for video_path in videos:
            cap = cv2.VideoCapture(str(video_path))
            frames = []
            last_features = [0.0] * 99
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                features = extract_pose(frame, landmarker)
                # Keep the video timeline intact when a frame is missed.
                # Reusing the previous landmarks is less disruptive than
                # removing the frame and making the sequence shorter.
                if features is not None:
                    last_features = features
                frames.append(last_features)
            cap.release()

            count = len(frames) - WINDOW_SIZE + 1
            if count <= 0:
                print(f"Skipped: {video_path}")
                continue

            windows.extend(frames[start:start + WINDOW_SIZE] for start in range(count))
            targets.extend([label_to_id[video_path.parent.name]] * count)
            print(f"Processed: {video_path}")

    if not windows:
        raise ValueError("No usable pose sequences were created")

    order = np.random.default_rng(42).permutation(len(windows))
    X = np.asarray(windows, dtype=np.float32)[order]
    y = np.asarray(targets, dtype=np.int64)[order]

    np.save("X_data.npy", X)
    np.save("y_data.npy", y)
    with open("labels.json", "w", encoding="utf-8") as file:
        json.dump({str(i): label for label, i in label_to_id.items()}, file, indent=2)

    print(f"Saved X_data.npy: {X.shape}")
    print(f"Saved y_data.npy: {y.shape}")
    print(f"Saved labels.json: {len(labels)} labels")


if __name__ == "__main__":
    main()
