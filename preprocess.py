"""Convert sign videos into 30-frame pose sequences for train.py."""

import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Use the original RGB videos. The MP-VID folder contains already-rendered
# MediaPipe videos, which are not reliable inputs for running landmark
# detection again.
DATASET_DIR = Path("Dataset/Dataset - Original")
PROCESSED_DIR = Path("data/processed")
POSE_MODEL = Path("models/pose_landmarker_lite.task")
HAND_MODEL = Path("models/hand_landmarker.task")
WINDOW_SIZE = 30
VIDEOS_PER_CLASS = 40
MAX_CLASSES = 10
LANDMARK_FEATURES = 225
USE_NORMALIZATION = False
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def extract_features(frame, pose_landmarker, hand_landmarker):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    pose_result = pose_landmarker.detect(image)
    hand_result = hand_landmarker.detect(image)

    pose_values = []
    if pose_result.pose_landmarks:
        for landmark in pose_result.pose_landmarks[0]:
            pose_values.extend([landmark.x, landmark.y, landmark.z])
    pose_values = pose_values if len(pose_values) == 99 else [0.0] * 99

    left_hand = [0.0] * 63
    right_hand = [0.0] * 63
    for landmarks, handedness in zip(
        hand_result.hand_landmarks, hand_result.handedness
    ):
        values = []
        for landmark in landmarks:
            values.extend([landmark.x, landmark.y, landmark.z])
        if len(values) != 63 or not handedness:
            continue
        label = handedness[0].category_name.lower()
        if label == "left":
            left_hand = values
        elif label == "right":
            right_hand = values

    return pose_values + left_hand + right_hand


def add_motion_features(sequence):
    """Append frame-to-frame landmark movement to each frame."""
    values = np.asarray(sequence, dtype=np.float32)
    movement = np.zeros_like(values)
    movement[1:] = values[1:] - values[:-1]
    return np.concatenate([values, movement], axis=1)


def normalize_features(sequence):
    """Make pose and hand coordinates independent of position and scale."""
    values = np.asarray(sequence, dtype=np.float32).reshape(-1, LANDMARK_FEATURES)

    pose = values[:, :99].reshape(-1, 33, 3)
    left_hand = values[:, 99:162].reshape(-1, 21, 3)
    right_hand = values[:, 162:225].reshape(-1, 21, 3)

    # Center the body at the midpoint of the hips and scale by shoulder width.
    hip_center = (pose[:, 23] + pose[:, 24]) / 2.0
    pose = pose - hip_center[:, None, :]
    shoulder_width = np.linalg.norm(pose[:, 11] - pose[:, 12], axis=1)
    shoulder_width = np.where(shoulder_width < 1e-6, 1.0, shoulder_width)
    pose = pose / shoulder_width[:, None, None]

    def normalize_hand(hand):
        present = np.linalg.norm(hand, axis=(1, 2)) > 1e-6
        wrist = hand[:, 0:1, :]
        hand = hand - wrist
        palm_size = np.linalg.norm(hand[:, 9], axis=1)
        palm_size = np.where(palm_size < 1e-6, 1.0, palm_size)
        hand = hand / palm_size[:, None, None]
        hand[~present] = 0.0
        return hand

    left_hand = normalize_hand(left_hand)
    right_hand = normalize_hand(right_hand)

    return np.concatenate([
        pose.reshape(-1, 99),
        left_hand.reshape(-1, 63),
        right_hand.reshape(-1, 63),
    ], axis=1)


def main():
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_DIR}")
    if not POSE_MODEL.exists():
        raise FileNotFoundError(
            f"Pose model not found: {POSE_MODEL}. "
            "Download a compatible pose_landmarker_lite.task file and place it there."
        )
    if not HAND_MODEL.exists():
        raise FileNotFoundError(
            f"Hand model not found: {HAND_MODEL}. "
            "Download a compatible hand_landmarker.task file and place it there."
        )

    videos = sorted(
        path for path in DATASET_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise ValueError(f"No videos found under: {DATASET_DIR}")

    videos_by_class = {}
    for video in videos:
        videos_by_class.setdefault(video.parent.name, []).append(video)

# Keep this experiment balanced: select the ten largest eligible classes,
# then use exactly thirty videos per class.
    eligible_labels = [
        label for label, class_videos in videos_by_class.items()
        if len(class_videos) >= VIDEOS_PER_CLASS
    ]
    selected_labels = sorted(
        eligible_labels,
        key=lambda label: (-len(videos_by_class[label]), label),
    )[:MAX_CLASSES]
    videos = []
    for label in selected_labels:
        videos.extend(sorted(videos_by_class[label])[:VIDEOS_PER_CLASS])

    labels = sorted({video.parent.name for video in videos})
    print(f"Classes retained: {len(labels)}")
    print(f"Videos per retained class: {VIDEOS_PER_CLASS}")
    print(f"Videos selected: {len(videos)}")
    print(f"Eligible classes: {len(eligible_labels)}")

    if not videos:
        raise ValueError("No classes have enough videos for the selected limit")

    label_to_id = {label: index for index, label in enumerate(labels)}
    sequences, targets = [], []

    pose_options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    hand_options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    with (
        vision.PoseLandmarker.create_from_options(pose_options) as pose_landmarker,
        vision.HandLandmarker.create_from_options(hand_options) as hand_landmarker,
    ):
        for video_path in videos:
            cap = cv2.VideoCapture(str(video_path))
            frames = []
            last_features = [0.0] * 225
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                features = extract_features(frame, pose_landmarker, hand_landmarker)
                # Keep the video timeline intact when a frame is missed.
                # Reusing the previous landmarks is less disruptive than
                # removing the frame and making the sequence shorter.
                if features is not None:
                    last_features = features
                frames.append(last_features)
            cap.release()

            if not frames:
                print(f"Skipped: {video_path}")
                continue

            # Create exactly one sequence per video.
            # Short videos are padded with their final frame; long videos
            # are sampled evenly so no overlapping duplicate windows are made.
            if len(frames) < WINDOW_SIZE:
                frames.extend([frames[-1]] * (WINDOW_SIZE - len(frames)))
                sequence = frames
            elif len(frames) == WINDOW_SIZE:
                sequence = frames
            else:
                indices = np.linspace(0, len(frames) - 1, WINDOW_SIZE).astype(int)
                sequence = [frames[index] for index in indices]

            base_sequence = normalize_features(sequence) if USE_NORMALIZATION else sequence
            sequences.append(add_motion_features(base_sequence))
            targets.append(label_to_id[video_path.parent.name])
            print(f"Processed: {video_path}")

    if not sequences:
        raise ValueError("No usable pose sequences were created")

    order = np.random.default_rng(42).permutation(len(sequences))
    X = np.asarray(sequences, dtype=np.float32)[order]
    y = np.asarray(targets, dtype=np.int64)[order]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(PROCESSED_DIR / "X_data.npy", X)
    np.save(PROCESSED_DIR / "y_data.npy", y)
    with open("labels.json", "w", encoding="utf-8") as file:
        json.dump({str(i): label for label, i in label_to_id.items()}, file, indent=2)

    print(f"Saved X_data.npy: {X.shape}")
    print(f"Features per frame: {X.shape[2]} (landmarks + motion)")
    print(f"Saved y_data.npy: {y.shape}")
    print(f"Saved labels.json: {len(labels)} labels")


if __name__ == "__main__":
    main()
