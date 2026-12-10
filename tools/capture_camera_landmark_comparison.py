"""Capture a side-by-side camera/model-landmark image for README.md.

Run from the project root:
    venv/bin/python tools/capture_camera_landmark_comparison.py

Press S to save the current frame, or Q to quit.
"""

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


ROOT = Path(__file__).resolve().parents[1]
POSE_MODEL = ROOT / "models" / "pose_landmarker_lite.task"
HAND_MODEL = ROOT / "models" / "hand_landmarker.task"
OUTPUT = ROOT / "docs" / "images" / "camera_landmark_comparison.png"


POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32),
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (0, 9), (0, 10),
]
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


def point(landmark, width, height):
    return int(landmark.x * width), int(landmark.y * height)


def draw_landmarks(frame, pose_result, hand_result):
    # Dark canvas: show the same pose-plus-hands representation used by the model.
    output = np.zeros_like(frame)
    output[:] = (18, 24, 38)
    height, width = output.shape[:2]

    if pose_result.pose_landmarks:
        pose_landmarks = pose_result.pose_landmarks[0]
        for start, end in POSE_CONNECTIONS:
            cv2.line(
                output,
                point(pose_landmarks[start], width, height),
                point(pose_landmarks[end], width, height),
                (80, 150, 255), 2, cv2.LINE_AA,
            )
        for landmark in pose_landmarks:
            cv2.circle(output, point(landmark, width, height), 5, (80, 150, 255), -1)
            cv2.circle(output, point(landmark, width, height), 6, (255, 255, 255), 1)

    for hand_index, hand in enumerate(hand_result.hand_landmarks):
        color = (80, 230, 130) if hand_index == 0 else (255, 180, 80)
        for start, end in HAND_CONNECTIONS:
            cv2.line(
                output,
                point(hand[start], width, height),
                point(hand[end], width, height),
                color, 2, cv2.LINE_AA,
            )
        for landmark in hand:
            cv2.circle(output, point(landmark, width, height), 4, color, -1)
            cv2.circle(output, point(landmark, width, height), 5, (255, 255, 255), 1)

    cv2.putText(output, "MODEL INPUT", (18, 34), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(output, "Pose + hands + motion", (18, 64), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (205, 215, 230), 1, cv2.LINE_AA)
    cv2.putText(output, "225 landmarks + 225 motion values", (18, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170, 185, 205), 1, cv2.LINE_AA)
    for y, label, color in [
        (height - 64, "Pose", (80, 150, 255)),
        (height - 40, "Hands", (80, 230, 130)),
    ]:
        cv2.circle(output, (25, y), 6, color, -1)
        cv2.putText(output, label, (40, y + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (235, 240, 250), 1, cv2.LINE_AA)
    return output


def main():
    if not POSE_MODEL.exists() or not HAND_MODEL.exists():
        raise FileNotFoundError("Both pose and hand .task model files are required")

    pose_options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=vision.RunningMode.IMAGE,
    )
    hand_options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
    )

    camera = cv2.VideoCapture(1)
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with (
        vision.PoseLandmarker.create_from_options(pose_options) as pose,
        vision.HandLandmarker.create_from_options(hand_options) as hands,
    ):
        while True:
            ok, frame = camera.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            pose_result = pose.detect(image)
            hand_result = hands.detect(image)
            landmark_view = draw_landmarks(frame, pose_result, hand_result)

            comparison = cv2.hconcat([frame, landmark_view])
            cv2.putText(comparison, "CAMERA VIEW", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(comparison, "LANDMARK REPRESENTATION", (frame.shape[1] + 20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.imshow("Test Cam", comparison)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                cv2.imwrite(str(OUTPUT), comparison)
                print(f"Saved: {OUTPUT}")
                break
            if key == ord("q"):
                break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
