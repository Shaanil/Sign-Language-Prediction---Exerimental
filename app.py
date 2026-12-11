"""
    venv/bin/streamlit run streamlit_app.py
"""

from collections import deque
import json
from pathlib import Path

import av
import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
import tensorflow as tf
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer


ROOT = Path(__file__).resolve().parent
MODEL_CANDIDATES = [ROOT / "models" / "trained_model.keras", ROOT / "ssl_model.keras"]
LABELS_PATH = ROOT / "labels.json"
POSE_MODEL = ROOT / "models" / "pose_landmarker_lite.task"
HAND_MODEL = ROOT / "models" / "hand_landmarker.task"


@st.cache_resource
def load_model_and_labels():
    model_path = next((path for path in MODEL_CANDIDATES if path.exists()), None)
    if model_path is None:
        raise FileNotFoundError("No trained model found")
    model = tf.keras.models.load_model(model_path)
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    return model, labels


def extract_features(frame, pose, hands):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    pose_result = pose.detect(image)
    hand_result = hands.detect(image)

    pose_values = []
    if pose_result.pose_landmarks:
        for landmark in pose_result.pose_landmarks[0]:
            pose_values.extend([landmark.x, landmark.y, landmark.z])
    pose_values = pose_values if len(pose_values) == 99 else [0.0] * 99

    left_hand = [0.0] * 63
    right_hand = [0.0] * 63
    for landmarks, handedness in zip(hand_result.hand_landmarks, hand_result.handedness):
        values = []
        for landmark in landmarks:
            values.extend([landmark.x, landmark.y, landmark.z])
        if len(values) != 63 or not handedness:
            continue
        if handedness[0].category_name.lower() == "left":
            left_hand = values
        elif handedness[0].category_name.lower() == "right":
            right_hand = values

    return pose_values + left_hand + right_hand


def add_motion_features(sequence):
    values = np.asarray(sequence, dtype=np.float32)
    motion = np.zeros_like(values)
    motion[1:] = values[1:] - values[:-1]
    return np.concatenate([values, motion], axis=1)


class SignVideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.model, self.labels = load_model_and_labels()
        self.position_history = deque(maxlen=30)
        pose_options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(POSE_MODEL)),
            running_mode=vision.RunningMode.IMAGE,
        )
        hand_options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
        )
        self.pose = vision.PoseLandmarker.create_from_options(pose_options)
        self.hands = vision.HandLandmarker.create_from_options(hand_options)

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)
        features = extract_features(image, self.pose, self.hands)
        self.position_history.append(features)

        label = "Collecting frames..."
        if len(self.position_history) == 30:
            sequence = add_motion_features(list(self.position_history))[None, ...]
            probabilities = self.model.predict(sequence, verbose=0)[0]
            index = int(np.argmax(probabilities))
            confidence = float(probabilities[index])
            label = f"{self.labels[str(index)]} ({confidence:.1%})"

        cv2.rectangle(image, (0, 0), (image.shape[1], 58), (15, 23, 42), -1)
        cv2.putText(image, label, (18, 38), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (255, 255, 255), 2, cv2.LINE_AA)
        return av.VideoFrame.from_ndarray(image, format="bgr24")


st.set_page_config(page_title="Sign Language", page_icon="🤟", layout="centered")
st.caption("The model predicts after collecting 30 frames.")

MODEL_PATH = next((path for path in MODEL_CANDIDATES if path.exists()), None)
if MODEL_PATH is None:
    st.error("Missing trained model. Expected models/trained_model.keras or ssl_model.keras.")
elif not POSE_MODEL.exists() or not HAND_MODEL.exists():
    st.error("Missing MediaPipe pose or hand model in the models/ folder.")
else:
    webrtc_streamer(
        key="sign-language-camera",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=SignVideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
