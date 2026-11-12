import cv2
import numpy as np
import mediapipe as mp
import joblib
from collections import deque, Counter

MODEL_PATH = "digit_model.joblib"
CONF_THRESHOLD = 0.60      # increase to 0.70 if it guesses wrong too much
SMOOTHING_WINDOW = 10      # 5–15 is good
RIGHT_HAND_ONLY = False    # set True if you only sign with right hand

model = joblib.load(MODEL_PATH)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

def normalize_landmarks(lm_21x3: np.ndarray) -> np.ndarray:
    pts = lm_21x3.copy()
    wrist = pts[0]
    pts = pts - wrist
    scale = np.linalg.norm(pts[9]) + 1e-6
    pts = pts / scale
    return pts.flatten()  # 63

history = deque(maxlen=SMOOTHING_WINDOW)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # mirror like a selfie
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)

    text = "No hand"
    if res.multi_hand_landmarks:
        hand_lm = res.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)

        if RIGHT_HAND_ONLY and res.multi_handedness:
            handed = res.multi_handedness[0].classification[0].label  # "Right"/"Left"
            if handed != "Right":
                text = "Use Right Hand"
            else:
                lm = np.array([[p.x, p.y, p.z] for p in hand_lm.landmark], dtype=np.float32)
                feat = normalize_landmarks(lm).reshape(1, -1)

                probs = model.predict_proba(feat)[0]
                pred = model.classes_[int(np.argmax(probs))]
                conf = float(np.max(probs))

                history.append(pred if conf >= CONF_THRESHOLD else None)
        else:
            lm = np.array([[p.x, p.y, p.z] for p in hand_lm.landmark], dtype=np.float32)
            feat = normalize_landmarks(lm).reshape(1, -1)

            probs = model.predict_proba(feat)[0]
            pred = model.classes_[int(np.argmax(probs))]
            conf = float(np.max(probs))

            history.append(pred if conf >= CONF_THRESHOLD else None)

        valid = [h for h in history if h is not None]
        if valid:
            stable = Counter(valid).most_common(1)[0][0]
            text = f"Digit: {stable}  (conf {conf:.2f})"
        else:
            text = "Unknown"

    cv2.putText(frame, text, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)

    cv2.imshow("Sinhala/SSL Digit Recognition", frame)
    if (cv2.waitKey(1) & 0xFF) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()