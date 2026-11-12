import os, json
import cv2
import numpy as np
import mediapipe as mp

WINDOW = 30
INCLUDE_FACE = True  # True => 1629 features, False => 225

def sliding_windows(frames, window=30):
    T, F = frames.shape
    if T < window:
        return np.empty((0, window, F), dtype=np.float32)
    return np.stack([frames[i:i+window] for i in range(T-window+1)], axis=0)

def build_from_videos(dataset_dir="dataset"):
    labels = sorted([d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))])
    label_map = {name: i for i, name in enumerate(labels)}

    X_list, y_list = [], []

    mp_holistic = mp.solutions.holistic

    with mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            refine_face_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
    ) as holistic:
        for label in labels:
            folder = os.path.join(dataset_dir, label)
            for fname in os.listdir(folder):
                if not fname.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
                    continue

                path = os.path.join(folder, fname)
                cap = cv2.VideoCapture(path)
                feats = []

                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = holistic.process(frame_rgb)

                    feats.append(extract_holistic_xyz(results, include_face=INCLUDE_FACE))

                cap.release()

                frames = np.stack(feats, axis=0)  # (T, F)
                Xw = sliding_windows(frames, WINDOW)
                if len(Xw) == 0:
                    print("Skipping (too short):", path)
                    continue

                X_list.append(Xw)
                y_list.append(np.full((len(Xw),), label_map[label], dtype=np.int64))

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    # Shuffle
    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]

    np.save("X_data.npy", X)
    np.save("y_data.npy", y)
    with open("labels.json", "w") as f:
        json.dump(label_map, f, indent=2)

    print("Saved X:", X.shape, " y:", y.shape)
    print("labels:", label_map)

if __name__ == "__main__":
    build_from_videos("dataset")