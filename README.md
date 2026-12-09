# Sinhala Sign Language Prediction

An experimental Sinhala Sign Language recognition system using the SSL400 Sri Lankan Sign Language dataset, MediaPipe landmarks, an LSTM sequence model, and a Flask/webcam interface.

## Current status

This is a working research prototype. The current baseline uses body-pose landmarks only. Hand and finger landmarks are planned for the next experiment because they are important for distinguishing signs.

## Pipeline

```text
SSL400 videos
    ↓
Keep five videos per eligible class
    ↓
MediaPipe Pose Landmarker
    ↓
33 landmarks × (x, y, z) = 99 features per frame
    ↓
One fixed 30-frame sequence per video
    ↓
LSTM classifier
    ↓
Flask API and browser interface
```

## Dataset decisions

The selected dataset is the SSL400 Dynamic Sri Lankan Sign Language dataset:

```text
Dataset/Dataset - MP - VID/
```

The dataset analysis found:

| Measurement | Result |
|---|---:|
| Total classes | 383 |
| Total videos | 4,236 |
| Classes with at least five videos | 244 |
| Classes with fewer than five videos | 139 |
| Selected videos per retained class | 5 |
| Maximum balanced video count | 1,220 |

The original data is strongly imbalanced: the class sizes range from 1 to 116 videos, with a median of 7 videos per class.


### Why five videos per class were chosen

Five videos per class provides a balanced baseline. It prevents large classes from dominating training while allowing the first experiment to include 244 classes. This is a controlled experiment, not a final dataset strategy.

Classes with fewer than five videos are excluded because they do not provide enough examples for a reliable train/validation split.

## Preprocessing

Run:

```bash
venv/bin/python preprocess.py
```

The script:

1. Finds videos under `Dataset/Dataset - MP - VID`.
2. Groups videos by class folder.
3. Keeps classes with at least five videos.
4. Selects five videos per retained class.
5. Extracts 33 pose landmarks from every frame.
6. Converts each frame into 99 numerical features.
7. Creates exactly one sequence per video.
8. Pads short videos by repeating the final frame.
9. Samples long videos evenly down to 30 frames.
10. Saves the processed arrays and label mapping.

Each sample has this shape:

```text
30 frames × 99 features
```

Generated files:

| File | Purpose |
|---|---|
| `X_data.npy` | Landmark sequences: `(samples, 30, 99)` |
| `y_data.npy` | Numeric class labels |
| `labels.json` | Numeric-label to sign-name mapping |

### Why one sequence per video was chosen

The analysis showed that most videos contain around 31 frames. A sliding-window approach would create two nearly identical 30-frame samples from a 31-frame video. One fixed sequence per video avoids this duplication and makes the evaluation more honest.

### Why 30 frames were chosen

The LSTM needs a fixed input length. Thirty frames is compatible with the existing model and is close to the length of most videos in the dataset.

## Training

Run:

```bash
venv/bin/python train.py
```

The model is a stacked LSTM with dropout, batch normalization, and a softmax output layer. The data is split using a stratified train/validation split so class proportions are preserved.

The trained model is saved as:

```text
ssl_model.keras
```

The current baseline uses 99 pose features. It does not yet use hand landmarks.

## Results and interpretation

An earlier experiment reached approximately 2.8% validation accuracy across a very large number of classes. This was only slightly better than random guessing and showed that the pose-only baseline needs improvement.

The main suspected causes are:

- Body pose does not capture detailed finger shapes.
- The original class distribution was highly imbalanced.
- The original sliding windows duplicated nearly identical samples.
- Hundreds of classes are being learned from very few examples per class.

## Normal video versus landmark video

The project contains original videos and MediaPipe-processed video representations.

| Normal video | Landmark representation |
|---|---|
| <!-- Add normal-video image here. --> | <!-- Add landmark-video image here. --> |
|  |  |

| Comparison | Normal video | Landmark video |
|---|---|---|
| Information | Complete RGB image | Body-keypoint coordinates |
| Background influence | Higher | Lower |
| Data size | Larger | Smaller |
| Processing speed | More expensive | Faster |
| Hand detail in current baseline | Visible in the source video | Not extracted by the pose-only pipeline |
| Main use | Original data and visual reference | Machine-learning input |

<!-- Reserve this space for a side-by-side normal/landmark comparison image or video. -->

## Pose-only versus holistic landmarks

The next comparison will evaluate body pose against holistic landmarks.

| Representation | Features | Expected benefit | Current status |
|---|---:|---|---|
| Pose only | 99 per frame | Simple, fast baseline | Current implementation |
| Pose + both hands | 225 per frame | Adds finger and hand shape information | Future experiment |
| Holistic pose + hands + face | More than 225 per frame | Captures body, hands, and facial information | Reserved for comparison |

<!-- Add notebook image comparing pose-only and holistic landmark extraction here. -->

## Notebook analysis images

The analysis notebook is:

```text
ssl400_dataset_analysis.ipynb
```

It measures class balance, frame lengths, unreadable videos, pose detection success, skipped videos, and generated sequences.

Reserved image spaces:

<!-- Add class-balance chart here. -->

**Class balance**

<!-- Add frame-count chart here. -->

**Frame-count distribution**

<!-- Add detection-success chart here. -->

**MediaPipe detection success**

<!-- Add final notebook summary here. -->

**Processing summary**

## Real-time prediction

```text
Webcam
  ↓
MediaPipe landmarks
  ↓
30-frame buffer
  ↓
POST /predict
  ↓
Flask server
  ↓
ssl_model.keras
  ↓
Predicted sign and confidence
```

Start the backend with:

```bash
venv/bin/python server.py
```

The prediction endpoint is:

```text
POST http://localhost:5005/predict
```

Relevant interface files:

- `index.html` — web interface
- `app.js` — webcam capture and API requests
- `server.py` — Flask prediction API

## Project files

| File | Description |
|---|---|
| `preprocess.py` | Selects balanced videos and creates landmark sequences |
| `train.py` | Trains the LSTM classifier |
| `server.py` | Serves predictions through Flask |
| `index.html` | Browser interface |
| `app.js` | Webcam and prediction logic |
| `ssl400_dataset_analysis.ipynb` | Dataset and preprocessing analysis |
| `ssl_model.keras` | Saved Keras model |
| `labels.json` | Class-label mapping |
| `models/pose_landmarker_lite.task` | MediaPipe pose model |
| `Dataset/` | Dataset files |

## Setup

Install the project dependencies inside the virtual environment:

```bash
venv/bin/pip install numpy pandas opencv-python mediapipe tensorflow scikit-learn matplotlib kagglehub jupyter
```

The MediaPipe model must exist at:

```text
models/pose_landmarker_lite.task
```

## Reproducible workflow

```bash
venv/bin/python preprocess.py
venv/bin/python train.py
venv/bin/python server.py
```

## Future work

- Add left- and right-hand landmarks.
- Compare pose-only, hand, and holistic representations.
- Add class-weighted training experiments.
- Increase the number of videos per class.
- Create a separate untouched test set.
- Report macro-F1, per-class accuracy, and confusion matrices.
- Add unknown-sign detection.
- Convert continuous signs into sentences.
- Add Sinhala text and speech output.

## Decision log

| Decision | Reason |
|---|---|
| Use SSL400 | It matches Sri Lankan/Sinhala Sign Language; WLASL is ASL. |
| Keep five videos per class | Creates a balanced first experiment. |
| Remove classes with fewer than five videos | Provides enough examples for splitting and evaluation. |
| Use one sequence per video | Prevents duplicate windows from 31-frame videos. |
| Normalize every sample to 30 frames | Gives the LSTM a fixed input shape. |
| Pad short videos | Prevents losing videos only because they are shorter than 30 frames. |
| Sample long videos evenly | Preserves motion across the whole video. |
| Start with pose-only landmarks | Provides a smaller, faster baseline before adding hands. |
| Keep holistic comparison space | Allows future evidence-based comparison of pose, hands, and face. |

## Dataset attribution

Add the SSL400 dataset citation, license, and project license here before public release.
