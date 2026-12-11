# Sign Language Prediction

> **A landmark-based AI system for recognizing Sinhala Sign Language from video.**
>
> From raw video to structured movement, from structured movement to meaning.

Sign Language is an experimental Sinhala Sign Language recognition system built as an end-to-end machine-learning prototype. It combines MediaPipe pose and hand tracking, temporal feature engineering, a stacked LSTM classifier, and a Flask/webcam interface.

The goal is simple: convert human signing into a form a computer can understand while keeping the system lightweight, explainable, and reproducible.

---

## Mission

Sign language is not a collection of still images. Meaning is carried through:

- Hand shape
- Finger position
- Body posture
- Movement direction
- Timing
- The relationship between consecutive frames

The system models a sign as a short movement sequence rather than a single image.

```text
Video
  ↓
Pose and hand landmarks
  ↓
Position + motion features
  ↓
30-frame temporal sequence
  ↓
LSTM neural network
  ↓
Predicted  Sign
```

---

## Current achievement

The current controlled experiment uses 10  classes and 40 videos per class.

| Metric | Result |
|---|---:|
| Classes tested | 10 |
| Videos per class | 40 |
| Total videos | 400 |
| Test videos | 60 |
| Test accuracy | **55%** |
| Macro F1-score | **0.51** |
| Random baseline | 10% |
| Features per frame | 450 |

The result is substantially above random guessing and demonstrates that the landmark-based approach learns meaningful sign patterns. It is an experimental baseline, not yet a production-ready translator.

---

## Why this project is interesting

This project investigates:

1. How to represent signing using landmarks instead of raw pixels.
2. How to handle videos with different lengths.
3. How to reduce the effect of class imbalance.
4. Whether hand landmarks improve over body pose alone.
5. Whether movement features help distinguish similar signs.
6. How to evaluate a model beyond a single accuracy number.

---

## Dataset

The project uses the SSL400 Dynamic Sri Lankan Sign Language dataset.

SSL400 is a video dataset of Sinhala/Sri Lankan signs organized into named sign classes such as greetings, actions, objects, colors, people, and everyday expressions. Each class contains short signing videos performed by signers, making the dataset suitable for learning both hand configuration and movement over time. The project uses the original RGB videos as input and extracts pose and hand landmarks from them.

```text
Dataset/Dataset - Original/
```

The dataset analysis found:

| Dataset property | Value |
|---|---:|
| Total classes available | 383 |
| Total videos available | 4,236 |
| Classes with at least 5 videos | 244 |
| Largest class | 116 videos |
| Median class size | 7 videos |
| Classes with fewer than 20 videos | 303 |

The complete dataset is strongly imbalanced. For controlled experiments, the pipeline selects the largest eligible classes and uses the same number of videos per selected class.

### Why SSL400 instead of WLASL?

WLASL represents American Sign Language. This project focuses on Sinhala/Sri Lankan Sign Language, so SSL400 is the appropriate dataset for the target language and signing system.

---

## Data strategy

### Balanced sampling

The current experiment uses:

```text
10 classes × 40 videos per class = 400 videos
```

This prevents large classes from dominating the first controlled test.

### One sequence per video

Many videos contain approximately 31 frames. Creating overlapping 30-frame windows would produce nearly identical samples from the same video.

Instead, the pipeline creates exactly one sequence per video:

```text
Short video  → pad by repeating the final frame
30 frames    → use directly
Long video   → sample 30 evenly spaced frames
```

This reduces duplicate training examples and makes evaluation easier to interpret.

---

## Feature engineering

### Landmark positions

Each frame contains:

```text
33 body-pose landmarks × 3 = 99
21 left-hand landmarks × 3 = 63
21 right-hand landmarks × 3 = 63
```

Total position features:

```text
99 + 63 + 63 = 225
```

### Motion features

To represent movement, the system also calculates the change between consecutive frames:

```text
225 position features
+ 225 frame-to-frame motion features
= 450 features per frame
```

The final model input is:

```text
30 frames × 450 features
```

This lets the model observe both where the hands are and how they move.

### Normalization experiment

Landmark normalization was tested by centering the body around the hips and hands around the wrists. In this dataset, that reduced performance from approximately 58% to 23%, so normalization is currently disabled.

This is an important result: removing absolute position information caused the model to lose useful information for these signs.

---

## Model architecture

The current classifier is a stacked LSTM:

```text
Input: 30 × 450
  ↓
LSTM(64)
  ↓
Dropout(0.3)
  ↓
LSTM(128)
  ↓
Dropout(0.3)
  ↓
LSTM(64)
  ↓
Batch normalization
  ↓
Dense(64)
  ↓
Softmax output
```

The model uses:

- Adam optimization
- Categorical cross-entropy
- Early stopping
- Training-only coordinate-noise augmentation
- Stratified train/validation/test splitting

---

## Evaluation protocol

The latest experiment uses:

```text
70% training
15% validation
15% final test
```

The final test set is not used to update the model. It is used only for final evaluation.

### Latest classification results

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Drink | 0.33 | 0.50 | 0.40 |
| Eat | 0.00 | 0.00 | 0.00 |
| Good | 0.71 | 0.83 | 0.77 |
| Hello | 0.86 | 1.00 | 0.92 |
| House | 0.75 | 1.00 | 0.86 |
| Man | 0.33 | 0.33 | 0.33 |
| Thank you | 0.75 | 1.00 | 0.86 |
| White | 0.17 | 0.17 | 0.17 |
| Yellow | 0.50 | 0.17 | 0.25 |
| You | 0.50 | 0.50 | 0.50 |

The strongest classes are `Hello`, `House`, `Thank you`, and `Good`. The weakest are `Eat`, `White`, `Yellow`, and `Man`.

---

## Confusion analysis

The confusion matrix showed that some signs are genuinely difficult to separate because their fingers occupy similar positions and their important movement differences are subtle.

Important confusion pairs include:

```text
Yellow ↔ White
Yellow ↔ You
White  ↔ You
Drink  ↔ Man
Eat    ↔ White
```

This suggests that the next gains will likely come from better data quality, richer hand features, and signer-independent evaluation—not simply training for more epochs.

### Confusion matrix

![Test-set confusion matrix](docs/images/confusion_matrix.png)

---

## Original video versus landmark representation

The system begins with original RGB videos and converts them into numerical landmark sequences.

| Original video | Landmark representation |
|---|---|
| <!-- Add original-video image here. --> | ![Camera and landmark representation](docs/images/camera_landmark_comparison.png) |

| Property | Original video | Landmark representation |
|---|---|---|
| Information | Complete RGB appearance | Body and hand coordinates |
| Background sensitivity | Higher | Lower |
| Data size | Larger | Smaller |
| Model input | Raw pixels | Numerical sequences |
| Hand information | Visible in the image | Explicitly represented as landmarks |
| Main advantage | Preserves all visual detail | Efficient and easier to analyze |

---

## Pose-only versus pose-plus-hands

| Representation | Features per frame | Observation |
|---|---:|---|
| Pose only | 99 | Simple baseline, insufficient for many hand-based distinctions |
| Pose + hands | 225 | Captures hand and finger geometry |
| Pose + hands + motion | 450 | Current experiment; captures position and temporal change |
| Holistic pose + hands + face | Future | Reserved for a later comparison |

<!-- Add a side-by-side pose-only/holistic comparison image here. -->

---

## Dataset analysis notebook

The notebook is:

```text
ssl400_dataset_analysis.ipynb
```

It measures:

- Class balance
- Videos per class
- Video frame lengths
- Videos shorter than 30 frames
- Unreadable videos
- MediaPipe detection success
- Generated sequences
- Per-class processing results

Reserved spaces for notebook images:

![Class balance](docs/images/class_balance.png)

**Class balance**

![Frame-count distribution](docs/images/frame_distribution.png)

**Frame-count distribution**

<!-- Add landmark detection-success chart here. -->

**Landmark detection success**

<!-- Add notebook summary screenshot here. -->

**Processing summary**

---

## Real-time architecture

```text
Webcam
  ↓
MediaPipe landmark extraction
  ↓
30-frame feature buffer
  ↓
POST /predict
  ↓
Flask backend
  ↓
models/trained_model.keras
  ↓
Predicted sign + confidence
```

Start the backend:

```bash
venv/bin/python server.py
```

The prediction endpoint is:

```text
POST http://localhost:5005/predict
```

---

## Running the project

### Install dependencies

```bash
venv/bin/pip install -r requirements.txt
```

### Required MediaPipe models

```text
models/pose_landmarker_lite.task
models/hand_landmarker.task
```

### Preprocess videos

```bash
venv/bin/python preprocess.py
```

Expected output for the latest experiment:

```text
Classes retained: 10
Videos per retained class: 40
Videos selected: 400
Features per frame: 450
```

### Train the model

```bash
venv/bin/python train.py
```

Generated evaluation files:

```text
models/trained_model.keras
docs/classification_report.csv
docs/confusion_matrix.png
```

### Start prediction

```bash
venv/bin/python server.py
```

### Simple Streamlit webcam demo

The simplest live interface is the Streamlit page. It captures webcam frames, extracts the same pose-and-hand features used during training, and displays the predicted sign directly on the video stream.

```bash
venv/bin/streamlit run app.py
```

---

## Project structure

| File or folder | Purpose |
|---|---|
| `preprocess.py` | Selects videos and extracts landmark/motion features |
| `train.py` | Trains and evaluates the LSTM model |
| `server.py` | Flask prediction API |
| `app.py` | Simple Streamlit webcam prediction page |
| `index.html` | Browser interface |
| `app.js` | Webcam capture and API communication |
| `ssl400_dataset_analysis.ipynb` | Dataset analysis notebook |
| `models/trained_model.keras` | Saved trained model |
| `labels.json` | Class-label mapping |
| `docs/classification_report.csv` | Per-class test metrics |
| `docs/confusion_matrix.png` | Test-set confusion matrix |
| `Dataset/` | Dataset files |
| `models/` | MediaPipe task models |

---

## Decisions and lessons learned

| Decision | Reason |
|---|---|
| Use SSL400 | It matches Sinhala/Sri Lankan Sign Language. |
| Reject WLASL for the main experiment | WLASL represents American Sign Language. |
| Use original RGB videos | Re-running landmark detection on rendered MP videos produced all-zero features. |
| Use five videos per class initially | Created a balanced first baseline. |
| Move to 40 videos per class | Provided more examples for the stronger test. |
| Use one sequence per video | Avoided duplicate overlapping windows. |
| Use pose plus hands | Hand shape is essential for sign recognition. |
| Add motion features | Some signs differ mainly by movement. |
| Disable raw normalization | It reduced performance from about 58% to 23%. |
| Add a separate test set | Measures generalization on unseen videos. |
| Use confusion matrices | Shows which signs need better data or features. |

---

## Limitations

- The current evaluation uses only 10 classes from the full dataset.
- The final test set contains six videos per class.
- The signer split is not yet guaranteed to be signer-independent.
- Performance varies significantly between classes.
- Some signs are visually similar even for human observers.
- Continuous sentence-level translation is not implemented.
- Confidence calibration and unknown-sign rejection are not yet implemented.

## Roadmap

- Create signer-independent train/validation/test splits.
- Add more videos for weak classes such as `Eat`, `White`, and `Yellow`.
- Engineer fingertip distances, finger angles, and hand orientation features.
- Compare pose-only, hand-only, pose-plus-hand, and holistic representations.
- Test CNN-LSTM and Transformer-based temporal models.
- Add top-5 accuracy and calibration metrics.
- Add unknown-sign detection.
- Expand from 10 classes to the full vocabulary gradually.
- Add Sinhala text and speech output.

---

## Final perspective

This project is not presented as a finished translator. It is a measured, evolving prototype that demonstrates a complete path from video capture to temporal sign classification.

The current results show that structured pose and hand movement can support Sinhala Sign Language recognition. The remaining challenge is not simply making the network larger—it is understanding the language of movement well enough to represent subtle differences between signs.

> **The system is learning the gesture. The next version must learn the nuance.**

---

## Dataset attribution

Add the official SSL400 citation, dataset license, and project license here before public release.

## README asset generation

Generate the charts and copy the latest evaluation outputs into `docs/images/`:

```bash
venv/bin/python tools/generate_readme_assets.py
```

This creates:

- `docs/images/class_balance.png`
- `docs/images/frame_distribution.png`
- `docs/images/confusion_matrix.png`
- `docs/images/classification_report.csv`

To capture the camera/model comparison image, run:

```bash
venv/bin/python tools/capture_camera_landmark_comparison.py
```

Press `S` to save a side-by-side image showing the camera view and the detected landmark view. It is saved as:

```text
docs/images/camera_landmark_comparison.png
```
