# Sinhala Sign Language Prediction — Version 2

Version 2 of a Sinhala Sign Language recognition project. This version experiments with MediaPipe Holistic landmark extraction and machine-learning classifiers for sign and number recognition.

## Highlights

- Extracts pose and hand landmarks from sign-language video data.
- Stores extracted features as CSV data for repeatable training.
- Trains scikit-learn classification models for gesture recognition.
- Includes a separate number-recognition workflow.
- Keeps trained model heads and label encoders for prediction.

## Main files

- `batch_extract_holistic.py` — batch landmark extraction.
- `Train.py` — model training and evaluation.
- `Class Identify.py` — class and dataset inspection.
- `Numbers/` — number-data preparation, training, and webcam prediction.

## Estimated development timeline

The local source files indicate development during 2026, with the Version 2 project structure and model artifacts being refined across the year. This is an estimate based on local file timestamps, not an exact activity log.

## Status

Experimental Version 2. The project is intended for continued model evaluation and integration into a complete application.
