# Sinhala Sign Language Prediction — Version 1

Version 1 of a Sinhala Sign Language recognition application. This version uses MediaPipe-preprocessed landmark sequences, an LSTM neural network, and a Flask backend with a browser-based interface.

## Highlights

- Preprocesses sign-language video landmarks into training sequences.
- Trains an LSTM model for temporal gesture classification.
- Serves predictions through a Flask API.
- Includes a simple web interface for interacting with the model.
- Supports the Sinhala Sign Language dataset used during the original project work.

## Main files

- `preprocess.py` — prepares landmark data.
- `train.py` — trains the LSTM model.
- `server.py` — Flask prediction server.
- `index.html` and `app.js` — browser interface.
- `ssl_model.keras` — trained model artifact.

## Estimated development timeline

The local Version 1 files indicate development from late 2025 into early 2026. This timeline is an estimate based on local file timestamps, not an exact activity log.

## Status

Completed Version 1 prototype. Version 2 is maintained on the `devlop` branch with a newer landmark and classifier workflow.
