import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import pandas as pd
import json
import os
from pathlib import Path

X_DATA = "data/processed/X_data.npy"
Y_DATA = "data/processed/y_data.npy"
MODEL_NAME = "models/trained_model.keras"
LABELS_JSON = "labels.json"
REPORT_DIR = Path("docs")

def main():
    # Load data
    print("Loading data...")
    X = np.load(X_DATA)
    y = np.load(Y_DATA)
    print(f"Input data shape: {X.shape}")

    if X.ndim != 3:
        raise ValueError(f"Expected X to have shape (samples, frames, features), got {X.shape}")

    with open(LABELS_JSON, 'r') as f:
        label_map = json.load(f)
        num_classes = len(label_map)

    # Split by video into train, validation, and untouched test sets.
    X_train, X_temp, y_train_ids, y_temp_ids = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val_ids, y_test_ids = train_test_split(
        X_temp, y_temp_ids, test_size=0.50, random_state=42, stratify=y_temp_ids
    )

    # Add small coordinate noise only to training data.
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.005, size=X_train.shape).astype(np.float32)
    X_train = np.concatenate([X_train, X_train + noise], axis=0)
    y_train_ids = np.concatenate([y_train_ids, y_train_ids], axis=0)

    y_train = to_categorical(y_train_ids, num_classes=num_classes)
    y_val = to_categorical(y_val_ids, num_classes=num_classes)
    y_test = to_categorical(y_test_ids, num_classes=num_classes)

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")

    # Build Model
    print("Building model...")
    model = Sequential([
        LSTM(
            64,
            return_sequences=True,
            activation='relu',
            input_shape=(X.shape[1], X.shape[2]),
        ),
        Dropout(0.3),
        LSTM(128, return_sequences=True, activation='relu'),
        Dropout(0.3),
        LSTM(64, return_sequences=False, activation='relu'),
        BatchNormalization(),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

    # Train
    print("Starting training...")
    # Using small number of epochs first to verify it works and save time
    # User can increase this later if needed.
    history = model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=32,
        validation_data=(X_val, y_val),
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        ]
    )

    # Save model
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    Path(MODEL_NAME).parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_NAME)
    print(f"Model saved to {MODEL_NAME}")

    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Final test loss: {test_loss:.4f}")
    print(f"Final test accuracy: {test_accuracy:.4f}")

    # Detailed test-set diagnostics.
    y_true = np.argmax(y_test, axis=1)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    class_names = [label_map[str(i)] for i in range(num_classes)]

    print("\nClassification report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=np.arange(num_classes),
        target_names=class_names,
        zero_division=0,
    ))

    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(num_classes),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(REPORT_DIR / "classification_report.csv")

    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=class_names)
    figure, axis = plt.subplots(figsize=(12, 12))
    display.plot(ax=axis, xticks_rotation="vertical", colorbar=False)
    axis.set_title("Test-set confusion matrix")
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "confusion_matrix.png", dpi=200)
    plt.close(figure)
    print("Saved docs/classification_report.csv and docs/confusion_matrix.png")

if __name__ == "__main__":
    main()
