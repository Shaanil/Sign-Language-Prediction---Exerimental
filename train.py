import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import json
import os

X_DATA = "X_data.npy"
Y_DATA = "y_data.npy"
MODEL_NAME = "ssl_model.keras"
LABELS_JSON = "labels.json"

def main():
    # Load data
    print("Loading data...")
    X = np.load(X_DATA)
    y = np.load(Y_DATA)

    with open(LABELS_JSON, 'r') as f:
        label_map = json.load(f)
        num_classes = len(label_map)

    # One-hot encode labels
    y = to_categorical(y, num_classes=num_classes)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

    # Build Model
    print("Building model...")
    model = Sequential([
        LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 99)),
        Dropout(0.2),
        LSTM(128, return_sequences=True, activation='relu'),
        Dropout(0.2),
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
        validation_data=(X_test, y_test),
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        ]
    )

    # Save model
    model.save(MODEL_NAME)
    print(f"Model saved to {MODEL_NAME}")

if __name__ == "__main__":
    main()
