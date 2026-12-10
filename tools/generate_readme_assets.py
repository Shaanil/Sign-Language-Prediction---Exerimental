"""Generate charts and figures used by README.md.

Run from the project root:
    venv/bin/python tools/generate_readme_assets.py
"""

from collections import Counter
from pathlib import Path
import os
import shutil

import cv2
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[1] / ".mplconfig"),
)
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "Dataset" / "Dataset - MP - VID"
OUTPUT = ROOT / "docs" / "images"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def find_videos():
    return sorted(
        path for path in DATASET.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    videos = find_videos()
    if not videos:
        raise FileNotFoundError(f"No videos found under {DATASET}")

    counts = Counter(path.parent.name for path in videos)
    balance = pd.Series(counts).sort_values(ascending=False)

    figure, axis = plt.subplots(figsize=(12, 6))
    balance.plot.bar(ax=axis, color="#6366f1")
    axis.set_title("SSL400 videos per class")
    axis.set_xlabel("Sign class")
    axis.set_ylabel("Videos")
    axis.tick_params(axis="x", labelrotation=75, labelsize=7)
    figure.tight_layout()
    figure.savefig(OUTPUT / "class_balance.png", dpi=200)
    plt.close(figure)

    frame_counts = []
    for path in videos:
        capture = cv2.VideoCapture(str(path))
        if capture.isOpened():
            frame_counts.append(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        capture.release()

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.hist(frame_counts, bins=30, color="#8b5cf6", edgecolor="white")
    axis.axvline(30, color="#dc2626", linestyle="--", label="30-frame sequence")
    axis.set_title("Video frame-count distribution")
    axis.set_xlabel("Frames per video")
    axis.set_ylabel("Videos")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT / "frame_distribution.png", dpi=200)
    plt.close(figure)

    confusion = ROOT / "confusion_matrix.png"
    if confusion.exists():
        shutil.copy2(confusion, OUTPUT / "confusion_matrix.png")

    report = ROOT / "classification_report.csv"
    if report.exists():
        shutil.copy2(report, OUTPUT / "classification_report.csv")

    print(f"Created README assets in: {OUTPUT}")
    print(f"Videos: {len(videos)} | Classes: {len(counts)}")


if __name__ == "__main__":
    main()
