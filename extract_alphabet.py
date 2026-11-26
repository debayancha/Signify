
import cv2
import csv
import random
import numpy as np

from pathlib import Path
from collections import Counter
from cvzone.HandTrackingModule import HandDetector

# Project directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data" / "SignAlphaSet" / "Static"
OUTPUT_FILE = BASE_DIR / "landmarks_alphabet.csv"

# CVZone detector
detector = HandDetector(
    maxHands=1,
    detectionCon=0.5
)

random.seed(42)

# CSV columns
feature_columns = [f"f{i}" for i in range(63)]
columns = feature_columns + ["label", "split"]

rows = []
stats = Counter()

# Process A-Z
for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":

    class_dir = DATA_DIR / letter

    if not class_dir.exists():
        print(f"Missing folder: {letter}")
        continue

    images = [
        p for p in class_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    random.shuffle(images)

    # Split each class independently
    n = len(images)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)

    splits = {
        "train": images[:train_end],
        "validation": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split_name, split_images in splits.items():

        for image_path in split_images:

            img = cv2.imread(str(image_path))

            if img is None:
                stats["unreadable"] += 1
                continue

            hands, _ = detector.findHands(
                img, draw=False
            )

            if not hands:
                stats["no_hand_detected"] += 1
                continue

            landmarks = np.array(
                hands[0]["lmList"],
                dtype=np.float32
            )

            if landmarks.shape != (21, 3):
                stats["invalid_landmarks"] += 1
                continue

            # Normalize using wrist as origin
            origin = landmarks[0].copy()
            landmarks -= origin

            # Normalize scale using palm width
            scale = np.linalg.norm(
                landmarks[5, :2] - landmarks[17, :2]
            )

            if scale < 1:
                stats["invalid_scale"] += 1
                continue

            landmarks /= scale

            features = landmarks.flatten()

            rows.append(
                features.tolist() +
                [letter, split_name]
            )

            stats[split_name] += 1

    print(f"{letter}: processed {n} images")

# Save CSV
with open(OUTPUT_FILE, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(columns)
    writer.writerows(rows)

print("\n========== EXTRACTION REPORT ==========")
print("Successfully extracted:", len(rows))
print("Training samples:", stats["train"])
print("Validation samples:", stats["validation"])
print("Testing samples:", stats["test"])
print("No hand detected:", stats["no_hand_detected"])
print("Unreadable images:", stats["unreadable"])
print("Invalid landmarks:", stats["invalid_landmarks"])
print("Invalid scale:", stats["invalid_scale"])

print("\nSaved:", OUTPUT_FILE)
