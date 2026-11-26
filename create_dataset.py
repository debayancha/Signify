import cv2
import os
import csv
from cvzone.HandTrackingModule import HandDetector

# -----------------------------
# Settings
# -----------------------------
DATA_FOLDER = "Data"
OUTPUT_FILE = "landmarks.csv"

detector = HandDetector(maxHands=1)

# Classes/folders
classes = ["Hello", "Yes", "No", "Thank You", "Help", "I Love You"]

data = []

print("Starting dataset creation...")

# -----------------------------
# Process each folder
# -----------------------------
for label in classes:

    folder_path = os.path.join(DATA_FOLDER, label)

    if not os.path.exists(folder_path):
        print(f"Folder not found: {folder_path}")
        continue

    print(f"Processing: {label}")

    for filename in os.listdir(folder_path):

        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        image_path = os.path.join(folder_path, filename)

        img = cv2.imread(image_path)

        if img is None:
            continue

        hands, img = detector.findHands(img, draw=False)

        if hands:

            hand = hands[0]

            landmarks = hand["lmList"]

            features = []

            # Get 21 landmarks
            for landmark in landmarks:
                x, y, z = landmark
                features.extend([x, y, z])

            # Add label at the end
            features.append(label)

            data.append(features)

print(f"\nTotal valid images: {len(data)}")

# -----------------------------
# Save CSV
# -----------------------------
if len(data) > 0:

    header = []

    for i in range(21):
        header.extend([
            f"x{i}",
            f"y{i}",
            f"z{i}"
        ])

    header.append("label")

    with open(OUTPUT_FILE, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(header)
        writer.writerows(data)

    print(f"Dataset saved as: {OUTPUT_FILE}")

else:

    print("No valid hand landmarks found.")