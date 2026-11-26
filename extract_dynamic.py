
import cv2
import csv
import numpy as np

from pathlib import Path
from collections import Counter
from cvzone.HandTrackingModule import HandDetector

# =====================================
# CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "Data" / "SignAlphaSet" / "Dynamic"

OUTPUT_FILE = BASE_DIR / "landmarks_dynamic.csv"

WORDS = ["HELLO", "NO", "SORRY", "THANKYOU", "YES"]

SEQUENCE_LENGTH = 20

FEATURES_PER_HAND = 64
FEATURES_PER_FRAME = FEATURES_PER_HAND * 2

# CVZone detector
detector = HandDetector(
    maxHands=2,
    detectionCon=0.35
)

# =====================================
# NORMALIZE LANDMARKS
# =====================================

def normalize_hand(landmarks):

    landmarks = np.array(
        landmarks,
        dtype=np.float32
    )

    if landmarks.shape != (21, 3):
        return None

    # Wrist as origin
    landmarks = landmarks - landmarks[0].copy()

    # Palm width normalization
    scale = np.linalg.norm(
        landmarks[5, :2] - landmarks[17, :2]
    )

    if scale < 1:
        return None

    landmarks = landmarks / scale

    return landmarks.flatten()


# =====================================
# CSV STRUCTURE
# =====================================

columns = [
    f"f{i}"
    for i in range(
        SEQUENCE_LENGTH * FEATURES_PER_FRAME
    )
]

columns += ["label", "video"]

rows = []

stats = Counter()


# =====================================
# PROCESS VIDEOS
# =====================================

for word in WORDS:

    folder = DATA_DIR / word

    if not folder.exists():

        print("\nMissing folder:", word)

        continue

    videos = sorted(folder.glob("*.avi"))

    print(
        f"\nProcessing {word}: "
        f"{len(videos)} videos"
    )

    for video_path in videos:

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():

            print("Cannot open:", video_path.name)

            stats["failed_videos"] += 1

            cap.release()

            continue

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:

            print("Invalid video:", video_path.name)

            stats["failed_videos"] += 1

            cap.release()

            continue

        # Sample 20 evenly spaced frames
        positions = np.linspace(
            0,
            total_frames - 1,
            SEQUENCE_LENGTH,
            dtype=int
        )

        sequence = []

        successful_frames = 0

        for position in positions:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(position)
            )

            success, frame = cap.read()

            if not success:

                sequence.append(
                    [0.0] * FEATURES_PER_FRAME
                )

                stats["failed_frames"] += 1

                continue

            hands, _ = detector.findHands(
                frame,
                draw=False
            )

            # Sort hands by horizontal position.
            # This avoids relying on CVZone's
            # Left/Right/Unknown classification.

            hands = sorted(
                hands,
                key=lambda h: np.mean(
                    [point[0] for point in h["lmList"]]
                )
            )

            hand_features = []

            for hand in hands[:2]:

                normalized = normalize_hand(
                    hand["lmList"]
                )

                if normalized is None:
                    continue

                hand_features.append(
                    normalized.tolist() + [1.0]
                )

            # Pad missing hand slots with zeros
            while len(hand_features) < 2:

                hand_features.append(
                    [0.0] * FEATURES_PER_HAND
                )

            # Combine both hand slots
            frame_data = (
                hand_features[0] +
                hand_features[1]
            )

            if any(
                hand_features[i][-1] == 1.0
                for i in range(2)
            ):

                successful_frames += 1

            sequence.append(frame_data)

        cap.release()

        # Reject videos with too few detected frames
        if successful_frames < 5:

            print(
                "Skipped:", video_path.name,
                "| Detected:",
                successful_frames,
                "/",
                SEQUENCE_LENGTH
            )

            stats["skipped_videos"] += 1

            continue

        # Save one row per video
        rows.append(
            np.array(sequence).flatten().tolist()
            + [word, video_path.name]
        )

        stats["processed_videos"] += 1

        stats["detected_frames"] += successful_frames

        print(
            video_path.name,
            "| Detected:",
            successful_frames,
            "/",
            SEQUENCE_LENGTH
        )


# =====================================
# SAVE CSV
# =====================================

with open(
    OUTPUT_FILE,
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow(columns)

    writer.writerows(rows)


# =====================================
# FINAL REPORT
# =====================================

expected_videos = sum(
    len(list((DATA_DIR / word).glob("*.avi")))
    for word in WORDS
)

print("\n================================")
print("DYNAMIC EXTRACTION REPORT")
print("================================")

print("Expected videos:", expected_videos)

print(
    "Successfully processed:",
    stats["processed_videos"]
)

print(
    "Skipped videos:",
    stats["skipped_videos"]
)

print(
    "Failed videos:",
    stats["failed_videos"]
)

print(
    "Detected frames:",
    stats["detected_frames"]
)

print(
    "Failed frames:",
    stats["failed_frames"]
)

print(
    "Features per video:",
    SEQUENCE_LENGTH * FEATURES_PER_FRAME
)

print("Saved CSV:", OUTPUT_FILE)

print("================================")
