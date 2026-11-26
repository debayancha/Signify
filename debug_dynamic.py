
import cv2
import numpy as np

from pathlib import Path
from cvzone.HandTrackingModule import HandDetector

DATA_DIR = Path("Data/SignAlphaSet/Dynamic")

detector = HandDetector(
    maxHands=2,
    detectionCon=0.35
)

test_videos = [
    DATA_DIR / "HELLO" / "HELLO_clip1.avi",
    DATA_DIR / "THANKYOU" / "THANKYOU_clip1.avi",
    DATA_DIR / "NO" / "NO_clip1.avi"
]

for video in test_videos:

    print("\n==========", video, "==========")

    if not video.exists():
        print("VIDEO NOT FOUND")
        continue

    cap = cv2.VideoCapture(str(video))

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("Total frames:", total)
    print("Video opened:", cap.isOpened())

    positions = np.linspace(
        0, total - 1, 20, dtype=int
    )

    detected = 0

    for position in positions:

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(position))

        success, frame = cap.read()

        if not success:
            print("Frame read failed:", position)
            continue

        hands, _ = detector.findHands(
            frame,
            draw=False
        )

        if hands:
            detected += 1

            for hand in hands:
                print(
                    "Frame:", position,
                    "| Hand type:", hand.get("type"),
                    "| Landmarks:", len(hand["lmList"])
                )

    cap.release()

    print("Detected sampled frames:", detected, "/ 20")

print("\nDiagnostic completed.")
