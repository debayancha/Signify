
import cv2
from pathlib import Path
from cvzone.HandTrackingModule import HandDetector

DATA_DIR = Path("Data/SignAlphaSet/Dynamic")

# Test one video from each type
videos = [
    DATA_DIR / "HELLO",
    DATA_DIR / "THANKYOU",
    DATA_DIR / "A"
]

detector = HandDetector(
    maxHands=2,
    detectionCon=0.5
)

for folder in videos:

    if not folder.exists():
        print("Folder missing:", folder)
        continue

    files = list(folder.glob("*.avi"))

    if not files:
        print("No video found in:", folder)
        continue

    video_path = files[0]

    cap = cv2.VideoCapture(str(video_path))

    total_frames = 0
    detected_frames = 0

    print("\nTesting:", video_path)

    while True:

        success, frame = cap.read()

        if not success:
            break

        total_frames += 1

        hands, frame = detector.findHands(
            frame,
            draw=True
        )

        if hands:
            detected_frames += 1

        cv2.imshow("Dynamic Hand Detection", frame)

        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    cap.release()

    print("Total frames:", total_frames)
    print("Detected frames:", detected_frames)

    if total_frames:
        print(
            "Detection rate:",
            round(detected_frames / total_frames * 100, 2),
            "%"
        )

cv2.destroyAllWindows()
