
import cv2
from pathlib import Path

DATA_DIR = Path("Data/SignAlphaSet/Dynamic")

videos = sorted(DATA_DIR.rglob("*.avi"))

print("Total videos:", len(videos))

for video_path in videos[:10]:

    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = frames / fps if fps > 0 else 0

    print("\nVideo:", video_path)
    print("Resolution:", width, "x", height)
    print("FPS:", fps)
    print("Frames:", frames)
    print("Duration:", round(duration, 2), "seconds")

    cap.release()
