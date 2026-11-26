
import cv2
from cvzone.HandTrackingModule import HandDetector

video = "Data/SignAlphaSet/Dynamic/THANKYOU/THANKYOU_clip1.avi"

cap = cv2.VideoCapture(video)

detector = HandDetector(
    maxHands=2,
    detectionCon=0.35
)

while True:
    success, frame = cap.read()

    if not success:
        break

    hands, frame = detector.findHands(
        frame,
        draw=True
    )

    cv2.imshow("THANKYOU Inspection", frame)

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
