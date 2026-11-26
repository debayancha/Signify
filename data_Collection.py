import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import time
import os


cap = cv2.VideoCapture(0)  # 0 for default camera 1 for webcam and 2 for external camera

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()


detector = HandDetector(maxHands=1)

offset = 20
imgSize = 300
counter = 0

#  folder path in which images are saved
folder = "Data/Help/"

# Creating folder if not exist
os.makedirs(folder, exist_ok=True)

print("Camera started.")
print("Press 'S' to save an image.")
print("Press 'Q' to quit.")


while True:

    success, img = cap.read()

    if not success:
        print("Could not read camera.")
        break

    hands, img = detector.findHands(img)

    if hands:

        hand = hands[0]

        x, y, w, h = hand['bbox']


        if w <= 0 or h <= 0:
            continue

        y1 = max(0, y - offset)
        y2 = min(img.shape[0], y + h + offset)

        x1 = max(0, x - offset)
        x2 = min(img.shape[1], x + w + offset)

        imgCrop = img[y1:y2, x1:x2]

        if imgCrop.size == 0:
            continue

        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255

        aspectRatio = h / w

        if aspectRatio > 1:

            k = imgSize / h

            wCal = math.ceil(k * w)

            if wCal <= 0:
                continue

            imgResize = cv2.resize(
                imgCrop,
                (wCal, imgSize)
            )

            wGap = math.ceil((imgSize - wCal) / 2)

            
            if wGap >= 0 and wGap + wCal <= imgSize:
                imgWhite[:, wGap:wGap + wCal] = imgResize


        else:

            k = imgSize / w

            hCal = math.ceil(k * h)

            if hCal <= 0:
                continue

            imgResize = cv2.resize(
                imgCrop,
                (imgSize, hCal)
            )

            hGap = math.ceil((imgSize - hCal) / 2)

            
            if hGap >= 0 and hGap + hCal <= imgSize:
                imgWhite[hGap:hGap + hCal, :] = imgResize


        cv2.imshow("Image Crop", imgCrop)
        cv2.imshow("Image White", imgWhite)


    cv2.imshow("Image", img)


    key = cv2.waitKey(1) & 0xFF

    # Press S to save
    if key == ord('s'):

        if hands and imgCrop.size != 0:

            counter += 1

            filename = f"{folder}Image_{time.time()}.jpg"

            cv2.imwrite(filename, imgWhite)

            print(f"Saved image {counter}")

    # Press Q to quit
    elif key == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()

print(f"Total images saved: {counter}")