import cv2
import pickle
import numpy as np
from cvzone.HandTrackingModule import HandDetector

# --------------------------------
# Load trained model
# --------------------------------

with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# --------------------------------
# Camera
# --------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

# --------------------------------
# Hand detector
# --------------------------------

detector = HandDetector(maxHands=1)

print("Real-time prediction started.")
print("Press Q to quit.")

# --------------------------------
# Main loop
# --------------------------------

while True:

    success, img = cap.read()

    if not success:
        print("Could not read camera.")
        break

    hands, img = detector.findHands(img)

    if hands:

        hand = hands[0]

        # Get 21 hand landmarks
        landmarks = hand["lmList"]

        features = []

        for landmark in landmarks:
            x, y, z = landmark
            features.extend([x, y, z])

        # Convert to NumPy array
        features = np.array(features).reshape(1, -1)

        # --------------------------------
        # Prediction
        # --------------------------------

        prediction = model.predict(features)[0]

        # Get confidence
        probabilities = model.predict_proba(features)[0]
        confidence = np.max(probabilities) * 100

        # --------------------------------
        # Display prediction
        # --------------------------------

        cv2.rectangle(
            img,
            (20, 20),
            (400, 100),
            (255, 255, 255),
            cv2.FILLED
        )

        cv2.putText(
            img,
            f"Sign: {prediction}",
            (40, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            2
        )

        cv2.putText(
            img,
            f"Confidence: {confidence:.1f}%",
            (40, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2
        )

    # --------------------------------
    # Show camera
    # --------------------------------

    cv2.imshow("Sign Language Recognition", img)

    # --------------------------------
    # Quit
    # --------------------------------

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

# --------------------------------
# Cleanup
# --------------------------------

cap.release()
cv2.destroyAllWindows()

print("Program stopped.")