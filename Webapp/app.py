
from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import pickle
import base64
import math
import os
import pandas as pd

from cvzone.HandTrackingModule import HandDetector

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =====================================
# LOAD ALL THREE MODELS
# =====================================

def load_model(filename):
    path = os.path.join(BASE_DIR, filename)

    with open(path, "rb") as file:
        return pickle.load(file)


original_model = load_model("model.pkl")
alphabet_model = load_model("model_alphabet.pkl")

dynamic_data = load_model("model_dynamic.pkl")
dynamic_model = dynamic_data["model"]
dynamic_encoder = dynamic_data["encoder"]
dynamic_columns = dynamic_data["feature_columns"]

# =====================================
# HAND DETECTORS
# =====================================

original_detector = HandDetector(maxHands=1)
alphabet_detector = HandDetector(
    maxHands=1,
    detectionCon=0.5
)
dynamic_detector = HandDetector(
    maxHands=2,
    detectionCon=0.35
)

IMG_SIZE = 300
OFFSET = 20

SEQUENCE_LENGTH = 20
FEATURES_PER_HAND = 64
FEATURES_PER_FRAME = 128


# =====================================
# IMAGE DECODING
# =====================================

def decode_image(image_string):
    image_data = image_string.split(",")[-1]
    image_bytes = base64.b64decode(image_data)

    image_array = np.frombuffer(
        image_bytes,
        np.uint8
    )

    return cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )


# =====================================
# NORMALIZE HAND LANDMARKS
# Used by alphabet and dynamic models
# =====================================

def normalize_hand(landmarks):

    landmarks = np.array(
        landmarks,
        dtype=np.float32
    )

    if landmarks.shape != (21, 3):
        return None

    landmarks = landmarks - landmarks[0].copy()

    scale = np.linalg.norm(
        landmarks[5, :2] - landmarks[17, :2]
    )

    if scale < 1:
        return None

    landmarks = landmarks / scale

    return landmarks.flatten()


# =====================================
# ORIGINAL MODEL PREDICTION
# =====================================

def predict_original(img):

    hands, img = original_detector.findHands(
        img,
        draw=False
    )

    if not hands:
        return None

    hand = hands[0]
    x, y, w, h = hand["bbox"]

    if w <= 0 or h <= 0:
        return None

    y1 = max(0, y - OFFSET)
    y2 = min(img.shape[0], y + h + OFFSET)
    x1 = max(0, x - OFFSET)
    x2 = min(img.shape[1], x + w + OFFSET)

    img_crop = img[y1:y2, x1:x2]

    if img_crop.size == 0:
        return None

    img_white = np.ones(
        (IMG_SIZE, IMG_SIZE, 3),
        np.uint8
    ) * 255

    aspect_ratio = h / w

    if aspect_ratio > 1:

        k = IMG_SIZE / h
        w_cal = math.ceil(k * w)

        if w_cal <= 0 or w_cal > IMG_SIZE:
            return None

        img_resize = cv2.resize(
            img_crop,
            (w_cal, IMG_SIZE)
        )

        w_gap = math.ceil((IMG_SIZE - w_cal) / 2)

        img_white[:, w_gap:w_gap + w_cal] = img_resize

    else:

        k = IMG_SIZE / w
        h_cal = math.ceil(k * h)

        if h_cal <= 0 or h_cal > IMG_SIZE:
            return None

        img_resize = cv2.resize(
            img_crop,
            (IMG_SIZE, h_cal)
        )

        h_gap = math.ceil((IMG_SIZE - h_cal) / 2)

        img_white[h_gap:h_gap + h_cal, :] = img_resize

    processed_hands, _ = original_detector.findHands(
        img_white.copy(),
        draw=False
    )

    if not processed_hands:
        return None

    features = []

    for point in processed_hands[0]["lmList"]:
        features.extend(point)

    if hasattr(original_model, "feature_names_in_"):
        input_data = pd.DataFrame(
            [features],
            columns=original_model.feature_names_in_
        )
    else:
        input_data = np.array(features).reshape(1, -1)

    prediction = original_model.predict(input_data)[0]
    probabilities = original_model.predict_proba(input_data)[0]

    return {
        "detected": True,
        "prediction": str(prediction),
        "confidence": round(
            float(np.max(probabilities) * 100), 2
        )
    }


# =====================================
# ALPHABET MODEL PREDICTION
# =====================================

def predict_alphabet(img):

    hands, _ = alphabet_detector.findHands(
        img,
        draw=False
    )

    if not hands:
        return None

    features = normalize_hand(hands[0]["lmList"])

    if features is None:
        return None

    input_data = pd.DataFrame(
        [features],
        columns=[f"f{i}" for i in range(63)]
    )

    prediction = alphabet_model.predict(input_data)[0]
    probabilities = alphabet_model.predict_proba(input_data)[0]

    return {
        "detected": True,
        "prediction": str(prediction),
        "confidence": round(
            float(np.max(probabilities) * 100), 2
        )
    }


# =====================================
# DYNAMIC MODEL FEATURE EXTRACTION
# =====================================

def extract_dynamic_frame(img):

    hands, _ = dynamic_detector.findHands(
        img,
        draw=False
    )

    # Same horizontal sorting as training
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

    while len(hand_features) < 2:
        hand_features.append(
            [0.0] * FEATURES_PER_HAND
        )

    frame_features = (
        hand_features[0] +
        hand_features[1]
    )

    detected = any(
        hand_features[i][-1] == 1.0
        for i in range(2)
    )

    return frame_features, detected


# =====================================
# ROUTES
# =====================================

@app.route("/")
def home():
    return render_template("index.html")


# Original and alphabet recognition
@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        if not data or "image" not in data:
            return jsonify({"error": "No image received"}), 400

        img = decode_image(data["image"])

        if img is None:
            return jsonify({"error": "Invalid image"}), 400

        mode = data.get("mode", "original")

        if mode == "alphabet":
            result = predict_alphabet(img)
        else:
            result = predict_original(img)

        if result is None:
            return jsonify({"detected": False})

        return jsonify(result)

    except Exception as e:
        print("Prediction error:", e)
        return jsonify({"error": str(e)}), 500


# Dynamic word recognition
@app.route("/predict_dynamic", methods=["POST"])
def predict_dynamic():

    try:
        data = request.get_json()

        frames = data.get("frames", []) if data else []

        if len(frames) != SEQUENCE_LENGTH:
            return jsonify({
                "error": "Exactly 20 frames are required"
            }), 400

        sequence = []
        detected_frames = 0

        for frame_data in frames:

            img = decode_image(frame_data)

            if img is None:
                sequence.append(
                    [0.0] * FEATURES_PER_FRAME
                )
                continue

            features, detected = extract_dynamic_frame(img)

            sequence.append(features)

            if detected:
                detected_frames += 1

        if detected_frames < 5:
            return jsonify({
                "detected": False,
                "message": "Not enough hand movement detected"
            })

        features = np.array(
            sequence,
            dtype=np.float32
        ).flatten().reshape(1, -1)

        input_data = pd.DataFrame(
            features,
            columns=dynamic_columns
        )

        encoded_prediction = dynamic_model.predict(input_data)[0]

        prediction = dynamic_encoder.inverse_transform(
            [encoded_prediction]
        )[0]

        probabilities = dynamic_model.predict_proba(input_data)[0]

        confidence = float(np.max(probabilities) * 100)

        return jsonify({
            "detected": True,
            "prediction": str(prediction),
            "confidence": round(confidence, 2)
        })

    except Exception as e:
        print("Dynamic prediction error:", e)
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(
        debug=True,
        threaded=False
    )
