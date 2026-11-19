"""
app.py
Flask backend for the emotion recognition web app.

Serves the frontend page, and exposes a /predict endpoint that takes a
webcam frame (as a base64 image) from the browser, runs face detection +
emotion classification, and returns the result as JSON.

Run with:
    uv run python app.py

Then open http://127.0.0.1:5000 in your browser.
"""

import base64
import io

import cv2
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from PIL import Image
from tensorflow.keras.models import load_model

from model import EMOTION_CLASSES

app = Flask(__name__, static_folder="frontend", static_url_path="")

MODEL_PATH = "emotion_model.h5"
model = load_model(MODEL_PATH)

face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)


def decode_base64_image(data_url: str) -> np.ndarray:
    """Converts a 'data:image/jpeg;base64,...' string from the browser into an OpenCV BGR image."""
    header, encoded = data_url.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    rgb_array = np.array(pil_img)
    bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    return bgr_array


@app.route("/")
def serve_frontend():
    """Serves the frontend webpage."""
    return send_from_directory(app.static_folder, "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Expects JSON: { "image": "data:image/jpeg;base64,...." }
    Returns JSON: { "emotion": "happy", "confidence": 87.3, "probabilities": {...} }
    or { "error": "no_face_detected" } if no face is found.
    """
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "missing_image"}), 400

    frame = decode_base64_image(data["image"])
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )

    if len(faces) == 0:
        return jsonify({"error": "no_face_detected"})

    # Use the largest detected face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face_roi = gray[y:y + h, x:x + w]
    face_roi = cv2.resize(face_roi, (48, 48))
    face_roi = face_roi.astype("float32") / 255.0
    face_roi = np.expand_dims(face_roi, axis=(0, -1))  # shape (1, 48, 48, 1)

    preds = model.predict(face_roi, verbose=0)[0]
    emotion_idx = int(np.argmax(preds))
    emotion = EMOTION_CLASSES[emotion_idx]
    confidence = float(preds[emotion_idx] * 100)
    probabilities = {
        EMOTION_CLASSES[i]: float(preds[i] * 100) for i in range(len(EMOTION_CLASSES))
    }

    return jsonify({
        "emotion": emotion,
        "confidence": round(confidence, 1),
        "probabilities": {k: round(v, 1) for k, v in probabilities.items()},
        "face_box": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
