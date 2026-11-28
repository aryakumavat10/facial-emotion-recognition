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
import onnxruntime as ort

EMOTION_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

app = Flask(__name__, static_folder="frontend", static_url_path="")

MODEL_PATH = "emotion_model.onnx"
session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)
input_name = session.get_inputs()[0].name

face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)


def decode_base64_image(data_url: str) -> np.ndarray:
    """Convert a base64 image into an OpenCV BGR image."""

    if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
        raise ValueError("invalid_image_format")

    try:
        _, encoded = data_url.split(",", 1)
        img_bytes = base64.b64decode(encoded, validate=True)

        if not img_bytes:
            raise ValueError("empty_image")

        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        rgb_array = np.array(pil_img)

        return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

    except Exception as error:
        raise ValueError("invalid_image_data") from error


@app.route("/")
def serve_frontend():
    """Serves the frontend webpage."""
    return send_from_directory(app.static_folder, "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict) or "image" not in data:
            return jsonify({"error": "missing_image"}), 400

        try:
            frame = decode_base64_image(data["image"])
        except (ValueError, TypeError):
            return jsonify({"error": "invalid_image"}), 400

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(40, 40)
        )

        if len(faces) == 0:
            return jsonify({"error": "no_face_detected"})

        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

        # Expand the detected face crop slightly to preserve facial context.
        margin_x = int(w * 0.12)
        margin_y = int(h * 0.12)

        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)
        x2 = min(gray.shape[1], x + w + margin_x)
        y2 = min(gray.shape[0], y + h + margin_y)

        face_roi = gray[y1:y2, x1:x2]
        face_roi = cv2.resize(
            face_roi,
            (48, 48),
            interpolation=cv2.INTER_AREA
        )
        face_roi = face_roi.astype(np.float32) / 255.0
        face_roi = np.expand_dims(face_roi, axis=(0, -1))

        preds = session.run(
            None,
            {input_name: face_roi.astype(np.float32)}
        )[0][0]

        if len(preds) != len(EMOTION_CLASSES) or not np.all(np.isfinite(preds)):
            return jsonify({"error": "invalid_model_output"}), 500

        emotion_idx = int(np.argmax(preds))
        emotion = EMOTION_CLASSES[emotion_idx]
        confidence = float(preds[emotion_idx] * 100)

        probabilities = {
            EMOTION_CLASSES[i]: float(preds[i] * 100)
            for i in range(len(EMOTION_CLASSES))
        }

        return jsonify({
            "emotion": emotion,
            "confidence": round(confidence, 1),
            "probabilities": {
                k: round(v, 1) for k, v in probabilities.items()
            },
            "face_box": {
                "x": int(x),
                "y": int(y),
                "w": int(w),
                "h": int(h)
            }
        })

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "prediction_failed"}), 500


if __name__ == "__main__":
    app.run(debug=False, port=5000)

