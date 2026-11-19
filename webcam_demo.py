"""
webcam_demo.py
Live webcam demo: detects faces and predicts emotion in real time.

Run with:
    python webcam_demo.py

Press 'q' to quit.
"""

import cv2
import numpy as np
from tensorflow.keras.models import load_model

from model import EMOTION_CLASSES

MODEL_PATH = "emotion_model.h5"

# Colors (BGR) per emotion, just for a nicer-looking demo
EMOTION_COLORS = {
    "angry": (0, 0, 255),
    "disgust": (0, 128, 0),
    "fear": (128, 0, 128),
    "happy": (0, 255, 255),
    "neutral": (200, 200, 200),
    "sad": (255, 0, 0),
    "surprise": (0, 165, 255),
}


def main():
    model = load_model(MODEL_PATH)

    # OpenCV ships with a pretrained Haar cascade for face detection
    face_cascade = cv2.CascadeClassifier(
        "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Check your camera permissions/index.")
        return

    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        for (x, y, w, h) in faces:
            face_roi = gray[y:y + h, x:x + w]
            face_roi = cv2.resize(face_roi, (48, 48))
            face_roi = face_roi.astype("float32") / 255.0
            face_roi = np.expand_dims(face_roi, axis=(0, -1))  # shape (1, 48, 48, 1)

            preds = model.predict(face_roi, verbose=0)[0]
            emotion_idx = int(np.argmax(preds))
            emotion = EMOTION_CLASSES[emotion_idx]
            confidence = preds[emotion_idx] * 100

            color = EMOTION_COLORS.get(emotion, (255, 255, 255))
            label = f"{emotion} ({confidence:.1f}%)"

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame, label, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
            )

        cv2.imshow("Emotion Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
