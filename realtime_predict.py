"""
realtime_predict.py
Opens your webcam and classifies the sign-language gesture being shown
in real time, displaying the predicted label and confidence on screen.

Run with: python realtime_predict.py
"""

import json

import cv2
import numpy as np
from tensorflow.keras.models import load_model

MODEL_PATH = "gesture_model.h5"
CLASSES_PATH = "class_names.json"
IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.6


def preprocess(frame):
    img = cv2.resize(frame, IMG_SIZE)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)


def main():
    model = load_model(MODEL_PATH)
    with open(CLASSES_PATH) as f:
        idx_to_class = json.load(f)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    print("Showing predictions live. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        input_tensor = preprocess(frame)
        predictions = model.predict(input_tensor, verbose=0)[0]
        best_idx = int(np.argmax(predictions))
        confidence = float(predictions[best_idx])
        label = idx_to_class[str(best_idx)]

        if confidence >= CONFIDENCE_THRESHOLD:
            text = f"{label} ({confidence * 100:.1f}%)"
            color = (0, 255, 0)
        else:
            text = "..."
            color = (0, 0, 255)

        cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.imshow("Sign Language Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
