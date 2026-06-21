"""
collect_data.py
Uses your webcam to collect training images for each sign-language gesture
you want to recognize (e.g. "A", "B", "hello", "thanks").

Controls:
  - Press the number key shown for a class to start/stop saving frames for it
  - Press 'q' to quit

Run with: python collect_data.py
"""

import os
import cv2

# Edit this list to match the signs you want to recognize
CLASSES = ["hello", "thanks", "yes", "no", "please"]
IMAGES_PER_CLASS = 200
DATA_DIR = "data"


def main():
    for c in CLASSES:
        os.makedirs(os.path.join(DATA_DIR, c), exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    current_class = None
    counts = {c: len(os.listdir(os.path.join(DATA_DIR, c))) for c in CLASSES}

    print("Press the number key (1-{}) to record that class, 'q' to quit.".format(len(CLASSES)))
    for i, c in enumerate(CLASSES, start=1):
        print(f"  {i}: {c}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()
        label = f"Recording: {current_class}" if current_class else "Press a number key to record"
        cv2.putText(display, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if current_class:
            cv2.putText(display, f"Count: {counts[current_class]}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Data Collection", display)

        if current_class and counts[current_class] < IMAGES_PER_CLASS:
            path = os.path.join(DATA_DIR, current_class, f"{counts[current_class]}.jpg")
            cv2.imwrite(path, frame)
            counts[current_class] += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        for i, c in enumerate(CLASSES, start=1):
            if key == ord(str(i)):
                current_class = c if current_class != c else None

    cap.release()
    cv2.destroyAllWindows()
    print("Done. Image counts per class:", counts)


if __name__ == "__main__":
    main()
