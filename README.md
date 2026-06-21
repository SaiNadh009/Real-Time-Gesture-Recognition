# Real-Time Sign Language Gesture Recognition

A webcam-based system that recognizes sign-language gestures in real time
using transfer learning on MobileNetV2.

## How it works
1. `collect_data.py` — use your webcam to capture training images for each
   sign you want to recognize.
2. `train_model.py` — trains a classifier on top of MobileNetV2 (a small,
   fast, pretrained image model) using your collected images.
3. `realtime_predict.py` — opens your webcam and shows live predictions.

## Requirements
- Python 3.9+
- A webcam

## Setup

```bash
pip install -r requirements.txt
```

## Step 1: Collect training data

Edit the `CLASSES` list at the top of `collect_data.py` to the signs you want
to recognize, then run:

```bash
python collect_data.py
```

Press the number key shown for each class to start/stop recording frames for
it. Aim for at least 150-200 images per class, taken from a few different
angles and distances for better accuracy.

## Step 2: Train the model

```bash
python train_model.py
```

This produces `gesture_model.h5` (the trained model) and `class_names.json`
(maps prediction indexes back to sign names).

## Step 3: Run live recognition

```bash
python realtime_predict.py
```

A window opens showing your webcam feed with the predicted sign and
confidence score overlaid live.

## Notes
- Training on CPU is slow but works; a GPU speeds this up significantly.
- If accuracy is low, collect more images per class and vary lighting/background.

## Tech used
Python, TensorFlow/Keras, MobileNetV2 (transfer learning), OpenCV
