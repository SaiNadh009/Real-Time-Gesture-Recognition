"""
train_model.py
Trains a sign-language classifier using transfer learning on top of
MobileNetV2 (a small, fast, pretrained image-recognition model).

Expects a folder structure like:
  data/
    hello/  (200 images)
    thanks/ (200 images)
    ...

Run with: python train_model.py
Outputs: gesture_model.h5 and class_names.json
"""

import json
import os

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DATA_DIR = "data"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15
MODEL_OUT = "gesture_model.h5"
CLASSES_OUT = "class_names.json"


def build_model(num_classes):
    base_model = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # freeze the pretrained layers

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
        rotation_range=15,
        zoom_range=0.15,
        horizontal_flip=True,
    )

    train_gen = datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
    )

    val_gen = datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
    )

    num_classes = len(train_gen.class_indices)
    print(f"Training on {num_classes} classes: {train_gen.class_indices}")

    model = build_model(num_classes)

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
    )

    model.save(MODEL_OUT)

    # Save class index -> name mapping so predict script knows the order
    idx_to_class = {v: k for k, v in train_gen.class_indices.items()}
    with open(CLASSES_OUT, "w") as f:
        json.dump(idx_to_class, f)

    print(f"Saved model to {MODEL_OUT} and class map to {CLASSES_OUT}")


if __name__ == "__main__":
    main()
