"""Train a MobileNetV2 emotion classifier on FER2013.

Usage (local):
    python training/train_emotion.py --epochs 3 --subset 2000

Usage (Google Colab):
    Upload this script and the datasets/ folder, then run the same command.
    Models are saved to models/ (or /content/models/ on Colab).
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

try:
    from google.colab import drive

    IN_COLAB = True
except ImportError:
    IN_COLAB = False

EMOTION_CLASSES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
IMG_SIZE = (128, 128)
BATCH_SIZE = 32


def build_model(num_classes: int) -> Model:
    base = MobileNetV2(
        weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3)
    )
    base.trainable = False  # frozen base for the first epochs
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation="softmax")(x)
    model = Model(inputs=base.input, outputs=predictions)
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _resolve_output_dir() -> str:
    if IN_COLAB:
        try:
            drive.mount("/content/drive", force_remount=False)
        except Exception:
            pass
        return "/content/models"
    return "models"


def main():
    parser = argparse.ArgumentParser(description="Train emotion model on FER2013")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument(
        "--subset",
        type=int,
        default=None,
        help="Max images per class for a quick test run",
    )
    args = parser.parse_args()

    output_dir = _resolve_output_dir()
    os.makedirs(output_dir, exist_ok=True)

    train_dir = "datasets/fer2013/train"
    val_dir = "datasets/fer2013/test"

    train_datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.1)
    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True,
    )
    val_gen = val_datagen.flow_from_directory(
        val_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )

    if args.subset:
        # Limit steps per epoch for a quick CPU test
        train_gen.samples = min(train_gen.samples, args.subset * len(EMOTION_CLASSES))
        val_gen.samples = min(val_gen.samples, args.subset * len(EMOTION_CLASSES))

    model = build_model(num_classes=len(EMOTION_CLASSES))

    steps_per_epoch = max(1, train_gen.samples // BATCH_SIZE)
    validation_steps = max(1, val_gen.samples // BATCH_SIZE)

    model.fit(
        train_gen,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_gen,
        validation_steps=validation_steps,
        verbose=1,
    )

    model_path = os.path.join(output_dir, "emotion_mobilenetv2.h5")
    model.save(model_path)
    print(f"Saved emotion model to {model_path}")


if __name__ == "__main__":
    main()
