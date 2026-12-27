"""Train a MobileNetV2 age classifier on UTKFace.

Usage (local):
    python train_age.py --epochs 3 --subset 500

Usage (Google Colab):
    Upload this script and the datasets/ folder, then run the same command.
    Models are saved to models/ (or /content/models/ on Colab).
"""

import argparse
import os
import re
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

try:
    from google.colab import drive

    IN_COLAB = True
except ImportError:
    IN_COLAB = False

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
AGE_BINS = ["0-2", "3-9", "10-19", "20-39", "40+"]


def age_to_bin(age: int) -> int:
    if age <= 2:
        return 0
    if age <= 9:
        return 1
    if age <= 19:
        return 2
    if age <= 39:
        return 3
    return 4


def build_model(num_classes: int) -> Model:
    base = MobileNetV2(
        weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3)
    )
    base.trainable = False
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


def load_utkface(data_dir: str, subset: int | None = None):
    """Load UTKFace images and age-bin labels.

    Filename format: {age}_{gender}_{race}_{timestamp}.jpg.chip.jpg
    """
    image_paths = []
    labels = []

    data_path = Path(data_dir)
    for img_file in data_path.glob("*.jpg"):
        try:
            age_str = img_file.name.split("_")[0]
            age = int(age_str)
        except (ValueError, IndexError):
            continue
        image_paths.append(str(img_file))
        labels.append(age_to_bin(age))

    if subset:
        # Take a balanced-ish subset: first `subset` per bin
        bin_indices = {b: [] for b in range(len(AGE_BINS))}
        for i, lab in enumerate(labels):
            bin_indices[lab].append(i)
        selected = []
        for b in range(len(AGE_BINS)):
            selected.extend(bin_indices[b][:subset])
        image_paths = [image_paths[i] for i in selected]
        labels = [labels[i] for i in selected]

    return image_paths, labels


def _load_and_preprocess(path: str, label: tf.Tensor):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    label = tf.cast(label, tf.float32)
    return img, label


def main():
    parser = argparse.ArgumentParser(description="Train age model on UTKFace")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument(
        "--subset",
        type=int,
        default=None,
        help="Max images per age bin for a quick test run",
    )
    args = parser.parse_args()

    output_dir = _resolve_output_dir()
    os.makedirs(output_dir, exist_ok=True)

    data_dir = "datasets/utkface/UTKFace"
    if not os.path.isdir(data_dir):
        # Try alternative layouts
        for alt in ["datasets/utkface", "datasets/utkface/crop_part1"]:
            if os.path.isdir(alt):
                data_dir = alt
                break

    image_paths, labels = load_utkface(data_dir, subset=args.subset)

    y = to_categorical(labels, num_classes=len(AGE_BINS))

    train_paths, val_paths, train_y, val_y = train_test_split(
        image_paths, y, test_size=0.2, random_state=42, stratify=y
    )

    train_ds = (
        tf.data.Dataset.from_tensor_slices((train_paths, train_y))
        .map(lambda p, l: (_load_and_preprocess(p, l)), num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((val_paths, val_y))
        .map(lambda p, l: (_load_and_preprocess(p, l)), num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    model = build_model(num_classes=len(AGE_BINS))

    model.fit(
        train_ds,
        epochs=args.epochs,
        validation_data=val_ds,
        verbose=1,
    )

    model_path = os.path.join(output_dir, "age_mobilenetv2.h5")
    model.save(model_path)
    print(f"Saved age model to {model_path}")


if __name__ == "__main__":
    main()
