"""Train a MobileNetV2 group classifier on a race-labeled dataset.

Dataset layout expected:

    data_dir/
        ├── train/
        │   └── image.jpg
        ├── val/
        │   └── image.jpg
        ├── train_labels_csv_name.csv
        └── validation_labels_csv_name.csv

CSV columns expected: file, age, gender, race, service_test (or similar).
Race column values are mapped to groups via RACE_TO_GROUP.

Usage (local):
    python training/train_group.py --epochs 3 --subset 5000 \
        --data-dir data_dir \
        --train-csv train_labels_csv_name.csv \
        --val-csv validation_labels_csv_name.csv

Usage (Google Colab):
    Upload this script and the data folder, then run the same command.
    Models are saved to models/ (or /content/models/ on Colab).

Race -> group mapping (proxy for nationality):
    Indian -> "Indian"
    Black -> "African"
    White or Latino_Hispanic -> "United States"
    East Asian, Southeast Asian, Middle Eastern -> "Other"
"""

import argparse
import csv
import os
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import tensorflow as tf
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
MAX_IMAGES = 5000

GROUP_CLASSES = ("Indian", "African", "United States", "Other")

RACE_TO_GROUP = {
    "Indian": "Indian",
    "Black": "African",
    "White": "United States",
    "Latino_Hispanic": "United States",
    "East Asian": "Other",
    "Southeast Asian": "Other",
    "Middle Eastern": "Other",
}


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


def _find_image(data_dir: str, filename: str) -> str | None:
    """Look for an image file under data_dir.

    The CSV 'file' column may contain paths like 'train/1.jpg' or just '1.jpg'.
    We try the filename as-is first, then fall back to train/ and val/ prefixes.
    """
    candidates = [
        os.path.join(data_dir, filename),  # e.g. data_dir/train/1.jpg
        os.path.join(data_dir, "train", filename),
        os.path.join(data_dir, "val", filename),
        os.path.join(data_dir, os.path.basename(filename)),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def load_group_data(
    data_dir: str,
    csv_paths: list[str],
    max_images: int = MAX_IMAGES,
):
    """Load images and group labels from one or more CSV files.

    Subsamples to max_images, balanced by group.
    """
    rows = []
    seen = set()
    for csv_path in csv_paths:
        if not os.path.isfile(csv_path):
            print(f"WARNING: CSV not found: {csv_path}", file=sys.stderr)
            continue
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                race = row.get("race", "").strip()
                group = RACE_TO_GROUP.get(race)
                if group is None:
                    continue
                filename = row.get("file", "").strip()
                if not filename or filename in seen:
                    continue
                img_path = _find_image(data_dir, filename)
                if img_path is None:
                    continue
                seen.add(filename)
                rows.append((img_path, group))

    # Balance: take up to max_images // num_groups per group
    by_group = defaultdict(list)
    for img_path, group in rows:
        by_group[group].append(img_path)

    per_group = max(1, max_images // len(GROUP_CLASSES))
    selected = []
    for group in GROUP_CLASSES:
        selected.extend(
            [(p, group) for p in by_group.get(group, [])[:per_group]]
        )

    image_paths = [p for p, _ in selected]
    labels = [GROUP_CLASSES.index(g) for _, g in selected]
    return image_paths, labels


def _load_and_preprocess(path: str, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    label = tf.cast(label, tf.float32)
    return img, label


def main():
    parser = argparse.ArgumentParser(description="Train group model on race-labeled data")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument(
        "--subset",
        type=int,
        default=MAX_IMAGES,
        help="Max images per group for a quick test run",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Root data directory containing train/, val/, and CSV files",
    )
    parser.add_argument(
        "--train-csv",
        type=str,
        required=True,
        help="Training CSV filename (inside data_dir)",
    )
    parser.add_argument(
        "--val-csv",
        type=str,
        required=True,
        help="Validation CSV filename (inside data_dir)",
    )
    args = parser.parse_args()

    output_dir = _resolve_output_dir()
    os.makedirs(output_dir, exist_ok=True)

    train_csv = os.path.join(args.data_dir, args.train_csv)
    val_csv = os.path.join(args.data_dir, args.val_csv)

    image_paths, labels = load_group_data(
        args.data_dir, [train_csv, val_csv], max_images=args.subset
    )

    if not image_paths:
        print(
            f"ERROR: No images found. Checked train/ and val/ under '{args.data_dir}'. "
            f"CSVs: {train_csv}, {val_csv}",
            file=sys.stderr,
        )
        sys.exit(1)

    y = to_categorical(labels, num_classes=len(GROUP_CLASSES))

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

    model = build_model(num_classes=len(GROUP_CLASSES))

    model.fit(
        train_ds,
        epochs=args.epochs,
        validation_data=val_ds,
        verbose=1,
    )

    model_path = os.path.join(output_dir, "group_mobilenetv2.h5")
    model.save(model_path)
    print(f"Saved group model to {model_path}")


if __name__ == "__main__":
    main()
