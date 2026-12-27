"""Analysis pipeline for the Nationality & Emotion Detector (no DeepFace).

All processing happens in memory - uploaded images are never saved to disk.
Models are small MobileNetV2 networks trained locally and saved to models/.
"""

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import os
import tensorflow as tf

from config import (
    AGE_BINS,
    AGE_MODEL_PATH,
    DEFAULT_GROUP,
    EMOTION_CLASSES,
    EMOTION_MODEL_PATH,
    FACE_CASCADE_PATH,
    GROUP_MODEL_PATH,
    IMG_SIZE,
    GROUP_ROUTES,
    RACE_TO_GROUP,
)

# Load OpenCV Haar cascade once (built into opencv, no download needed).
_face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

# Lazy-loaded TF models.
_emotion_model = None
_age_model = None
_group_model = None

# Track which models are missing so the app can show visible warnings.
_missing_models: List[str] = []


def _load_emotion_model():
    global _emotion_model
    if _emotion_model is None:
        if not os.path.exists(EMOTION_MODEL_PATH):
            _missing_models.append("emotion")
            raise FileNotFoundError(
                f"Emotion model not found at {EMOTION_MODEL_PATH}. "
                "Run: python training/train_emotion.py --epochs 3 --subset 2000"
            )
        _emotion_model = tf.keras.models.load_model(EMOTION_MODEL_PATH)
    return _emotion_model


def _load_age_model():
    global _age_model
    if _age_model is None:
        if not os.path.exists(AGE_MODEL_PATH):
            _missing_models.append("age")
            raise FileNotFoundError(
                f"Age model not found at {AGE_MODEL_PATH}. "
                "Run: python training/train_age.py --epochs 3 --subset 2000"
            )
        _age_model = tf.keras.models.load_model(AGE_MODEL_PATH)
    return _age_model


def _load_group_model():
    global _group_model
    if _group_model is None:
        if not os.path.exists(GROUP_MODEL_PATH):
            _missing_models.append("group")
            raise FileNotFoundError(
                f"Group model not found at {GROUP_MODEL_PATH}. "
                "Run: python training/train_group.py --epochs 3 --subset 5000 "
                "--data-dir <data_dir> --train-csv <train_csv> --val-csv <val_csv>"
            )
        _group_model = tf.keras.models.load_model(GROUP_MODEL_PATH)
    return _group_model


def get_missing_models() -> List[str]:
    """Return the list of model names that could not be loaded."""
    return list(_missing_models)


def load_image_from_bytes(data: bytes) -> np.ndarray:
    """Decode uploaded file bytes into a BGR numpy array (in memory, no disk).

    Resizes large images so inference is tractable on CPU.
    """
    from PIL import Image

    import io

    image = Image.open(io.BytesIO(data)).convert("RGB")
    max_dim = 640
    w, h = image.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    rgb = np.array(image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def detect_face(bgr: np.ndarray) -> Optional[Tuple[np.ndarray, Dict[str, int]]]:
    """Detect the largest face using OpenCV Haar cascade.

    Returns the cropped face (BGR uint8) and the facial area in original image
    coordinates: {"x", "y", "w", "h"}. Returns None if no face is found.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )
    if len(faces) == 0:
        return None

    # Pick the largest face.
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face = bgr[y : y + h, x : x + w]
    facial_area = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
    return face, facial_area


def _preprocess_for_model(face_bgr: np.ndarray) -> np.ndarray:
    """Resize and normalize a face crop for MobileNetV2 input."""
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_rgb = cv2.resize(face_rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
    face_rgb = face_rgb.astype(np.float32) / 255.0
    return np.expand_dims(face_rgb, axis=0)


def predict_emotion(face_bgr: np.ndarray) -> Tuple[str, float]:
    model = _load_emotion_model()
    x = _preprocess_for_model(face_bgr)
    preds = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(preds))
    return EMOTION_CLASSES[idx], float(preds[idx])


def predict_age(face_bgr: np.ndarray) -> str:
    model = _load_age_model()
    x = _preprocess_for_model(face_bgr)
    preds = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(preds))
    return AGE_BINS[idx]


def predict_group(face_bgr: np.ndarray) -> str:
    try:
        model = _load_group_model()
    except FileNotFoundError:
        return DEFAULT_GROUP
    x = _preprocess_for_model(face_bgr)
    preds = model.predict(x, verbose=0)[0]
    group_classes = ("Indian", "African", "United States", "Other")
    idx = int(np.argmax(preds))
    return group_classes[idx]


def resolve_group(group: str) -> str:
    """Look up the routing group for a predicted group label, case-insensitive."""
    for key in GROUP_ROUTES:
        if key.lower() == group.lower():
            return key
    return DEFAULT_GROUP


def predict_dress_colour(rgb_image: np.ndarray, facial_area: Dict[str, int]) -> str:
    """Crop the region below the face and name its dominant colour via k-means (k=3)."""
    h, w = rgb_image.shape[:2]
    x, y = facial_area["x"], facial_area["y"]
    fw, fh = facial_area["w"], facial_area["h"]

    top = y + fh
    bottom = min(h, int(top + fh * 1.0))
    cx = x + fw // 2
    half_w = int(fw * 1.2 / 2)
    left = max(0, cx - half_w)
    right = min(w, cx + half_w)

    if bottom <= top or right <= left or fh == 0:
        return "unknown"

    crop = rgb_image[top:bottom, left:right]
    pixels = crop.reshape(-1, 3).astype(np.float32)
    if pixels.shape[0] < 3:
        return "unknown"

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
    _, labels, centers = cv2.kmeans(
        pixels, 3, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    counts = np.bincount(labels.flatten(), minlength=3)
    dominant = centers[int(np.argmax(counts))]
    return _nearest_colour_name(tuple(dominant))


def _nearest_colour_name(rgb: Tuple[float, float, float]) -> str:
    centroids = {
        "red": (200, 40, 40),
        "blue": (40, 70, 190),
        "green": (50, 150, 70),
        "yellow": (225, 205, 50),
        "black": (35, 35, 35),
        "white": (235, 235, 235),
        "grey": (150, 150, 150),
        "brown": (140, 90, 50),
        "pink": (225, 130, 170),
        "orange": (235, 140, 50),
        "purple": (160, 70, 190),
    }
    best_name, best_dist = "unknown", float("inf")
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    for name, (cr, cg, cb) in centroids.items():
        dist = (r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def analyze_image(bgr: np.ndarray) -> Dict[str, Any]:
    """Full pipeline: detect face, predict emotion/age/group, dress colour."""
    result: Dict[str, Any] = {
        "image_with_box": None,
        "group": None,
        "emotion": None,
        "emotion_confidence": None,
        "age": None,
        "dress_colour": None,
        "show_age": False,
        "show_dress_colour": False,
        "error": None,
        "debug_info": {},
        "missing_models": [],
    }

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    detected = detect_face(bgr)
    if detected is None:
        result["error"] = "No face found in the image."
        result["image_with_box"] = rgb
        return result

    face_bgr, facial_area = detected

    # Draw the face box on a copy of the uploaded image (RGB for Streamlit).
    image_with_box = rgb.copy()
    x, y, w, h = (
        facial_area["x"],
        facial_area["y"],
        facial_area["w"],
        facial_area["h"],
    )
    cv2.rectangle(image_with_box, (x, y), (x + w, y + h), (0, 200, 0), 3)
    result["image_with_box"] = image_with_box

    # Predict group first (determines routing).
    try:
        group = predict_group(face_bgr)
    except FileNotFoundError:
        group = DEFAULT_GROUP
        result["missing_models"].append("group")

    # Resolve group case-insensitively against routing rules.
    resolved_group = resolve_group(group)
    routes = GROUP_ROUTES.get(resolved_group, [])
    show_age = "age" in routes
    show_dress_colour = "dress_colour" in routes

    # Predict emotion (always shown).
    emotion, confidence = predict_emotion(face_bgr)

    # Predict age and dress colour only if routed.
    age = None
    dress_colour = None
    if show_age:
        try:
            age = predict_age(face_bgr)
        except FileNotFoundError:
            age = None
            result["missing_models"].append("age")
    if show_dress_colour:
        dress_colour = predict_dress_colour(rgb, facial_area)

    result["debug_info"] = {
        "predicted_group_raw": group,
        "resolved_group": resolved_group,
        "routes": routes,
        "show_age": show_age,
        "show_dress_colour": show_dress_colour,
        "face_box": facial_area,
    }
    result["missing_models"] = list(set(result["missing_models"]))

    result.update(
        {
            "group": resolved_group,
            "emotion": emotion,
            "emotion_confidence": confidence,
            "age": age,
            "dress_colour": dress_colour,
            "show_age": show_age,
            "show_dress_colour": show_dress_colour,
        }
    )
    return result
