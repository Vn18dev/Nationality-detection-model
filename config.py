"""Configuration for the Nationality & Emotion Detector (no DeepFace).

The group mapping is a PROXY only: we train a race classifier on FairFace and
map race labels to broad groups. Race, ethnicity and nationality cannot be
reliably determined from a face.
"""

import cv2  # needed for haarcascade path

# FairFace race label -> predicted group (proxy for nationality).
RACE_TO_GROUP = {
    "Indian": "Indian",
    "Black": "African",
    "White": "United States",
    "Latino_Hispanic": "United States",
    "East Asian": "Other",
    "Southeast Asian": "Other",
    "Middle Eastern": "Other",
}

# Which result fields to show per predicted group.
GROUP_ROUTES = {
    "Indian": ["emotion", "age", "dress_colour"],
    "United States": ["emotion", "age"],
    "African": ["emotion", "dress_colour"],
    "Other": ["group", "emotion"],
}

# Default group when the race label is unknown.
DEFAULT_GROUP = "Other"

# Model files (saved by training scripts).
EMOTION_MODEL_PATH = "models/emotion_mobilenetv2.h5"
AGE_MODEL_PATH = "models/age_mobilenetv2.h5"
GROUP_MODEL_PATH = "models/group_mobilenetv2.h5"

# OpenCV Haar cascade for face detection (built into opencv, no download).
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# Image input size for all MobileNetV2 models.
IMG_SIZE = (128, 128)

# Emotion classes (FER2013).
EMOTION_CLASSES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")

# Age bins (UTKFace age -> bin).
AGE_BINS = ["0-2", "3-9", "10-19", "20-39", "40+"]


def age_to_bin(age: int) -> str:
    """Map an integer age to one of 5 age bins."""
    if age <= 2:
        return "0-2"
    if age <= 9:
        return "3-9"
    if age <= 19:
        return "10-19"
    if age <= 39:
        return "20-39"
    return "40+"


def bin_to_age_range(bin_label: str) -> str:
    """Return a human-readable age range for a bin label."""
    return bin_label


DISCLAIMER = (
    "Predictions are estimates from a face image. Race, ethnicity and "
    "nationality cannot be reliably determined from a face. Do not use this "
    "app for decisions about people."
)

MODEL_NOTICE = (
    "Models are trained locally and saved to models/. No model weights are "
    "downloaded at runtime."
)

MEMORY_NOTE = (
    "All models are small MobileNetV2 networks (~5 MB each) and are loaded "
    "once with @st.cache_resource."
)
