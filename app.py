"""Nationality & Emotion Detector - Streamlit app (no DeepFace).

Uses locally trained MobileNetV2 models and OpenCV Haar cascade face detection.
Ready to deploy on Streamlit Community Cloud.
"""

import hashlib
import io

import streamlit as st
from PIL import Image
import numpy as np

from config import DISCLAIMER, MODEL_NOTICE, MEMORY_NOTE
from pipeline import get_missing_models

st.set_page_config(
    page_title="Nationality & Emotion Detector",
    page_icon="🧭",
    layout="centered",
)

st.title("🧭 Nationality & Emotion Detector")
st.write(
    "Upload a photo and the app detects the face, predicts the emotion, and "
    "shows extra attributes depending on the predicted group."
)
st.info(DISCLAIMER)
st.caption(MODEL_NOTICE)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Upload photo")
    uploaded = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
    )
    analyse = st.button("Analyse", type="primary", width="stretch")
    st.caption("Images are processed in memory and are not saved to disk.")

# Show warnings for any missing models (names the missing model + training command).
missing = get_missing_models()
if "emotion" in missing:
    st.warning(
        "⚠️ Emotion model not found. Train it with: "
        "`python training/train_emotion.py --epochs 3 --subset 2000`"
    )
if "age" in missing:
    st.warning(
        "⚠️ Age model not found. Train it with: "
        "`python training/train_age.py --epochs 3 --subset 2000`"
    )
if "group" in missing:
    st.warning(
        "⚠️ Group model not found. Train it with: "
        "`python training/train_group.py --epochs 3 --subset 5000 "
        "--data-dir <data_dir> --train-csv <train_csv> --val-csv <val_csv>`"
    )
if not missing:
    st.success("✅ All models loaded.")

# ---------------------------------------------------------------------------
# Load models once per session
# ---------------------------------------------------------------------------
@st.cache_resource
def _load_models():
    """Load available MobileNetV2 models once.

    Models are lazy-loaded in pipeline.py; this just warms the cache for
    whichever model files exist. Missing models produce a clear error at
    prediction time instead of crashing startup.
    """
    from pipeline import (
        _load_emotion_model,
        _load_age_model,
        _load_group_model,
        EMOTION_MODEL_PATH,
        AGE_MODEL_PATH,
        GROUP_MODEL_PATH,
    )
    import os

    loaded = []
    if os.path.exists(EMOTION_MODEL_PATH):
        _load_emotion_model()
        loaded.append("emotion")
    if os.path.exists(AGE_MODEL_PATH):
        _load_age_model()
        loaded.append("age")
    if os.path.exists(GROUP_MODEL_PATH):
        _load_group_model()
        loaded.append("group")
    return loaded


if "results" not in st.session_state:
    st.session_state.results = None
if "image_rgb" not in st.session_state:
    st.session_state.image_rgb = None
if "models_loaded" not in st.session_state:
    st.session_state.models_loaded = _load_models()

# ---------------------------------------------------------------------------
# Layout: two columns
# ---------------------------------------------------------------------------
left_col, right_col = st.columns(2)

if uploaded is not None:
    bytes_data = uploaded.getvalue()
    image_signature = hashlib.sha256(bytes_data).hexdigest()
    try:
        image = Image.open(io.BytesIO(bytes_data)).convert("RGB")
        st.session_state.image_rgb = np.array(image)
    except Exception:
        st.session_state.image_rgb = None
        st.error("Unreadable image. Please upload a valid JPG, JPEG or PNG file.")

    if analyse and st.session_state.image_rgb is not None:
        with st.spinner(
            "Analysing ... (models load once; CPU inference takes a few seconds)"
        ):
            from pipeline import analyze_image as _analyze

            try:
                st.session_state.results = _analyze(st.session_state.image_rgb)
                st.session_state.result_signature = image_signature
            except FileNotFoundError as exc:
                st.session_state.results = {"error": str(exc)}
                st.session_state.result_signature = image_signature

    # Left column: image with face box.
    with left_col:
        st.subheader("Image")
        res = (
            st.session_state.results
            if st.session_state.get("result_signature") == image_signature
            else None
        )
        if res is not None and res.get("image_with_box") is not None:
            st.image(
                res["image_with_box"],
                caption="Uploaded image with detected face box",
                width="stretch",
            )
        elif st.session_state.image_rgb is not None:
            st.image(
                st.session_state.image_rgb,
                caption="Uploaded image (click Analyse to detect the face)",
                width="stretch",
            )

    # Right column: results.
    with right_col:
        st.subheader("Results")
        res = (
            st.session_state.results
            if st.session_state.get("result_signature") == image_signature
            else None
        )
        if res is None:
            st.info("Upload a photo and click Analyse.")
        elif res.get("error"):
            st.error(res["error"])
        else:
            st.write(f"**Predicted group:** {res['group']}")
            st.write(
                f"**Emotion:** {res['emotion'].title()} "
                f"({res['emotion_confidence']:.0%} confidence)"
            )
            if res["show_age"]:
                st.write(f"**Age:** {res['age']}")
            if res["show_dress_colour"]:
                st.write(f"**Dress colour:** {res['dress_colour']}")

            # Debug info expander
            with st.expander("Debug info"):
                dbg = res.get("debug_info", {})
                st.write(f"Raw predicted group: {dbg.get('predicted_group_raw', 'N/A')}")
                st.write(f"Resolved group: {dbg.get('resolved_group', 'N/A')}")
                st.write(f"Routes: {dbg.get('routes', [])}")
                st.write(f"Show age: {dbg.get('show_age', False)}")
                st.write(f"Show dress colour: {dbg.get('show_dress_colour', False)}")
                st.write(f"Face box: {dbg.get('face_box', 'N/A')}")
                missing_models = res.get("missing_models", [])
                if missing_models:
                    st.write(f"Missing models: {missing_models}")
else:
    with left_col:
        st.subheader("Image")
        st.info("No image uploaded yet.")
    with right_col:
        st.subheader("Results")
        st.info("Upload a photo and click Analyse.")

st.caption(MEMORY_NOTE)
