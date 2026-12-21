"""Streamlit web app for AI Hand Gestures (A-Z) using 300x300 preprocessing and TensorFlow."""
from __future__ import annotations

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from config import IMG_SIZE, MODEL_PATH
from hand_utils import (
    create_hands_detector,
    draw_prediction,
    get_bounding_box,
    load_tf_model,
    predict_top_k,
    preprocess_hand_crop,
)

st.set_page_config(page_title="AI Hand Gestures (A-Z) - TensorFlow", page_icon="✋", layout="centered")
st.title("✋ AI Hand Gestures (A–Z)")
st.write(
    f"Detects the hand region, preprocesses it to **{IMG_SIZE}×{IMG_SIZE} pixels**, "
    "and classifies it using a **TensorFlow/Keras CNN**."
)


@st.cache_resource
def init_detector_and_model():
    hands, mp_hands, mp_drawing, mp_styles = create_hands_detector(static_image_mode=True)
    model_bundle = load_tf_model()
    return hands, mp_hands, mp_drawing, mp_styles, model_bundle


try:
    hands, mp_hands, mp_drawing, mp_styles, model_bundle = init_detector_and_model()
except Exception as exc:
    st.error(f"Could not initialize MediaPipe or TensorFlow model: {exc}")
    st.stop()

if model_bundle is not None:
    trained_labels = model_bundle["labels"]
    st.success(f"Using trained TensorFlow CNN (`{MODEL_PATH.name}` — {len(trained_labels)}/26 letters).")
else:
    st.info(
        "No trained TensorFlow model found yet — using built-in geometric A–Z starter rules. "
        "Run `python collect_data.py` and `python train_model.py` to train your TensorFlow 300×300 CNN."
    )

tab_cam, tab_upload = st.tabs(["Webcam Snapshot", "Upload Image"])
source_file = None

with tab_cam:
    cam_file = st.camera_input("Show a letter A–Z and capture")
    if cam_file is not None:
        source_file = cam_file

with tab_upload:
    up_file = st.file_uploader("Upload a JPG/PNG hand image", type=["jpg", "jpeg", "png"])
    if up_file is not None:
        source_file = up_file

if source_file is not None:
    pil_img = Image.open(source_file).convert("RGB")
    rgb = np.array(pil_img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    results = hands.process(rgb)
    if results.multi_hand_landmarks:
        hand_lm = results.multi_hand_landmarks[0]
        bbox = get_bounding_box(hand_lm.landmark, bgr.shape[1], bgr.shape[0])
        white_300 = preprocess_hand_crop(bgr, bbox, IMG_SIZE)

        display = bgr.copy()
        mp_drawing.draw_landmarks(
            display,
            hand_lm,
            mp_hands.HAND_CONNECTIONS,
            mp_styles.get_default_hand_landmarks_style(),
            mp_styles.get_default_hand_connections_style(),
        )

        if white_300 is not None:
            top_preds = predict_top_k(white_300, hand_lm.landmark, model_bundle, k=3)
            label, confidence = top_preds[0]
            source = "TensorFlow CNN" if model_bundle is not None else "Built-in Rule"
            display_text = f"{label}  {confidence:.0%}" if label != "Unknown" else "Unknown (show A-Z)"
            draw_prediction(display, bbox, display_text)

            col1, col2 = st.columns([2, 1])
            with col1:
                st.image(cv2.cvtColor(display, cv2.COLOR_BGR2RGB), caption="Detected Hand", use_container_width=True)
            with col2:
                st.image(cv2.cvtColor(white_300, cv2.COLOR_BGR2RGB), caption=f"Preprocessed {IMG_SIZE}×{IMG_SIZE}", use_container_width=True)

            if label == "Unknown":
                st.warning("Hand detected, but it didn't clearly match a built-in A–Z rule.")
            else:
                st.metric(label="Predicted Letter", value=label, delta=f"{confidence:.0%} confidence ({source})")
                if len(top_preds) > 1:
                    st.subheader("Top 3 matches")
                    for cand_lbl, cand_prob in top_preds:
                        st.write(f"**{cand_lbl}** — {cand_prob:.1%}")
                        st.progress(min(max(cand_prob, 0.0), 1.0))
    else:
        st.image(rgb, caption="No hand detected", use_container_width=True)
        st.warning("No hand detected. Keep one hand clearly visible inside the frame with good lighting.")
