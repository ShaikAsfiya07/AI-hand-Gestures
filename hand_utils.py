"""Hand region detection, 300x300 preprocessing, TensorFlow CNN inference, and drawing helpers."""
from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from config import (
    COLOR_BOX,
    COLOR_TEXT,
    CROP_OFFSET,
    IMG_SIZE,
    LABELS,
    LABELS_PATH,
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    MODEL_PATH,
)

NUM_LANDMARKS = 21


def create_hands_detector(static_image_mode: bool = False):
    """Create a MediaPipe Hands detector with clear error guidance if missing."""
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            "MediaPipe is not installed. Run setup.bat or: pip install -r requirements.txt"
        ) from exc

    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "hands"):
        raise RuntimeError(
            "Installed MediaPipe version does not include mp.solutions.hands. "
            "Install mediapipe==0.10.21 inside your Python 3.10 virtual environment."
        )

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    hands = mp_hands.Hands(
        static_image_mode=static_image_mode,
        max_num_hands=MAX_NUM_HANDS,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    return hands, mp_hands, mp_drawing, mp_styles


def landmarks_to_xy_list(landmarks: Sequence) -> list[tuple[float, float]]:
    """Convert MediaPipe NormalizedLandmark sequence (or tuples) to (x, y) tuples."""
    coords: list[tuple[float, float]] = []
    for lm in landmarks:
        if hasattr(lm, "x") and hasattr(lm, "y"):
            coords.append((float(lm.x), float(lm.y)))
        else:
            coords.append((float(lm[0]), float(lm[1])))
    if len(coords) != NUM_LANDMARKS:
        raise ValueError(f"Expected {NUM_LANDMARKS} landmarks, got {len(coords)}.")
    return coords


def get_bounding_box(
    landmarks: Sequence,
    img_width: int,
    img_height: int,
    padding: int = CROP_OFFSET,
) -> tuple[int, int, int, int]:
    """Return clamped pixel bounding box (x1, y1, x2, y2) around the hand region."""
    pts = landmarks_to_xy_list(landmarks)
    xs = [int(x * img_width) for x, _ in pts]
    ys = [int(y * img_height) for _, y in pts]
    x1 = max(0, min(xs) - padding)
    y1 = max(0, min(ys) - padding)
    x2 = min(img_width, max(xs) + padding)
    y2 = min(img_height, max(ys) + padding)
    return x1, y1, x2, y2


def preprocess_hand_crop(
    frame_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    img_size: int = IMG_SIZE,
) -> np.ndarray | None:
    """Crop the hand region and center it on a white img_size x img_size BGR canvas.

    Uses the actual cropped image shape (crop_h, crop_w) to preserve aspect ratio
    even when the hand touches the edge of the webcam frame.
    """
    x1, y1, x2, y2 = bbox
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    crop_h, crop_w = crop.shape[:2]
    white = np.ones((img_size, img_size, 3), dtype=np.uint8) * 255

    if crop_h / crop_w > 1.0:
        new_w = max(1, min(img_size, math.ceil(img_size * crop_w / crop_h)))
        resized = cv2.resize(crop, (new_w, img_size))
        gap = (img_size - new_w) // 2
        white[:, gap:gap + new_w] = resized
    else:
        new_h = max(1, min(img_size, math.ceil(img_size * crop_h / crop_w)))
        resized = cv2.resize(crop, (img_size, new_h))
        gap = (img_size - new_h) // 2
        white[gap:gap + new_h, :] = resized

    return white


def _dist(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def predict_geometric(landmarks: Sequence) -> tuple[str, float]:
    """Built-in geometric starter rules used only before training the TensorFlow model."""
    pts = landmarks_to_xy_list(landmarks)
    wrist = pts[0]
    palm_size = max(_dist(wrist, pts[9]), 1e-6)

    joints = [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]
    ratios, extended, curled = [], [], []
    for _, pip, tip in joints:
        r = _dist(wrist, pts[tip]) / max(_dist(wrist, pts[pip]), 1e-6)
        ratios.append(r)
        extended.append(r > 1.25)
        curled.append(r < 1.15)

    ext_i, ext_m, ext_r, ext_p = extended
    cur_i, cur_m, cur_r, cur_p = curled
    ext_count = sum(extended)
    cur_count = sum(curled)

    thumb_tip, thumb_ip = pts[4], pts[3]
    thumb_ext = _dist(thumb_tip, pts[17]) > _dist(thumb_ip, pts[17]) * 1.12
    thumb_to_index_tip = _dist(thumb_tip, pts[8]) / palm_size
    thumb_to_index_mcp = _dist(thumb_tip, pts[5]) / palm_size
    thumb_to_pinky_mcp = _dist(thumb_tip, pts[17]) / palm_size
    index_middle_gap = _dist(pts[8], pts[12]) / palm_size
    middle_ring_gap = _dist(pts[12], pts[16]) / palm_size

    dx_i = abs(pts[8][0] - pts[5][0])
    dy_i = pts[8][1] - pts[5][1]

    if thumb_ext and ext_p and cur_i and cur_m and cur_r:
        return "Y", 0.80
    if (not thumb_ext) and ext_p and cur_i and cur_m and cur_r:
        return "I", 0.80
    if ext_i and ext_m and ext_r and cur_p:
        return "W", 0.80
    if thumb_to_index_tip < 0.35 and ext_m and ext_r and ext_p:
        return "F", 0.80
    if thumb_ext and ext_i and cur_m and cur_r and cur_p and dx_i < abs(dy_i):
        return "L", 0.82
    if ext_i and cur_m and cur_r and cur_p and dx_i > abs(dy_i) * 1.25:
        return "G", 0.72
    if ext_i and cur_m and cur_r and cur_p and dy_i > dx_i * 1.1:
        return "Q", 0.70
    if (not thumb_ext) and ext_i and cur_m and cur_r and cur_p and dy_i < 0:
        return "D", 0.78
    if ext_i and ext_m and cur_r and cur_p:
        dx_im = abs(pts[8][0] - pts[5][0])
        dy_im = abs(pts[8][1] - pts[5][1])
        if dx_im > dy_im * 1.25:
            return "H", 0.72
        if index_middle_gap > 0.36:
            return "V", 0.80
        mcp_sign = pts[5][0] - pts[9][0]
        tip_sign = pts[8][0] - pts[12][0]
        if mcp_sign * tip_sign < 0:
            return "R", 0.70
        return "U", 0.76
    if ext_count == 4 and thumb_to_pinky_mcp < 0.85:
        return "B", 0.85
    if thumb_to_index_tip < 0.32 and middle_ring_gap < 0.35 and ext_count == 0 and cur_count <= 2:
        return "O", 0.75
    if cur_count == 4:
        if thumb_to_index_mcp < 0.75 and (_dist(thumb_tip, pts[6]) / palm_size < 0.75):
            return "A", 0.78
        return "S", 0.65
    avg_ratio = sum(ratios) / len(ratios)
    if 0.95 <= avg_ratio <= 1.65 and cur_count <= 2 and ext_count <= 3 and 0.42 <= thumb_to_index_tip <= 1.75:
        return "C", 0.75
    return "Unknown", 0.0


def load_labels(labels_path=LABELS_PATH) -> list[str]:
    """Load class labels from labels.txt ('0 A', '1 B', ...)."""
    if not labels_path.is_file():
        return list(LABELS)
    labels = []
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            labels.append(line.split(maxsplit=1)[-1])
    return labels


def load_tf_model(model_path=MODEL_PATH, labels_path=LABELS_PATH) -> dict | None:
    """Load the trained TensorFlow/Keras CNN model and labels if present."""
    if not model_path.is_file() or not labels_path.is_file():
        return None
    import tensorflow as tf

    model = tf.keras.models.load_model(str(model_path), compile=False)
    labels = load_labels(labels_path)
    if model.output_shape[-1] != len(labels):
        raise ValueError(
            f"Model outputs ({model.output_shape[-1]}) do not match labels.txt ({len(labels)})."
        )
    return {"model": model, "labels": tuple(labels)}


def predict_top_k(
    white_300_bgr: np.ndarray,
    landmarks: Sequence,
    model_bundle: dict | None,
    k: int = 3,
) -> list[tuple[str, float]]:
    """Predict top-k gestures using the 300x300 TensorFlow CNN (or geometric fallback)."""
    if model_bundle is not None:
        # Match training channel order: Keras image_dataset_from_directory loads RGB
        rgb = cv2.cvtColor(white_300_bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (IMG_SIZE, IMG_SIZE):
            rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
        batch = np.expand_dims(rgb.astype(np.float32), axis=0)
        probs = model_bundle["model"].predict(batch, verbose=0)[0]
        labels = model_bundle["labels"]
        order = np.argsort(probs)[::-1][:k]
        return [(str(labels[i]), float(probs[i])) for i in order]

    label, conf = predict_geometric(landmarks)
    return [(label, conf)]


def predict_gesture(
    white_300_bgr: np.ndarray,
    landmarks: Sequence,
    model_bundle: dict | None,
) -> tuple[str, float, str]:
    """Return (label, confidence, source) where source is 'TensorFlow' or 'Rule'."""
    top = predict_top_k(white_300_bgr, landmarks, model_bundle, k=1)
    label, conf = top[0]
    source = "TensorFlow" if model_bundle is not None else "Rule"
    return label, conf, source


def draw_prediction(frame: np.ndarray, bbox: tuple[int, int, int, int], text: str) -> None:
    """Draw a bounding box and readable label banner around the detected hand."""
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_BOX, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.85
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    banner_h = th + baseline + 14
    banner_x2 = min(w, x1 + tw + 18)
    banner_y1 = max(0, y1 - banner_h)
    banner_y2 = banner_y1 + banner_h
    if y1 < banner_h and y2 + banner_h < h:
        banner_y1 = y2
        banner_y2 = y2 + banner_h

    cv2.rectangle(frame, (x1, banner_y1), (banner_x2, banner_y2), COLOR_BOX, -1)
    cv2.putText(
        frame,
        text,
        (x1 + 8, banner_y2 - baseline - 6),
        font,
        font_scale,
        COLOR_TEXT,
        thickness,
        cv2.LINE_AA,
    )
