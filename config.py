"""Shared configuration for the AI Hand Gestures (A-Z) TensorFlow 300x300 CNN project."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "images"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "gesture_model.h5"
LABELS_PATH = MODEL_DIR / "labels.txt"

LABELS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
# In standard ASL, J and Z are dynamic motion signs; for static image training,
# capture their signature pose.
MOTION_LABELS = ("J", "Z")

IMG_SIZE = 300          # Preprocessed hand image size: 300x300x3
CROP_OFFSET = 20        # Pixel margin added around the detected hand bounding box
RECOMMENDED_SAMPLES_PER_LABEL = 40

CAMERA_INDEX = 0
MIN_DETECTION_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.6
MAX_NUM_HANDS = 1

# BGR colors for OpenCV drawing
COLOR_BOX = (200, 0, 200)
COLOR_TEXT = (255, 255, 255)
COLOR_INFO = (0, 255, 255)
