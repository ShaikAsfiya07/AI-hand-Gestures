"""Real-time hand gesture recognition using OpenCV, MediaPipe, and TensorFlow (300x300 CNN).

Pipeline per webcam frame:
    1. Capture live frame from webcam.
    2. Detect the hand region with MediaPipe.
    3. Crop and resize the hand onto a 300x300 white canvas.
    4. Pass the preprocessed 300x300 image to the trained TensorFlow CNN classifier.
       (If no model has been trained yet, falls back to built-in A-Z starter rules.)
    5. Display the predicted gesture label and confidence in real time.

Controls (with the camera window focused):
    ENTER     : Add the currently detected letter to the spelled text bar
    SPACE     : Add a space
    BACKSPACE : Delete the last character
    0         : Clear the spelled text
    Q or ESC  : Quit
"""
from __future__ import annotations

from collections import deque

import cv2

from config import CAMERA_INDEX, COLOR_INFO, IMG_SIZE, MODEL_PATH
from hand_utils import (
    create_hands_detector,
    draw_prediction,
    get_bounding_box,
    load_tf_model,
    predict_gesture,
    preprocess_hand_crop,
)


def main() -> None:
    model_bundle = load_tf_model()
    if model_bundle is not None:
        print(f"Loaded TensorFlow 300x300 CNN ({len(model_bundle['labels'])}/26 letters): {MODEL_PATH}")
    else:
        print(
            "No trained TensorFlow model found yet — using built-in geometric A-Z starter rules.\n"
            "Collect 300x300 images with collect_data.py and train with train_model.py."
        )

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permission and connection.")

    hands, mp_hands, mp_drawing, mp_styles = create_hands_detector(static_image_mode=False)
    history: deque[str] = deque(maxlen=5)
    spelled_text = ""

    try:
        while True:
            success, frame = cap.read()
            if not success:
                print("Could not read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            display = frame.copy()
            if model_bundle is not None:
                mode_text = f"TensorFlow CNN ({len(model_bundle['labels'])}/26) | {IMG_SIZE}x{IMG_SIZE}"
            else:
                mode_text = "Built-in Rules (run collect_data.py + train_model.py for TF CNN)"

            cv2.rectangle(display, (0, 0), (w, 38), (25, 25, 25), -1)
            cv2.putText(
                display,
                f"Mode: {mode_text}  |  Q/ESC: quit",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                COLOR_INFO,
                2,
                cv2.LINE_AA,
            )

            smoothed_label = "Unknown"
            if results.multi_hand_landmarks:
                hand_lm = results.multi_hand_landmarks[0]
                bbox = get_bounding_box(hand_lm.landmark, w, h)
                white_300 = preprocess_hand_crop(frame, bbox, IMG_SIZE)

                mp_drawing.draw_landmarks(
                    display,
                    hand_lm,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

                if white_300 is not None:
                    label, confidence, _ = predict_gesture(white_300, hand_lm.landmark, model_bundle)
                    history.append(label)
                    smoothed_label = max(set(history), key=history.count)

                    text = "Show A-Z" if smoothed_label == "Unknown" else f"{smoothed_label}  {confidence:.0%}"
                    draw_prediction(display, bbox, text)
                    cv2.imshow(f"Preprocessed ({IMG_SIZE}x{IMG_SIZE})", white_300)
            else:
                history.clear()

            # Bottom spelling bar
            cv2.rectangle(display, (0, h - 58), (w, h), (25, 25, 25), -1)
            shown_text = spelled_text[-36:] if len(spelled_text) > 36 else spelled_text
            cv2.putText(
                display,
                f"Text: {shown_text}_",
                (12, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                "ENTER: add letter | SPACE: space | BACKSPACE: delete | 0: clear",
                (12, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("AI Hand Gestures (A-Z) - TensorFlow 300x300", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            elif key in (10, 13) and smoothed_label != "Unknown":
                spelled_text += smoothed_label
            elif key == 32:
                spelled_text += " "
            elif key == 8:
                spelled_text = spelled_text[:-1]
            elif key == ord("0"):
                spelled_text = ""
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
