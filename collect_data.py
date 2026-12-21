"""Capture and save preprocessed 300x300 hand images for letters A-Z.

Each detected hand region is cropped with a margin, centered on a 300x300 white
canvas (preserving aspect ratio), and saved to data/images/<LETTER>/.

Controls (with the camera window focused):
    A - Z   : Select that gesture label immediately
    TAB     : Jump to the letter with the fewest images
    ENTER   : Save 1 image for the active label
    SPACE   : Toggle auto-save (~4 images/sec)
    ESC     : Quit
"""
from __future__ import annotations

import argparse
import time

import cv2

from config import (
    CAMERA_INDEX,
    COLOR_INFO,
    DATA_DIR,
    IMG_SIZE,
    LABELS,
    MOTION_LABELS,
    RECOMMENDED_SAMPLES_PER_LABEL,
)
from hand_utils import (
    create_hands_detector,
    get_bounding_box,
    preprocess_hand_crop,
)


def load_counts() -> dict[str, int]:
    """Count existing saved .jpg images per gesture folder."""
    counts = {label: 0 for label in LABELS}
    for lbl in LABELS:
        folder = DATA_DIR / lbl
        if folder.is_dir():
            counts[lbl] = sum(1 for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    return counts


def save_hand_image(label: str, image_300) -> bool:
    """Save one preprocessed 300x300 BGR hand image into data/images/<LABEL>/."""
    folder = DATA_DIR / label
    folder.mkdir(parents=True, exist_ok=True)
    out_path = folder / f"img_{time.time_ns()}.jpg"
    return bool(cv2.imwrite(str(out_path), image_300))


def draw_progress_bar(frame, counts: dict[str, int], current_label: str) -> None:
    """Draw a compact 26-letter image count strip across the bottom of the camera frame."""
    h, w = frame.shape[:2]
    strip_h = 54
    cv2.rectangle(frame, (0, h - strip_h), (w, h), (25, 25, 25), -1)
    cell_w = max(18, w // 26)
    for i, lbl in enumerate(LABELS):
        c = counts[lbl]
        x1 = i * cell_w
        if lbl == current_label:
            color = (200, 0, 200)
        elif c >= RECOMMENDED_SAMPLES_PER_LABEL:
            color = (40, 160, 40)
        elif c > 0:
            color = (30, 140, 200)
        else:
            color = (60, 60, 60)
        cv2.rectangle(frame, (x1 + 1, h - strip_h + 4), (x1 + cell_w - 2, h - 4), color, -1)
        cv2.putText(frame, lbl, (x1 + 4, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, str(min(c, 99)), (x1 + 2, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (235, 235, 235), 1, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect 300x300 hand images for A-Z.")
    parser.add_argument("--label", default="A", help="Starting letter A-Z (default: A)")
    args = parser.parse_args()

    current_label = args.label.strip().upper()
    if current_label not in LABELS:
        raise ValueError(f"Invalid label '{args.label}'. Choose a letter from A to Z.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    counts = load_counts()
    auto_save = False
    last_auto_save = 0.0
    auto_interval = 0.25

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permission and connection.")

    hands, mp_hands, mp_drawing, mp_styles = create_hands_detector(static_image_mode=False)
    print(
        f"300x300 Image Collector started (saving to {DATA_DIR}).\n"
        "Keys: A-Z select letter | TAB next needed | ENTER save 1 | SPACE auto-save | ESC quit"
    )

    try:
        while True:
            success, frame = cap.read()
            if not success:
                print("Could not read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            display = frame.copy()
            white_300 = None
            if results.multi_hand_landmarks:
                hand_lm = results.multi_hand_landmarks[0]
                h, w = frame.shape[:2]
                bbox = get_bounding_box(hand_lm.landmark, w, h)
                # Crop clean hand image (without UI overlays) and resize to 300x300 white canvas
                white_300 = preprocess_hand_crop(frame, bbox, IMG_SIZE)

                mp_drawing.draw_landmarks(
                    display,
                    hand_lm,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )
                cv2.rectangle(display, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (200, 0, 200), 2)

                if white_300 is not None:
                    cv2.imshow(f"Preprocessed ({IMG_SIZE}x{IMG_SIZE})", white_300)
                    if auto_save and (time.monotonic() - last_auto_save >= auto_interval):
                        if save_hand_image(current_label, white_300):
                            counts[current_label] += 1
                            last_auto_save = time.monotonic()

            done = sum(1 for lbl in LABELS if counts[lbl] >= RECOMMENDED_SAMPLES_PER_LABEL)
            status = "AUTO-SAVING" if auto_save else "READY"
            motion_note = " (motion sign — hold start pose)" if current_label in MOTION_LABELS else ""
            cv2.rectangle(display, (0, 0), (display.shape[1], 74), (25, 25, 25), -1)
            cv2.putText(
                display,
                f"Label: {current_label} ({counts[current_label]}/{RECOMMENDED_SAMPLES_PER_LABEL}) [{status}]  |  Done: {done}/26{motion_note}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                COLOR_INFO,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                "A-Z: letter | TAB: next needed | ENTER: save 1 | SPACE: auto-save | ESC: quit",
                (10, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
            draw_progress_bar(display, counts, current_label)

            cv2.imshow("AI Hand Gestures (A-Z) - 300x300 Image Collector", display)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == 9:  # TAB
                current_label = min(LABELS, key=lambda lbl: (counts[lbl], lbl))
                auto_save = False
            elif key == 32:  # SPACE
                auto_save = not auto_save
                print(f"Auto-save {'ON' if auto_save else 'OFF'} for '{current_label}'")
            elif key in (10, 13) and white_300 is not None:  # ENTER
                if save_hand_image(current_label, white_300):
                    counts[current_label] += 1
                    print(f"Saved image #{counts[current_label]} for '{current_label}'")
                else:
                    print(f"Failed to save image for '{current_label}'")
            elif ord("a") <= key <= ord("z") or ord("A") <= key <= ord("Z"):
                current_label = chr(key).upper()
                auto_save = False
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()

    print(f"Total images saved: {sum(counts.values())}")
    print("Per-letter:", " ".join(f"{lbl}:{counts[lbl]}" for lbl in LABELS if counts[lbl] > 0))
    print(f"Folder: {DATA_DIR}")


if __name__ == "__main__":
    main()
