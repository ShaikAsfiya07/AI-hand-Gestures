"""Train a TensorFlow/Keras CNN classifier on preprocessed 300x300 hand images (A-Z).

Expects class subfolders under data/images/<LETTER>/ created by collect_data.py.
Saves:
    model/gesture_model.h5
    model/labels.txt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models

from config import DATA_DIR, IMG_SIZE, LABELS, LABELS_PATH, MODEL_DIR, MODEL_PATH, RECOMMENDED_SAMPLES_PER_LABEL

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def discover_classes(data_dir: Path) -> tuple[list[str], dict[str, int]]:
    """Find non-empty gesture folders under data_dir."""
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Image dataset folder not found: {data_dir}. Run 'python collect_data.py' first."
        )
    counts: dict[str, int] = {}
    for entry in sorted(data_dir.iterdir()):
        if entry.is_dir() and entry.name.upper() in LABELS:
            n = sum(1 for p in entry.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
            if n > 0:
                counts[entry.name] = n
    classes = sorted(counts.keys())
    return classes, counts


def build_cnn_model(num_classes: int, img_size: int = IMG_SIZE) -> tf.keras.Model:
    """Build a lightweight TensorFlow CNN for 300x300x3 RGB hand images."""
    model = models.Sequential(
        [
            layers.Input(shape=(img_size, img_size, 3)),
            layers.Rescaling(1.0 / 255.0),
            # Mild augmentation (no horizontal flip so asymmetric signs like L/G/R stay accurate)
            layers.RandomRotation(0.06),
            layers.RandomZoom(0.08),
            layers.RandomTranslation(0.05, 0.05),
            layers.Conv2D(16, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="hand_gesture_cnn_300",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_save(
    data_dir: Path = DATA_DIR,
    model_path: Path = MODEL_PATH,
    labels_path: Path = LABELS_PATH,
    epochs: int = 12,
    batch_size: int = 16,
) -> dict:
    """Train the 300x300 TensorFlow CNN and save model/gesture_model.h5 + model/labels.txt."""
    classes, counts = discover_classes(data_dir)
    if len(classes) < 2:
        raise ValueError(
            f"Need images for at least 2 gesture classes to train (found: {counts}). "
            "Collect images using collect_data.py."
        )

    total = sum(counts.values())
    print(f"Found {total} images across {len(classes)}/26 classes: " + " ".join(f"{c}={counts[c]}" for c in classes))
    low = [c for c in classes if counts[c] < RECOMMENDED_SAMPLES_PER_LABEL]
    if low:
        print(f"Tip: classes below recommended {RECOMMENDED_SAMPLES_PER_LABEL} images: {' '.join(low)}")

    use_validation = total >= len(classes) * 5
    common_kwargs = dict(
        directory=str(data_dir),
        class_names=classes,
        labels="inferred",
        label_mode="int",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        shuffle=True,
        seed=42,
    )

    if use_validation:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            validation_split=0.2, subset="training", **common_kwargs
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            validation_split=0.2, subset="validation", **common_kwargs
        )
        train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
        val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    else:
        print("Note: small dataset — training without a validation split.")
        train_ds = tf.keras.utils.image_dataset_from_directory(**common_kwargs).prefetch(tf.data.AUTOTUNE)
        val_ds = None

    model = build_cnn_model(len(classes), IMG_SIZE)
    model.summary()

    callbacks = []
    if val_ds is not None:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=4, restore_best_weights=True
            )
        )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    labels_path.write_text(
        "\n".join(f"{idx} {lbl.upper()}" for idx, lbl in enumerate(classes)) + "\n",
        encoding="utf-8",
    )

    metrics = {
        "classes": classes,
        "images": total,
        "final_train_accuracy": float(history.history["accuracy"][-1]),
    }
    if val_ds is not None and "val_accuracy" in history.history:
        metrics["best_val_accuracy"] = float(max(history.history["val_accuracy"]))
        print(f"\nBest validation accuracy: {metrics['best_val_accuracy']:.2%}")
    print(f"Saved TensorFlow model to: {model_path}")
    print(f"Saved labels mapping to:   {labels_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TensorFlow 300x300 CNN for A-Z gestures.")
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs (default: 12)")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16)")
    args = parser.parse_args()
    train_and_save(epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
