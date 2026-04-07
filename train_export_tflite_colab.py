import argparse
import csv
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def safe_class_name(name):
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", name.strip())
    cleaned = cleaned.strip("_")
    if not cleaned:
        raise ValueError(f"Invalid class name: {name!r}")
    return cleaned


def read_annotations(csv_path):
    grouped = defaultdict(list)
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        expected = {"filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax"}
        if not expected.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"CSV missing expected columns in {csv_path}: {expected}")

        for row in reader:
            grouped[row["filename"]].append(row)
    return grouped


def clamp(v, lo, hi):
    return max(lo, min(v, hi))


def export_crops(dataset_root, crops_root):
    class_alias = {}
    split_counts = {}

    for split in ["train", "valid", "test"]:
        split_dir = dataset_root / split
        csv_path = split_dir / "_annotations.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing CSV: {csv_path}")

        grouped = read_annotations(csv_path)
        written = 0

        for filename, rows in grouped.items():
            image_path = split_dir / filename
            if not image_path.exists():
                raise FileNotFoundError(f"Image listed in CSV not found: {image_path}")

            with Image.open(image_path) as img:
                img = img.convert("RGB")
                iw, ih = img.size

                for idx, rec in enumerate(rows):
                    original_class = rec["class"]
                    safe_class = safe_class_name(original_class)

                    if safe_class in class_alias and class_alias[safe_class] != original_class:
                        raise ValueError(
                            "Class name collision after sanitization: "
                            f"{class_alias[safe_class]!r} and {original_class!r} -> {safe_class!r}"
                        )
                    class_alias[safe_class] = original_class

                    xmin = clamp(int(float(rec["xmin"])), 0, iw - 1)
                    ymin = clamp(int(float(rec["ymin"])), 0, ih - 1)
                    xmax = clamp(int(float(rec["xmax"])), 1, iw)
                    ymax = clamp(int(float(rec["ymax"])), 1, ih)

                    if xmax <= xmin + 2 or ymax <= ymin + 2:
                        continue

                    crop = img.crop((xmin, ymin, xmax, ymax))
                    out_dir = crops_root / split / safe_class
                    out_dir.mkdir(parents=True, exist_ok=True)

                    stem = Path(filename).stem
                    out_name = f"{stem}_{idx:04d}.jpg"
                    crop.save(out_dir / out_name, format="JPEG", quality=95)
                    written += 1

        split_counts[split] = written

    for split in ["train", "valid", "test"]:
        for safe_class in sorted(class_alias):
            (crops_root / split / safe_class).mkdir(parents=True, exist_ok=True)

    return class_alias, split_counts


def build_datasets(crops_root, image_size, batch_size, seed):
    train_dir = crops_root / "train"
    valid_dir = crops_root / "valid"
    test_dir = crops_root / "test"

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        image_size=(image_size, image_size),
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )

    class_names = list(train_ds.class_names)

    valid_ds = tf.keras.utils.image_dataset_from_directory(
        valid_dir,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        shuffle=False,
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        shuffle=False,
    )

    autotune = tf.data.AUTOTUNE
    augment = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="train_augment",
    )

    train_ds_aug = train_ds.map(
        lambda x, y: (augment(x, training=True), y), num_parallel_calls=autotune
    )

    train_ds_aug = train_ds_aug.prefetch(autotune)
    valid_ds = valid_ds.prefetch(autotune)
    test_ds = test_ds.prefetch(autotune)

    return train_ds_aug, valid_ds, test_ds, class_names, train_ds


def build_model(image_size, num_classes):
    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="image")
    x = tf.keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)(inputs)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="probs")(x)

    model = tf.keras.Model(inputs, outputs, name="student_behavior_classifier")
    return model, base


def train_model(model, base, train_ds, valid_ds, output_dir, head_epochs, finetune_epochs):
    ckpt_path = output_dir / "best.weights.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, mode="max", restore_best_weights=True
        ),
    ]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    model.fit(train_ds, validation_data=valid_ds, epochs=head_epochs, callbacks=callbacks)

    base.trainable = True
    for layer in base.layers[:-40]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=head_epochs + finetune_epochs,
        initial_epoch=head_epochs,
        callbacks=callbacks,
    )

    if ckpt_path.exists():
        model.load_weights(str(ckpt_path))


def export_tflite(model, train_ds_raw, output_dir, rep_samples):
    fp32_path = output_dir / "student_behavior_fp32.tflite"
    int8_path = output_dir / "student_behavior_int8.tflite"

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    fp32_tflite = converter.convert()
    fp32_path.write_bytes(fp32_tflite)

    def representative_data_gen():
        count = 0
        for images, _ in train_ds_raw.unbatch().batch(1):
            img = tf.cast(images, tf.float32)
            yield [img]
            count += 1
            if count >= rep_samples:
                break

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8
    int8_tflite = converter.convert()
    int8_path.write_bytes(int8_tflite)

    return fp32_path, int8_path


def save_metadata(output_dir, class_names, class_alias):
    labels_path = output_dir / "labels.txt"
    with open(labels_path, "w", encoding="utf-8") as f:
        for safe_name in class_names:
            f.write(class_alias.get(safe_name, safe_name) + "\n")

    metadata = {
        "class_names_safe": class_names,
        "class_names_original": [class_alias.get(x, x) for x in class_names],
        "attentive_class_default": "Raise",
        "inattentive_classes_default": ["sleep", "whispering"],
    }
    with open(output_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Train student behavior model and export TFLite")
    parser.add_argument("--dataset_root", type=str, default=".", help="Dataset root with train/valid/test")
    parser.add_argument("--output_dir", type=str, default="colab_artifacts", help="Output directory")
    parser.add_argument("--image_size", type=int, default=160)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--head_epochs", type=int, default=10)
    parser.add_argument("--finetune_epochs", type=int, default=8)
    parser.add_argument("--rep_samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    dataset_root = Path(args.dataset_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    crops_root = output_dir / "crops"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Dataset root: {dataset_root}")
    print(f"Output dir  : {output_dir}")

    class_alias, split_counts = export_crops(dataset_root, crops_root)
    print(f"Crops exported: {split_counts}")

    train_ds, valid_ds, test_ds, class_names, train_ds_raw = build_datasets(
        crops_root, args.image_size, args.batch_size, args.seed
    )

    model, base = build_model(args.image_size, len(class_names))
    train_model(
        model,
        base,
        train_ds,
        valid_ds,
        output_dir,
        args.head_epochs,
        args.finetune_epochs,
    )

    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")

    keras_path = output_dir / "student_behavior.keras"
    model.save(keras_path)

    saved_model_dir = output_dir / "saved_model"
    if hasattr(model, "export"):
        model.export(saved_model_dir)
    else:
        model.save(saved_model_dir, save_format="tf")

    fp32_path, int8_path = export_tflite(model, train_ds_raw, output_dir, args.rep_samples)
    save_metadata(output_dir, class_names, class_alias)

    print("\nDone.")
    print(f"Keras model : {keras_path}")
    print(f"SavedModel  : {saved_model_dir}")
    print(f"TFLite fp32 : {fp32_path}")
    print(f"TFLite int8 : {int8_path}")
    print(f"Labels      : {output_dir / 'labels.txt'}")


if __name__ == "__main__":
    main()
