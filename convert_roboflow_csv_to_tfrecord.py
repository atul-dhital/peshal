import argparse
import csv
import os
import re
from collections import defaultdict

from tfrecord.writer import TFRecordWriter


def parse_label_map(path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    # Supports standard Object Detection API label_map.pbtxt format.
    pattern = re.compile(r"item\s*\{\s*id:\s*(\d+)\s*name:\s*['\"]([^'\"]+)['\"]\s*\}", re.MULTILINE)
    matches = pattern.findall(text)
    if not matches:
        raise ValueError(f"No classes found in label map: {path}")

    class_to_id = {name: int(class_id) for class_id, name in matches}
    return class_to_id


def create_example(image_path, records, class_to_id):
    with open(image_path, "rb") as fid:
        encoded_jpg = fid.read()

    # Roboflow CSV includes image dimensions for each row.
    height = int(records[0]["height"])
    width = int(records[0]["width"])

    filename = os.path.basename(image_path).encode("utf-8")
    image_format = b"jpg"

    xmins = []
    xmaxs = []
    ymins = []
    ymaxs = []
    classes_text = []
    classes = []

    for rec in records:
        xmin = float(rec["xmin"])
        ymin = float(rec["ymin"])
        xmax = float(rec["xmax"])
        ymax = float(rec["ymax"])
        class_name = rec["class"]

        if class_name not in class_to_id:
            raise ValueError(f"Class '{class_name}' not found in label map")

        xmins.append(xmin / width)
        xmaxs.append(xmax / width)
        ymins.append(ymin / height)
        ymaxs.append(ymax / height)
        classes_text.append(class_name.encode("utf-8"))
        classes.append(class_to_id[class_name])

    example = {
        "image/height": (height, "int"),
        "image/width": (width, "int"),
        "image/filename": (filename, "byte"),
        "image/source_id": (filename, "byte"),
        "image/encoded": (encoded_jpg, "byte"),
        "image/format": (image_format, "byte"),
        "image/object/bbox/xmin": (xmins, "float"),
        "image/object/bbox/xmax": (xmaxs, "float"),
        "image/object/bbox/ymin": (ymins, "float"),
        "image/object/bbox/ymax": (ymaxs, "float"),
        "image/object/class/text": (classes_text, "byte"),
        "image/object/class/label": (classes, "int"),
    }

    return example


def convert_split(split_dir, output_record_path, class_to_id):
    csv_path = os.path.join(split_dir, "_annotations.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing annotations file: {csv_path}")

    grouped = defaultdict(list)
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        expected = {"filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax"}
        if not expected.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"CSV missing expected columns: {expected}")

        for row in reader:
            grouped[row["filename"]].append(row)

    os.makedirs(os.path.dirname(output_record_path), exist_ok=True)
    writer = TFRecordWriter(output_record_path)
    try:
        for filename, rows in grouped.items():
            image_path = os.path.join(split_dir, filename)
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image in CSV not found on disk: {image_path}")
            example = create_example(image_path, rows, class_to_id)
            writer.write(example)
    finally:
        writer.close()

    return len(grouped)


def main():
    parser = argparse.ArgumentParser(description="Convert Roboflow TensorFlow CSV exports to TFRecord files")
    parser.add_argument("--dataset_root", default=".", help="Path containing train/valid/test folders")
    parser.add_argument("--label_map", default="label_map.pbtxt", help="Path to label_map.pbtxt")
    parser.add_argument("--output_dir", default="tfrecord", help="Directory to write *.record files")
    args = parser.parse_args()

    dataset_root = os.path.abspath(args.dataset_root)
    label_map_path = args.label_map
    if not os.path.isabs(label_map_path):
        label_map_path = os.path.join(dataset_root, label_map_path)

    class_to_id = parse_label_map(label_map_path)

    splits = ["train", "valid", "test"]
    for split in splits:
        split_dir = os.path.join(dataset_root, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Missing split directory: {split_dir}")

        output_record = os.path.join(dataset_root, args.output_dir, f"{split}.record")
        count = convert_split(split_dir, output_record, class_to_id)
        print(f"Wrote {output_record} ({count} images)")


if __name__ == "__main__":
    main()