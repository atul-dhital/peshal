import argparse
import os
from collections import deque

import cv2
import numpy as np


def load_interpreter(model_path, prefer_edgetpu=True):
    if prefer_edgetpu:
        try:
            from pycoral.utils.edgetpu import make_interpreter

            interpreter = make_interpreter(model_path)
            interpreter.allocate_tensors()
            return interpreter, "edgetpu"
        except Exception:
            pass

    try:
        import tflite_runtime.interpreter as tflite

        interpreter = tflite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        return interpreter, "cpu"
    except Exception as e:
        raise RuntimeError(f"Failed to load model {model_path}: {e}")


def load_labels(path):
    labels = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            t = line.strip()
            if t:
                labels.append(t)
    return labels


def set_input_tensor(interpreter, image):
    info = interpreter.get_input_details()[0]
    idx = info["index"]
    dtype = info["dtype"]
    q_scale, q_zero = info.get("quantization", (0.0, 0))

    x = np.expand_dims(image, axis=0).astype(np.float32)

    if dtype == np.float32:
        x = x / 255.0
        interpreter.set_tensor(idx, x.astype(np.float32))
        return

    if q_scale and q_scale > 0:
        x = x / q_scale + q_zero

    if dtype == np.uint8:
        x = np.clip(np.rint(x), 0, 255).astype(np.uint8)
    elif dtype == np.int8:
        x = np.clip(np.rint(x), -128, 127).astype(np.int8)
    else:
        x = x.astype(dtype)

    interpreter.set_tensor(idx, x)


def get_output_probs(interpreter):
    info = interpreter.get_output_details()[0]
    out = interpreter.get_tensor(info["index"])  # shape [1, num_classes]
    out = out.reshape(-1)

    dtype = info["dtype"]
    q_scale, q_zero = info.get("quantization", (0.0, 0))
    if dtype in (np.uint8, np.int8) and q_scale and q_scale > 0:
        out = (out.astype(np.float32) - q_zero) * q_scale
    else:
        out = out.astype(np.float32)

    return out


class FaceTrack:
    _counter = 0

    def __init__(self, cx, cy, smooth_n=8):
        FaceTrack._counter += 1
        self.id = FaceTrack._counter
        self.cx = cx
        self.cy = cy
        self.frames_seen = 0
        self.attentive = 0
        self.inattentive = 0
        self.scores = deque(maxlen=smooth_n)

    def distance(self, cx, cy):
        return ((self.cx - cx) ** 2 + (self.cy - cy) ** 2) ** 0.5

    def update_center(self, cx, cy):
        alpha = 0.2
        self.cx = alpha * cx + (1.0 - alpha) * self.cx
        self.cy = alpha * cy + (1.0 - alpha) * self.cy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--face_model", type=str, default="models/face_detector_edgetpu.tflite")
    parser.add_argument("--behavior_model", type=str, default="models/student_behavior_int8.tflite")
    parser.add_argument("--labels", type=str, default="models/labels.txt")
    parser.add_argument("--face_threshold", type=float, default=0.05)
    parser.add_argument("--match_dist", type=float, default=120.0)
    parser.add_argument("--smooth_n", type=int, default=8)
    args = parser.parse_args()

    if not os.path.exists(args.video):
        raise FileNotFoundError(f"Video not found: {args.video}")
    if not os.path.exists(args.face_model):
        raise FileNotFoundError(f"Face model not found: {args.face_model}")
    if not os.path.exists(args.behavior_model):
        raise FileNotFoundError(f"Behavior model not found: {args.behavior_model}")
    if not os.path.exists(args.labels):
        raise FileNotFoundError(f"Labels file not found: {args.labels}")

    labels = load_labels(args.labels)
    attentive_label = "Raise"

    face_interpreter, face_mode = load_interpreter(args.face_model, prefer_edgetpu=True)
    cls_interpreter, cls_mode = load_interpreter(args.behavior_model, prefer_edgetpu=True)
    print(f"Face detector loaded ({face_mode})")
    print(f"Behavior model loaded ({cls_mode})")
    print(f"Classes: {labels}")

    face_input = face_interpreter.get_input_details()[0]
    face_output = face_interpreter.get_output_details()
    face_h = int(face_input["shape"][1])
    face_w = int(face_input["shape"][2])
    face_dtype = face_input["dtype"]

    cls_input = cls_interpreter.get_input_details()[0]
    cls_h = int(cls_input["shape"][1])
    cls_w = int(cls_input["shape"][2])

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video")

    tracks = []

    def get_track(cx, cy):
        best = None
        best_d = args.match_dist
        for t in tracks:
            d = t.distance(cx, cy)
            if d < best_d:
                best = t
                best_d = d
        if best is None:
            best = FaceTrack(cx, cy, smooth_n=args.smooth_n)
            tracks.append(best)
        return best

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]

        det_in = cv2.resize(frame, (face_w, face_h))
        det_in = cv2.cvtColor(det_in, cv2.COLOR_BGR2RGB)
        det_in = np.expand_dims(det_in, axis=0).astype(face_dtype)
        if face_dtype != np.uint8:
            det_in = (det_in / 255.0).astype(np.float32)

        face_interpreter.set_tensor(face_input["index"], det_in)
        face_interpreter.invoke()

        boxes = face_interpreter.get_tensor(face_output[0]["index"]).reshape(-1, 4)
        scores = face_interpreter.get_tensor(face_output[2]["index"]).reshape(-1)

        for i in range(len(scores)):
            score = float(scores[i])
            if score < args.face_threshold:
                continue

            ymin = int(np.clip(float(boxes[i][0]), 0.0, 1.0) * h)
            xmin = int(np.clip(float(boxes[i][1]), 0.0, 1.0) * w)
            ymax = int(np.clip(float(boxes[i][2]), 0.0, 1.0) * h)
            xmax = int(np.clip(float(boxes[i][3]), 0.0, 1.0) * w)

            bw = xmax - xmin
            bh = ymax - ymin
            if bw < 10 or bh < 10:
                continue

            crop = frame[ymin:ymax, xmin:xmax]
            if crop.size < 100:
                continue

            crop_rgb = cv2.cvtColor(cv2.resize(crop, (cls_w, cls_h)), cv2.COLOR_BGR2RGB)
            set_input_tensor(cls_interpreter, crop_rgb)
            cls_interpreter.invoke()

            probs = get_output_probs(cls_interpreter)
            if len(probs) != len(labels):
                continue

            pred_idx = int(np.argmax(probs))
            pred_label = labels[pred_idx]
            pred_conf = float(np.max(probs))

            cx = (xmin + xmax) / 2.0
            cy = (ymin + ymax) / 2.0
            track = get_track(cx, cy)
            track.update_center(cx, cy)
            track.frames_seen += 1

            attentive_score = 1.0 if pred_label == attentive_label else 0.0
            track.scores.append(attentive_score)
            smoothed = float(np.mean(track.scores))

            if smoothed >= 0.5:
                display_label = "ATTENTIVE"
                color = (0, 220, 0)
                track.attentive += 1
            else:
                display_label = "INATTENTIVE"
                color = (0, 0, 220)
                track.inattentive += 1

            pct = int(max(5, min(95, smoothed * 100)))
            overlay = f"{display_label} {pct}% | {pred_label} {pred_conf:.2f}"

            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
            ty = ymin - 10 if ymin > 30 else ymax + 25
            cv2.putText(frame, overlay, (xmin, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        valid_tracks = [t for t in tracks if t.frames_seen >= 3]
        total_faces = len(valid_tracks)
        attentive_faces = sum(1 for t in valid_tracks if t.attentive >= t.inattentive)
        inattentive_faces = total_faces - attentive_faces
        attn_rate = 100.0 * attentive_faces / total_faces if total_faces else 0.0

        panel_y = h - 80
        cv2.rectangle(frame, (0, panel_y), (w, h), (15, 15, 15), -1)
        cv2.putText(
            frame,
            f"ATTENTION: {attn_rate:.1f}%",
            (15, panel_y + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"Faces: {total_faces}  Attentive: {attentive_faces}  Inattentive: {inattentive_faces}",
            (15, panel_y + 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        cv2.imshow("Student Attention - Dataset Model", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    valid_tracks = [t for t in tracks if t.frames_seen >= 3]
    total_faces = len(valid_tracks)
    attentive_faces = sum(1 for t in valid_tracks if t.attentive >= t.inattentive)
    inattentive_faces = total_faces - attentive_faces

    print("\n" + "=" * 42)
    print("STUDENT ATTENTION REPORT")
    print("=" * 42)
    print(f"Faces Detected   : {total_faces}")
    print(f"Attentive        : {attentive_faces}")
    print(f"Inattentive      : {inattentive_faces}")
    if total_faces > 0:
        print(f"Attention Rate   : {100.0 * attentive_faces / total_faces:.1f}%")
        print(f"Inattention Rate : {100.0 * inattentive_faces / total_faces:.1f}%")
    print("=" * 42)


if __name__ == "__main__":
    main()
