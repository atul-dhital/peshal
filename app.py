# Team Members_NP069688_NP069603_NP069611_NP069845_NP069617
"""
Flask web app for uploading classroom videos and detecting student behaviors
(Raise Hand, Sleep, Gossip/Whispering).
"""
import os
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, jsonify

# ---------------------------------------------------------------------------
# Constants (must match the classifier labels and training preprocessing)
# ---------------------------------------------------------------------------
DEFAULT_LABELS = ["Raise", "sleep", "whispering"]
CLASS_THRESHOLDS = {"raise": 0.30, "sleep": 0.30, "whispering": 0.45}
CLASS_BIAS = {"raise": 1.60, "sleep": 1.25, "whispering": 0.80}

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = BASE_DIR / "local_artifacts" / "student_behavior_int8.tflite"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB

# ---------------------------------------------------------------------------
# Model loading helpers (same logic as the CLI script)
# ---------------------------------------------------------------------------

def load_interpreter(model_path: str):
    try:
        from tflite_runtime.interpreter import Interpreter
        interpreter = Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        return interpreter
    except Exception:
        pass
    import tensorflow as tf
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter


def load_haar(cascade_name: str):
    if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
        path = str(Path(cv2.data.haarcascades) / cascade_name)
        det = cv2.CascadeClassifier(path)
        if not det.empty():
            return det
    return None


def preprocess(frame_bgr, input_shape, input_dtype):
    _, h, w, _ = input_shape
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    if input_dtype == np.float32:
        x = resized.astype(np.float32)
        x = (x / 127.5) - 1.0
    else:
        x = resized.astype(input_dtype)
    return np.expand_dims(x, axis=0)


def dequantize(output_data, output_details):
    scale, zp = output_details.get("quantization", (0.0, 0))
    if scale and scale > 0:
        return scale * (output_data.astype(np.float32) - zp)
    return output_data.astype(np.float32)


def classify_crop(crop_bgr, interpreter, in_det, out_det, labels, class_bias):
    tensor = preprocess(crop_bgr, in_det["shape"], in_det["dtype"])
    interpreter.set_tensor(in_det["index"], tensor)
    interpreter.invoke()
    raw = np.squeeze(interpreter.get_tensor(out_det["index"]))
    probs = dequantize(raw, out_det)
    probs = np.maximum(probs, 1e-8)
    adj = probs.astype(np.float32).copy()
    for i, lab in enumerate(labels):
        adj[i] *= float(class_bias.get(lab.lower(), 1.0))
    s = float(np.sum(adj))
    if s > 0:
        probs = adj / s
    return probs


# ---------------------------------------------------------------------------
# Video processing
# ---------------------------------------------------------------------------

def process_video(video_path: str):
    """Run detection on every frame, produce annotated video + summary counts."""
    interpreter = load_interpreter(str(MODEL_PATH))
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    labels = list(DEFAULT_LABELS)

    face_det = load_haar("haarcascade_frontalface_default.xml")
    upper_det = load_haar("haarcascade_upperbody.xml")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, {"error": "Cannot open video"}

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_name = f"result_{uuid.uuid4().hex[:8]}.mp4"
    out_path = OUTPUT_DIR / out_name
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    counts = {"raise": 0, "sleep": 0, "whispering": 0, "normal": 0}
    frame_idx = 0
    tracks = {}
    next_tid = 1

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        display = frame.copy()
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

        regions = []
        if upper_det is not None:
            for (x, y, bw, bh) in upper_det.detectMultiScale(gray, 1.04, 2, minSize=(45, 45)):
                regions.append((x, y, bw, bh, "upperbody"))
        if face_det is not None:
            for (x, y, bw, bh) in face_det.detectMultiScale(gray, 1.06, 3, minSize=(28, 28)):
                regions.append((x, y, bw, bh, "face"))

        # Simple NMS by IoU
        regions = sorted(regions, key=lambda r: r[2] * r[3], reverse=True)
        kept = []
        for r in regions:
            dup = False
            for k in kept:
                if _iou(r[:4], k[:4]) > 0.45:
                    dup = True
                    break
            if not dup:
                kept.append(r)
        regions = kept[:8]

        for tid in tracks:
            tracks[tid]["seen"] = False

        used = set()
        for x, y, bw, bh, kind in regions:
            cx_det = x + bw // 2
            # Expand crop based on detection type
            if kind == "upperbody":
                top = y - int(0.15 * bh)
                bot = y + int(1.45 * bh)
                half = int(0.70 * bw)
            else:
                top = y - int(0.6 * bh)
                bot = y + int(4.2 * bh)
                half = int(1.8 * bw)
            x1 = max(0, cx_det - half)
            y1 = max(0, top)
            x2 = min(w, cx_det + half)
            y2 = min(h, bot)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            probs = classify_crop(crop, interpreter, in_det, out_det, labels, CLASS_BIAS)
            box = (x1, y1, x2 - x1, y2 - y1)

            # Simple tracking by nearest center
            bcx, bcy = x1 + (x2 - x1) / 2, y1 + (y2 - y1) / 2
            best_tid = -1
            best_d = 140.0
            for tid, tr in tracks.items():
                if tid in used:
                    continue
                tx, ty = tr["cx"], tr["cy"]
                d = ((bcx - tx) ** 2 + (bcy - ty) ** 2) ** 0.5
                if d < best_d:
                    best_d = d
                    best_tid = tid

            if best_tid < 0:
                best_tid = next_tid
                next_tid += 1
                tracks[best_tid] = {"cx": bcx, "cy": bcy, "probs": probs, "label": "normal", "streak": 0, "missed": 0, "seen": True}
            else:
                tr = tracks[best_tid]
                tr["probs"] = 0.75 * tr["probs"] + 0.25 * probs
                tr["cx"] = 0.8 * tr["cx"] + 0.2 * bcx
                tr["cy"] = 0.8 * tr["cy"] + 0.2 * bcy
                tr["seen"] = True
                tr["missed"] = 0
            used.add(best_tid)

            sm = tracks[best_tid]["probs"]
            idx = int(np.argmax(sm))
            pred_label = labels[idx].lower()
            pred_conf = float(sm[idx])
            threshold = CLASS_THRESHOLDS.get(pred_label, 0.30)
            status = pred_label if pred_conf >= threshold else "normal"

            # Streak filter for stability
            tr = tracks[best_tid]
            if status != "normal":
                if tr["label"] == status:
                    tr["streak"] += 1
                else:
                    tr["label"] = status
                    tr["streak"] = 1
            else:
                tr["label"] = "normal"
                tr["streak"] = 0

            min_streak = 2 if status == "raise" else 4
            stable = tr["label"] if tr["streak"] >= min_streak else "normal"
            counts[stable] += 1

            # Draw on frame
            color, disp = _label_style(stable)
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            text = f"{disp} {pred_conf:.0%}"
            ty_text = max(0, y1 - 10)
            cv2.putText(display, text, (x1 + 4, ty_text), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

        # Clean stale tracks
        for tid in list(tracks):
            if not tracks[tid].get("seen"):
                tracks[tid]["missed"] += 1
            if tracks[tid]["missed"] > 8:
                del tracks[tid]

        # Status bar
        cv2.rectangle(display, (0, h - 40), (w, h), (20, 20, 20), -1)
        bar = f"Raise: {counts['raise']}  |  Sleep: {counts['sleep']}  |  Gossip: {counts['whispering']}  |  Frame: {frame_idx}/{total_frames}"
        cv2.putText(display, bar, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

        writer.write(display)

    cap.release()
    writer.release()

    # Convert to browser-playable H.264 if ffmpeg is available
    h264_name = out_name.replace(".mp4", "_h264.mp4")
    h264_path = OUTPUT_DIR / h264_name
    try:
        import subprocess
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(out_path), "-vcodec", "libx264", "-acodec", "aac", str(h264_path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        os.remove(str(out_path))
        out_name = h264_name
    except Exception:
        # ffmpeg not available, serve the mp4v file as-is
        pass

    summary = {
        "total_frames": frame_idx,
        "raise_hand": counts["raise"],
        "sleep": counts["sleep"],
        "gossip": counts["whispering"],
        "normal": counts["normal"],
        "output_video": out_name,
    }
    return out_name, summary


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    return inter / max(1, aw * ah + bw * bh - inter)


def _label_style(status):
    if status == "raise":
        return (0, 255, 255), "Raise Hand"
    elif status == "sleep":
        return (255, 0, 255), "Sleep"
    elif status == "whispering":
        return (255, 180, 0), "Gossip"
    return (120, 120, 120), "Normal"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "video" not in request.files:
        return redirect(url_for("index"))
    file = request.files["video"]
    if file.filename == "":
        return redirect(url_for("index"))

    ext = Path(file.filename).suffix or ".mp4"
    save_name = f"{uuid.uuid4().hex[:12]}{ext}"
    save_path = UPLOAD_DIR / save_name
    file.save(str(save_path))

    out_name, summary = process_video(str(save_path))

    return render_template("result.html", summary=summary, video_file=out_name)


@app.route("/outputs/<path:filename>")
def serve_output(filename):
    return send_from_directory(str(OUTPUT_DIR), filename)


@app.route("/api/process", methods=["POST"])
def api_process():
    """JSON API endpoint for programmatic access."""
    if "video" not in request.files:
        return jsonify({"error": "No video file provided"}), 400
    file = request.files["video"]
    ext = Path(file.filename).suffix or ".mp4"
    save_name = f"{uuid.uuid4().hex[:12]}{ext}"
    save_path = UPLOAD_DIR / save_name
    file.save(str(save_path))
    out_name, summary = process_video(str(save_path))
    return jsonify(summary)


if __name__ == "__main__":
    print(f"Model: {MODEL_PATH}")
    print(f"Uploads: {UPLOAD_DIR}")
    print(f"Outputs: {OUTPUT_DIR}")
    app.run(host="0.0.0.0", port=5000, debug=True)
