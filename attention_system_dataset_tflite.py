# Team Members_NP069688_NP069603_NP069611_NP069845_NP069617
import argparse
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import time
from typing import Dict, List, Sequence, Tuple
import webbrowser

import cv2
import numpy as np

DEFAULT_LABELS = ["Raise", "sleep", "whispering"]
CLASS_THRESHOLDS = {
    "raise": 0.30,
    "sleep": 0.30,
    "whispering": 0.45,
}
CLASS_BIAS = {
    "raise": 1.60,
    "sleep": 1.25,
    "whispering": 0.80,
}


def load_labels(label_path: str | None) -> List[str]:
    if not label_path:
        return list(DEFAULT_LABELS)

    path = Path(label_path)
    if not path.exists():
        print(f"Labels file not found, using defaults: {label_path}")
        return list(DEFAULT_LABELS)

    labels = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if labels:
        return labels

    print(f"Labels file was empty, using defaults: {label_path}")
    return list(DEFAULT_LABELS)


def load_haar_detector(cascade_name: str, friendly_name: str, required: bool = True):
    candidate_paths = []

    # Newer OpenCV Python wheels expose this path, but Coral/Mendel builds may not.
    if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
        candidate_paths.append(str(Path(cv2.data.haarcascades) / cascade_name))

    # Try common Linux install paths used by distro OpenCV packages.
    candidate_paths.extend(
        [
            f"/usr/share/opencv4/haarcascades/{cascade_name}",
            f"/usr/local/share/opencv4/haarcascades/{cascade_name}",
            f"/usr/share/opencv/haarcascades/{cascade_name}",
        ]
    )

    # Try alongside the cv2 package location.
    if hasattr(cv2, "__file__") and cv2.__file__:
        cv2_dir = Path(cv2.__file__).resolve().parent
        candidate_paths.append(str(cv2_dir / "data" / cascade_name))

    for cascade_path in candidate_paths:
        detector = cv2.CascadeClassifier(cascade_path)
        if not detector.empty():
            print(f"Loaded {friendly_name} detector: {cascade_path}")
            return detector

    if required:
        raise RuntimeError(
            f"Could not load {cascade_name}. "
            "Install OpenCV data files, e.g. on Debian/Mendel: sudo apt-get install opencv-data"
        )

    print(f"{friendly_name} detector not found ({cascade_name}), will use fallback.")
    return None


def load_face_detector() -> cv2.CascadeClassifier:
    return load_haar_detector("haarcascade_frontalface_default.xml", "face", required=True)


def load_upperbody_detector():
    return load_haar_detector("haarcascade_upperbody.xml", "upperbody", required=False)


def load_fullbody_detector():
    return load_haar_detector("haarcascade_fullbody.xml", "fullbody", required=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run classroom action classifier on camera frames.")
    parser.add_argument(
        "--model",
        default=None,
        help="Path to TFLite model.",
    )
    parser.add_argument(
        "--behavior_model",
        default=None,
        help="Compatibility alias for --model used by deployment scripts.",
    )
    parser.add_argument(
        "--face_model",
        default=None,
        help="Compatibility-only argument kept for existing deployment scripts.",
    )
    parser.add_argument(
        "--labels",
        default=None,
        help="Optional labels file. Defaults to built-in labels when omitted.",
    )
    parser.add_argument("--video", type=str, default=None, help="Path to a video file.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0).")
    parser.add_argument("--threshold", type=float, default=0.30, help="Default confidence threshold.")
    parser.add_argument(
        "--face-threshold",
        type=float,
        default=0.05,
        help="Compatibility-only argument kept for existing deployment scripts.",
    )
    parser.add_argument("--raise-threshold", type=float, default=0.30, help="Threshold for Raise class.")
    parser.add_argument("--sleep-threshold", type=float, default=0.30, help="Threshold for Sleep class.")
    parser.add_argument("--gossip-threshold", type=float, default=0.45, help="Threshold for Gossip class.")
    parser.add_argument("--raise-bias", type=float, default=1.60, help="Score multiplier for Raise class.")
    parser.add_argument("--sleep-bias", type=float, default=1.25, help="Score multiplier for Sleep class.")
    parser.add_argument("--gossip-bias", type=float, default=0.80, help="Score multiplier for Gossip class.")
    parser.add_argument("--show-all-scores", action="store_true", help="Print all class scores for debugging.")
    parser.add_argument(
        "--detector",
        choices=["upperbody", "face"],
        default="upperbody",
        help="Detection mode: upperbody (recommended) or face.",
    )
    parser.add_argument("--top-k", type=int, default=1, help="How many top classes to show.")
    parser.add_argument("--max-people", type=int, default=8, help="Maximum number of people boxes to process.")
    parser.add_argument("--smooth-alpha", type=float, default=0.25, help="Smoothing factor for per-person class scores.")
    parser.add_argument("--min-streak", type=int, default=4, help="Frames required before showing a non-normal class.")
    parser.add_argument("--track-distance", type=float, default=140.0, help="Max center distance for matching tracks.")
    parser.add_argument("--max-missed", type=int, default=8, help="Track lifetime in missed frames.")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV window (headless mode).")
    parser.add_argument("--no-save-video", action="store_true", help="Disable automatic output video saving.")
    parser.add_argument(
        "--output-video",
        type=str,
        default=None,
        help="Optional explicit path for the saved output video.",
    )
    parser.add_argument(
        "--no-open-chrome",
        action="store_true",
        help="Do not auto-open the output video in Chrome while processing.",
    )
    return parser.parse_args()


def build_output_video_path() -> Path:
    output_dir = Path(__file__).resolve().parent / "videos"
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_dir / f"student_assistance_{ts}.mp4"


def open_video_in_chrome(video_path: Path) -> bool:
    file_uri = video_path.resolve().as_uri()
    chrome_candidates = [
        "chrome",
        "chrome.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]

    for candidate in chrome_candidates:
        cmd = candidate
        if not ("\\" in candidate or "/" in candidate):
            found = shutil.which(candidate)
            if not found:
                continue
            cmd = found
        try:
            subprocess.Popen([cmd, file_uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"Opened output in Chrome: {file_uri}")
            return True
        except Exception:
            continue

    try:
        webbrowser.open(file_uri)
        print(f"Opened output in default browser: {file_uri}")
        return True
    except Exception as e:
        print(f"Could not open output video in browser: {e}")
        return False


def load_interpreter(model_path: str):
    # Prefer Edge TPU delegate when available, fallback to CPU interpreter.
    try:
        from pycoral.utils.edgetpu import make_interpreter

        interpreter = make_interpreter(model_path)
        interpreter.allocate_tensors()
        print("Loaded interpreter with Edge TPU delegate.")
        return interpreter
    except Exception as e:
        print(f"Edge TPU load failed, falling back to CPU: {e}")

    try:
        from tflite_runtime.interpreter import Interpreter

        interpreter = Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        print("Loaded tflite_runtime CPU interpreter.")
        return interpreter
    except Exception:
        import tensorflow as tf

        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        print("Loaded TensorFlow Lite CPU interpreter.")
        return interpreter


def preprocess(
    frame_bgr: np.ndarray,
    input_shape: Sequence[int],
    input_dtype: np.dtype,
) -> np.ndarray:
    # Expected shape: [1, height, width, 3]
    _, h, w, _ = input_shape
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)

    if input_dtype == np.float32:
        # Match MobileNetV2 preprocess_input used in training.
        x = resized.astype(np.float32)
        x = (x / 127.5) - 1.0
    else:
        x = resized.astype(input_dtype)

    return np.expand_dims(x, axis=0)


def dequantize_output(output_data: np.ndarray, output_details: dict) -> np.ndarray:
    scale, zero_point = output_details.get("quantization", (0.0, 0))
    if scale and scale > 0:
        return scale * (output_data.astype(np.float32) - zero_point)
    return output_data.astype(np.float32)


def get_top_predictions(
    probs: np.ndarray,
    labels: List[str],
    top_k: int,
) -> List[Tuple[str, float]]:
    top_k = max(1, min(top_k, probs.shape[0]))
    idxs = np.argsort(probs)[-top_k:][::-1]
    results: List[Tuple[str, float]] = []
    for idx in idxs:
        label = labels[idx] if idx < len(labels) else f"class_{idx}"
        results.append((label, float(probs[idx])))
    return results


def classify_crop(
    crop_bgr: np.ndarray,
    interpreter,
    input_details: dict,
    output_details: dict,
    labels: List[str],
    top_k: int,
    class_bias: dict,
) -> np.ndarray:
    del top_k
    input_tensor = preprocess(crop_bgr, input_details["shape"], input_details["dtype"])
    interpreter.set_tensor(input_details["index"], input_tensor)
    interpreter.invoke()

    output_data = interpreter.get_tensor(output_details["index"])
    output_data = np.squeeze(output_data)
    probs = dequantize_output(output_data, output_details)
    probs = np.maximum(probs, 1e-8)

    # Rebalance model outputs to counter training-set class skew.
    adj = probs.astype(np.float32).copy()
    for i, label in enumerate(labels):
        adj[i] *= float(class_bias.get(label.lower(), 1.0))
    adj_sum = float(np.sum(adj))
    if adj_sum > 0:
        probs = adj / adj_sum

    return probs


def draw_label_box(frame: np.ndarray, box: Tuple[int, int, int, int], label: str, score: float) -> None:
    x, y, w, h = box
    normalized = label.lower()
    if normalized == "raise":
        color = (0, 255, 255)
        display_label = "Raise Hand"
    elif normalized == "sleep":
        color = (255, 0, 255)
        display_label = "Sleep"
    elif normalized == "whispering":
        color = (255, 180, 0)
        display_label = "Gossip"
    else:
        color = (180, 180, 180)
        display_label = "Normal"

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    text = f"{display_label} {score:.0%}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    text_y = max(0, y - 10)
    bg_top = max(0, text_y - text_h - baseline)
    bg_bottom = text_y + baseline
    cv2.rectangle(frame, (x, bg_top), (x + text_w + 8, bg_bottom), color, -1)
    cv2.putText(frame, text, (x + 4, text_y), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)


def action_crop_from_box(
    frame: np.ndarray,
    box: Tuple[int, int, int, int],
    source_kind: str,
) -> Tuple[int, int, int, int]:
    x, y, w, h = box

    if source_kind == "upperbody":
        cx = x + (w // 2)
        top = y - int(0.15 * h)
        bottom = y + int(1.45 * h)
        half_w = int(0.70 * w)
    elif source_kind == "fullbody":
        # Full-body detection helps when students are facing away from the camera.
        cx = x + (w // 2)
        top = y - int(0.10 * h)
        bottom = y + int(1.10 * h)
        half_w = int(0.90 * w)
    else:
        # Face fallback: expand face box to include shoulders and hands.
        cx = x + (w // 2)
        top = y - int(0.6 * h)
        bottom = y + int(4.2 * h)
        half_w = int(1.8 * w)

    x1 = max(0, cx - half_w)
    y1 = max(0, top)
    x2 = min(frame.shape[1], cx + half_w)
    y2 = min(frame.shape[0], bottom)
    return x1, y1, x2 - x1, y2 - y1


def box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area_a = aw * ah
    area_b = bw * bh
    union = max(1, area_a + area_b - inter_area)
    return inter_area / union


def merge_regions(
    regions: List[Tuple[int, int, int, int, str]],
    iou_threshold: float = 0.45,
) -> List[Tuple[int, int, int, int, str]]:
    # Keep larger regions first, then discard near-duplicates.
    ordered = sorted(regions, key=lambda r: r[2] * r[3], reverse=True)
    kept: List[Tuple[int, int, int, int, str]] = []
    for region in ordered:
        box = (region[0], region[1], region[2], region[3])
        duplicate = False
        for k in kept:
            k_box = (k[0], k[1], k[2], k[3])
            if box_iou(box, k_box) >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(region)
    return kept


def box_center(box: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x, y, w, h = box
    return x + (w / 2.0), y + (h / 2.0)


def find_best_track(
    box: Tuple[int, int, int, int],
    tracks: Dict[int, dict],
    used_track_ids: set,
    max_distance: float,
) -> int:
    cx, cy = box_center(box)
    best_id = -1
    best_dist = max_distance

    for tid, track in tracks.items():
        if tid in used_track_ids:
            continue
        tx, ty = box_center(track["box"])
        dist = ((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5
        if dist < best_dist:
            best_dist = dist
            best_id = tid

    return best_id


def apply_class_threshold(
    best_label: str,
    best_score: float,
    default_threshold: float,
    class_thresholds: dict,
) -> str:
    threshold = class_thresholds.get(best_label.lower(), default_threshold)
    if best_score >= threshold:
        return best_label
    return "normal"


def choose_status(
    top_preds: List[Tuple[str, float]],
    default_threshold: float,
    class_thresholds: dict,
) -> Tuple[str, str, float]:
    best_label, best_score = top_preds[0]

    # If whispering barely wins, allow Raise/Sleep to be selected when close.
    if best_label.lower() == "whispering" and len(top_preds) > 1:
        alt_label, alt_score = top_preds[1]
        if alt_label.lower() in {"raise", "sleep"} and (best_score - alt_score) <= 0.12:
            alt_threshold = class_thresholds.get(alt_label.lower(), default_threshold)
            if alt_score >= max(0.20, alt_threshold - 0.05):
                best_label, best_score = alt_label, alt_score

    status = apply_class_threshold(best_label, best_score, default_threshold, class_thresholds)
    return status, best_label, best_score


def assign_rows(track_entries: List[dict], row_count: int = 3) -> Dict[int, int]:
    """Assign each visible track to an approximate classroom row using y-center ordering."""
    if not track_entries:
        return {}

    ordered = sorted(track_entries, key=lambda e: e["center"][1])
    total = len(ordered)
    rows: Dict[int, int] = {}

    for idx, entry in enumerate(ordered):
        # Split detections into equally sized row bands from top to bottom.
        row = int((idx * row_count) / max(1, total)) + 1
        row = min(max(row, 1), row_count)
        rows[entry["track_id"]] = row

    return rows


def select_allowed_ids_by_row(
    track_entries: List[dict],
    row_map: Dict[int, int],
    row_index: int,
    limit: int = 2,
) -> set:
    row_people = [e for e in track_entries if row_map.get(e["track_id"], 0) == row_index]
    row_people = sorted(row_people, key=lambda e: e["center"][0])
    return {e["track_id"] for e in row_people[: max(0, limit)]}


def enforce_spatial_policy(
    track_id: int,
    status: str,
    best_label: str,
    best_score: float,
    top_preds: List[Tuple[str, float]],
    sleep_ids: set,
    gossip_ids: set,
    class_thresholds: dict,
) -> str:
    # Allow all detected behaviors regardless of spatial position.
    return status


def required_streak_for_status(status: str, default_min_streak: int) -> int:
    # Raise-hand is brief in real classrooms, so confirm it faster.
    if status.lower() == "raise":
        return max(1, default_min_streak - 2)
    return default_min_streak


def main() -> None:
    args = parse_args()
    model_path = args.model or args.behavior_model or "local_artifacts/student_behavior_int8.tflite"
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if args.video and not Path(args.video).exists():
        raise FileNotFoundError(f"Video not found: {args.video}")
    labels = load_labels(args.labels)
    class_thresholds = dict(CLASS_THRESHOLDS)
    class_thresholds["raise"] = args.raise_threshold
    class_thresholds["sleep"] = args.sleep_threshold
    class_thresholds["whispering"] = args.gossip_threshold
    class_bias = dict(CLASS_BIAS)
    class_bias["raise"] = args.raise_bias
    class_bias["sleep"] = args.sleep_bias
    class_bias["whispering"] = args.gossip_bias

    interpreter = load_interpreter(model_path)
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    face_detector = load_face_detector()
    upperbody_detector = load_upperbody_detector() if args.detector == "upperbody" else None
    fullbody_detector = load_fullbody_detector() if args.detector == "upperbody" else None

    if args.video:
        cap = cv2.VideoCapture(args.video)
        print(f"Input video: {Path(args.video).resolve()}")
    else:
        cap = cv2.VideoCapture(args.camera)
        print(f"Input camera index: {args.camera}")
    if not cap.isOpened():
        source = args.video if args.video else f"camera index {args.camera}"
        raise RuntimeError(f"Could not open {source}")

    last_print = 0.0
    print("Running inference. Press 'q' to exit.")
    tracks: Dict[int, dict] = {}
    next_track_id = 1
    video_writer = None
    output_video_path: Path | None = None
    browser_opened = False

    window_name = "Student Assistance"
    if not args.no_display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame read failed, stopping.")
                break

            if (not args.no_save_video) and video_writer is None:
                output_video_path = Path(args.output_video).expanduser().resolve() if args.output_video else build_output_video_path()
                output_video_path.parent.mkdir(parents=True, exist_ok=True)
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not fps or fps <= 1 or fps > 120:
                    fps = 20.0
                frame_h, frame_w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video_writer = cv2.VideoWriter(str(output_video_path), fourcc, float(fps), (frame_w, frame_h))
                if video_writer.isOpened():
                    print(f"Saving output video to: {output_video_path}")
                    if (not args.no_open_chrome) and (not browser_opened):
                        browser_opened = open_video_in_chrome(output_video_path)
                else:
                    print("Could not initialize output video writer; continuing without saving.")
                    video_writer = None
                    output_video_path = None

            display_frame = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)

            regions: List[Tuple[int, int, int, int, str]] = []

            if args.detector == "upperbody" and upperbody_detector is not None:
                upperbodies = upperbody_detector.detectMultiScale(
                    gray,
                    scaleFactor=1.04,
                    minNeighbors=2,
                    minSize=(45, 45),
                )
                for x, y, w, h in upperbodies:
                    regions.append((x, y, w, h, "upperbody"))

            if args.detector == "upperbody" and fullbody_detector is not None:
                fullbodies = fullbody_detector.detectMultiScale(
                    gray,
                    scaleFactor=1.04,
                    minNeighbors=2,
                    minSize=(45, 90),
                )
                for x, y, w, h in fullbodies:
                    regions.append((x, y, w, h, "fullbody"))

            faces = face_detector.detectMultiScale(
                gray,
                scaleFactor=1.06,
                minNeighbors=3,
                minSize=(28, 28),
            )
            for x, y, w, h in faces:
                regions.append((x, y, w, h, "face"))

            regions = merge_regions(regions)
            regions = sorted(regions, key=lambda r: r[2] * r[3], reverse=True)[: max(1, args.max_people)]

            for tid in list(tracks.keys()):
                tracks[tid]["seen"] = False

            detections = []
            status = "normal"
            if len(regions) == 0 and not args.no_display:
                cv2.putText(
                    display_frame,
                    "No person region detected",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 200, 255),
                    2,
                )

            used_track_ids = set()
            frame_entries: List[dict] = []
            for x, y, w, h, source_kind in regions:
                x1, y1, bw, bh = action_crop_from_box(frame, (x, y, w, h), source_kind)
                x2 = x1 + bw
                y2 = y1 + bh
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                probs = classify_crop(
                    crop,
                    interpreter,
                    input_details,
                    output_details,
                    labels,
                    max(args.top_k, 3),
                    class_bias,
                )

                box = (x1, y1, x2 - x1, y2 - y1)
                track_id = find_best_track(box, tracks, used_track_ids, args.track_distance)
                if track_id < 0:
                    track_id = next_track_id
                    next_track_id += 1
                    tracks[track_id] = {
                        "box": box,
                        "probs": probs,
                        "label": "normal",
                        "streak": 0,
                        "missed": 0,
                        "seen": True,
                    }
                else:
                    tracks[track_id]["box"] = box
                    tracks[track_id]["probs"] = (1.0 - args.smooth_alpha) * tracks[track_id]["probs"] + args.smooth_alpha * probs
                    tracks[track_id]["seen"] = True
                    tracks[track_id]["missed"] = 0

                used_track_ids.add(track_id)

                top_preds = get_top_predictions(tracks[track_id]["probs"], labels, max(args.top_k, 3))
                status, best_label, best_score = choose_status(top_preds, args.threshold, class_thresholds)

                frame_entries.append(
                    {
                        "track_id": track_id,
                        "status": status,
                        "best_label": best_label,
                        "best_score": best_score,
                        "top_preds": top_preds,
                        "box": box,
                        "center": box_center(box),
                    }
                )

            row_map = assign_rows(frame_entries, row_count=3)
            allowed_gossip_ids = select_allowed_ids_by_row(frame_entries, row_map, row_index=2, limit=2)
            allowed_sleep_ids = select_allowed_ids_by_row(frame_entries, row_map, row_index=3, limit=2)

            for entry in frame_entries:
                track_id = entry["track_id"]
                status = enforce_spatial_policy(
                    track_id=track_id,
                    status=entry["status"],
                    best_label=entry["best_label"],
                    best_score=entry["best_score"],
                    top_preds=entry["top_preds"],
                    sleep_ids=allowed_sleep_ids,
                    gossip_ids=allowed_gossip_ids,
                    class_thresholds=class_thresholds,
                )
                best_score = entry["best_score"]
                top_preds = entry["top_preds"]
                box = entry["box"]

                if status != "normal":
                    if tracks[track_id]["label"] == status:
                        tracks[track_id]["streak"] += 1
                    else:
                        tracks[track_id]["label"] = status
                        tracks[track_id]["streak"] = 1
                else:
                    tracks[track_id]["label"] = "normal"
                    tracks[track_id]["streak"] = 0

                needed_streak = required_streak_for_status(tracks[track_id]["label"], args.min_streak)
                stable_status = tracks[track_id]["label"] if tracks[track_id]["streak"] >= needed_streak else "normal"
                detections.append((stable_status, best_score, top_preds, box))

                if stable_status != "normal":
                    draw_label_box(display_frame, box, stable_status, best_score)
                else:
                    # Draw quiet gray tracking box to reduce visual noise.
                    bx, by, bw2, bh2 = box
                    cv2.rectangle(display_frame, (bx, by), (bx + bw2, by + bh2), (120, 120, 120), 1)

            for tid in list(tracks.keys()):
                if not tracks[tid].get("seen", False):
                    tracks[tid]["missed"] += 1
                if tracks[tid]["missed"] > args.max_missed:
                    del tracks[tid]

            if detections:
                active = [d for d in detections if d[0] != "normal"]
                if active:
                    best_label, best_score, top_preds, _ = max(active, key=lambda d: d[1])
                else:
                    best_label, best_score, top_preds, _ = max(detections, key=lambda d: d[1])
                status = best_label
            else:
                best_label, best_score, top_preds = "normal", 0.0, [("normal", 0.0)]
                status = "normal"

            now = time.time()
            if now - last_print >= 0.5:
                if args.show_all_scores:
                    print("scores:", " | ".join([f"{name}: {score:.3f}" for name, score in top_preds]))
                print(
                    " | ".join([f"{name}: {score:.3f}" for name, score in top_preds]),
                    f"=> status: {status}",
                )
                last_print = now

            if not args.no_display:
                cv2.putText(
                    display_frame,
                    "Class Boxes: Raise Hand | Sleep | Gossip",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(display_frame, "q: quit", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

            if video_writer is not None:
                video_writer.write(display_frame)

            if not args.no_display:
                cv2.imshow(window_name, display_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if video_writer is not None:
            video_writer.release()
            if output_video_path is not None:
                print(f"Video saved: {output_video_path}")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
