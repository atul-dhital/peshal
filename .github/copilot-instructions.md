# Project Guidelines

## Code Style
- Use Python script style consistent with this repo: small focused helpers plus a `main()` entrypoint guarded by `if __name__ == "__main__":`.
- Keep scripts argparse-driven. Add new behavior through CLI flags instead of hardcoded absolute paths.
- Preserve existing explicit validation style (`FileNotFoundError`, `ValueError`) with actionable error messages.
- Keep changes minimal and local. Avoid broad refactors in training/runtime scripts unless requested.

## Architecture
- `train_export_tflite_colab.py` is the primary training/export pipeline:
  - Reads Roboflow CSV annotations.
  - Exports cropped face images by split/class.
  - Trains a MobileNetV2-based classifier.
  - Exports `.keras`, SavedModel, fp32 TFLite, int8 TFLite, labels, and metadata.
- `convert_roboflow_csv_to_tfrecord.py` is an optional converter when TFRecord output is needed.
- `attention_system_dataset_tflite.py` is the runtime inference app:
  - Face detection + behavior classification + temporal smoothing.
  - Produces per-student and aggregate attention metrics.
- `start_mendel_deploy.ps1` handles copy + remote setup + execution on Coral Mendel.
- Generated artifacts are expected in `local_artifacts/` (or `colab_artifacts/` in Colab runs).

## Build And Test
- Install training/export dependencies:
  - `pip install -r requirements-colab.txt`
- Convert CSV dataset to TFRecord:
  - `python convert_roboflow_csv_to_tfrecord.py --dataset_root . --label_map label_map.pbtxt --output_dir tfrecord`
- Train and export model artifacts locally:
  - `python train_export_tflite_colab.py --dataset_root . --output_dir local_artifacts`
- Deploy and run on Mendel from Windows:
  - `.\start_mendel_deploy.ps1 -BoardIp <board-ip> -BoardUser mendel -VideoPath videos/classroom_test.mp4`
- No automated unit/integration test suite exists yet. For non-trivial changes, run script-level smoke checks for affected workflows.

## Conventions
- Dataset layout is fixed: `train/`, `valid/`, and `test/`, each containing `_annotations.csv` plus images.
- Expected annotation columns: `filename,width,height,class,xmin,ymin,xmax,ymax`.
- Current class taxonomy must stay consistent across pipeline files:
  - `Raise` (attentive default)
  - `sleep` and `whispering` (inattentive defaults)
- If class names change, update all related sources together:
  - `label_map.pbtxt`
  - metadata defaults in `train_export_tflite_colab.py`
  - runtime attentive mapping in `attention_system_dataset_tflite.py`
- Prefer regenerating artifacts via scripts rather than hand-editing generated files in `local_artifacts/`.

## Known Pitfalls
- `requirements-colab.txt` pins TensorFlow 2.15.1. Uncoordinated TF version changes can break export/conversion.
- `start_mendel_deploy.ps1` expects:
  - `local_artifacts/student_behavior_int8.tflite`
  - `local_artifacts/labels.txt`
  - `attention_system_dataset_tflite.py` at repo root
- Coral board IP varies by network. Always pass `-BoardIp` explicitly.
- Runtime assumes OpenCV availability and a face detector model at `models/face_detector_edgetpu.tflite` on the device.

## Documentation Links
- End-to-end Colab to Mendel steps: `COLAB_MENDEL_TFLITE_STEPS.md`
- Roboflow export metadata and preprocessing notes: `README.roboflow.txt`
- Top-level repo readme currently minimal: `README.md`
