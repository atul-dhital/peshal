# Task Plan

## Current Task

- [x] Restate the task and success criteria
  Add a local upload/select-video flow so a user can choose a video file, run classroom action detection, and see live processing status without manually building CLI commands.
- [x] Inspect relevant code, data, and constraints
  Repo currently has only Python scripts, no UI framework, and minimal dependencies. The runtime script is `attention_system_dataset_tflite.py`.
- [x] Write the implementation plan before editing
  1. Add a small standard-library desktop app for selecting a video and starting analysis.
  2. Keep the current runtime script as the processing engine.
  3. Stream subprocess logs into the UI as status output.
  4. Add any tiny runtime hooks needed for smoother UI integration.
  5. Verify with syntax checks.
- [x] Implement the minimal correct change
- [x] Verify with tests, logs, or artifacts
  Verified with `python -m py_compile attention_system_dataset_tflite.py` and `python -m py_compile video_upload_app.py`.
- [x] Review for elegance and unnecessary complexity
  Used Tkinter from the standard library instead of adding a web stack or third-party UI dependency.
- [x] Summarize outcome and residual risks

## Review

- Added `video_upload_app.py` to let a user pick a video, start analysis, and monitor live logs/status.
- Added `--output-video` plus stricter input file checks to `attention_system_dataset_tflite.py` so the UI can direct saved output reliably.
- Residual risk: no end-to-end video inference run was executed here, so OpenCV/TFLite runtime behavior still needs to be validated with your actual video on this machine.
