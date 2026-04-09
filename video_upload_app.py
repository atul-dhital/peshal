import queue
import subprocess
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "local_artifacts" / "student_behavior_int8.tflite"
DEFAULT_LABELS = ROOT / "local_artifacts" / "labels.txt"
DEFAULT_OUTPUT_DIR = ROOT / "videos"
RUNTIME_SCRIPT = ROOT / "attention_system_dataset_tflite.py"


class VideoUploadApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Student Assistance Video Checker")
        self.root.geometry("900x640")

        self.process: subprocess.Popen | None = None
        self.log_queue: queue.Queue[str] = queue.Queue()
        self.reader_thread: threading.Thread | None = None

        self.video_path = tk.StringVar()
        self.model_path = tk.StringVar(value=str(DEFAULT_MODEL))
        self.labels_path = tk.StringVar(value=str(DEFAULT_LABELS))
        self.output_path = tk.StringVar(value=str(DEFAULT_OUTPUT_DIR / "student_assistance_result.mp4"))
        self.detector = tk.StringVar(value="upperbody")
        self.show_preview = tk.BooleanVar(value=False)
        self.save_output = tk.BooleanVar(value=True)
        self.status_text = tk.StringVar(value="Idle")

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(150, self._drain_logs)

    def _build_ui(self) -> None:
        frame = ttk.Frame(self.root, padding=16)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="Upload Video And Check Status", font=("Segoe UI", 16, "bold")).pack(anchor="w")
        ttk.Label(
            frame,
            text="Select a video, run the detector, and monitor live processing output.",
        ).pack(anchor="w", pady=(4, 16))

        form = ttk.Frame(frame)
        form.pack(fill="x")
        form.columnconfigure(1, weight=1)

        self._add_path_row(form, 0, "Video File", self.video_path, self.pick_video)
        self._add_path_row(form, 1, "Model File", self.model_path, self.pick_model)
        self._add_path_row(form, 2, "Labels File", self.labels_path, self.pick_labels)
        self._add_path_row(form, 3, "Output Video", self.output_path, self.pick_output)

        ttk.Label(form, text="Detector").grid(row=4, column=0, sticky="w", padx=(0, 12), pady=8)
        detector_box = ttk.Combobox(form, textvariable=self.detector, values=["upperbody", "face"], state="readonly")
        detector_box.grid(row=4, column=1, sticky="ew", pady=8)

        checks = ttk.Frame(frame)
        checks.pack(fill="x", pady=(12, 12))
        ttk.Checkbutton(checks, text="Show live OpenCV preview", variable=self.show_preview).pack(anchor="w")
        ttk.Checkbutton(checks, text="Save output video", variable=self.save_output).pack(anchor="w")

        buttons = ttk.Frame(frame)
        buttons.pack(fill="x", pady=(4, 12))
        self.start_button = ttk.Button(buttons, text="Start Analysis", command=self.start_analysis)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(buttons, text="Stop", command=self.stop_analysis, state="disabled")
        self.stop_button.pack(side="left", padx=8)
        ttk.Button(buttons, text="Open Output Folder", command=self.open_output_folder).pack(side="left")

        status_frame = ttk.Frame(frame)
        status_frame.pack(fill="x", pady=(0, 8))
        ttk.Label(status_frame, text="Status:", font=("Segoe UI", 10, "bold")).pack(side="left")
        ttk.Label(status_frame, textvariable=self.status_text).pack(side="left", padx=(6, 0))

        self.log_text = tk.Text(frame, wrap="word", height=24, bg="#111111", fg="#f2f2f2")
        self.log_text.pack(fill="both", expand=True)
        self.log_text.configure(state="disabled")

    def _add_path_row(self, parent: ttk.Frame, row: int, label: str, variable: tk.StringVar, callback) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=8)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=8)
        ttk.Button(parent, text="Browse", command=callback).grid(row=row, column=2, padx=(8, 0), pady=8)

    def pick_video(self) -> None:
        selected = filedialog.askopenfilename(
            title="Select video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("All files", "*.*")],
        )
        if selected:
            self.video_path.set(selected)
            output_name = Path(selected).stem + "_checked.mp4"
            self.output_path.set(str(DEFAULT_OUTPUT_DIR / output_name))

    def pick_model(self) -> None:
        selected = filedialog.askopenfilename(title="Select TFLite model", filetypes=[("TFLite model", "*.tflite"), ("All files", "*.*")])
        if selected:
            self.model_path.set(selected)

    def pick_labels(self) -> None:
        selected = filedialog.askopenfilename(title="Select labels file", filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if selected:
            self.labels_path.set(selected)

    def pick_output(self) -> None:
        selected = filedialog.asksaveasfilename(
            title="Choose output video path",
            defaultextension=".mp4",
            filetypes=[("MP4 video", "*.mp4"), ("All files", "*.*")],
        )
        if selected:
            self.output_path.set(selected)

    def start_analysis(self) -> None:
        if self.process is not None:
            return

        video = Path(self.video_path.get().strip())
        model = Path(self.model_path.get().strip())
        labels = Path(self.labels_path.get().strip()) if self.labels_path.get().strip() else None

        if not video.exists():
            messagebox.showerror("Missing video", "Select a valid video file first.")
            return
        if not model.exists():
            messagebox.showerror("Missing model", "Select a valid TFLite model file.")
            return
        if labels and not labels.exists():
            messagebox.showerror("Missing labels", "Select a valid labels file or clear the field.")
            return

        command = [
            sys.executable,
            str(RUNTIME_SCRIPT),
            "--video",
            str(video),
            "--model",
            str(model),
            "--detector",
            self.detector.get(),
            "--no-open-chrome",
        ]

        if labels:
            command.extend(["--labels", str(labels)])
        if not self.show_preview.get():
            command.append("--no-display")
        if self.save_output.get():
            output_file = Path(self.output_path.get().strip())
            output_file.parent.mkdir(parents=True, exist_ok=True)
            command.extend(["--output-video", str(output_file)])
        else:
            command.append("--no-save-video")

        self._append_log("$ " + " ".join(f'"{part}"' if " " in part else part for part in command))
        self.status_text.set("Running")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")

        self.process = subprocess.Popen(
            command,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        self.reader_thread = threading.Thread(target=self._read_output, daemon=True)
        self.reader_thread.start()

    def stop_analysis(self) -> None:
        if self.process is None:
            return
        self.status_text.set("Stopping")
        self.process.terminate()

    def open_output_folder(self) -> None:
        output_file = Path(self.output_path.get().strip())
        folder = output_file.parent if output_file.parent else DEFAULT_OUTPUT_DIR
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(["explorer", str(folder)])

    def _read_output(self) -> None:
        assert self.process is not None
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.log_queue.put(line.rstrip())
        return_code = self.process.wait()
        if return_code == 0:
            self.log_queue.put("[done] Analysis completed successfully.")
        else:
            self.log_queue.put(f"[error] Analysis exited with code {return_code}.")
        self.log_queue.put("__PROCESS_DONE__")

    def _drain_logs(self) -> None:
        while True:
            try:
                message = self.log_queue.get_nowait()
            except queue.Empty:
                break

            if message == "__PROCESS_DONE__":
                self.process = None
                self.reader_thread = None
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")
                if self.status_text.get() == "Stopping":
                    self.status_text.set("Stopped")
                elif "[error]" in self._get_last_log_line():
                    self.status_text.set("Failed")
                else:
                    self.status_text.set("Completed")
                continue

            if message.startswith("Video saved:"):
                self.status_text.set("Completed")
            elif message.startswith("Saving output video to:"):
                self.status_text.set("Processing and saving")
            elif message.startswith("Running inference"):
                self.status_text.set("Processing")
            self._append_log(message)

        self.root.after(150, self._drain_logs)

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _get_last_log_line(self) -> str:
        content = self.log_text.get("1.0", "end").strip().splitlines()
        return content[-1] if content else ""

    def on_close(self) -> None:
        if self.process is not None:
            if not messagebox.askyesno("Exit", "Analysis is still running. Stop it and exit?"):
                return
            self.stop_analysis()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    style = ttk.Style(root)
    if "vista" in style.theme_names():
        style.theme_use("vista")
    app = VideoUploadApp(root)
    del app
    root.mainloop()


if __name__ == "__main__":
    main()
