#!/usr/bin/env python3
"""
Desktop Eye-Tracking Deepfake Detection Experiment
===================================================
MediaPipe FaceLandmarker iris tracking + tkinter UI.
No browser, no Flask, no WebGazer.

Run:  python experiment/desktop_experiment.py
Data: data/raw/gaze.csv  |  data/raw/calibration.csv
"""

import json
import math
import os
import sys
import csv
import time
import random
import threading
import tkinter as tk
from datetime import datetime

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import urllib.request
from PIL import Image, ImageTk

FACE_LANDMARKER_MODEL = "face_landmarker.task"

def download_model_if_needed():
    if not os.path.exists(FACE_LANDMARKER_MODEL):
        url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        print("Downloading face landmarker model...")
        urllib.request.urlretrieve(url, FACE_LANDMARKER_MODEL)
        print("Model downloaded.")

# -- Paths ---------------------------------------------------------------------
HERE     = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(HERE)
STIMULI  = os.path.join(BASE_DIR, "data", "stimuli")
RAW_DIR  = os.path.join(BASE_DIR, "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

LABEL_DIRS = {
    "real":           os.path.join(STIMULI, "real"),
    "fake":           os.path.join(STIMULI, "gan_fake"),
    "diffusion_fake": os.path.join(STIMULI, "diffusion_fake"),
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# -- Timing --------------------------------------------------------------------
FIXATION_MS    = 600
DISPLAY_MS     = 4000
BLANK_MS       = 400
GAZE_HZ        = 30
GAZE_MS        = 1000 // GAZE_HZ   # ~33 ms

# -- Calibration ---------------------------------------------------------------
CAL_DWELL_MS   = 2000              # ms to collect iris data per point
CAL_LEAD_MS    = 500               # settle time before sampling starts
CAL_SETTLE_MS  = 500               # discard first 500ms of samples (blink/saccade artefacts)
CAL_DOT_R      = 25               # default dot radius
CAL_PULSE_MIN  = 20               # pulse animation min radius
CAL_PULSE_MAX  = 30               # pulse animation max radius
CAL_PULSE_MS   = 500              # half-cycle period (ms)
CAL_POINTS_PCT = [                 # (x%, y%) of screen
    (10, 10), (50, 10), (90, 10),
    (10, 50), (50, 50), (90, 50),
    (10, 90), (50, 90), (90, 90),
]
CAL_COLORS = [
    "#E53935", "#FB8C00", "#FDD835",
    "#43A047", "#00ACC1", "#1E88E5",
    "#8E24AA", "#F06292", "#FFFFFF",
]

# -- Validation ----------------------------------------------------------------
VAL_POINTS_PCT      = [(25, 25), (75, 25), (25, 75), (75, 75)]
VAL_DWELL_MS        = 2000
VAL_LEAD_MS         = 500
VIEWING_DISTANCE_CM = 60
SCREEN_PX_PER_CM    = 37.8        # 96 DPI / 2.54 cm per inch

# -- Distance estimation -------------------------------------------------------
REAL_IOD_CM      = 6.3            # average inter-ocular distance (cm)
DEFAULT_FOCAL_PX = 600.0          # Lenovo IdeaPad 5 Pro approx. at 640×480

# -- Config paths --------------------------------------------------------------
CONFIG_DIR         = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
CAMERA_CONFIG_PATH = os.path.join(CONFIG_DIR, "camera_config.json")
os.makedirs(CONFIG_DIR, exist_ok=True)

# -- Quality thresholds (visual degrees; Papoutsaki et al. 2016, Huang et al. 2024)
QUALITY_EXCELLENT = 1.5
QUALITY_GOOD      = 2.5
QUALITY_FAIR      = 4.0

# -- Shared CSV fieldnames (calibration + validation rows in one file) ---------
CAL_FIELDNAMES = [
    "participant_id", "point_id", "target_x", "target_y",
    "iris_x", "iris_y",
    "mean_error_deg", "quality_label",
    "gaze_x", "gaze_y", "error_deg",
]

# -- Palette -------------------------------------------------------------------
BG     = "#1a1a1a"
FG     = "#f0f0f0"
ACCENT = "#2d72c8"
GREEN  = "#43a047"
YELLOW = "#fdd835"
ORANGE = "#fb8c00"
RED    = "#e53935"
GREY   = "#555555"
FONT   = "Arial"

# -- Setup Check condition names (ordered) -------------------------------------
SETUP_COND_NAMES = (
    "Face Detected",
    "Face Centered",
    "Viewing Distance",
    "Lighting",
    "Head Stable",
)


# ==============================================================================
#  IrisTracker  -  background thread, webcam + MediaPipe Tasks API
# ==============================================================================
class IrisTracker:

    def __init__(self):
        self._stop           = threading.Event()
        self.iris_pos        = None
        self.eye_dist_px     = None    # pixel distance between eye outer corners (lm 33 & 263)
        self.error           = None
        self.camera_ready    = False   # True once the first video frame arrives
        self.focal_length_px = self._load_focal_length()  # per-camera calibration
        self._frame          = None    # latest BGR frame (flipped)
        self._thread         = None
        self._lock           = threading.Lock()

    @staticmethod
    def _load_focal_length():
        """Load saved focal length from configs/camera_config.json, or return default."""
        try:
            if os.path.isfile(CAMERA_CONFIG_PATH):
                with open(CAMERA_CONFIG_PATH) as f:
                    cfg = json.load(f)
                fl = float(cfg.get("focal_length_px", DEFAULT_FOCAL_PX))
                print(f"[IrisTracker] Loaded focal_length_px = {fl:.1f} from config")
                return fl
        except Exception:
            pass
        return DEFAULT_FOCAL_PX

    def get_frame(self):
        """Return a copy of the latest BGR camera frame, or None."""
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def start(self):
        download_model_if_needed()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def get_iris(self):
        with self._lock:
            return self.iris_pos

    def get_eye_dist(self):
        with self._lock:
            return self.eye_dist_px

    def _run(self):
        try:
            # CLAHE for contrast enhancement before MediaPipe
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

            base_options = python.BaseOptions(model_asset_path=FACE_LANDMARKER_MODEL)
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                num_faces=1
            )
            detector = vision.FaceLandmarker.create_from_options(options)

            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            # Try 60 fps first; fall back to 30 if not supported
            cap.set(cv2.CAP_PROP_FPS, 60)
            actual_fps = cap.get(cv2.CAP_PROP_FPS)
            if actual_fps < 50:
                cap.set(cv2.CAP_PROP_FPS, 30)
                actual_fps = cap.get(cv2.CAP_PROP_FPS)
            print(f"[IrisTracker] Camera FPS: {actual_fps:.0f}")

            # Auto-brightness: sample 10 warm-up frames and adjust if needed
            brightness_samples = []
            for _ in range(10):
                ret, fr = cap.read()
                if ret:
                    brightness_samples.append(fr)

            if brightness_samples:
                mean_b = float(np.mean([
                    np.mean(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
                    for fr in brightness_samples
                ]))
                orig_b = cap.get(cv2.CAP_PROP_BRIGHTNESS)
                if mean_b < 80 and orig_b > 0:
                    cap.set(cv2.CAP_PROP_BRIGHTNESS, orig_b * 1.2)
                elif mean_b > 200 and orig_b > 0:
                    cap.set(cv2.CAP_PROP_BRIGHTNESS, orig_b * 0.8)
                # Measure brightness after adjustment (ignore if camera ignores it)
                ret2, chk = cap.read()
                new_b = float(np.mean(cv2.cvtColor(chk, cv2.COLOR_BGR2GRAY))) if ret2 else mean_b
                print(f"[IrisTracker] Auto brightness: {mean_b:.0f} → {new_b:.0f}, CLAHE active")

            frame_count    = 0   # counts every captured frame
            log_proc_count = 0   # counts only the frames sent to MediaPipe

            while not self._stop.is_set():
                ret, frame = cap.read()
                if not ret:
                    continue

                frame_count += 1
                if not self.camera_ready:
                    self.camera_ready = True

                frame = cv2.flip(frame, 1)

                # Always store raw frame for previews and lighting checks
                with self._lock:
                    self._frame = frame.copy()

                # Frame skip: only run MediaPipe on every other frame
                if frame_count % 2 == 0:
                    continue

                log_proc_count += 1

                # Apply CLAHE (grayscale enhancement) before MediaPipe
                gray         = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                enhanced     = clahe.apply(gray)
                enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
                mp_image     = mp.Image(image_format=mp.ImageFormat.SRGB,
                                        data=enhanced_rgb)
                result       = detector.detect(mp_image)

                if result.face_landmarks:
                    lm = result.face_landmarks[0]

                    def _d(i, j):
                        dx = lm[i].x - lm[j].x
                        dy = lm[i].y - lm[j].y
                        return math.sqrt(dx * dx + dy * dy)

                    # SIGNAL 1 - Iris position (average of 5 iris landmarks)
                    iris_lm_ids = [468, 469, 470, 471, 472]
                    iris_x = float(np.mean([lm[i].x for i in iris_lm_ids]))
                    iris_y = float(np.mean([lm[i].y for i in iris_lm_ids]))

                    # SIGNAL 2 - Sclera ratio horizontal
                    eye_width      = _d(133, 33)
                    iris_to_medial = _d(468, 133)
                    sclera_ratio_h = iris_to_medial / eye_width if eye_width > 1e-6 else 0.5

                    # SIGNAL 3 - Sclera ratio vertical
                    eye_height     = _d(159, 145)
                    iris_to_upper  = _d(468, 159)
                    sclera_ratio_v = iris_to_upper / eye_height if eye_height > 1e-6 else 0.5

                    # SIGNAL 4 - EAR (Eye Aspect Ratio)
                    ear_num = _d(159, 145) + _d(158, 153)
                    ear_den = 2.0 * _d(33, 133)
                    ear     = ear_num / ear_den if ear_den > 1e-6 else 0.3

                    # SIGNAL 5 - Eye openness
                    eye_openness = eye_height / eye_width if eye_width > 1e-6 else 0.3

                    dist_px = abs(lm[263].x - lm[33].x) * 640

                    with self._lock:
                        self.iris_pos    = (iris_x, iris_y, sclera_ratio_h,
                                            sclera_ratio_v, ear, eye_openness)
                        self.eye_dist_px = dist_px

                    if log_proc_count % 30 == 0:
                        print(f"[GazeFeatures] iris=({iris_x:.3f},{iris_y:.3f}) "
                              f"sclera_h={sclera_ratio_h:.3f} "
                              f"sclera_v={sclera_ratio_v:.3f} EAR={ear:.3f}")
                else:
                    with self._lock:
                        self.iris_pos    = None
                        self.eye_dist_px = None
                    if log_proc_count % 30 == 0:
                        print("[IrisTracker] No face detected")

            cap.release()
            detector.close()

        except Exception as exc:
            self.error = str(exc)
            print(f"[IrisTracker] ERROR: {exc}")


# ==============================================================================
#  GazeModel  -  affine iris->screen mapping fitted from calibration points
# ==============================================================================
class GazeModel:
    """
    Affine 6-feature model:
        screen_x = c0 + c1*iris_x + c2*iris_y + c3*sclera_h + c4*sclera_v + c5*ear + c6*openness
        screen_y = d0 + d1*iris_x + d2*iris_y + d3*sclera_h + d4*sclera_v + d5*ear + d6*openness

    Fitted via numpy least-squares from calibration data.
    Requires >= 7 points for a fully-determined system; 9 points give a solid result.
    """

    def __init__(self, screen_w, screen_h):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.coef_x   = None   # shape (7,)
        self.coef_y   = None
        self.fitted   = False

    def fit(self, feature_vectors, screen_points):
        # Filter out degenerate points (None or all-zero features)
        valid = [
            (fv, sp)
            for fv, sp in zip(feature_vectors, screen_points)
            if fv is not None and any(v != 0.0 for v in fv)
        ]

        if len(valid) < 6:
            print(f"[GazeModel] WARNING: only {len(valid)} valid points "
                  f"(need >= 6) — skipping fit")
            return

        feat_pts, screen_pts = zip(*valid)
        F = np.array(feat_pts,   dtype=float)   # (N, 6)
        S = np.array(screen_pts, dtype=float)   # (N, 2)

        # Add bias term
        ones = np.ones((len(F), 1))
        A    = np.hstack([ones, F])             # (N, 7)

        self.coef_x, _, _, _ = np.linalg.lstsq(A, S[:, 0], rcond=None)
        self.coef_y, _, _, _ = np.linalg.lstsq(A, S[:, 1], rcond=None)
        self.fitted = True

        # Print residuals to evaluate fit quality
        pred_x = A @ self.coef_x
        pred_y = A @ self.coef_y
        res_x  = np.mean(np.abs(pred_x - S[:, 0]))
        res_y  = np.mean(np.abs(pred_y - S[:, 1]))
        print(f"[GazeModel] Fit residuals: x={res_x:.1f}px y={res_y:.1f}px")

        # Log sclera_h range (index 2 in the 6-feature vector)
        sclera_h_vals = F[:, 2]
        min_sclera_h  = float(np.min(sclera_h_vals))
        max_sclera_h  = float(np.max(sclera_h_vals))
        print(f"[GazeModel] Sclera H range: {min_sclera_h:.3f} - {max_sclera_h:.3f} "
              f"(larger = better signal)")
        if max_sclera_h - min_sclera_h < 0.05:
            print("[GazeModel] WARNING: sclera signal too weak, results may be inaccurate")

    def predict(self, features):
        if not self.fitted:
            return None
        f  = np.array([1.0, *features])   # add bias
        sx = float(np.dot(f, self.coef_x))
        sy = float(np.dot(f, self.coef_y))
        sx = max(0, min(self.screen_w, sx))
        sy = max(0, min(self.screen_h, sy))
        return (sx, sy)

    @property
    def is_fitted(self):
        return self.fitted


# ==============================================================================
#  Helpers
# ==============================================================================
def load_images():
    items = []
    for label, folder in LABEL_DIRS.items():
        if not os.path.isdir(folder):
            continue
        for fn in os.listdir(folder):
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                csv_label = "real" if label == "real" else "fake"
                items.append({
                    "image_id": f"{label}__{os.path.splitext(fn)[0]}",
                    "path":     os.path.join(folder, fn),
                    "label":    csv_label,
                    "category": label,
                })
    random.shuffle(items)
    return items


def participant_id_exists(pid):
    """Return True if pid already appears in gaze.csv or calibration.csv."""
    for filename in ("gaze.csv", "calibration.csv"):
        path = os.path.join(RAW_DIR, filename)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get("participant_id", "").strip() == pid:
                        return True
        except Exception:
            pass
    return False


def append_csv(filepath, fieldnames, rows):
    exists = os.path.isfile(filepath)
    with open(filepath, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames,
                           extrasaction="ignore", restval="")
        if not exists:
            w.writeheader()
        w.writerows(rows)


def px_to_deg(error_px, viewing_distance_cm=VIEWING_DISTANCE_CM):
    """Convert pixel distance to visual degrees at the given (or default) viewing distance."""
    error_cm = error_px / SCREEN_PX_PER_CM
    return math.degrees(math.atan(error_cm / viewing_distance_cm))


def quality_label(mean_deg):
    """Return (label_str, color_hex) for a given mean error in degrees."""
    if mean_deg < QUALITY_EXCELLENT:
        return "Excellent", GREEN
    elif mean_deg < QUALITY_GOOD:
        return "Good", YELLOW
    elif mean_deg < QUALITY_FAIR:
        return "Fair", ORANGE
    else:
        return "Poor", RED


# ==============================================================================
#  ExperimentApp
# ==============================================================================
class ExperimentApp:

    def __init__(self):
        # -- window ------------------------------------------------
        self.root = tk.Tk()
        self.root.title("Eye-Tracking Experiment")
        self.root.configure(bg=BG)
        self.root.attributes("-fullscreen", True)
        self.root.bind("<Escape>", lambda e: None)   # block accidental close
        self.root.config(cursor="arrow")

        self.sw = self.root.winfo_screenwidth()
        self.sh = self.root.winfo_screenheight()
        self.cx = self.sw // 2
        self.cy = self.sh // 2

        # -- canvas fills entire window -----------------------------
        self.canvas = tk.Canvas(self.root, bg=BG, highlightthickness=0,
                                cursor="arrow")
        self.canvas.pack(fill="both", expand=True)

        # -- gaze infrastructure -----------------------------------
        self.tracker    = IrisTracker()
        self.gaze_model = GazeModel(self.sw, self.sh)

        # -- state -------------------------------------------------
        self.participant_id   = None
        self.images           = []
        self.gaze_rows        = []
        self.cal_rows         = []

        self._recording       = False
        self._gaze_after_id   = None
        self._current_trial   = None
        self._trial_idx       = 0
        self._tk_img_ref      = None   # keep PIL ref alive to prevent GC

        # calibration accumulators
        self._cal_iris_pts    = []
        self._cal_screen_pts  = []
        self._cal_point_idx   = 0
        self._cal_samples     = []
        self._cal_collecting  = False
        self._cal_start_time  = 0.0
        self._cal_sx          = 0
        self._cal_sy          = 0
        self._cal_pulse_after = None
        self._cal_pulse_large = True

        # validation accumulators
        self._val_point_idx  = 0
        self._val_samples    = []
        self._val_collecting = False
        self._val_start_time = 0.0
        self._val_sx         = 0
        self._val_sy         = 0
        self._val_results    = []   # list of dicts per validation point

        # calibration overlay loops
        self._cal_cursor_running = False   # live gaze cursor
        self._cal_preview_ref    = None    # keeps PhotoImage alive for camera preview

        # welcome screen state
        self._on_welcome        = False
        self._begin_btn_enabled = False
        self._tracker_tick      = 0
        self._tracker_bright    = True

        # setup check state
        self._setup_active           = False
        self._setup_dist_var         = None   # tk.IntVar for distance slider
        self._setup_iris_history     = []     # last 10 iris positions for stability check
        self._setup_preview_ref      = None   # PhotoImage ref for setup camera preview
        self._viewing_distance_cm    = float(VIEWING_DISTANCE_CM)
        self._setup_dist_cal_msg        = ""     # feedback message for distance calibration
        self._setup_dist_cal_msg_until  = 0.0   # perf_counter expiry time for the message
        self._setup_cal_btn_offset_y    = 0      # Y coord for message below calibrate button

        # -- start camera, then show welcome -----------------------
        self.tracker.start()
        self.root.after(150, self._show_welcome)

    # ==============================================================
    #  Canvas primitives
    # ==============================================================
    def _clear(self, *, keep_widgets=False):
        """Delete all canvas items and any embedded tk widgets."""
        self.canvas.delete("all")
        self._tk_img_ref = None
        if not keep_widgets:
            for w in self.canvas.winfo_children():
                w.destroy()

    def _txt(self, x, y, text, size=18, bold=False, color=FG,
             anchor="center", tag=""):
        weight = "bold" if bold else "normal"
        return self.canvas.create_text(
            x, y, text=text, fill=color, anchor=anchor,
            font=(FONT, size, weight), tags=tag,
        )

    def _rect_btn(self, x, y, label, cmd, w=240, h=56, color=ACCENT):
        """Clickable rectangle button."""
        tag = f"btn_{label.replace(' ', '_')}"
        x0, y0, x1, y1 = x - w // 2, y - h // 2, x + w // 2, y + h // 2
        self.canvas.create_rectangle(x0, y0, x1, y1, fill=color,
                                     outline="", tags=tag)
        self.canvas.create_text(x, y, text=label, fill="white",
                                font=(FONT, 15, "bold"), tags=tag)
        self.canvas.tag_bind(tag, "<Button-1>", lambda _: cmd())
        return tag

    def _dot(self, x, y, r, color, tag="dot"):
        return self.canvas.create_oval(
            x - r, y - r, x + r, y + r,
            fill=color, outline="white", width=2, tags=tag,
        )

    def _crosshair(self, x, y, size, tag="dot"):
        """White crosshair centred at (x, y) with arm length = size."""
        half = max(size // 2, 4)
        self.canvas.create_line(x - half, y, x + half, y,
                                fill="white", width=2, tags=tag)
        self.canvas.create_line(x, y - half, x, y + half,
                                fill="white", width=2, tags=tag)

    def _fixation_cross(self, size=28, lw=3):
        self.canvas.create_line(
            self.cx - size, self.cy, self.cx + size, self.cy,
            fill=FG, width=lw, tags="fixation",
        )
        self.canvas.create_line(
            self.cx, self.cy - size, self.cx, self.cy + size,
            fill=FG, width=lw, tags="fixation",
        )

    def _progress_strip(self, done, total):
        """Thin coloured bar at top of screen."""
        if total == 0:
            return
        w = int(self.sw * done / total)
        self.canvas.create_rectangle(0, 0, self.sw, 5, fill="#2a2a2a",
                                     outline="", tags="prog")
        self.canvas.create_rectangle(0, 0, w, 5, fill=ACCENT,
                                     outline="", tags="prog")
        self._txt(self.sw - 12, 16,
                  f"{done} / {total}", size=13, color="#666666",
                  anchor="e", tag="prog")

    # ==============================================================
    #  SCREEN 1  -  Welcome
    # ==============================================================
    def _show_welcome(self):
        self._on_welcome        = True
        self._begin_btn_enabled = False
        self._tracker_tick      = 0
        self._tracker_bright    = True
        self._clear()

        self._txt(self.cx, self.cy - 220,
                  "Eye-Tracking Study", size=48, bold=True)
        self._txt(self.cx, self.cy - 155,
                  "CMPE 490  |  TED University  |  Spring 2026",
                  size=16, color="#666666")

        self._txt(self.cx, self.cy - 80,
                  "You will view face photographs while your gaze\n"
                  "is recorded via webcam using iris tracking.",
                  size=18, color="#aaaaaa")

        self._txt(self.cx, self.cy + 10,
                  "Make sure your webcam is connected and your face\n"
                  "is centred, well-lit, and ~60 cm from the screen.",
                  size=16, color="#888888")

        # Button starts disabled; enabled once an iris is detected
        self._draw_begin_btn(enabled=False)
        self._poll_begin_btn()
        self._update_tracker_indicator()

    def _draw_begin_btn(self, enabled):
        """Draw (or redraw) the Begin Session button in enabled or disabled state."""
        self.canvas.delete("welcome_begin_btn")
        x, y, w, h = self.cx, self.cy + 140, 300, 64
        x0, y0, x1, y1 = x - w // 2, y - h // 2, x + w // 2, y + h // 2
        if enabled:
            fill, text_color, text = ACCENT, "white", "Begin Session  ->"
        else:
            fill, text_color, text = "#444444", "#888888", "Waiting for camera..."
        self.canvas.create_rectangle(x0, y0, x1, y1, fill=fill, outline="",
                                     tags="welcome_begin_btn")
        self.canvas.create_text(x, y, text=text, fill=text_color,
                                font=(FONT, 15, "bold"), tags="welcome_begin_btn")
        if enabled:
            self.canvas.tag_bind("welcome_begin_btn", "<Button-1>",
                                 lambda _: self._show_id_entry())

    def _poll_begin_btn(self):
        """Poll every 500ms; enable the Begin button once an iris is detected."""
        if not self._on_welcome:
            return
        if not self._begin_btn_enabled and self.tracker.get_iris() is not None:
            self._begin_btn_enabled = True
            self._draw_begin_btn(enabled=True)
        if not self._begin_btn_enabled:
            self.root.after(500, self._poll_begin_btn)

    def _update_tracker_indicator(self):
        """Redraw the live tracking indicator every 200ms; pulse brightness every 400ms."""
        if not self._on_welcome:
            return
        self._tracker_tick += 1
        if self._tracker_tick % 2 == 0:            # toggle every 2 ticks = 400ms
            self._tracker_bright = not self._tracker_bright

        self.canvas.delete("tracker_ind")
        iris      = self.tracker.get_iris()
        err       = self.tracker.error
        cam_ready = self.tracker.camera_ready
        r         = 8
        dot_y     = self.sh - 40
        dot_x     = self.cx - 150

        if err:
            self.canvas.create_oval(
                dot_x - r, dot_y - r, dot_x + r, dot_y + r,
                fill=RED, outline="", tags="tracker_ind")
            self._txt(dot_x + r + 10, dot_y,
                      f"Camera error: {err}",
                      size=14, color=RED, anchor="w", tag="tracker_ind")
        elif iris is not None:
            color = "#66bb6a" if self._tracker_bright else "#2e7d32"
            self.canvas.create_oval(
                dot_x - r, dot_y - r, dot_x + r, dot_y + r,
                fill=color, outline="", tags="tracker_ind")
            self._txt(dot_x + r + 10, dot_y,
                      "Face detected - tracking active",
                      size=14, color=color, anchor="w", tag="tracker_ind")
        elif cam_ready:
            self.canvas.create_oval(
                dot_x - r, dot_y - r, dot_x + r, dot_y + r,
                fill=RED, outline="", tags="tracker_ind")
            self._txt(dot_x + r + 10, dot_y,
                      "No face detected",
                      size=14, color=RED, anchor="w", tag="tracker_ind")
        else:
            color = GREY if self._tracker_bright else "#333333"
            self.canvas.create_oval(
                dot_x - r, dot_y - r, dot_x + r, dot_y + r,
                fill=color, outline="", tags="tracker_ind")
            self._txt(dot_x + r + 10, dot_y,
                      "Camera initializing...",
                      size=14, color=GREY, anchor="w", tag="tracker_ind")

        self.root.after(200, self._update_tracker_indicator)

    # ==============================================================
    #  SCREEN 2  -  Participant ID entry
    # ==============================================================
    def _show_id_entry(self):
        self._on_welcome = False
        self._clear()

        self._txt(self.cx, self.cy - 130,
                  "Enter Participant ID", size=30, bold=True)
        self._txt(self.cx, self.cy - 80,
                  "Letters, numbers and hyphens only.", size=16, color="#888888")
        self._txt(self.cx, self.cy - 46,
                  "Each participant must use a unique ID (e.g. P01, P02, P03...)",
                  size=13, color="#666666")

        pid_var = tk.StringVar()
        entry = tk.Entry(
            self.root, textvariable=pid_var,
            font=(FONT, 22), bg="#2e2e2e", fg=FG,
            insertbackground=FG, relief="flat",
            width=14, justify="center",
        )
        self.canvas.create_window(self.cx, self.cy + 10, window=entry,
                                  width=310, height=58)
        entry.focus_set()

        msg_id = self._txt(self.cx, self.cy + 72, "", size=14, color=RED)

        def submit():
            pid = pid_var.get().strip()
            if not pid:
                self.canvas.itemconfigure(msg_id, text="Please enter an ID.")
                return
            if participant_id_exists(pid):
                self.canvas.itemconfigure(
                    msg_id,
                    text=f"Participant ID '{pid}' already exists. "
                         "Please use a different ID.",
                )
                pid_var.set("")
                return
            self.participant_id = pid
            self.images = load_images()
            self._show_setup_check()

        self._rect_btn(self.cx, self.cy + 140, "Start  ->", submit, w=240, h=58)
        entry.bind("<Return>", lambda _: submit())

    # ==============================================================
    #  SCREEN 2b  -  Setup Check (between ID entry and calibration)
    # ==============================================================
    def _show_setup_check(self):
        self._setup_active        = True
        self._setup_iris_history  = []
        self._viewing_distance_cm = float(VIEWING_DISTANCE_CM)
        self._clear()

        # Static title / subtitle
        self._txt(self.cx, 58, "Setup Check", size=36, bold=True)
        self._txt(self.cx, 108,
                  "Confirm these conditions before starting calibration.",
                  size=16, color="#aaaaaa")

        # Condition name column (static labels drawn once)
        cond_start_y = 190
        cond_spacing = 58
        for i, name in enumerate(SETUP_COND_NAMES):
            cy_ = cond_start_y + i * cond_spacing
            self.canvas.create_text(
                self.cx - 220, cy_,
                text=name, fill="#cccccc", anchor="w",
                font=(FONT, 15, "bold"), tags="setup_static",
            )

        # Separator line above slider
        sep_y = cond_start_y + len(SETUP_COND_NAMES) * cond_spacing + 20
        self.canvas.create_line(
            self.cx - 380, sep_y, self.cx + 380, sep_y,
            fill="#333333", width=1, tags="setup_static",
        )

        # Distance slider
        slider_y = sep_y + 52
        self._txt(self.cx - 60, slider_y - 24,
                  "Your viewing distance:", size=14, color="#888888",
                  anchor="e", tag="setup_static")
        self._setup_dist_var = tk.IntVar(value=int(VIEWING_DISTANCE_CM))
        slider = tk.Scale(
            self.root,
            from_=30, to=120,
            orient="horizontal",
            variable=self._setup_dist_var,
            command=self._on_dist_slider,
            bg="#2a2a2a", fg=FG,
            troughcolor="#444444",
            activebackground=ACCENT,
            highlightthickness=0,
            length=320,
            font=(FONT, 12),
            label="cm",
        )
        self.canvas.create_window(self.cx + 60, slider_y, window=slider,
                                  anchor="w", tags="setup_static")

        # "Calibrate at 60 cm" button — below slider, left-of-centre
        cal_btn_y = slider_y + 80
        self._txt(self.cx - 10, cal_btn_y - 28,
                  "Sit exactly 60 cm away, then click to calibrate distance:",
                  size=13, color="#666666", anchor="center", tag="setup_static")
        self._rect_btn(self.cx - 10, cal_btn_y + 10,
                       "Calibrate at 60 cm",
                       self._do_dist_calibration,
                       w=260, h=50, color="#444444")

        # Store calibration button Y for the dynamic message placement
        self._setup_cal_btn_offset_y = cal_btn_y + 10

        # Kick off the dynamic update loop
        self._setup_dist_cal_msg      = ""
        self._setup_dist_cal_msg_until = 0.0
        self.root.after(100, self._update_setup_check)

    def _on_dist_slider(self, val):
        self._viewing_distance_cm = float(val)

    def _do_dist_calibration(self):
        """User is sitting at exactly 60 cm. Measure eye_dist_px and derive focal length."""
        eye_dist = self.tracker.get_eye_dist()
        if eye_dist is None or eye_dist <= 0:
            self._setup_dist_cal_msg = "No face detected — try again"
            self._setup_dist_cal_msg_until = time.perf_counter() + 2.5
            return

        # focal_length_px = eye_dist_px × reference_distance_cm / REAL_IOD_CM
        focal_length = (eye_dist * 60.0) / REAL_IOD_CM
        self.tracker.focal_length_px = focal_length

        try:
            os.makedirs(CONFIG_DIR, exist_ok=True)
            cfg = {}
            if os.path.isfile(CAMERA_CONFIG_PATH):
                with open(CAMERA_CONFIG_PATH) as f:
                    cfg = json.load(f)
            cfg["focal_length_px"]       = round(focal_length, 1)
            cfg["eye_dist_px_at_60cm"]   = round(eye_dist, 1)
            with open(CAMERA_CONFIG_PATH, "w") as f:
                json.dump(cfg, f, indent=2)
            self._setup_dist_cal_msg = (
                f"\u2713 Calibrated  |  focal length: {focal_length:.0f} px  "
                f"|  eye span: {eye_dist:.1f} px @ 60 cm"
            )
            print(f"[DistCal] focal_length_px = {focal_length:.1f}  "
                  f"(eye_dist @ 60 cm = {eye_dist:.1f} px)  saved to {CAMERA_CONFIG_PATH}")
        except Exception as exc:
            self._setup_dist_cal_msg = f"Save error: {exc}"

        self._setup_dist_cal_msg_until = time.perf_counter() + 4.0

    def _update_setup_check(self):
        if not self._setup_active:
            return

        iris     = self.tracker.get_iris()
        frame    = self.tracker.get_frame()
        eye_dist = self.tracker.get_eye_dist()

        # Maintain rolling iris history for stability check
        if iris is not None:
            self._setup_iris_history.append(iris)
            if len(self._setup_iris_history) > 10:
                self._setup_iris_history.pop(0)

        conditions = self._eval_setup_conditions(iris, frame, eye_dist)

        # --- Redraw dynamic condition dots + status text ----------
        self.canvas.delete("setup_dyn")
        cond_start_y = 190
        cond_spacing = 58
        for i, (_, color, text) in enumerate(conditions):
            cy_ = cond_start_y + i * cond_spacing
            r   = 10
            self.canvas.create_oval(
                self.cx - 260 - r, cy_ - r,
                self.cx - 260 + r, cy_ + r,
                fill=color, outline="", tags="setup_dyn",
            )
            self.canvas.create_text(
                self.cx + 30, cy_,
                text=text, fill=color, anchor="w",
                font=(FONT, 13), tags="setup_dyn",
            )

        # --- Camera preview (right side, 120×90) -----------------
        self.canvas.delete("setup_preview")
        if frame is not None:
            pw, ph = 120, 90
            small = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_NEAREST)
            rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            pil   = Image.fromarray(rgb)
            self._setup_preview_ref = ImageTk.PhotoImage(pil)
            px0 = self.sw - pw - 24
            py0 = 165
            self.canvas.create_rectangle(
                px0 - 2, py0 - 2, px0 + pw + 2, py0 + ph + 2,
                outline="white", width=1, fill="", tags="setup_preview",
            )
            self.canvas.create_image(
                px0 + pw // 2, py0 + ph // 2,
                image=self._setup_preview_ref, tags="setup_preview",
            )
            self.canvas.create_text(
                px0 + pw // 2, py0 - 14,
                text="Camera Preview", fill="#666666",
                font=(FONT, 11), tags="setup_preview",
            )

        # --- Distance calibration feedback message ----------------
        self.canvas.delete("setup_dist_msg")
        if (self._setup_dist_cal_msg and
                time.perf_counter() < self._setup_dist_cal_msg_until):
            msg_color = GREEN if "\u2713" in self._setup_dist_cal_msg else RED
            self.canvas.create_text(
                self.cx - 10, self._setup_cal_btn_offset_y + 68,
                text=self._setup_dist_cal_msg,
                fill=msg_color, font=(FONT, 13),
                tags="setup_dist_msg",
            )

        # --- Counter + proceed button at bottom ------------------
        self.canvas.delete("setup_btn")
        red_count = sum(1 for _, c, _ in conditions if c == RED)
        met_count = sum(1 for _, c, _ in conditions if c in (GREEN, YELLOW))

        counter_color = GREEN if met_count == 5 else (YELLOW if red_count == 0 else RED)
        btn_y = self.sh - 80
        self.canvas.create_text(
            self.cx, btn_y - 52,
            text=f"{met_count} of 5 conditions met",
            fill=counter_color, font=(FONT, 14),
            tags="setup_btn",
        )

        if red_count > 0:
            btn_fill       = GREY
            btn_text_color = "#888888"
            btn_label      = "Fix issues above to continue"
            clickable      = False
        else:
            btn_fill       = ACCENT
            btn_text_color = "white"
            btn_label      = "Start Calibration  ->"
            clickable      = True

        bw, bh = 360, 62
        self.canvas.create_rectangle(
            self.cx - bw // 2, btn_y - bh // 2,
            self.cx + bw // 2, btn_y + bh // 2,
            fill=btn_fill, outline="", tags="setup_btn",
        )
        self.canvas.create_text(
            self.cx, btn_y,
            text=btn_label, fill=btn_text_color,
            font=(FONT, 15, "bold"), tags="setup_btn",
        )
        if clickable:
            self.canvas.tag_bind("setup_btn", "<Button-1>",
                                 lambda _: self._show_calibration_intro())

        self.root.after(300, self._update_setup_check)

    def _eval_setup_conditions(self, iris, frame, eye_dist):
        """Return list of (status, color_hex, description) for each Setup Check condition."""
        results = []

        # 1. Face Detected
        if iris is not None:
            results.append(("ok",   GREEN,  "Face detected"))
        else:
            results.append(("fail", RED,    "No face detected — look at camera"))

        # 2. Face Centered
        if iris is not None:
            ix, iy = iris
            if 0.35 <= ix <= 0.65 and 0.25 <= iy <= 0.75:
                results.append(("ok",   GREEN,  "Face is centered"))
            else:
                results.append(("warn", YELLOW, "Move your face to center of camera"))
        else:
            results.append(("fail", RED, "Cannot check — no face detected"))

        # 3. Viewing Distance  —  dist = REAL_IOD_CM × focal_length_px / eye_dist_px
        if eye_dist is not None and eye_dist > 0:
            focal_px = self.tracker.focal_length_px
            dist_cm  = (REAL_IOD_CM * focal_px) / eye_dist
            if 45 <= dist_cm <= 75:
                results.append(("ok",   GREEN,
                                 f"Good distance ({dist_cm:.0f} cm)"))
            elif 75 < dist_cm <= 100:
                results.append(("warn", YELLOW,
                                 f"A bit far ({dist_cm:.0f} cm) — move closer"))
            elif 30 <= dist_cm < 45:
                results.append(("warn", YELLOW,
                                 f"A bit close ({dist_cm:.0f} cm) — move back"))
            else:
                direction = "far" if dist_cm > 100 else "close"
                results.append(("fail", RED,
                                 f"Too {direction} ({dist_cm:.0f} cm)"))
        else:
            results.append(("fail", RED, "Cannot measure distance — show face"))

        # 4. Lighting  (mean brightness of centre 50% crop)
        if frame is not None:
            h, w  = frame.shape[:2]
            cy_f, cx_f = h // 2, w // 2
            crop  = frame[cy_f - h // 4 : cy_f + h // 4,
                          cx_f - w // 4 : cx_f + w // 4]
            gray  = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            brightness = float(np.mean(gray))
            if 80 <= brightness <= 200:
                results.append(("ok",   GREEN,
                                 f"Good lighting (brightness {brightness:.0f})"))
            elif 50 <= brightness < 80:
                results.append(("warn", YELLOW,
                                 f"Dim ({brightness:.0f}) — add light"))
            elif brightness < 50:
                results.append(("fail", RED,
                                 f"Too dark ({brightness:.0f}) — add more light"))
            else:
                results.append(("fail", RED,
                                 f"Too bright ({brightness:.0f}) — reduce light"))
        else:
            results.append(("fail", RED, "No camera frame available"))

        # 5. Head Stable  (sum of std-dev over last ≤10 iris positions)
        if len(self._setup_iris_history) >= 5:
            xs  = [p[0] for p in self._setup_iris_history]
            ys  = [p[1] for p in self._setup_iris_history]
            std = float(np.std(xs) + np.std(ys))
            if std < 0.01:
                results.append(("ok",   GREEN,  "Head is stable"))
            elif std < 0.025:
                results.append(("warn", YELLOW, "Minor movement — try to hold still"))
            else:
                results.append(("fail", RED,    "Too much movement — keep head still"))
        else:
            results.append(("warn", YELLOW, "Checking stability... hold still"))

        return results

    # ==============================================================
    #  SCREEN 3  -  Calibration intro
    # ==============================================================
    def _show_calibration_intro(self):
        self._setup_active       = False
        self._cal_cursor_running = False
        self._clear()
        self._cal_iris_pts    = []
        self._cal_screen_pts  = []
        self._cal_rows_local  = []
        self._cal_point_idx   = 0

        self._txt(self.cx, self.cy - 175,
                  "Calibration", size=36, bold=True)
        self._txt(self.cx, self.cy - 110,
                  f"{len(CAL_POINTS_PCT)} coloured dots will appear one at a time.",
                  size=18, color="#cccccc")
        self._txt(self.cx, self.cy - 55,
                  "Look at each dot and click on it.\n"
                  "Hold your gaze steady until it disappears.",
                  size=16, color="#aaaaaa")
        self._txt(self.cx, self.cy + 30,
                  "Keep your head still throughout.", size=16, color="#888888")

        self._rect_btn(self.cx, self.cy + 140,
                       "Start Calibration", self._cal_next_point, w=280, h=62)

    # -- Calibration point loop -------------------------------------
    def _cal_next_point(self):
        if self._cal_pulse_after:
            self.root.after_cancel(self._cal_pulse_after)
            self._cal_pulse_after = None

        if self._cal_point_idx >= len(CAL_POINTS_PCT):
            self._finish_calibration()
            return

        xp, yp = CAL_POINTS_PCT[self._cal_point_idx]
        self._cal_sx = int(self.sw * xp / 100)
        self._cal_sy = int(self.sh * yp / 100)

        self._clear()

        # Instruction at top centre
        self._txt(self.cx, 48,
                  "Look at the dot and click on it",
                  size=22, bold=True, color=FG)

        # Progress top right
        n   = self._cal_point_idx + 1
        tot = len(CAL_POINTS_PCT)
        self._txt(self.sw - 28, 28,
                  f"Point {n} of {tot}",
                  size=18, color="#888888", anchor="e")

        # Already-done pips along the bottom
        spacing = 28
        for i in range(tot):
            px = self.cx - (tot - 1) * spacing // 2 + i * spacing
            c  = GREEN if i < self._cal_point_idx else "#444444"
            self.canvas.create_oval(px - 8, self.sh - 34,
                                    px + 8, self.sh - 18,
                                    fill=c, outline="")

        self._draw_cal_dot(CAL_DOT_R)

        self._cal_samples     = []
        self._cal_collecting  = False
        self._cal_start_time  = 0.0
        self._cal_pulse_large = True

        # Click on dot allows early advance once sampling has started
        self.canvas.tag_bind("cal_dot", "<Button-1>",
                             lambda _: self._cal_on_click())

        # Start overlay loops once the first point has been collected
        if not self._cal_cursor_running and self._cal_point_idx >= 1:
            self._cal_cursor_running = True
            self._update_cal_gaze_cursor()
            self._update_cal_camera_preview()

        self.root.after(CAL_LEAD_MS, self._cal_begin_sampling)

    def _draw_cal_dot(self, r):
        color = CAL_COLORS[self._cal_point_idx % len(CAL_COLORS)]
        self.canvas.delete("cal_dot")
        self._dot(self._cal_sx, self._cal_sy, max(r, 6), color, tag="cal_dot")
        self._crosshair(self._cal_sx, self._cal_sy, max(r, 6), tag="cal_dot")

    def _cal_begin_sampling(self):
        self._cal_collecting = True
        self._cal_start_time = time.perf_counter()
        self._cal_collect()
        self._cal_pulse()

    def _cal_pulse(self):
        """Oscillate dot between CAL_PULSE_MIN and CAL_PULSE_MAX every half-cycle."""
        if not self._cal_collecting:
            return
        self._cal_pulse_large = not self._cal_pulse_large
        r = CAL_PULSE_MAX if self._cal_pulse_large else CAL_PULSE_MIN
        self._draw_cal_dot(r)
        self._cal_pulse_after = self.root.after(CAL_PULSE_MS, self._cal_pulse)

    def _cal_collect(self):
        if not self._cal_collecting:
            return

        elapsed_ms = (time.perf_counter() - self._cal_start_time) * 1000
        iris = self.tracker.get_iris()
        # Discard first CAL_SETTLE_MS to skip blink/saccade artefacts from dot appearance
        if iris and elapsed_ms >= CAL_SETTLE_MS:
            self._cal_samples.append(iris)

        if elapsed_ms < CAL_DWELL_MS:
            self.root.after(GAZE_MS, self._cal_collect)
        else:
            self._cal_collecting = False
            if self._cal_pulse_after:
                self.root.after_cancel(self._cal_pulse_after)
                self._cal_pulse_after = None
            self._cal_point_done()

    def _cal_on_click(self):
        """Early advance on click: settle time must have passed and >= 5 clean samples."""
        if self._cal_collecting:
            elapsed_ms = (time.perf_counter() - self._cal_start_time) * 1000
            if elapsed_ms >= CAL_SETTLE_MS and len(self._cal_samples) >= 5:
                self._cal_collecting = False
                if self._cal_pulse_after:
                    self.root.after_cancel(self._cal_pulse_after)
                    self._cal_pulse_after = None
                self._cal_point_done()

    def _cal_point_done(self):
        samples = self._cal_samples

        # Fewer than 10 clean samples → tracking was lost; retry this point
        if len(samples) < 10:
            self.canvas.delete("cal_dot")
            self.canvas.delete("cal_warn")
            self._txt(self.cx, self.cy - 24,
                      "Lost tracking — please redo this point",
                      size=20, color=YELLOW, tag="cal_warn")
            self._txt(self.cx, self.cy + 24,
                      f"({len(samples)} samples collected, need at least 10)",
                      size=15, color="#888888", tag="cal_warn")
            print(f"[Calibration] Point {self._cal_point_idx}: "
                  f"only {len(samples)} samples — retrying")
            self.root.after(1400, self._cal_next_point)   # redo without incrementing
            return

        avg_features = tuple(float(np.mean([s[i] for s in samples])) for i in range(6))
        ix, iy = avg_features[0], avg_features[1]
        print(f"[Calibration] Point {self._cal_point_idx}: {len(samples)} samples  "
              f"iris=({ix:.4f}, {iy:.4f})  screen=({self._cal_sx}, {self._cal_sy})")

        self._cal_iris_pts.append(avg_features)
        self._cal_screen_pts.append((self._cal_sx, self._cal_sy))
        self._cal_rows_local.append({
            "participant_id": self.participant_id,
            "point_id":       self._cal_point_idx,
            "target_x":       self._cal_sx,
            "target_y":       self._cal_sy,
            "iris_x":         round(ix, 6),
            "iris_y":         round(iy, 6),
        })

        # Re-fit model incrementally; polynomial model needs >= 6 points
        if len(self._cal_iris_pts) >= 6:
            self.gaze_model.fit(self._cal_iris_pts, self._cal_screen_pts)

        # Flash green, then advance
        self.canvas.delete("cal_dot")
        self._dot(self._cal_sx, self._cal_sy, CAL_DOT_R, GREEN, tag="cal_dot")
        self._crosshair(self._cal_sx, self._cal_sy, CAL_DOT_R, tag="cal_dot")
        self._cal_point_idx += 1
        self.root.after(320, self._cal_next_point)

    # -- Calibration overlay: live gaze cursor (50ms) ---------------
    def _update_cal_gaze_cursor(self):
        if not self._cal_cursor_running:
            return
        self.canvas.delete("gaze_cursor")
        if self.gaze_model.is_fitted:
            iris = self.tracker.get_iris()
            if iris:
                result = self.gaze_model.predict(iris)
                if result is None:
                    self.root.after(50, self._update_cal_gaze_cursor)
                    return
                gx, gy = int(result[0]), int(result[1])
                r = 12
                self.canvas.create_oval(
                    gx - r, gy - r, gx + r, gy + r,
                    outline=RED, width=2, fill="", tags="gaze_cursor")
                self.canvas.create_line(
                    gx - r, gy, gx + r, gy,
                    fill=RED, width=1, tags="gaze_cursor")
                self.canvas.create_line(
                    gx, gy - r, gx, gy + r,
                    fill=RED, width=1, tags="gaze_cursor")
                self._txt(gx, gy + r + 12, "Gaze",
                          size=11, color=RED, tag="gaze_cursor")
        self.root.after(50, self._update_cal_gaze_cursor)

    # -- Calibration overlay: camera preview 120x90 (100ms) ----------
    def _update_cal_camera_preview(self):
        if not self._cal_cursor_running:
            self._cal_preview_ref = None
            return
        self.canvas.delete("cal_preview")
        frame = self.tracker.get_frame()
        if frame is not None:
            # Resize to 120×90 and convert BGR→RGB→PhotoImage
            small = cv2.resize(frame, (120, 90), interpolation=cv2.INTER_NEAREST)
            rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            pil   = Image.fromarray(rgb)
            self._cal_preview_ref = ImageTk.PhotoImage(pil)
            bx, by = 4, 30
            self.canvas.create_rectangle(
                bx - 2, by - 2, bx + 122, by + 92,
                outline="white", width=1, fill="", tags="cal_preview")
            self.canvas.create_image(
                bx + 60, by + 45,
                image=self._cal_preview_ref, tags="cal_preview")
        self._txt(64, 18, "Camera", size=11, color=FG, tag="cal_preview")
        self.root.after(100, self._update_cal_camera_preview)

    # -- Finish calibration -----------------------------------------
    def _finish_calibration(self):
        n = len(self._cal_iris_pts)
        if n < 4:
            self._clear()
            self._txt(self.cx, self.cy - 80,
                      "Calibration Failed", size=30, bold=True, color=RED)
            self._txt(self.cx, self.cy,
                      f"Only {n} points recorded (need >= 4).\n"
                      "Ensure your face is visible and well-lit.",
                      size=18, color="#cccccc")
            self._rect_btn(self.cx, self.cy + 120,
                           "Try Again", self._show_calibration_intro,
                           w=240, h=58)
            return

        self._cal_cursor_running = False
        self.gaze_model.fit(self._cal_iris_pts, self._cal_screen_pts)
        self.cal_rows.extend(self._cal_rows_local)
        append_csv(
            os.path.join(RAW_DIR, "calibration.csv"),
            CAL_FIELDNAMES,
            self._cal_rows_local,
        )

        self._start_validation()

    # ==============================================================
    #  Validation phase
    # ==============================================================
    def _start_validation(self):
        self._val_point_idx = 0
        self._val_results   = []
        self._clear()

        self._txt(self.cx, self.cy - 150,
                  "Calibration Validation", size=34, bold=True)
        self._txt(self.cx, self.cy - 85,
                  "4 new dots will appear one at a time.",
                  size=18, color="#cccccc")
        self._txt(self.cx, self.cy - 35,
                  "Simply look at each dot — no clicking needed.\n"
                  "Your gaze accuracy will be measured.",
                  size=16, color="#aaaaaa")

        self._rect_btn(self.cx, self.cy + 110,
                       "Start Validation", self._val_next_point, w=280, h=62)

    def _val_next_point(self):
        if self._val_point_idx >= len(VAL_POINTS_PCT):
            self._show_validation_results()
            return

        xp, yp = VAL_POINTS_PCT[self._val_point_idx]
        self._val_sx = int(self.sw * xp / 100)
        self._val_sy = int(self.sh * yp / 100)

        self._clear()

        n   = self._val_point_idx + 1
        tot = len(VAL_POINTS_PCT)
        self._txt(self.cx, 48,
                  "Look at the dot", size=22, bold=True, color=FG)
        self._txt(self.sw - 28, 28,
                  f"Point {n} of {tot}",
                  size=18, color="#888888", anchor="e")

        self._dot(self._val_sx, self._val_sy, 25, "#00ACC1", tag="val_dot")
        self._crosshair(self._val_sx, self._val_sy, 25, tag="val_dot")

        self._val_samples     = []
        self._val_collecting  = False
        self._val_start_time  = 0.0
        self.root.after(VAL_LEAD_MS, self._val_begin_sampling)

    def _val_begin_sampling(self):
        self._val_collecting = True
        self._val_start_time = time.perf_counter()
        self._val_collect()

    def _val_collect(self):
        if not self._val_collecting:
            return

        iris = self.tracker.get_iris()
        if iris and self.gaze_model.is_fitted:
            result = self.gaze_model.predict(iris)
            if result is not None:
                self._val_samples.append(result)

        elapsed_ms = (time.perf_counter() - self._val_start_time) * 1000

        if elapsed_ms < VAL_DWELL_MS:
            self.root.after(GAZE_MS, self._val_collect)
        else:
            self._val_collecting = False
            self._val_point_done()

    def _val_point_done(self):
        tx, ty = self._val_sx, self._val_sy

        if self._val_samples:
            gx = float(np.mean([s[0] for s in self._val_samples]))
            gy = float(np.mean([s[1] for s in self._val_samples]))
        else:
            gx, gy = float(tx), float(ty)

        error_px  = math.hypot(gx - tx, gy - ty)
        error_deg = px_to_deg(error_px, self._viewing_distance_cm)

        self._val_results.append({
            "target_x":   tx,
            "target_y":   ty,
            "gaze_x":     round(gx, 2),
            "gaze_y":     round(gy, 2),
            "error_deg":  round(error_deg, 3),
            "has_sample": len(self._val_samples) > 0,
        })

        # Flash green then advance
        self.canvas.delete("val_dot")
        self._dot(self._val_sx, self._val_sy, 25, GREEN, tag="val_dot")
        self._val_point_idx += 1
        self.root.after(350, self._val_next_point)

    # -- Validation results screen ----------------------------------
    def _show_validation_results(self):
        errors     = [r["error_deg"] for r in self._val_results]
        mean_error = float(np.mean(errors)) if errors else 0.0
        label, label_color = quality_label(mean_error)

        print(f"Calibration quality: {label} | Mean error: {mean_error:.2f} deg")

        # Append one row per validation point to calibration.csv
        val_rows = []
        for i, r in enumerate(self._val_results):
            val_rows.append({
                "participant_id": self.participant_id,
                "point_id":       i,
                "target_x":       r["target_x"],
                "target_y":       r["target_y"],
                "gaze_x":         r["gaze_x"],
                "gaze_y":         r["gaze_y"],
                "error_deg":      r["error_deg"],
                "mean_error_deg": round(mean_error, 3),
                "quality_label":  label,
            })
        append_csv(
            os.path.join(RAW_DIR, "calibration.csv"),
            CAL_FIELDNAMES,
            val_rows,
        )

        self._clear()

        # -- Title and quality label --------------------------------
        self._txt(self.cx, 52, "Calibration Results", size=32, bold=True)
        self._txt(self.cx, 114, label.upper(), size=48, bold=True,
                  color=label_color)

        # -- Mean error readout ------------------------------------
        self._txt(self.cx, 178,
                  f"Mean Error:  {mean_error:.2f}\u00b0",
                  size=28, color=FG)

        # -- Accuracy bar ------------------------------------------
        meter_x = self.cx - 300
        meter_y = 220
        meter_w = 600
        meter_h = 28
        # Full bar = 0° error; empty bar = QUALITY_FAIR (4.0°) or worse
        fill_frac = max(0.0, 1.0 - mean_error / QUALITY_FAIR)
        fill_w    = int(meter_w * fill_frac)

        self.canvas.create_rectangle(
            meter_x, meter_y, meter_x + meter_w, meter_y + meter_h,
            fill="#333333", outline="#555555")
        if fill_w > 0:
            self.canvas.create_rectangle(
                meter_x, meter_y, meter_x + fill_w, meter_y + meter_h,
                fill=label_color, outline="")

        for thresh, tick_lbl in [
            (QUALITY_EXCELLENT, f"{QUALITY_EXCELLENT}\u00b0"),
            (QUALITY_GOOD,      f"{QUALITY_GOOD}\u00b0"),
            (QUALITY_FAIR,      f"{QUALITY_FAIR}\u00b0"),
        ]:
            tick_x = meter_x + int(meter_w * (1.0 - thresh / QUALITY_FAIR))
            self.canvas.create_line(
                tick_x, meter_y - 4, tick_x, meter_y + meter_h + 4,
                fill="#888888", width=1)
            self._txt(tick_x, meter_y + meter_h + 16,
                      tick_lbl, size=11, color="#666666")

        # -- Validation table --------------------------------------
        col_x = [self.cx - 310, self.cx - 140, self.cx + 30,
                 self.cx + 180, self.cx + 315]
        hdr_y = 316

        for cx_, hdr in zip(col_x,
                            ["Point", "Target", "Predicted",
                             "Error (\u00b0)", "Status"]):
            self._txt(cx_, hdr_y, hdr, size=14, bold=True, color="#aaaaaa")

        self.canvas.create_line(
            self.cx - 370, hdr_y + 16, self.cx + 370, hdr_y + 16,
            fill="#444444", width=1)

        row_y = hdr_y + 34
        for i, r in enumerate(self._val_results):
            good         = r["error_deg"] < QUALITY_GOOD   # < 2.5° → checkmark
            status_char  = "\u2713" if good else "\u2717"
            status_color = GREEN    if good else RED
            target_str   = f"({r['target_x']}, {r['target_y']})"
            pred_str     = f"({r['gaze_x']:.0f}, {r['gaze_y']:.0f})"

            self._txt(col_x[0], row_y, f"P{i + 1}",   size=14, color=FG)
            self._txt(col_x[1], row_y, target_str,     size=13, color="#cccccc")
            self._txt(col_x[2], row_y, pred_str,       size=13, color="#cccccc")
            self._txt(col_x[3], row_y,
                      f"{r['error_deg']:.2f}\u00b0",   size=14, color=FG)
            self._txt(col_x[4], row_y, status_char,
                      size=18, bold=True, color=status_color)

            if i < len(self._val_results) - 1:
                self.canvas.create_line(
                    self.cx - 370, row_y + 14, self.cx + 370, row_y + 14,
                    fill="#2a2a2a", width=1)
            row_y += 32

        # -- Threshold legend --------------------------------------
        legend_y = row_y + 22
        self._txt(self.cx, legend_y,
                  f"Excellent < {QUALITY_EXCELLENT}\u00b0  |  "
                  f"Good < {QUALITY_GOOD}\u00b0  |  "
                  f"Fair < {QUALITY_FAIR}\u00b0  |  "
                  f"Poor \u2265 {QUALITY_FAIR}\u00b0",
                  size=13, color="#666666")

        # -- Action buttons ----------------------------------------
        btn_y = self.sh - 90

        if label in ("Excellent", "Good"):
            self._rect_btn(self.cx, btn_y,
                           "Proceed to Experiment  ->",
                           self._show_instructions,
                           w=340, h=62, color=GREEN)

        elif label == "Fair":
            self._txt(self.cx, btn_y - 66,
                      "Your calibration is acceptable. You may still proceed.",
                      size=15, color=ORANGE)
            self._rect_btn(self.cx - 190, btn_y,
                           "Proceed Anyway  ->",
                           self._show_instructions,
                           w=290, h=58, color=ORANGE)
            self._rect_btn(self.cx + 190, btn_y,
                           "Recalibrate",
                           self._show_calibration_intro,
                           w=260, h=58, color=GREY)

        else:  # Poor — proceeding is blocked
            self._txt(self.cx, btn_y - 66,
                      "Accuracy too low — please recalibrate.",
                      size=16, color=RED)
            self._rect_btn(self.cx, btn_y,
                           "Recalibrate",
                           self._show_calibration_intro,
                           w=260, h=62, color=RED)

    # ==============================================================
    #  SCREEN 4  -  Instructions
    # ==============================================================
    def _show_instructions(self):
        self._clear()
        self._txt(self.cx, self.cy - 240,
                  "Instructions", size=32, bold=True)

        items = [
            ("[1]", "A series of face photographs will appear one at a time."),
            ("[2]", "Each image is shown for 4 seconds."),
            ("[3]", "Before each image, look at the fixation cross ( + ) to reset your gaze."),
            ("[4]", "Simply look naturally at each face — no button presses needed."),
            ("[5]", "Do not move your head. Stay at the same distance as during calibration."),
            ("[6]", "Gaze data is saved automatically when the session ends."),
        ]
        y = self.cy - 165
        for icon, text in items:
            self._txt(self.cx - 340, y, icon, size=18, anchor="w")
            self._txt(self.cx - 295, y, text, size=16, color="#cccccc", anchor="w")
            y += 48

        img_count = len(self.images)
        est_min   = round(img_count * (FIXATION_MS + DISPLAY_MS + BLANK_MS) / 60000, 1)
        self._txt(self.cx, y + 18,
                  f"{img_count} images  |  ~{est_min} minutes",
                  size=15, color="#666666")

        self._rect_btn(self.cx, self.sh - 76,
                       "Begin Experiment  ->", self._start_experiment,
                       w=320, h=62)

    # ==============================================================
    #  SCREEN 5  -  Experiment loop
    # ==============================================================
    def _start_experiment(self):
        self._trial_idx = 0
        if not self.images:
            self._show_no_images_warning()
            return
        self._run_trial()

    def _show_no_images_warning(self):
        self._clear()
        self._txt(self.cx, self.cy - 50,
                  "No Images Found", size=26, bold=True, color=RED)
        self._txt(self.cx, self.cy + 20,
                  "Add images to:\n"
                  "data/stimuli/real/\n"
                  "data/stimuli/gan_fake/\n"
                  "data/stimuli/diffusion_fake/",
                  size=16, color="#aaaaaa")
        self._rect_btn(self.cx, self.cy + 160,
                       "Finish", self._show_thankyou, w=200, h=52)

    # -- Trial ------------------------------------------------------
    def _run_trial(self):
        if self._trial_idx >= len(self.images):
            self._save_gaze()
            self._show_thankyou()
            return

        self._current_trial = self.images[self._trial_idx]

        self._clear()
        self._fixation_cross()
        self._progress_strip(self._trial_idx, len(self.images))
        self.root.after(FIXATION_MS, self._show_image)

    def _show_image(self):
        self._clear()
        trial = self._current_trial

        try:
            pil = Image.open(trial["path"])
            max_w = int(self.sw * 0.82)
            max_h = int(self.sh * 0.84)
            pil.thumbnail((max_w, max_h), Image.LANCZOS)
            tk_img = ImageTk.PhotoImage(pil)
            self._tk_img_ref = tk_img
            self.canvas.create_image(self.cx, self.cy, image=tk_img,
                                     anchor="center")
        except Exception as exc:
            self._txt(self.cx, self.cy,
                      f"[Image load error]\n{exc}", size=15, color=RED)

        self._progress_strip(self._trial_idx, len(self.images))

        self._gaze_buf  = []
        self._recording = True
        self._record_gaze()
        self.root.after(DISPLAY_MS, self._end_image)

    def _record_gaze(self):
        if not self._recording:
            return
        iris = self.tracker.get_iris()
        if iris and self.gaze_model.is_fitted:
            result = self.gaze_model.predict(iris)
            if result is None:
                self._gaze_after_id = self.root.after(GAZE_MS, self._record_gaze)
                return
            gx, gy = result
            t = self._current_trial
            self._gaze_buf.append({
                "timestamp":      int(time.time() * 1000),
                "x":              round(gx, 2),
                "y":              round(gy, 2),
                "participant_id": self.participant_id,
                "image_id":       t["image_id"],
                "label":          t["label"],
                "category":       t["category"],
            })
        self._gaze_after_id = self.root.after(GAZE_MS, self._record_gaze)

    def _end_image(self):
        self._recording = False
        if self._gaze_after_id:
            self.root.after_cancel(self._gaze_after_id)
            self._gaze_after_id = None
        self.gaze_rows.extend(self._gaze_buf)

        self._clear()
        self._trial_idx += 1
        self.root.after(BLANK_MS, self._run_trial)

    # -- Gaze data persistence --------------------------------------
    def _save_gaze(self):
        if not self.gaze_rows:
            return
        append_csv(
            os.path.join(RAW_DIR, "gaze.csv"),
            ["timestamp", "x", "y", "participant_id",
             "image_id", "label", "category"],
            self.gaze_rows,
        )

    # ==============================================================
    #  SCREEN 6  -  Thank you
    # ==============================================================
    def _show_thankyou(self):
        self._clear()
        n_img  = self._trial_idx
        n_gaze = len(self.gaze_rows)

        self._txt(self.cx, self.cy - 160,
                  "OK", size=64, color=GREEN, bold=True)
        self._txt(self.cx, self.cy - 78,
                  "Thank You!", size=36, bold=True)
        self._txt(self.cx, self.cy,
                  f"Session complete  -  participant  {self.participant_id}",
                  size=18, color="#cccccc")
        self._txt(self.cx, self.cy + 54,
                  f"{n_img} images viewed   |   {n_gaze} gaze samples recorded",
                  size=15, color="#888888")
        self._txt(self.cx, self.cy + 100,
                  "Saved to:   data/raw/gaze.csv   and   data/raw/calibration.csv",
                  size=14, color="#555555")

        self._rect_btn(self.cx - 150, self.cy + 196,
                       "Run Another", self._restart, w=220, h=56)
        self._rect_btn(self.cx + 150, self.cy + 196,
                       "Quit", self._quit, w=220, h=56, color="#555555")

    # ==============================================================
    #  Restart / Quit
    # ==============================================================
    def _restart(self):
        self.gaze_rows                 = []
        self.cal_rows                  = []
        self.participant_id            = None
        self._trial_idx                = 0
        self._on_welcome               = False
        self._setup_active             = False
        self._setup_dist_cal_msg       = ""
        self._setup_dist_cal_msg_until = 0.0
        self._viewing_distance_cm      = float(VIEWING_DISTANCE_CM)
        self.gaze_model                = GazeModel(self.sw, self.sh)
        self._show_welcome()

    def _quit(self):
        self.tracker.stop()
        self.root.destroy()

    # -- Entry point ------------------------------------------------
    def run(self):
        self.root.mainloop()


# ==============================================================================
if __name__ == '__main__':
    app = ExperimentApp()
    app.run()
