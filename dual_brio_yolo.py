"""
dual_brio_yolo.py
Runs YOLO inference on both Logitech Brio cameras and displays
bounding boxes side by side in a single window.

Supports both:
  - Ultralytics .pt  model  (slower, no TensorRT required)
  - TensorRT     .engine    (fast, recommended on Jetson AGX Orin)

Usage:
    # First run: export .pt → .engine (do this once, takes ~2 min)
    python3 dual_brio_yolo.py --export --model yolov8n.pt

    # Normal run with TensorRT engine
    python3 dual_brio_yolo.py --model yolov8n.engine

    # Normal run with plain .pt model
    python3 dual_brio_yolo.py --model yolov8n.pt

Controls:
    Q / ESC  — quit
    S        — save screenshot
    +  / -   — raise / lower confidence threshold
"""

import argparse
import sys
import time
import cv2
import numpy as np

# ── Configuration ─────────────────────────────────────────────────────────────
CAM_INDEX_0    = 0      # First  Brio  (/dev/video0)
CAM_INDEX_1    = 4      # Second Brio  (/dev/video4)
CAPTURE_WIDTH  = 1280
CAPTURE_HEIGHT = 720
CAPTURE_FPS    = 30
DISPLAY_WIDTH  = 960    # Width of each pane in the output window
DISPLAY_HEIGHT = 540
CONF_THRESHOLD = 0.45   # Starting confidence threshold (raise/lower with +/-)
CONF_STEP      = 0.05
WINDOW_TITLE   = "Dual Brio YOLO  |  Q=quit  S=screenshot  +/-=confidence"

# Bounding box colours per camera (BGR)
BOX_COLOR_CAM0 = (0, 255, 0)    # green
BOX_COLOR_CAM1 = (0, 200, 255)  # yellow
LABEL_BG_ALPHA = 0.55           # translucency of label background
# ──────────────────────────────────────────────────────────────────────────────


# ── Colour palette for 80 COCO classes ───────────────────────────────────────
_RNG = np.random.default_rng(42)
_CLASS_COLORS = [
    tuple(int(c) for c in color)
    for color in _RNG.integers(80, 220, size=(80, 3))
]

def class_color(class_id: int) -> tuple:
    return _CLASS_COLORS[int(class_id) % len(_CLASS_COLORS)]


# ── Drawing helpers ───────────────────────────────────────────────────────────
def draw_detections(frame: np.ndarray, boxes, conf_thresh: float) -> np.ndarray:
    """
    Draw bounding boxes and labels onto frame in-place.
    `boxes` is the ultralytics result.boxes object.
    Returns the annotated frame.
    """
    overlay = frame.copy()
    font      = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness  = 2

    for box in boxes:
        conf = float(box.conf[0])
        if conf < conf_thresh:
            continue

        cls_id = int(box.cls[0])
        label  = boxes.data  # accessed below via model.names
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = class_color(cls_id)

        # Box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # Label text
        cls_name  = box._model_names[cls_id] if hasattr(box, '_model_names') \
                    else str(cls_id)
        label_txt = f"{cls_name} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(
            label_txt, font, font_scale, thickness)

        # Semi-transparent label background
        lx1, ly1 = x1, max(y1 - th - baseline - 4, 0)
        lx2, ly2 = x1 + tw + 4, y1
        cv2.rectangle(overlay, (lx1, ly1), (lx2, ly2), color, -1)
        cv2.addWeighted(overlay, LABEL_BG_ALPHA,
                        frame,   1 - LABEL_BG_ALPHA, 0, frame)

        cv2.putText(frame, label_txt,
                    (x1 + 2, y1 - baseline - 2),
                    font, font_scale, (255, 255, 255), thickness)

    return frame


def draw_detections_v2(frame: np.ndarray, result, conf_thresh: float,
                       model_names: dict) -> np.ndarray:
    """
    Cleaner draw path that takes the raw result and model.names dict.
    Preferred — avoids the private _model_names attribute.
    """
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness  = 2

    if result.boxes is None or len(result.boxes) == 0:
        return frame

    for box in result.boxes:
        conf   = float(box.conf[0])
        if conf < conf_thresh:
            continue
        cls_id   = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color    = class_color(cls_id)
        cls_name = model_names.get(cls_id, str(cls_id))
        label    = f"{cls_name} {conf:.2f}"

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # Label pill
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        pill_y1 = max(y1 - th - baseline - 6, 0)
        pill_y2 = y1
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, pill_y1), (x1 + tw + 6, pill_y2),
                      color, -1)
        cv2.addWeighted(overlay, LABEL_BG_ALPHA,
                        frame,   1 - LABEL_BG_ALPHA, 0, frame)
        cv2.putText(frame, label,
                    (x1 + 3, y1 - baseline - 3),
                    font, font_scale, (255, 255, 255), thickness)

    return frame


def draw_hud(canvas: np.ndarray, fps: float,
             conf_thresh: float, n0: int, n1: int) -> None:
    """Draw FPS, confidence, and detection counts onto the combined canvas."""
    h, w  = canvas.shape[:2]
    half  = w // 2
    font  = cv2.FONT_HERSHEY_SIMPLEX
    white = (255, 255, 255)
    black = (0, 0, 0)
    scale = 0.6
    thick = 2

    def put(text, x, y):
        cv2.putText(canvas, text, (x + 1, y + 1), font, scale, black, thick)
        cv2.putText(canvas, text, (x,     y    ), font, scale, white, thick)

    put(f"Cam {CAM_INDEX_0}  |  {n0} det",  10,        28)
    put(f"Cam {CAM_INDEX_1}  |  {n1} det",  half + 10, 28)
    put(f"{fps:.1f} fps  conf>{conf_thresh:.2f}",
        w - 200, 28)

    # Divider
    cv2.line(canvas, (half, 0), (half, h), (60, 60, 60), 1)


# ── Camera helpers ────────────────────────────────────────────────────────────
def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open /dev/video{index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          CAPTURE_FPS)
    cap.set(cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG"))
    return cap


def read_frame(cap: cv2.VideoCapture, idx: int) -> np.ndarray:
    """Read a frame; return a black error frame if read fails."""
    ret, frame = cap.read()
    if ret:
        return frame
    blank = np.zeros((DISPLAY_HEIGHT, DISPLAY_WIDTH, 3), dtype=np.uint8)
    cv2.putText(blank, f"Camera {idx} — no signal",
                (20, DISPLAY_HEIGHT // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 200), 2)
    return blank


# ── Export helper ─────────────────────────────────────────────────────────────
def export_to_engine(pt_path: str) -> str:
    """Export a .pt model to TensorRT .engine and return the engine path."""
    from ultralytics import YOLO
    print(f"Exporting {pt_path} → TensorRT engine …")
    print("This runs once and takes ~2 minutes on AGX Orin.")
    model = YOLO(pt_path)
    model.export(
        format="engine",
        device=0,
        half=True,           # FP16 — best speed/accuracy on Orin
        workspace=4,         # GB of GPU memory for TRT builder
        batch=1,
    )
    engine_path = pt_path.replace(".pt", ".engine")
    print(f"Engine saved to: {engine_path}")
    return engine_path


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default="yolov8n.pt",
        help="Path to .pt or .engine model file")
    parser.add_argument(
        "--export", action="store_true",
        help="Export --model (.pt) to TensorRT .engine then exit")
    args = parser.parse_args()

    # ── Optional export step ──────────────────────────────────────────────────
    if args.export:
        if not args.model.endswith(".pt"):
            sys.exit("--export requires a .pt model path")
        export_to_engine(args.model)
        sys.exit(0)

    # ── Load model ────────────────────────────────────────────────────────────
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit(
            "ultralytics not found.\n"
            "Install with:  pip install ultralytics --break-system-packages\n"
            "Or inside a venv: pip install ultralytics"
        )

    print(f"Loading model: {args.model}")
    model = YOLO(args.model, task='detect')
    # Warm up (compiles CUDA kernels on first call)
    print("Warming up model …")
    dummy = np.zeros((CAPTURE_HEIGHT, CAPTURE_WIDTH, 3), dtype=np.uint8)
    model(dummy, verbose=False)
    print("Model ready.\n")

    names = model.names  # {0: 'person', 1: 'bicycle', …}

    # ── Open cameras ──────────────────────────────────────────────────────────
    print(f"Opening camera {CAM_INDEX_0} …")
    cap0 = open_camera(CAM_INDEX_0)
    print(f"Opening camera {CAM_INDEX_1} …")
    cap1 = open_camera(CAM_INDEX_1)

    # ── Window ────────────────────────────────────────────────────────────────
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, DISPLAY_WIDTH * 2, DISPLAY_HEIGHT)

    conf_thresh    = CONF_THRESHOLD
    screenshot_n   = 0
    fps            = 0.0
    frame_count    = 0
    t_start        = time.perf_counter()

    print("Running. Controls: Q/ESC=quit  S=screenshot  +/-=confidence\n")

    try:
        while True:
            frame0 = read_frame(cap0, CAM_INDEX_0)
            frame1 = read_frame(cap1, CAM_INDEX_1)

            # ── Inference ─────────────────────────────────────────────────────
            # Engine was exported with batch=1 so run each frame separately
            result0 = model(frame0, conf=conf_thresh, verbose=False)[0]
            result1 = model(frame1, conf=conf_thresh, verbose=False)[0]

            n0 = len(result0.boxes) if result0.boxes is not None else 0
            n1 = len(result1.boxes) if result1.boxes is not None else 0

            # ── Draw boxes ────────────────────────────────────────────────────
            frame0 = draw_detections_v2(frame0, result0, conf_thresh, names)
            frame1 = draw_detections_v2(frame1, result1, conf_thresh, names)

            # ── Compose side-by-side canvas ───────────────────────────────────
            left  = cv2.resize(frame0, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
            right = cv2.resize(frame1, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
            canvas = np.concatenate([left, right], axis=1)

            # ── FPS (rolling 30-frame window) ─────────────────────────────────
            frame_count += 1
            if frame_count % 30 == 0:
                fps     = 30.0 / (time.perf_counter() - t_start)
                t_start = time.perf_counter()

            draw_hud(canvas, fps, conf_thresh, n0, n1)
            cv2.imshow(WINDOW_TITLE, canvas)

            # ── Key handling ──────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("s"), ord("S")):
                fname = f"screenshot_{screenshot_n:04d}.png"
                cv2.imwrite(fname, canvas)
                screenshot_n += 1
                print(f"Saved {fname}")
            elif key == ord("+"):
                conf_thresh = min(0.95, round(conf_thresh + CONF_STEP, 2))
                print(f"Confidence threshold: {conf_thresh:.2f}")
            elif key == ord("-"):
                conf_thresh = max(0.05, round(conf_thresh - CONF_STEP, 2))
                print(f"Confidence threshold: {conf_thresh:.2f}")

    finally:
        cap0.release()
        cap1.release()
        cv2.destroyAllWindows()
        print("Cameras released. Bye!")


if __name__ == "__main__":
    main()