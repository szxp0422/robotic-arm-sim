"""
dual_brio_viewer.py
Displays both Logitech Brio cameras side by side in a single window.

Usage:
    python3 dual_brio_viewer.py

Controls:
    Q or ESC  — quit
    S         — save a screenshot of the combined frame

The script auto-detects which /dev/video* indices correspond to your
two Brio cameras. If auto-detection fails, set CAM_INDEX_0 and
CAM_INDEX_1 manually at the top of the file.
"""

import sys
import time
import cv2
import numpy as np

# ── Configuration ─────────────────────────────────────────────────────────────
CAM_INDEX_0   = 0   # Set to an int (e.g. 0) to skip auto-detection
CAM_INDEX_1   = 4   # Set to an int (e.g. 2) to skip auto-detection
DISPLAY_WIDTH = 960    # Width of each camera feed in the output window
DISPLAY_HEIGHT = 540   # Height of each camera feed in the output window
CAPTURE_WIDTH = 1280   # Width to request from each camera
CAPTURE_HEIGHT = 720  # Height to request from each camera
CAPTURE_FPS   = 30     # FPS to request from each camera
WINDOW_TITLE  = "Dual Brio Viewer  |  Q/ESC = quit  |  S = screenshot"
# ──────────────────────────────────────────────────────────────────────────────


def find_camera_indices(max_index: int = 10) -> list:
    """Return the indices of all accessible video capture devices."""
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                found.append(i)
        cap.release()
    return found


def open_camera(index: int) -> cv2.VideoCapture:
    """Open a camera at the given index with Brio-friendly settings."""
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera at index {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          CAPTURE_FPS)
    # MJPG gives the Brio much better USB bandwidth than raw YUYV
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    return cap


def build_side_by_side(
    frame_left: np.ndarray,
    frame_right: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Resize both frames and concatenate them horizontally."""
    left  = cv2.resize(frame_left,  (width, height))
    right = cv2.resize(frame_right, (width, height))
    return np.concatenate([left, right], axis=1)


def draw_overlay(canvas: np.ndarray, fps: float, cam0: int, cam1: int) -> None:
    """Draw camera labels and FPS counter directly onto canvas."""
    h, w = canvas.shape[:2]
    half  = w // 2
    font  = cv2.FONT_HERSHEY_SIMPLEX
    color = (255, 255, 255)
    shadow = (0, 0, 0)
    scale = 0.65
    thick = 2

    labels = [
        (10,            f"Camera {cam0} (Brio)"),
        (half + 10,     f"Camera {cam1} (Brio)"),
    ]
    for x, text in labels:
        cv2.putText(canvas, text, (x + 1, 31), font, scale, shadow, thick)
        cv2.putText(canvas, text, (x,     30), font, scale, color,  thick)

    fps_text = f"{fps:.1f} fps"
    (tw, _), _ = cv2.getTextSize(fps_text, font, scale, thick)
    cv2.putText(canvas, fps_text, (w - tw - 9, 31), font, scale, shadow, thick)
    cv2.putText(canvas, fps_text, (w - tw - 10, 30), font, scale, color, thick)

    # Thin divider line between the two feeds
    cv2.line(canvas, (half, 0), (half, h), (80, 80, 80), 1)


def main() -> None:
    # ── Camera discovery ──────────────────────────────────────────────────────
    idx0, idx1 = CAM_INDEX_0, CAM_INDEX_1

    if idx0 is None or idx1 is None:
        print("Auto-detecting cameras …")
        indices = find_camera_indices()
        if len(indices) < 2:
            sys.exit(
                f"Error: found {len(indices)} camera(s) but need 2. "
                "Set CAM_INDEX_0 / CAM_INDEX_1 manually if your devices "
                "are not enumerated as /dev/video0–9."
            )
        idx0, idx1 = indices[0], indices[1]
        print(f"Using camera indices: {idx0} and {idx1}")

    # ── Open cameras ──────────────────────────────────────────────────────────
    print(f"Opening camera {idx0} …")
    cap0 = open_camera(idx0)
    print(f"Opening camera {idx1} …")
    cap1 = open_camera(idx1)

    actual_w0 = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h0 = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_w1 = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h1 = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  cam{idx0}: {actual_w0}×{actual_h0}")
    print(f"  cam{idx1}: {actual_w1}×{actual_h1}")

    # ── Window setup ──────────────────────────────────────────────────────────
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, DISPLAY_WIDTH * 2, DISPLAY_HEIGHT)

    screenshot_count = 0
    fps = 0.0
    frame_count = 0
    t_start = time.perf_counter()

    print("\nViewer running. Press Q or ESC to quit, S to save a screenshot.\n")

    try:
        while True:
            ret0, frame0 = cap0.read()
            ret1, frame1 = cap1.read()

            # If a frame is dropped, show a black placeholder rather than crash
            if not ret0:
                frame0 = np.zeros((DISPLAY_HEIGHT, DISPLAY_WIDTH, 3),
                                  dtype=np.uint8)
                cv2.putText(frame0, f"Camera {idx0} — no signal",
                            (20, DISPLAY_HEIGHT // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 200), 2)
            if not ret1:
                frame1 = np.zeros((DISPLAY_HEIGHT, DISPLAY_WIDTH, 3),
                                  dtype=np.uint8)
                cv2.putText(frame1, f"Camera {idx1} — no signal",
                            (20, DISPLAY_HEIGHT // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 200), 2)

            canvas = build_side_by_side(frame0, frame1,
                                        DISPLAY_WIDTH, DISPLAY_HEIGHT)
            draw_overlay(canvas, fps, idx0, idx1)
            cv2.imshow(WINDOW_TITLE, canvas)

            # FPS calculation (rolling over 30 frames)
            frame_count += 1
            if frame_count % 30 == 0:
                elapsed = time.perf_counter() - t_start
                fps = 30 / elapsed
                t_start = time.perf_counter()

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                break
            if key in (ord("s"), ord("S")):
                filename = f"screenshot_{screenshot_count:04d}.png"
                cv2.imwrite(filename, canvas)
                screenshot_count += 1
                print(f"Saved {filename}")

    finally:
        cap0.release()
        cap1.release()
        cv2.destroyAllWindows()
        print("Cameras released. Bye!")


if __name__ == "__main__":
    main()