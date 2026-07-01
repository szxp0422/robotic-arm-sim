"""
stereo_calibrate_charuco.py
Stereo calibration using a ChArUco board displayed on any monitor.
No printing required.

Workflow:
    1. Generate the board image and display it fullscreen on a monitor
       python3 stereo_calibrate_charuco.py --show-board

    2. Collect calibration frames (point both cameras at the monitor)
       python3 stereo_calibrate_charuco.py

    3. View live depth after calibration
       python3 stereo_calibrate_charuco.py --depth

Controls during collection:
    SPACE  — capture current pair (auto-captures when board found in both)
    A      — toggle auto-capture
    Q/ESC  — done collecting, run calibration
"""

import argparse
import glob
import os
import sys
import time

import cv2
import cv2.aruco as aruco
import numpy as np

# ── Configuration ─────────────────────────────────────────────────────────────
CAM_INDEX_0     = 0
CAM_INDEX_1     = 4
CAPTURE_WIDTH   = 1280
CAPTURE_HEIGHT  = 720
CAPTURE_FPS     = 30

# ChArUco board parameters
CHARUCO_COLS        = 11      # number of squares wide
CHARUCO_ROWS        = 8       # number of squares tall
SQUARE_SIZE_MM      = 20.0    # measured on-screen with ruler
MARKER_SIZE_MM      = 15.0    # ~75% of square size
ARUCO_DICT          = aruco.DICT_5X5_100

CALIB_DIR           = "calib_charuco"
CALIB_FILE          = "stereo_calib.npz"
BOARD_IMAGE_FILE    = "charuco_board.png"
MIN_PAIRS           = 15
DISPLAY_WIDTH       = 800
DISPLAY_HEIGHT      = 450
AUTO_CAPTURE_DELAY  = 2.5     # seconds between auto-captures
# ──────────────────────────────────────────────────────────────────────────────


# ── Board setup ───────────────────────────────────────────────────────────────
def make_board():
    dictionary = aruco.getPredefinedDictionary(ARUCO_DICT)
    board = aruco.CharucoBoard(
        (CHARUCO_COLS, CHARUCO_ROWS),
        SQUARE_SIZE_MM,
        MARKER_SIZE_MM,
        dictionary,
    )
    return board, dictionary


def generate_board_image(board, path: str = BOARD_IMAGE_FILE,
                         px_per_mm: float = 8.0):
    """Save the board as a PNG. Display this fullscreen on your monitor."""
    w = int(CHARUCO_COLS * SQUARE_SIZE_MM * px_per_mm)
    h = int(CHARUCO_ROWS * SQUARE_SIZE_MM * px_per_mm)
    img = board.generateImage((w, h), marginSize=20, borderBits=1)
    cv2.imwrite(path, img)
    print(f"Board image saved to '{path}'")
    print(f"  Display it fullscreen on a monitor.")
    print(f"  Then measure one square on-screen with a ruler and update")
    print(f"  SQUARE_SIZE_MM in this script if it differs from "
          f"{SQUARE_SIZE_MM:.0f}mm.")
    return img


# ── Camera helpers ────────────────────────────────────────────────────────────
def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open /dev/video{index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          CAPTURE_FPS)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
    return cap


def read_frame(cap: cv2.VideoCapture) -> np.ndarray:
    ret, frame = cap.read()
    return frame if ret else np.zeros(
        (CAPTURE_HEIGHT, CAPTURE_WIDTH, 3), dtype=np.uint8)


# ── ChArUco detection ─────────────────────────────────────────────────────────
def detect_charuco(gray: np.ndarray, board, dictionary):
    """
    Returns (charuco_corners, charuco_ids, n_corners) or (None, None, 0).
    Uses CharucoDetector API (OpenCV 4.8+).
    """
    charuco_params  = aruco.CharucoParameters()
    detector_params = aruco.DetectorParameters()
    refine_params   = aruco.RefineParameters()
    detector = aruco.CharucoDetector(
        board, charuco_params, detector_params, refine_params)

    charuco_corners, charuco_ids, _, _ = detector.detectBoard(gray)

    if charuco_ids is None or len(charuco_ids) < 20:
        return None, None, 0

    return charuco_corners, charuco_ids, len(charuco_ids)


def draw_detection(frame: np.ndarray, corners, ids, n: int,
                   board, dictionary) -> np.ndarray:
    out = frame.copy()
    if corners is not None and ids is not None:
        aruco.drawDetectedCornersCharuco(out, corners, ids)
    return out


# ── Stage 1: Collect ──────────────────────────────────────────────────────────
def collect(cap0, cap1, board, dictionary) -> int:
    os.makedirs(CALIB_DIR, exist_ok=True)
    existing = len(glob.glob(f"{CALIB_DIR}/left_*.png"))
    idx = existing

    print(f"\n── COLLECTION MODE ──────────────────────────────────────────────")
    print(f"  Display '{BOARD_IMAGE_FILE}' fullscreen on a monitor.")
    print(f"  Move both cameras to view it from different angles.")
    print(f"  A = toggle auto-capture (default ON)")
    print(f"  SPACE = manual capture")
    print(f"  Q / ESC = done")
    print(f"  Already have {existing} pairs.\n")

    win = "ChArUco Calibration — Collection  |  A=auto  SPACE=capture  Q=done"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, DISPLAY_WIDTH * 2, DISPLAY_HEIGHT)

    auto_capture   = True
    last_capture   = 0.0

    try:
        while True:
            f0 = read_frame(cap0)
            f1 = read_frame(cap1)

            g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
            g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)

            c0, ids0, n0 = detect_charuco(g0, board, dictionary)
            c1, ids1, n1 = detect_charuco(g1, board, dictionary)

            both = (n0 >= 20 and n1 >= 20 and
                min(n0, n1) / max(n0, n1) >= 0.4)

            d0 = draw_detection(f0, c0, ids0, n0, board, dictionary)
            d1 = draw_detection(f1, c1, ids1, n1, board, dictionary)

            # Status banners
            color = (0, 220, 0) if both else (0, 80, 220)
            mode_str = "AUTO" if auto_capture else "MANUAL"
            msg = (f"BOTH DETECTED ({n0}/{n1} corners) [{idx} pairs] [{mode_str}]"
                   if both
                   else f"Corners: cam0={n0}  cam1={n1}  [{idx} pairs] [{mode_str}]")
            for d in (d0, d1):
                cv2.rectangle(d, (0, 0), (d.shape[1], 38), (0, 0, 0), -1)
                cv2.putText(d, msg, (8, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            left  = cv2.resize(d0, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
            right = cv2.resize(d1, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
            canvas = np.concatenate([left, right], axis=1)
            cv2.imshow(win, canvas)

            now = time.perf_counter()
            do_capture = False
            if both:
                if auto_capture and (now - last_capture) > AUTO_CAPTURE_DELAY:
                    do_capture = True

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("a"), ord("A")):
                auto_capture = not auto_capture
                print(f"  Auto-capture: {'ON' if auto_capture else 'OFF'}")
            elif key == ord(" ") and both:
                do_capture = True

            if do_capture:
                cv2.imwrite(f"{CALIB_DIR}/left_{idx:04d}.png",  f0)
                cv2.imwrite(f"{CALIB_DIR}/right_{idx:04d}.png", f1)
                print(f"  Captured pair {idx:04d}  "
                      f"(corners: {n0}/{n1})")
                idx += 1
                last_capture = now

    finally:
        cv2.destroyAllWindows()

    print(f"\nCollection done — {idx} total pairs.")
    return idx


# ── Stage 2: Calibrate ────────────────────────────────────────────────────────
def calibrate(board, dictionary) -> dict:
    left_files  = sorted(glob.glob(f"{CALIB_DIR}/left_*.png"))
    right_files = sorted(glob.glob(f"{CALIB_DIR}/right_*.png"))

    if len(left_files) < MIN_PAIRS:
        sys.exit(f"Need at least {MIN_PAIRS} pairs, only {len(left_files)} found.")

    print(f"\n── CALIBRATION ──────────────────────────────────────────────────")
    print(f"  Processing {len(left_files)} image pairs …")

    all_corners0, all_ids0 = [], []
    all_corners1, all_ids1 = [], []
    img_size = None
    rejected = 0

    for lf, rf in zip(left_files, right_files):
        img0 = cv2.imread(lf)
        img1 = cv2.imread(rf)
        g0   = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
        g1   = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)

        if img_size is None:
            img_size = (g0.shape[1], g0.shape[0])

        c0, ids0, n0 = detect_charuco(g0, board, dictionary)
        c1, ids1, n1 = detect_charuco(g1, board, dictionary)

        # Reject pairs where one camera sees far fewer corners than the other
        # (ratio < 0.4 means one camera saw less than 40% of what the other saw)
        if n0 >= 20 and n1 >= 20:
            ratio = min(n0, n1) / max(n0, n1)
            if ratio >= 0.4:
                all_corners0.append(c0)
                all_ids0.append(ids0)
                all_corners1.append(c1)
                all_ids1.append(ids1)
            else:
                rejected += 1
        else:
            rejected += 1

    valid = len(all_corners0)
    print(f"  Valid: {valid}  |  Rejected: {rejected}")

    if valid < MIN_PAIRS:
        sys.exit(f"Only {valid} valid pairs — need {MIN_PAIRS}.")

    print("  Calibrating individual cameras …")
    # CALIB_RATIONAL_MODEL fits an 8-coeff distortion model, good for wide-angle
    flags_ind = cv2.CALIB_RATIONAL_MODEL

    # ChArUco corner IDs map directly into board.getChessboardCorners().
    # We build (obj_points, img_points) by looking up each detected ID.
    board_obj = board.getChessboardCorners()  # (total_corners, 3) float32

    def ids_to_obj_img(all_corners, all_ids):
        """Convert detected ChArUco corners+ids to calibrateCamera inputs."""
        obj_out, img_out = [], []
        for corners, ids in zip(all_corners, all_ids):
            ids_flat = ids.flatten().astype(int)
            # Sort by ID so ordering is deterministic
            order = np.argsort(ids_flat)
            ids_sorted = ids_flat[order]
            pts_sorted = corners[order]
            obj = board_obj[ids_sorted].astype(np.float32)   # (N,3)
            img = pts_sorted.reshape(-1, 1, 2).astype(np.float32)
            obj_out.append(obj)
            img_out.append(img)
        return obj_out, img_out

    obj0_ind, img0_ind = ids_to_obj_img(all_corners0, all_ids0)
    obj1_ind, img1_ind = ids_to_obj_img(all_corners1, all_ids1)

    rms0, K0, D0, _, _ = cv2.calibrateCamera(
        obj0_ind, img0_ind, img_size, None, None, flags=flags_ind)
    rms1, K1, D1, _, _ = cv2.calibrateCamera(
        obj1_ind, img1_ind, img_size, None, None, flags=flags_ind)

    print(f"  Cam0 RMS: {rms0:.4f} px")
    print(f"  Cam1 RMS: {rms1:.4f} px")

    # ── Stereo calibration ────────────────────────────────────────────────────
    # For each frame, find corners present in BOTH cameras, sorted by ID so
    # the obj/img point arrays are aligned correctly.
    print("  Running stereo calibration …")
    obj_pts, img_pts0, img_pts1 = [], [], []

    for c0, ids0, c1, ids1 in zip(
            all_corners0, all_ids0, all_corners1, all_ids1):
        ids0_flat = ids0.flatten().astype(int)
        ids1_flat = ids1.flatten().astype(int)
        common = np.intersect1d(ids0_flat, ids1_flat)
        if len(common) < 6:
            continue

        # Index each camera's corners by position of common IDs in sorted order
        idx0 = np.array([np.where(ids0_flat == i)[0][0] for i in common])
        idx1 = np.array([np.where(ids1_flat == i)[0][0] for i in common])

        obj_pts.append(
            board_obj[common].astype(np.float32))          # (N,3)
        img_pts0.append(
            c0[idx0].reshape(-1, 1, 2).astype(np.float32))
        img_pts1.append(
            c1[idx1].reshape(-1, 1, 2).astype(np.float32))

    print(f"  Stereo pairs with >=6 common corners: {len(obj_pts)}")

    # Do NOT fix intrinsics — planar calibration targets (all Z=0) cause
    # stereoCalibrate to diverge when intrinsics are fixed. Let it refine
    # everything jointly, which resolves the degeneracy.
    stereo_flags = (
        cv2.CALIB_RATIONAL_MODEL      |  # 8-coeff distortion
        cv2.CALIB_USE_INTRINSIC_GUESS    # start from our good per-cam result
    )
    rms_s, K0, D0, K1, D1, R, T, E, F = cv2.stereoCalibrate(
        obj_pts, img_pts0, img_pts1,
        K0, D0, K1, D1,
        img_size,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7),
        flags=stereo_flags,
    )
    print(f"  Stereo RMS: {rms_s:.4f} px  (good if < 1.0)")

    print("  Computing rectification …")
    R0, R1, P0, P1, Q, _, _ = cv2.stereoRectify(
        K0, D0, K1, D1, img_size, R, T, alpha=0)

    map0x, map0y = cv2.initUndistortRectifyMap(
        K0, D0, R0, P0, img_size, cv2.CV_32FC1)
    map1x, map1y = cv2.initUndistortRectifyMap(
        K1, D1, R1, P1, img_size, cv2.CV_32FC1)

    baseline_mm = float(np.linalg.norm(T))
    print(f"  Baseline: {baseline_mm:.1f} mm")

    calib = dict(
        K0=K0, D0=D0, K1=K1, D1=D1,
        R=R, T=T, E=E, F=F,
        R0=R0, R1=R1, P0=P0, P1=P1, Q=Q,
        map0x=map0x, map0y=map0y,
        map1x=map1x, map1y=map1y,
        img_size=np.array(img_size),
        rms_stereo=rms_s,
        baseline_mm=baseline_mm,
    )
    np.savez(CALIB_FILE, **calib)
    print(f"  Saved to '{CALIB_FILE}'")
    return calib


# ── Threaded camera reader ────────────────────────────────────────────────────
import threading

class CameraThread:
    """Reads frames in a background thread so cap.read() never blocks the main loop."""
    def __init__(self, cap, name="cam"):
        self.cap   = cap
        self.frame = None
        self.lock  = threading.Lock()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.thread.start()

    def _run(self):
        while not self._stop.is_set():
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = frame

    def read(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self._stop.set()
        self.thread.join()


# ── Stage 3: Live depth ───────────────────────────────────────────────────────
def live_depth(cap0, cap1, calib: dict):
    map0x, map0y = calib["map0x"], calib["map0y"]
    map1x, map1y = calib["map1x"], calib["map1y"]

    # Recompute rectification maps with alpha=0.5 — less aggressive crop,
    # reduces the black borders that cause the "double image" artefact
    K0  = calib["K0"];  D0  = calib["D0"]
    K1  = calib["K1"];  D1  = calib["D1"]
    R   = calib["R"];   T   = calib["T"]
    img_size = tuple(calib["img_size"].tolist())

    R0, R1, P0, P1, Q, _, _ = cv2.stereoRectify(
        K0, D0, K1, D1, img_size, R, T,
        alpha=0.3,   # 0=max crop (no black), 1=keep all pixels (has black)
    )
    map0x, map0y = cv2.initUndistortRectifyMap(K0, D0, R0, P0, img_size, cv2.CV_32FC1)
    map1x, map1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, img_size, cv2.CV_32FC1)

    # Upload rectification maps to GPU for faster remap
    map0x_gpu = cv2.cuda_GpuMat(map0x)
    map0y_gpu = cv2.cuda_GpuMat(map0y)
    map1x_gpu = cv2.cuda_GpuMat(map1x)
    map1y_gpu = cv2.cuda_GpuMat(map1y)

    # CUDA StereoBM
    stereo      = cv2.cuda.createStereoBM(numDisparities=256, blockSize=15)
    cuda_stream = cv2.cuda_Stream()

    # Threaded camera readers — eliminates sequential blocking reads
    cam0 = CameraThread(cap0, "cam0")
    cam1 = CameraThread(cap1, "cam1")

    # Wait for first frames
    while cam0.read() is None or cam1.read() is None:
        time.sleep(0.05)

    win = "Live Depth  |  D=disparity  R=rectified  Q=quit  +/-=numDisp"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, DISPLAY_WIDTH * 2, DISPLAY_HEIGHT)

    show_disp   = False
    fps         = 0.0
    fc          = 0
    t0          = time.perf_counter()
    num_disp    = 256

    try:
        while True:
            f0 = cam0.read()
            f1 = cam1.read()
            if f0 is None or f1 is None:
                continue

            # GPU remap (rectify)
            f0_gpu    = cv2.cuda_GpuMat(f0)
            f1_gpu    = cv2.cuda_GpuMat(f1)
            rect0_gpu = cv2.cuda.remap(f0_gpu, map0x_gpu, map0y_gpu,
                                       cv2.INTER_LINEAR, stream=cuda_stream)
            rect1_gpu = cv2.cuda.remap(f1_gpu, map1x_gpu, map1y_gpu,
                                       cv2.INTER_LINEAR, stream=cuda_stream)

            # Convert to grayscale on GPU
            g0_gpu = cv2.cuda.cvtColor(rect0_gpu, cv2.COLOR_BGR2GRAY,
                                       stream=cuda_stream)
            g1_gpu = cv2.cuda.cvtColor(rect1_gpu, cv2.COLOR_BGR2GRAY,
                                       stream=cuda_stream)

            # Compute disparity on GPU
            disp_raw = stereo.compute(g0_gpu, g1_gpu, cuda_stream)
            cuda_stream.waitForCompletion()

            rect0 = rect0_gpu.download()
            rect1 = rect1_gpu.download()
            disp  = disp_raw.download().astype(np.float32) / 16.0

            # Colour-map disparity
            disp_vis   = cv2.normalize(disp, None, 0, 255,
                                       cv2.NORM_MINMAX, cv2.CV_8U)
            disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_TURBO)

            if show_disp:
                canvas = cv2.resize(disp_color,
                                    (DISPLAY_WIDTH * 2, DISPLAY_HEIGHT))
            else:
                for img in (rect0, rect1):
                    for y in range(0, img.shape[0], 60):
                        cv2.line(img, (0, y), (img.shape[1], y),
                                 (0, 200, 0), 1)
                l = cv2.resize(rect0, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
                r = cv2.resize(rect1, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
                canvas = np.concatenate([l, r], axis=1)

            fc += 1
            if fc % 20 == 0:
                fps = 20.0 / (time.perf_counter() - t0)
                t0  = time.perf_counter()

            cv2.putText(canvas, f"{fps:.1f} fps  nDisp={num_disp}",
                        (canvas.shape[1] - 220, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow(win, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("d"), ord("D")):
                show_disp = True
            elif key in (ord("r"), ord("R")):
                show_disp = False
            elif key == ord("+") and num_disp < 256:
                num_disp = min(256, num_disp + 16)
                stereo.setNumDisparities(num_disp)
            elif key == ord("-") and num_disp > 16:
                num_disp = max(16, num_disp - 16)
                stereo.setNumDisparities(num_disp)

    finally:
        cam0.stop()
        cam1.stop()
        cv2.destroyAllWindows()


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show-board", action="store_true",
                        help="Generate board image and display it fullscreen")
    parser.add_argument("--depth", action="store_true",
                        help="Live depth view using saved calibration")
    parser.add_argument("--calibrate-only", action="store_true",
                        help="Re-run calibration on existing images")
    args = parser.parse_args()

    board, dictionary = make_board()

    if args.show_board:
        img = generate_board_image(board)
        win = "ChArUco Board — display this fullscreen on your monitor  |  Q=close"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.imshow(win, img)
        print("\nPress Q to close this window.")
        while True:
            if cv2.waitKey(50) & 0xFF in (ord("q"), ord("Q"), 27):
                break
        cv2.destroyAllWindows()
        return

    if args.depth:
        data   = np.load(CALIB_FILE)
        calib  = dict(data)
        print(f"Loaded calibration — RMS={calib['rms_stereo']:.3f} px  "
              f"baseline={calib['baseline_mm']:.1f} mm")
        cap0 = open_camera(CAM_INDEX_0)
        cap1 = open_camera(CAM_INDEX_1)
        try:
            live_depth(cap0, cap1, calib)
        finally:
            cap0.release()
            cap1.release()
        return

    if not args.calibrate_only:
        cap0 = open_camera(CAM_INDEX_0)
        cap1 = open_camera(CAM_INDEX_1)
        try:
            n = collect(cap0, cap1, board, dictionary)
        finally:
            cap0.release()
            cap1.release()
        if n < MIN_PAIRS:
            sys.exit(f"Not enough pairs ({n}/{MIN_PAIRS}). Collect more.")

    calib = calibrate(board, dictionary)
    print(f"\nDone!  RMS={calib['rms_stereo']:.4f} px  "
          f"baseline={calib['baseline_mm']:.1f} mm")
    print(f"Run:  python3 stereo_calibrate_charuco.py --depth")


if __name__ == "__main__":
    main()