"""
main_pipeline.py
Full integrated pipeline:
  Cameras → YOLO + stereo depth → LLM target selection → IK → ROS 2 → Isaac Sim

Usage:
    # Type commands at the terminal:
    python3 main_pipeline.py --model yolov8n.engine

    # Single-shot test mode (no interactive input):
    python3 main_pipeline.py --model yolov8n.engine --command "pick up the bottle"

Controls in viewer window:
    Space    — type a command in terminal
    H        — send robot to home position
    Q / ESC  — quit
"""

import argparse
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np

# Local imports
from llm_target_selector import LLMTargetSelector
from robot_controller    import RobotController, camera_to_world

# Reuse machinery from stereo_yolo_depth.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stereo_yolo_depth import (
    CameraThread, open_camera, sample_depth, draw_boxes_scaled, draw_hud,
    class_color,
    CAM_INDEX_0, CAM_INDEX_1, CAPTURE_WIDTH, CAPTURE_HEIGHT,
    DISPLAY_WIDTH, DISPLAY_HEIGHT, CONF_THRESHOLD,
)


# ── Detection list builder ────────────────────────────────────────────────────
def build_detection_list(result0, disp, focal_px, baseline_mm, names,
                         conf_thresh: float, max_objects: int = 10) -> list:
    """
    Take YOLO result + disparity map, return a list of dicts the LLM can read.
    """
    if result0 is None or result0.boxes is None or len(result0.boxes) == 0:
        return []
    detections = []
    for box in result0.boxes:
        conf = float(box.conf[0])
        if conf < conf_thresh:
            continue
        cls_id   = int(box.cls[0])
        cls_name = names.get(cls_id, str(cls_id))
        depth_m  = sample_depth(box.xyxy[0], disp, focal_px, baseline_mm,
                                disp_scale=2.0)
        if depth_m is None:
            continue
        # Compute centre pixel of box
        x1, y1, x2, y2 = box.xyxy[0]
        cx = (float(x1) + float(x2)) / 2.0
        cy = (float(y1) + float(y2)) / 2.0
        # Back-project to 3D using camera intrinsics (focal + principal point)
        # We approximate principal point as image centre for simplicity
        ppx = CAPTURE_WIDTH  / 2.0
        ppy = CAPTURE_HEIGHT / 2.0
        x_m = (cx - ppx) * depth_m / focal_px
        y_m = (cy - ppy) * depth_m / focal_px
        z_m = depth_m
        detections.append({
            "class": cls_name,
            "x":     float(x_m),
            "y":     float(y_m),
            "z":     float(z_m),
            "conf":  conf,
            "box":   [int(x1), int(y1), int(x2), int(y2)],
        })
    # Sort by confidence and cap
    detections.sort(key=lambda d: d["conf"], reverse=True)
    return detections[:max_objects]


# ── Command thread (terminal input) ──────────────────────────────────────────
class CommandReader:
    """Reads commands from stdin in a background thread."""
    def __init__(self):
        self.queue   = queue.Queue()
        self._stop   = threading.Event()
        self.thread  = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                line = input("\nCommand > ").strip()
                if line:
                    self.queue.put(line)
            except EOFError:
                break

    def get_nowait(self):
        try:
            return self.queue.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        self._stop.set()


# ── Compute thread (perception only) ─────────────────────────────────────────
def compute_loop(cam0, cam1, model, stereo, cuda_stream,
                 map0x_gpu, map0y_gpu, map1x_gpu, map1y_gpu,
                 shared, ctrl):
    while ctrl["running"]:
        f0 = cam0.read(); f1 = cam1.read()
        if f0 is None or f1 is None:
            continue
        f0g = cv2.cuda_GpuMat(f0); f1g = cv2.cuda_GpuMat(f1)
        r0g = cv2.cuda.remap(f0g, map0x_gpu, map0y_gpu,
                             cv2.INTER_LINEAR, stream=cuda_stream)
        r1g = cv2.cuda.remap(f1g, map1x_gpu, map1y_gpu,
                             cv2.INTER_LINEAR, stream=cuda_stream)
        g0  = cv2.cuda.cvtColor(r0g, cv2.COLOR_BGR2GRAY, stream=cuda_stream)
        g1  = cv2.cuda.cvtColor(r1g, cv2.COLOR_BGR2GRAY, stream=cuda_stream)
        h0  = cv2.cuda.resize(g0, (640, 360), stream=cuda_stream)
        h1  = cv2.cuda.resize(g1, (640, 360), stream=cuda_stream)
        dg  = stereo.compute(h0, h1, cuda_stream)
        s0g = cv2.cuda.resize(r0g, (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                              stream=cuda_stream)
        s1g = cv2.cuda.resize(r1g, (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                              stream=cuda_stream)
        cuda_stream.waitForCompletion()
        rect0_small = s0g.download()
        rect1_small = s1g.download()
        disp        = dg.download().astype(np.float32) / 16.0

        result0 = None
        if ctrl["yolo_on"]:
            rect0_full = r0g.download()
            result0    = model(rect0_full, conf=ctrl["conf_thresh"],
                               verbose=False)[0]
        shared.payload = (rect0_small, rect1_small, disp, result0)


class SharedState:
    def __init__(self): self.payload = None


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   default="yolov8n.engine")
    parser.add_argument("--calib",   default="stereo_calib.npz")
    parser.add_argument("--llm",     default="llama3.1:8b")
    parser.add_argument("--command", default=None,
                        help="If set, run this command once then exit")
    parser.add_argument("--no-ros",  action="store_true",
                        help="Dry-run mode without ROS 2 publishing")
    args = parser.parse_args()

    # ── Calibration ───────────────────────────────────────────────────────────
    data        = np.load(args.calib)
    K0,D0       = data["K0"], data["D0"]
    K1,D1       = data["K1"], data["D1"]
    R, T        = data["R"],  data["T"]
    img_size    = tuple(data["img_size"].tolist())
    baseline_mm = float(data["baseline_mm"])
    print(f"Calibration: baseline={baseline_mm:.1f}mm")

    R0,R1,P0,P1,Q,_,_ = cv2.stereoRectify(K0,D0,K1,D1,img_size,R,T,alpha=0.3)
    focal_px = float(P0[0,0])
    map0x,map0y = cv2.initUndistortRectifyMap(K0,D0,R0,P0,img_size,cv2.CV_32FC1)
    map1x,map1y = cv2.initUndistortRectifyMap(K1,D1,R1,P1,img_size,cv2.CV_32FC1)
    map0x_gpu=cv2.cuda_GpuMat(map0x); map0y_gpu=cv2.cuda_GpuMat(map0y)
    map1x_gpu=cv2.cuda_GpuMat(map1x); map1y_gpu=cv2.cuda_GpuMat(map1y)

    stereo      = cv2.cuda.createStereoBM(numDisparities=128, blockSize=15)
    cuda_stream = cv2.cuda_Stream()

    # ── YOLO ─────────────────────────────────────────────────────────────────
    from ultralytics import YOLO
    print(f"Loading YOLO: {args.model}")
    model = YOLO(args.model, task="detect")
    model(np.zeros((720, 1280, 3), dtype=np.uint8), verbose=False)
    names = model.names

    # ── LLM ──────────────────────────────────────────────────────────────────
    print(f"Connecting to LLM ({args.llm})…")
    llm = LLMTargetSelector(model=args.llm)
    print("LLM ready.")

    # ── Robot ────────────────────────────────────────────────────────────────
    print("Initialising robot controller…")
    robot = RobotController(use_ros=not args.no_ros)
    print("Robot ready.")

    # ── Cameras ──────────────────────────────────────────────────────────────
    cap0=open_camera(CAM_INDEX_0); cap1=open_camera(CAM_INDEX_1)
    cam0=CameraThread(cap0,"cam0"); cam1=CameraThread(cap1,"cam1")
    while cam0.read() is None or cam1.read() is None: time.sleep(0.05)
    print("Cameras ready.")

    shared = SharedState()
    ctrl   = {"running": True, "conf_thresh": CONF_THRESHOLD, "yolo_on": True}

    compute_t = threading.Thread(
        target=compute_loop,
        args=(cam0, cam1, model, stereo, cuda_stream,
              map0x_gpu, map0y_gpu, map1x_gpu, map1y_gpu, shared, ctrl),
        daemon=True)
    compute_t.start()

    # Wait for first perception result
    while shared.payload is None: time.sleep(0.05)
    print("\nPipeline running.\n")

    # ── Single-command mode ──────────────────────────────────────────────────
    if args.command:
        print(f"Command: {args.command}")
        time.sleep(1.0)  # let the camera stabilise
        _, _, disp, result0 = shared.payload
        detections = build_detection_list(
            result0, disp, focal_px, baseline_mm, names,
            ctrl["conf_thresh"])
        print(f"Detected: {[d['class'] for d in detections]}")
        target = llm.select(args.command, detections)
        if target:
            print(f"Target: {target['class']} at "
                  f"({target['x']:+.2f}, {target['y']:+.2f}, {target['z']:.2f})")
            print(f"Action: {target['action']}  Reason: {target['reason']}")
            robot.move_to((target['x'], target['y'], target['z']))
        else:
            print("No actionable target.")
        ctrl["running"] = False
        compute_t.join(timeout=2.0)
        cam0.stop(); cam1.stop(); cap0.release(); cap1.release()
        robot.shutdown()
        return

    # ── Interactive mode ─────────────────────────────────────────────────────
    win = "Robot Perception"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, DISPLAY_WIDTH*2, DISPLAY_HEIGHT)

    cmd_reader = CommandReader()
    print("Type commands at the terminal (e.g. 'pick up the bottle')")
    print("In viewer: H=home, Q=quit\n")

    fps         = 0.0
    fc          = 0
    t0          = time.perf_counter()
    sx = DISPLAY_WIDTH  / CAPTURE_WIDTH
    sy = DISPLAY_HEIGHT / CAPTURE_HEIGHT

    try:
        while True:
            payload = shared.payload
            if payload is None:
                cv2.waitKey(1); continue
            rect0_small, rect1_small, disp, result0 = payload

            # Draw boxes on display
            d0 = rect0_small.copy()
            d1 = rect1_small.copy()
            for img in (d0, d1):
                for y in range(0, img.shape[0], 60):
                    cv2.line(img, (0,y), (img.shape[1],y), (0,200,0), 1)
            if ctrl["yolo_on"]:
                d0 = draw_boxes_scaled(
                    d0, result0, disp, focal_px, baseline_mm,
                    ctrl["conf_thresh"], names,
                    disp_scale=2.0, sx=sx, sy=sy)
            canvas = np.concatenate([d0, d1], axis=1)

            fc += 1
            if fc % 20 == 0:
                fps = 20.0 / (time.perf_counter() - t0)
                t0 = time.perf_counter()
            draw_hud(canvas, fps, ctrl["conf_thresh"],
                     ctrl["yolo_on"], False, 128)
            cv2.imshow(win, canvas)

            # ── Check for terminal command ──────────────────────────────────
            cmd = cmd_reader.get_nowait()
            if cmd:
                detections = build_detection_list(
                    result0, disp, focal_px, baseline_mm, names,
                    ctrl["conf_thresh"])
                print(f"\n[Pipeline] Detected: {[d['class'] for d in detections]}")
                if not detections:
                    print("[Pipeline] No objects detected, ignoring command")
                else:
                    target = llm.select(cmd, detections)
                    if target:
                        print(f"[Pipeline] Target: {target['class']}  "
                              f"action={target['action']}  reason={target['reason']}")
                        print(f"[Pipeline] Moving to ({target['x']:+.2f}, "
                              f"{target['y']:+.2f}, {target['z']:.2f})")
                        robot.move_to(
                            (target['x'], target['y'], target['z']))
                    else:
                        print("[Pipeline] No valid target selected")

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("h"), ord("H")):
                print("[Pipeline] Sending robot to home")
                robot.home()

    finally:
        ctrl["running"] = False
        compute_t.join(timeout=2.0)
        cam0.stop(); cam1.stop()
        cap0.release(); cap1.release()
        cmd_reader.stop()
        cv2.destroyAllWindows()
        robot.shutdown()
        print("Done.")


if __name__ == "__main__":
    main()