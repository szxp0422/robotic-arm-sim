"""
stereo_yolo_depth.py  —  pipelined version
Two-thread producer/consumer architecture:

  CameraThreads (×2) ──► ComputeThread ──► DisplayThread
                          (GPU + YOLO)      (draw + imshow)

The display thread's imshow (21ms) overlaps with the compute thread's
GPU work (~36ms), so effective throughput approaches the compute limit.

Usage:
    python3 stereo_yolo_depth.py --model yolov8n.engine
    python3 stereo_yolo_depth.py --model yolov8n.pt

Controls:
    D / R    — disparity / rectified view
    Y        — toggle YOLO
    + / -    — confidence threshold
    [ / ]    — numDisparities
    S        — screenshot
    Q / ESC  — quit
"""

import argparse, os, queue, sys, threading, time
import cv2, numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
CAM_INDEX_0    = 0
CAM_INDEX_1    = 4
CAPTURE_WIDTH  = 1280
CAPTURE_HEIGHT = 720
CAPTURE_FPS    = 30
CALIB_FILE     = "stereo_calib.npz"
DISPLAY_WIDTH  = 960
DISPLAY_HEIGHT = 540
CONF_THRESHOLD = 0.45
CONF_STEP      = 0.05
# ─────────────────────────────────────────────────────────────────────────────

_RNG          = np.random.default_rng(42)
_CLASS_COLORS = [tuple(int(c) for c in col)
                 for col in _RNG.integers(80, 220, size=(80, 3))]
def class_color(cid): return _CLASS_COLORS[int(cid) % 80]


# ── Camera thread ─────────────────────────────────────────────────────────────
class CameraThread:
    def __init__(self, cap, name="cam"):
        self.cap   = cap; self.frame = None
        self.lock  = threading.Lock()
        self._stop = threading.Event()
        threading.Thread(target=self._run, name=name, daemon=True).start()
    def _run(self):
        while not self._stop.is_set():
            ret, frame = self.cap.read()
            if ret:
                with self.lock: self.frame = frame
    def read(self):
        with self.lock:
            return np.ascontiguousarray(self.frame) if self.frame is not None else None
    def stop(self): self._stop.set()


def open_camera(index):
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC,       cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          CAPTURE_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   4)
    return cap


# ── Depth sampling ────────────────────────────────────────────────────────────
def sample_depth(box_xyxy, disp, focal_px, baseline_mm, disp_scale=1.0):
    x1,y1,x2,y2 = map(int, box_xyxy)
    sx = disp.shape[1] / CAPTURE_WIDTH
    sy = disp.shape[0] / CAPTURE_HEIGHT
    pad = 8
    x1c=max(int(x1*sx)+pad,0); y1c=max(int(y1*sy)+pad,0)
    x2c=min(int(x2*sx)-pad,disp.shape[1])
    y2c=min(int(y2*sy)-pad,disp.shape[0])
    if x2c<=x1c or y2c<=y1c: return None
    valid = disp[y1c:y2c, x1c:x2c]; valid = valid[valid > 1.0]
    if len(valid) < 10: return None
    d = float(np.median(valid)) * disp_scale
    return (focal_px * baseline_mm) / d / 1000.0 if d > 0 else None


# ── Drawing ───────────────────────────────────────────────────────────────────
def draw_boxes_scaled(frame, result, disp, focal_px, baseline_mm,
                      conf_thresh, names, disp_scale=1.0, sx=1.0, sy=1.0):
    if result is None or result.boxes is None or len(result.boxes) == 0:
        return frame
    font=cv2.FONT_HERSHEY_SIMPLEX; scale=0.5; thick=2
    for box in result.boxes:
        conf = float(box.conf[0])
        if conf < conf_thresh: continue
        cid   = int(box.cls[0]); color = class_color(cid)
        depth = sample_depth(box.xyxy[0], disp, focal_px, baseline_mm, disp_scale)
        x1 = int(box.xyxy[0][0]*sx); y1 = int(box.xyxy[0][1]*sy)
        x2 = int(box.xyxy[0][2]*sx); y2 = int(box.xyxy[0][3]*sy)
        cv2.rectangle(frame, (x1,y1), (x2,y2), color, thick)
        label = (f"{names.get(cid,str(cid))} {conf:.2f}  {depth:.2f}m"
                 if depth else f"{names.get(cid,str(cid))} {conf:.2f}")
        (tw,th),bl = cv2.getTextSize(label, font, scale, thick)
        py1 = max(y1-th-bl-4, 0); ov = frame.copy()
        cv2.rectangle(ov, (x1,py1), (x1+tw+4,y1), color, -1)
        cv2.addWeighted(ov, 0.55, frame, 0.45, 0, frame)
        cv2.putText(frame, label, (x1+2,y1-bl-2), font, scale, (255,255,255), thick)
    return frame


def draw_hud(canvas, fps, conf, yolo_on, show_disp, num_disp):
    font=cv2.FONT_HERSHEY_SIMPLEX; w=canvas.shape[1]; scale=0.6; thick=2
    def put(text, x, y):
        cv2.putText(canvas,text,(x+1,y+1),font,scale,(0,0,0),thick)
        cv2.putText(canvas,text,(x,  y  ),font,scale,(255,255,255),thick)
    mode = "DISP" if show_disp else "RECT"
    ystr = "YOLO:ON" if yolo_on else "YOLO:OFF"
    put(f"{mode}  {ystr}  conf>{conf:.2f}  nDisp={num_disp}", 10, 28)
    put(f"{fps:.1f} fps", w-100, 28)
    if not show_disp:
        h = canvas.shape[0]
        cv2.line(canvas, (w//2,0), (w//2,h), (60,60,60), 1)


# ── Shared state (compute → display) ─────────────────────────────────────────
class SharedState:
    """Lock-free single-slot buffer — compute writes, display reads latest."""
    def __init__(self):
        self.lock    = threading.Lock()
        self.payload = None   # (rect0_small, rect1_small, disp, result0)
    def put(self, payload):
        with self.lock: self.payload = payload
    def get(self):
        with self.lock: return self.payload


# ── Compute thread ────────────────────────────────────────────────────────────
def compute_loop(cam0, cam1, model, stereo, cuda_stream,
                 map0x_gpu, map0y_gpu, map1x_gpu, map1y_gpu,
                 shared, ctrl):
    """
    Runs GPU pipeline + YOLO continuously.
    ctrl is a dict of live parameters: conf_thresh, yolo_on, running
    """
    while ctrl["running"]:
        f0 = cam0.read(); f1 = cam1.read()
        if f0 is None or f1 is None:
            continue

        # GPU upload + rectify
        f0g = cv2.cuda_GpuMat(f0); f1g = cv2.cuda_GpuMat(f1)
        r0g = cv2.cuda.remap(f0g, map0x_gpu, map0y_gpu,
                             cv2.INTER_LINEAR, stream=cuda_stream)
        r1g = cv2.cuda.remap(f1g, map1x_gpu, map1y_gpu,
                             cv2.INTER_LINEAR, stream=cuda_stream)

        # Disparity at half resolution
        g0  = cv2.cuda.cvtColor(r0g, cv2.COLOR_BGR2GRAY, stream=cuda_stream)
        g1  = cv2.cuda.cvtColor(r1g, cv2.COLOR_BGR2GRAY, stream=cuda_stream)
        h0  = cv2.cuda.resize(g0, (640,360), stream=cuda_stream)
        h1  = cv2.cuda.resize(g1, (640,360), stream=cuda_stream)
        dg  = stereo.compute(h0, h1, cuda_stream)

        # GPU resize both frames to display size before download
        s0g = cv2.cuda.resize(r0g, (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                              stream=cuda_stream)
        s1g = cv2.cuda.resize(r1g, (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                              stream=cuda_stream)
        cuda_stream.waitForCompletion()

        # Download — small frames only
        rect0_small = s0g.download()
        rect1_small = s1g.download()
        disp        = dg.download().astype(np.float32) / 16.0

        # YOLO on full-res left frame (needed for accurate box coords)
        result0 = None
        if ctrl["yolo_on"]:
            rect0_full  = r0g.download()
            result0     = model(rect0_full,
                                conf=ctrl["conf_thresh"],
                                verbose=False)[0]

        shared.put((rect0_small, rect1_small, disp, result0))


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default="yolov8n.engine")
    parser.add_argument("--calib",  default=CALIB_FILE)
    args = parser.parse_args()

    # Calibration
    if not os.path.exists(args.calib):
        sys.exit(f"'{args.calib}' not found.")
    data        = np.load(args.calib)
    K0,D0       = data["K0"],data["D0"]
    K1,D1       = data["K1"],data["D1"]
    R, T        = data["R"], data["T"]
    img_size    = tuple(data["img_size"].tolist())
    baseline_mm = float(data["baseline_mm"])
    print(f"Calibration: RMS={data['rms_stereo']:.3f}  baseline={baseline_mm:.1f}mm")

    R0,R1,P0,P1,Q,_,_ = cv2.stereoRectify(K0,D0,K1,D1,img_size,R,T,alpha=0.3)
    focal_px = float(P0[0,0])
    map0x,map0y = cv2.initUndistortRectifyMap(K0,D0,R0,P0,img_size,cv2.CV_32FC1)
    map1x,map1y = cv2.initUndistortRectifyMap(K1,D1,R1,P1,img_size,cv2.CV_32FC1)
    map0x_gpu=cv2.cuda_GpuMat(map0x); map0y_gpu=cv2.cuda_GpuMat(map0y)
    map1x_gpu=cv2.cuda_GpuMat(map1x); map1y_gpu=cv2.cuda_GpuMat(map1y)

    # Stereo matcher
    num_disp    = 128
    stereo      = cv2.cuda.createStereoBM(numDisparities=num_disp, blockSize=15)
    cuda_stream = cv2.cuda_Stream()

    # YOLO
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("pip install ultralytics --break-system-packages")
    print(f"Loading YOLO: {args.model}")
    model = YOLO(args.model, task="detect")
    model(np.zeros((720,1280,3),dtype=np.uint8), verbose=False)
    names = model.names
    print("YOLO ready.")

    # Cameras
    print(f"Opening cameras {CAM_INDEX_0} and {CAM_INDEX_1}…")
    cap0=open_camera(CAM_INDEX_0); cap1=open_camera(CAM_INDEX_1)
    cam0=CameraThread(cap0,"cam0"); cam1=CameraThread(cap1,"cam1")
    while cam0.read() is None or cam1.read() is None: time.sleep(0.05)
    print("Cameras ready.")

    # Shared state + control dict
    shared = SharedState()
    ctrl   = {"running": True, "conf_thresh": CONF_THRESHOLD, "yolo_on": True}

    # Start compute thread
    compute_thread = threading.Thread(
        target=compute_loop,
        args=(cam0, cam1, model, stereo, cuda_stream,
              map0x_gpu, map0y_gpu, map1x_gpu, map1y_gpu,
              shared, ctrl),
        name="compute", daemon=True)
    compute_thread.start()
    print("Pipeline running.")
    print("D=disp  R=rect  Y=yolo  +/-=conf  [/]=nDisp  S=save  Q=quit\n")

    # Display loop (main thread)
    win = "Stereo YOLO Depth"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, DISPLAY_WIDTH*2, DISPLAY_HEIGHT)

    show_disp    = False
    fps          = 0.0
    fc           = 0
    t0           = time.perf_counter()
    screenshot_n = 0
    last_canvas  = np.zeros((DISPLAY_HEIGHT, DISPLAY_WIDTH*2, 3), dtype=np.uint8)

    sx = DISPLAY_WIDTH  / CAPTURE_WIDTH
    sy = DISPLAY_HEIGHT / CAPTURE_HEIGHT

    try:
        while True:
            payload = shared.get()
            if payload is None:
                cv2.waitKey(1)
                continue

            rect0_small, rect1_small, disp, result0 = payload

            # Build canvas
            if show_disp:
                vis        = cv2.normalize(disp, None, 0, 255,
                                           cv2.NORM_MINMAX, cv2.CV_8U)
                disp_color = cv2.applyColorMap(vis, cv2.COLORMAP_TURBO)
                # Resize directly to display size — skip intermediate full-res
                canvas     = cv2.resize(disp_color,
                                        (DISPLAY_WIDTH*2, DISPLAY_HEIGHT))
                if ctrl["yolo_on"] and result0 is not None:
                    # Scale box coords to the display canvas size
                    dsx = (DISPLAY_WIDTH*2) / CAPTURE_WIDTH
                    dsy = DISPLAY_HEIGHT    / CAPTURE_HEIGHT
                    canvas = draw_boxes_scaled(
                        canvas, result0, disp,
                        focal_px, baseline_mm, ctrl["conf_thresh"], names,
                        disp_scale=2.0, sx=dsx, sy=dsy)
            else:
                d0 = rect0_small.copy()
                d1 = rect1_small.copy()
                for img in (d0, d1):
                    for y in range(0, img.shape[0], 60):
                        cv2.line(img, (0,y), (img.shape[1],y), (0,200,0), 1)
                if ctrl["yolo_on"] and result0 is not None:
                    d0 = draw_boxes_scaled(
                        d0, result0, disp,
                        focal_px, baseline_mm, ctrl["conf_thresh"], names,
                        disp_scale=2.0, sx=sx, sy=sy)
                canvas = np.concatenate([d0, d1], axis=1)

            # FPS
            fc += 1
            if fc % 20 == 0:
                fps = 20.0 / (time.perf_counter() - t0)
                t0  = time.perf_counter()

            draw_hud(canvas, fps, ctrl["conf_thresh"],
                     ctrl["yolo_on"], show_disp, num_disp)
            cv2.imshow(win, canvas)
            last_canvas = canvas

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("d"), ord("D")): show_disp = True
            elif key in (ord("r"), ord("R")): show_disp = False
            elif key in (ord("y"), ord("Y")):
                ctrl["yolo_on"] = not ctrl["yolo_on"]
                print(f"YOLO: {'ON' if ctrl['yolo_on'] else 'OFF'}")
            elif key == ord("+"):
                ctrl["conf_thresh"] = min(0.95, round(ctrl["conf_thresh"]+CONF_STEP,2))
                print(f"Confidence: {ctrl['conf_thresh']:.2f}")
            elif key == ord("-"):
                ctrl["conf_thresh"] = max(0.05, round(ctrl["conf_thresh"]-CONF_STEP,2))
                print(f"Confidence: {ctrl['conf_thresh']:.2f}")
            elif key == ord("]"):
                num_disp = min(256, num_disp+16)
                stereo.setNumDisparities(num_disp)
                print(f"numDisparities: {num_disp}")
            elif key == ord("["):
                num_disp = max(16, num_disp-16)
                stereo.setNumDisparities(num_disp)
                print(f"numDisparities: {num_disp}")
            elif key in (ord("s"), ord("S")):
                fname = f"screenshot_{screenshot_n:04d}.png"
                cv2.imwrite(fname, last_canvas)
                screenshot_n += 1
                print(f"Saved {fname}")

    finally:
        ctrl["running"] = False
        compute_thread.join(timeout=3.0)
        cam0.stop(); cam1.stop()
        cap0.release(); cap1.release()
        cv2.destroyAllWindows()
        print("Done.")


if __name__ == "__main__":
    main()