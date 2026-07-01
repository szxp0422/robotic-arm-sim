"""
stereo_yolo_depth_timed.py
Same as stereo_yolo_depth.py but prints per-step timing every 30 frames
so we can find exactly what is blocking in the real loop.
"""

import argparse, os, sys, threading, time
import cv2, numpy as np

CAM_INDEX_0    = 0
CAM_INDEX_1    = 4
CAPTURE_WIDTH  = 1280
CAPTURE_HEIGHT = 720
CAPTURE_FPS    = 30
CALIB_FILE     = "stereo_calib.npz"
DISPLAY_WIDTH  = 960
DISPLAY_HEIGHT = 540
CONF_THRESHOLD = 0.45

_RNG          = np.random.default_rng(42)
_CLASS_COLORS = [tuple(int(c) for c in col)
                 for col in _RNG.integers(80, 220, size=(80, 3))]
def class_color(cid): return _CLASS_COLORS[int(cid) % 80]


class CameraThread:
    def __init__(self, cap, name="cam"):
        self.cap   = cap; self.frame = None
        self.lock  = threading.Lock()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.thread.start()
    def _run(self):
        while not self._stop.is_set():
            ret, frame = self.cap.read()
            if ret:
                with self.lock: self.frame = frame
    def read(self):
        with self.lock:
            return np.ascontiguousarray(self.frame) if self.frame is not None else None
    def stop(self): self._stop.set(); self.thread.join(timeout=2.0)


def open_camera(index):
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC,       cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          CAPTURE_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   4)
    return cap


def sample_depth(box_xyxy, disp, focal_px, baseline_mm, disp_scale=1.0):
    x1,y1,x2,y2 = map(int, box_xyxy)
    sx = disp.shape[1]/CAPTURE_WIDTH; sy = disp.shape[0]/CAPTURE_HEIGHT
    pad = 8
    x1c=max(int(x1*sx)+pad,0); y1c=max(int(y1*sy)+pad,0)
    x2c=min(int(x2*sx)-pad,disp.shape[1]); y2c=min(int(y2*sy)-pad,disp.shape[0])
    if x2c<=x1c or y2c<=y1c: return None
    valid = disp[y1c:y2c,x1c:x2c]; valid = valid[valid>1.0]
    if len(valid)<10: return None
    d = float(np.median(valid))*disp_scale
    return (focal_px*baseline_mm)/d/1000.0 if d>0 else None


def draw_boxes(frame, result, disp, focal_px, baseline_mm, conf_thresh, names, disp_scale=1.0):
    if result.boxes is None or len(result.boxes)==0: return frame
    font=cv2.FONT_HERSHEY_SIMPLEX; scale=0.55; thick=2
    for box in result.boxes:
        conf=float(box.conf[0])
        if conf<conf_thresh: continue
        cid=int(box.cls[0]); color=class_color(cid)
        x1,y1,x2,y2=map(int,box.xyxy[0])
        cv2.rectangle(frame,(x1,y1),(x2,y2),color,thick)
        depth_m=sample_depth(box.xyxy[0],disp,focal_px,baseline_mm,disp_scale)
        label=(f"{names.get(cid,str(cid))} {conf:.2f}  {depth_m:.2f}m"
               if depth_m else f"{names.get(cid,str(cid))} {conf:.2f}")
        (tw,th),bl=cv2.getTextSize(label,font,scale,thick)
        py1=max(y1-th-bl-6,0); ov=frame.copy()
        cv2.rectangle(ov,(x1,py1),(x1+tw+6,y1),color,-1)
        cv2.addWeighted(ov,0.55,frame,0.45,0,frame)
        cv2.putText(frame,label,(x1+3,y1-bl-3),font,scale,(255,255,255),thick)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default="yolov8n.engine")
    parser.add_argument("--calib",  default=CALIB_FILE)
    args = parser.parse_args()

    data        = np.load(args.calib)
    K0,D0       = data["K0"],data["D0"]
    K1,D1       = data["K1"],data["D1"]
    R,T         = data["R"], data["T"]
    img_size    = tuple(data["img_size"].tolist())
    baseline_mm = float(data["baseline_mm"])

    R0,R1,P0,P1,Q,_,_ = cv2.stereoRectify(K0,D0,K1,D1,img_size,R,T,alpha=0.3)
    focal_px = float(P0[0,0])
    map0x,map0y = cv2.initUndistortRectifyMap(K0,D0,R0,P0,img_size,cv2.CV_32FC1)
    map1x,map1y = cv2.initUndistortRectifyMap(K1,D1,R1,P1,img_size,cv2.CV_32FC1)
    map0x_gpu=cv2.cuda_GpuMat(map0x); map0y_gpu=cv2.cuda_GpuMat(map0y)
    map1x_gpu=cv2.cuda_GpuMat(map1x); map1y_gpu=cv2.cuda_GpuMat(map1y)

    num_disp=128
    stereo      = cv2.cuda.createStereoBM(numDisparities=num_disp,blockSize=15)
    cuda_stream = cv2.cuda_Stream()

    from ultralytics import YOLO
    model = YOLO(args.model, task="detect")
    model(np.zeros((720,1280,3),dtype=np.uint8), verbose=False)
    names = model.names

    cap0=open_camera(CAM_INDEX_0); cap1=open_camera(CAM_INDEX_1)
    cam0=CameraThread(cap0,"cam0"); cam1=CameraThread(cap1,"cam1")
    while cam0.read() is None or cam1.read() is None: time.sleep(0.05)

    win="Stereo YOLO Depth (timed)"
    cv2.namedWindow(win,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win,DISPLAY_WIDTH*2,DISPLAY_HEIGHT)

    conf_thresh=CONF_THRESHOLD; show_disp=False; yolo_on=True
    fc=0; fps=0.0; screenshot_n=0

    # Per-step accumulators (ms)
    T = {k:0.0 for k in ["grab","upload","rectify","disp","yolo",
                          "download","colormap","draw","imshow","total"]}
    REPORT_EVERY = 30

    try:
        while True:
            t_frame = time.perf_counter()

            # 1 grab
            t=time.perf_counter()
            f0=cam0.read(); f1=cam1.read()
            if f0 is None or f1 is None: continue
            T["grab"] += (time.perf_counter()-t)*1000

            # 2 upload
            t=time.perf_counter()
            f0_gpu=cv2.cuda_GpuMat(f0); f1_gpu=cv2.cuda_GpuMat(f1)
            T["upload"] += (time.perf_counter()-t)*1000

            # 3 rectify
            t=time.perf_counter()
            rect0_gpu=cv2.cuda.remap(f0_gpu,map0x_gpu,map0y_gpu,
                                     cv2.INTER_LINEAR,stream=cuda_stream)
            rect1_gpu=cv2.cuda.remap(f1_gpu,map1x_gpu,map1y_gpu,
                                     cv2.INTER_LINEAR,stream=cuda_stream)
            T["rectify"] += (time.perf_counter()-t)*1000

            # 4 disparity
            t=time.perf_counter()
            g0=cv2.cuda.cvtColor(rect0_gpu,cv2.COLOR_BGR2GRAY,stream=cuda_stream)
            g1=cv2.cuda.cvtColor(rect1_gpu,cv2.COLOR_BGR2GRAY,stream=cuda_stream)
            h0=cv2.cuda.resize(g0,(640,360),stream=cuda_stream)
            h1=cv2.cuda.resize(g1,(640,360),stream=cuda_stream)
            disp_gpu=stereo.compute(h0,h1,cuda_stream)
            cuda_stream.waitForCompletion()
            T["disp"] += (time.perf_counter()-t)*1000

            # 5 yolo
            t=time.perf_counter()
            rect0=rect0_gpu.download()
            result0=model(rect0,conf=conf_thresh,verbose=False)[0] if yolo_on else None
            T["yolo"] += (time.perf_counter()-t)*1000

            # 6 download rest
            t=time.perf_counter()
            rect1=rect1_gpu.download()
            disp=disp_gpu.download().astype(np.float32)/16.0
            T["download"] += (time.perf_counter()-t)*1000

            # 7 colormap
            t=time.perf_counter()
            if show_disp:
                vis=cv2.normalize(disp,None,0,255,cv2.NORM_MINMAX,cv2.CV_8U)
                disp_color=cv2.applyColorMap(vis,cv2.COLORMAP_TURBO)
            T["colormap"] += (time.perf_counter()-t)*1000

            # 8 draw
            t=time.perf_counter()
            if show_disp:
                canvas=cv2.resize(disp_color,(DISPLAY_WIDTH*2,DISPLAY_HEIGHT))
                if yolo_on and result0:
                    canvas=draw_boxes(canvas,result0,disp,focal_px,baseline_mm,
                                      conf_thresh,names,disp_scale=2.0)
            else:
                d0=rect0.copy(); d1=rect1.copy()
                for img in (d0,d1):
                    for y in range(0,img.shape[0],60):
                        cv2.line(img,(0,y),(img.shape[1],y),(0,200,0),1)
                if yolo_on and result0:
                    d0=draw_boxes(d0,result0,disp,focal_px,baseline_mm,
                                  conf_thresh,names,disp_scale=2.0)
                l=cv2.resize(d0,(DISPLAY_WIDTH,DISPLAY_HEIGHT))
                r=cv2.resize(d1,(DISPLAY_WIDTH,DISPLAY_HEIGHT))
                canvas=np.concatenate([l,r],axis=1)
            T["draw"] += (time.perf_counter()-t)*1000

            # 9 imshow
            t=time.perf_counter()
            fc+=1
            if fc%REPORT_EVERY==0:
                fps=REPORT_EVERY/(time.perf_counter()-t_frame+ \
                    T["total"]/1000*(REPORT_EVERY-1)/REPORT_EVERY)
            h,w=canvas.shape[:2]
            cv2.putText(canvas,f"{fps:.1f} fps",(w-100,28),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
            cv2.imshow(win,canvas)
            key=cv2.waitKey(1)&0xFF
            T["imshow"] += (time.perf_counter()-t)*1000

            T["total"] += (time.perf_counter()-t_frame)*1000

            # Print report every N frames
            if fc%REPORT_EVERY==0:
                n=REPORT_EVERY
                print(f"\n── Frame {fc} timing (avg over {n} frames) ──")
                for k,v in T.items():
                    ms=v/n
                    print(f"  {k:<12} {ms:6.2f} ms")
                print(f"  {'FPS':<12} {1000/(T['total']/n):6.1f}")
                T={k:0.0 for k in T}  # reset

            if key in (ord("q"),ord("Q"),27): break
            elif key in (ord("d"),ord("D")): show_disp=True
            elif key in (ord("r"),ord("R")): show_disp=False
            elif key in (ord("y"),ord("Y")): yolo_on=not yolo_on
            elif key in (ord("s"),ord("S")):
                cv2.imwrite(f"screenshot_{screenshot_n:04d}.png",canvas)
                screenshot_n+=1

    finally:
        cam0.stop(); cam1.stop()
        cap0.release(); cap1.release()
        cv2.destroyAllWindows()

if __name__=="__main__":
    main()