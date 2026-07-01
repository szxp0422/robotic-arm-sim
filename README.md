# Stereo-Vision LLM-Controlled Robotic Arm

A complete pipeline that lets you control a robotic arm in simulation using natural language commands, with stereo depth perception running on an NVIDIA Jetson AGX Orin.

**The flow:** two Logitech Brio cameras → YOLO object detection + stereo depth → local LLM picks target from user command → inverse kinematics → ROS 2 → Isaac Sim executes on a Franka Panda.

---

## Demo

Type a command in the terminal, watch the arm move in Isaac Sim:

```
Command > pick up the bottle

[Pipeline] Detected: ['bottle', 'cup', 'person']
[Pipeline] Target: bottle  action=pick  reason=user wants to pick up the bottle
[Pipeline] Moving to (+0.15, -0.05, 0.45)
[ROS2] Published trajectory: ['0.42', '-0.18', '0.03', '-2.21', '0.05', '2.04', '0.78']
```

---

## Hardware

- **NVIDIA Jetson AGX Orin** (64GB) — runs perception, LLM, and IK
- **2× Logitech Brio 4K** webcams (USB 3.0) — stereo pair, mounted ~10cm apart
- **Desktop PC with NVIDIA RTX GPU** — runs Isaac Sim (Sim doesn't run well on Jetson)
- Both machines on the same network for ROS 2 communication

---

## Software stack

| Layer | Component | Why |
|---|---|---|
| Perception | YOLOv8n + TensorRT | 30 FPS object detection on Orin GPU |
| Depth | OpenCV CUDA StereoBM | Real-time disparity from stereo pair |
| Reasoning | Ollama + Llama 3.1 8B | Local LLM, no cloud calls, JSON-constrained output |
| Kinematics | Robotics Toolbox (Python) | Levenberg-Marquardt IK solver for Franka Panda |
| Communication | ROS 2 Humble | Standard robotics middleware, bridges Jetson ↔ Isaac Sim |
| Simulation | NVIDIA Isaac Sim 4.2 | Physically-accurate Franka simulation |

---

## Project structure

```
.
├── dual_brio_viewer.py             # Step 1: dual camera live view
├── dual_brio_yolo.py               # Step 2: YOLO bounding boxes on both cameras
├── stereo_calibrate_charuco.py     # Step 3: stereo calibration with ChArUco board
├── stereo_yolo_depth.py            # Step 4: stereo depth + YOLO with depth labels
├── llm_target_selector.py          # Step 5: LLM module for natural language target selection
├── robot_controller.py             # Step 6: IK solver + ROS 2 publisher
├── main_pipeline.py                # Full integrated pipeline (perception → LLM → robot)
└── isaac_sim_franka_bridge.py      # Isaac Sim subscriber (runs on desktop)
```

---

## Setup

### Part 1 — System prep (Jetson)

JetPack 6.0 with Python 3.8, CUDA 12.2, and TensorRT 8.5 are assumed.

```bash
# Install OpenCV with CUDA support (one-time ~45 min build)
# Required because pip's opencv-python doesn't include CUDA modules
cd ~
git clone --branch 4.8.0 --depth 1 https://github.com/opencv/opencv.git
git clone --branch 4.8.0 --depth 1 https://github.com/opencv/opencv_contrib.git
mkdir ~/opencv/build && cd ~/opencv/build

cmake -D CMAKE_BUILD_TYPE=RELEASE \
      -D CMAKE_INSTALL_PREFIX=/usr/local \
      -D OPENCV_EXTRA_MODULES_PATH=~/opencv_contrib/modules \
      -D WITH_CUDA=ON \
      -D CUDA_ARCH_BIN=8.7 \
      -D WITH_CUDNN=ON \
      -D OPENCV_DNN_CUDA=ON \
      -D ENABLE_FAST_MATH=ON \
      -D CUDA_FAST_MATH=ON \
      -D WITH_CUBLAS=ON \
      -D WITH_V4L=ON \
      -D BUILD_opencv_python3=ON \
      -D PYTHON3_EXECUTABLE=$(which python3) \
      -D BUILD_EXAMPLES=OFF \
      -D BUILD_TESTS=OFF \
      ..

make -j$(nproc)
sudo make install
sudo ldconfig

# Make the new OpenCV findable by Python
echo '/usr/local/lib/python3.8/site-packages' | \
  sudo tee /usr/local/lib/python3.8/dist-packages/opencv.pth

# Verify
python3 -c "import cv2; print(cv2.__version__, cv2.cuda.getCudaEnabledDeviceCount())"
# Should print: 4.8.0 1
```

### Part 2 — Python dependencies

```bash
pip install ultralytics onnx onnxslim --break-system-packages
pip install numpy==1.23.4 --break-system-packages --force-reinstall
pip install requests roboticstoolbox-python spatialmath-python --break-system-packages

# Patch TensorRT's deprecated np.bool reference
sudo sed -i 's/np\.bool,/np.bool_,/g' /usr/lib/python3.8/dist-packages/tensorrt/__init__.py
```

### Part 3 — ROS 2 Humble

```bash
sudo apt install software-properties-common -y
sudo add-apt-repository universe
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
| sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

sudo apt update
sudo apt install ros-humble-ros-base ros-humble-trajectory-msgs -y
echo 'source /opt/ros/humble/setup.bash' >> ~/.bashrc
echo 'export ROS_DOMAIN_ID=42' >> ~/.bashrc
source ~/.bashrc
```

### Part 4 — Local LLM with Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
sudo systemctl enable ollama
sudo systemctl start ollama

# Pull the model (~5GB)
ollama pull llama3.1:8b

# For faster but less accurate inference, use the smaller model:
# ollama pull llama3.2:3b

# Verify
ollama run llama3.1:8b "Reply with the word 'ready'."
```

### Part 5 — Isaac Sim (on desktop, not Jetson)

1. Install NVIDIA Omniverse Launcher: https://www.nvidia.com/en-us/omniverse/download/
2. Through the launcher, install Isaac Sim 4.2 or later
3. In Isaac Sim: `Window → Extensions → search "ROS 2" → enable`
4. Set the same ROS domain ID on the desktop:
   ```bash
   echo 'export ROS_DOMAIN_ID=42' >> ~/.bashrc
   source ~/.bashrc
   ```

### Part 6 — Camera setup

The two Brios should be mounted side by side, ~10cm apart, both pointing the same direction at the workspace. Set the V4L2 format before running Python:

```bash
v4l2-ctl -d /dev/video0 --set-fmt-video=width=1280,height=720,pixelformat=MJPG
v4l2-ctl -d /dev/video0 --set-parm=30
v4l2-ctl -d /dev/video4 --set-fmt-video=width=1280,height=720,pixelformat=MJPG
v4l2-ctl -d /dev/video4 --set-parm=30
```

If your Brios enumerate at different `/dev/video*` indices, find them with:
```bash
v4l2-ctl --list-devices
```
And update `CAM_INDEX_0` / `CAM_INDEX_1` at the top of the Python scripts.

---

## Build steps

### Step 1 — Verify both cameras work

```bash
python3 dual_brio_viewer.py
```

You should see two camera feeds side by side. Press Q to quit.

### Step 2 — Generate the TensorRT YOLO engine (one-time, ~3 min)

```bash
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt

python3 -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.export(format='engine', device=0, half=True, workspace=4, batch=1)
"
```

This produces `yolov8n.engine`. The export looks frozen during the TensorRT profiling stage — leave it alone for 2-4 minutes until it finishes.

### Step 3 — Test YOLO on both cameras

```bash
python3 dual_brio_yolo.py --model yolov8n.engine
```

Bounding boxes should appear on detected objects in both feeds.

### Step 4 — Stereo calibration

Open the ChArUco board:
```bash
python3 stereo_calibrate_charuco.py --show-board
```
Display it fullscreen on a monitor. **Measure one square with a ruler** and verify it matches `SQUARE_SIZE_MM` in the script (default 20mm). Update if different.

Then collect calibration pairs:
```bash
python3 stereo_calibrate_charuco.py
```
Point both cameras at the board displayed on the monitor. Tilt the cameras (or the monitor) to varied angles. Aim for 20–30 high-quality pairs. The script auto-captures whenever both cameras see at least 20 corners with balanced coverage.

Press Q when done — calibration runs automatically. You should see:
```
Stereo RMS: 0.6 px (good if < 1.0)
Baseline: 91.2 mm
```

If RMS is > 5px, recollect with more varied poses. The calibration is saved to `stereo_calib.npz`.

### Step 5 — Live stereo depth with YOLO

```bash
python3 stereo_yolo_depth.py --model yolov8n.engine
```

Bounding boxes now show depth labels in metres. Press D to see the disparity map, R to return to rectified view. Press `]` to increase the disparity range for closer objects.

### Step 6 — Run the full pipeline

**On the desktop**, launch Isaac Sim's bridge script:
```bash
~/.local/share/ov/pkg/isaac-sim-4.2.0/python.sh isaac_sim_franka_bridge.py
```

**On the Jetson**, start the main pipeline:
```bash
python3 main_pipeline.py --model yolov8n.engine
```

Type commands at the terminal:
```
Command > pick up the bottle
Command > move the cup to the left
Command > point at the person
```

The LLM picks the target, IK solves for joint angles, and Isaac Sim's Franka executes the trajectory.

---

## How it works

### Perception pipeline

The two Brio cameras are read in background threads to avoid blocking the main loop. Each frame goes through:

1. **GPU rectification** — undoes lens distortion and warps both images so corresponding points lie on the same horizontal line (epipolar constraint).
2. **CUDA StereoBM** — computes per-pixel disparity at half resolution (640×360) for speed.
3. **YOLO inference** — runs on the rectified left frame only, producing 2D bounding boxes.
4. **Depth sampling** — for each box, takes the median valid disparity inside the box, converts to depth using `depth = focal × baseline / disparity`.
5. **3D back-projection** — combines pixel coordinates with depth to get `(x, y, z)` in the camera frame.

### LLM reasoning

The detection list is formatted as text and sent to a local Llama 3.1 8B running on Ollama:

```
Detected objects in scene:
1. class=bottle, position=(+0.15, -0.05, 0.40)m, confidence=0.92
2. class=cup,    position=(-0.10, +0.02, 0.35)m, confidence=0.81
3. class=person, position=(+0.00, +0.20, 1.20)m, confidence=0.96

User command: "pick up the drink"
```

The model is forced to return JSON (`format: "json"` in Ollama) with strict fields: `class`, `action`, and `reason`. This makes it safe to act on programmatically — no parsing of free-form text. The system prompt also includes safety rules (refuse to "pick up" a person).

### Inverse kinematics

The 3D target gets transformed from the camera frame to the robot's world frame via a measured rigid transform `CAMERA_TO_WORLD`. Robotics Toolbox's Levenberg-Marquardt solver computes the 7 joint angles for the Franka Panda using the previous joint state as the initial guess (for continuity).

Safety checks reject targets outside the 0.85m reach radius or below the table surface.

### ROS 2 bridge

The Jetson publishes `JointTrajectory` messages on `/joint_trajectory`. The Isaac Sim bridge script subscribes to this topic and applies the joint positions to the Franka articulation each frame. Both machines using `ROS_DOMAIN_ID=42` ensures messages route correctly.

---

## Performance

Measured on Jetson AGX Orin 64GB at 1280×720 stereo capture:

| Component | Time | Notes |
|---|---|---|
| Camera capture (×2, threaded) | 0ms | Overlapped with compute |
| GPU upload | 4ms | Both frames |
| GPU rectification | 3ms | Both frames |
| CUDA StereoBM (half-res) | 9ms | numDisparities=128 |
| YOLO inference (TensorRT FP16) | 22ms | Left frame only |
| GPU download | 2ms | rect0 + disparity |
| **Full pipeline** | **~36ms** | **~28 FPS** |

LLM inference adds ~1-2 seconds per command but only runs when the user types something — it doesn't affect the perception framerate.

---

## Troubleshooting

**Camera read is slow (10-15 FPS instead of 30):**
Set the V4L2 format explicitly before running Python (see Part 6 setup). The driver locks the codec at the moment resolution is set — if OpenCV negotiates raw YUYV instead of MJPG, USB bandwidth saturates.

**Stereo calibration RMS > 5px:**
Recollect with the cameras pointing in the **same direction** (not at right angles to each other). Both cameras need to see the board from similar angles. The script's balance filter (ratio >= 0.4) helps but you need the physical setup to be correct.

**Depth map looks like noise:**
StereoBM needs texture. Try on a scene with detailed objects (keyboard, hands, fabric) rather than smooth walls. Increase `numDisparities` with `]` key for closer objects.

**Ollama returns garbage JSON:**
The model is hallucinating field names. Make sure you're using `llama3.1:8b` or newer — older Llama 2 models don't follow JSON mode well. The `temperature: 0.1` setting in the request keeps output deterministic.

**ROS 2 messages not reaching Isaac Sim:**
Both machines must have `ROS_DOMAIN_ID=42` set in the shell that launches the script. Verify with:
```bash
# On Jetson
ros2 topic pub /joint_trajectory trajectory_msgs/msg/JointTrajectory "{}"

# On desktop
ros2 topic echo /joint_trajectory
```
If the desktop doesn't see the message, check both machines are on the same network and firewalls allow UDP multicast.

**TensorRT segfaults at startup:**
Check numpy version. TRT 8.5's Python bindings require numpy 1.23.x (`np.bool` was removed in 1.24+). Use:
```bash
pip install numpy==1.23.4 --break-system-packages --force-reinstall
```

---

## Calibrating camera-to-world transform

The `CAMERA_TO_WORLD` matrix in `robot_controller.py` is a placeholder. For accurate real-world execution, measure the rigid transform from your camera midpoint to your robot's base:

1. Place an ArUco marker at the robot's base origin (0, 0, 0 in robot frame).
2. Detect the marker with your stereo cameras to get its position in camera frame.
3. The transform from camera to world is the inverse of that detected pose.

For simulation-only use, the default transform is approximately correct for cameras mounted 50cm above and 30cm behind the arm at a 30° downward tilt. Adjust by editing the matrix directly.

---

## Going further

- **Better stereo matcher** — switch from `StereoBM` to `StereoSGM` once OpenCV is built with the `cudastereo` contrib module fully enabled. SGM produces cleaner depth maps but takes more time per frame.
- **Replace IK with cuMotion** — NVIDIA's CUDA-accelerated motion planner generates collision-free trajectories instead of just IK solutions. Drop-in replacement on the trajectory generation side.
- **Add a VLM** — instead of feeding text to the LLM, send the actual RGB image to a vision-language model like Qwen2.5-VL or Phi-3.5-Vision. This enables commands like "the red one" without needing colour info in the YOLO labels.
- **Gripper control** — the current pipeline moves the arm but doesn't open/close the gripper. Add an `ArticulationAction` with the gripper joints in `isaac_sim_franka_bridge.py` and a `grip: bool` field in the LLM's JSON output.
- **Closed-loop control** — re-detect the target after the arm moves and adjust if the object has shifted, enabling robust pick-up against perturbation.

---

## License

MIT — use and modify freely.