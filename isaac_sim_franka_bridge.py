"""
isaac_sim_franka_bridge.py
Run this INSIDE Isaac Sim's Python environment to subscribe to ROS 2
joint commands from your pipeline and execute them on a Franka Panda.

Usage (inside Isaac Sim):
    1. Open Isaac Sim 4.2+
    2. Window → Script Editor → New
    3. Paste this code and click Run
    4. Or save as a standalone script and launch with:
       ~/.local/share/ov/pkg/isaac-sim-4.2.0/python.sh isaac_sim_franka_bridge.py
"""

import sys
import threading

# Isaac Sim app
from omni.isaac.kit import SimulationApp
simulation_app = SimulationApp({"headless": False})

# Isaac Sim core
from omni.isaac.core         import World
from omni.isaac.franka       import Franka
from omni.isaac.core.objects import DynamicCuboid
from omni.isaac.core.utils.types import ArticulationAction

# ROS 2
import rclpy
from rclpy.node                import Node
from trajectory_msgs.msg       import JointTrajectory
import numpy as np


# ── ROS 2 subscriber thread ───────────────────────────────────────────────────
class JointCommandSubscriber(Node):
    """Listens for joint trajectories from the perception pipeline."""
    def __init__(self):
        super().__init__("isaac_franka_bridge")
        self.latest_joints = None
        self.lock          = threading.Lock()
        self.sub = self.create_subscription(
            JointTrajectory, "/joint_trajectory",
            self._on_trajectory, 10)
        self.get_logger().info(
            "Listening on /joint_trajectory for joint commands")

    def _on_trajectory(self, msg: JointTrajectory):
        if not msg.points:
            return
        joints = list(msg.points[0].positions)
        with self.lock:
            self.latest_joints = joints
        self.get_logger().info(
            f"Received joint command: "
            f"{[f'{j:.2f}' for j in joints]}")

    def get_latest(self):
        with self.lock:
            j = self.latest_joints
            self.latest_joints = None  # consume
            return j


def ros2_spin(node):
    """Run rclpy.spin in a background thread."""
    rclpy.spin(node)


# ── Set up scene ──────────────────────────────────────────────────────────────
world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()

# Add Franka Panda
franka = world.scene.add(
    Franka(prim_path="/World/Franka", name="franka"))

# Add a few props on the "table" for the robot to interact with
for i, (name, pos, color) in enumerate([
    ("bottle", [ 0.45,  0.10, 0.05], [0.2, 0.6, 0.9]),
    ("cup",    [ 0.40, -0.15, 0.04], [0.9, 0.4, 0.2]),
    ("box",    [ 0.55,  0.00, 0.03], [0.3, 0.8, 0.3]),
]):
    world.scene.add(
        DynamicCuboid(
            prim_path=f"/World/{name}",
            name=name,
            position=np.array(pos),
            size=0.06,
            color=np.array(color)))

world.reset()
print("[IsaacSim] Scene loaded — Franka + 3 props")

# ── Start ROS 2 ──────────────────────────────────────────────────────────────
rclpy.init()
sub_node = JointCommandSubscriber()
ros_thread = threading.Thread(target=ros2_spin, args=(sub_node,), daemon=True)
ros_thread.start()
print("[IsaacSim] ROS 2 subscriber running")

# ── Simulation loop ──────────────────────────────────────────────────────────
print("[IsaacSim] Ready. Send commands from main_pipeline.py")

try:
    while simulation_app.is_running():
        world.step(render=True)

        # Check for new joint command
        joints = sub_node.get_latest()
        if joints is not None and len(joints) >= 7:
            action = ArticulationAction(
                joint_positions=np.array(joints[:7] + [0.04, 0.04]))
            franka.apply_action(action)

except KeyboardInterrupt:
    print("[IsaacSim] Interrupted")

finally:
    rclpy.shutdown()
    simulation_app.close()