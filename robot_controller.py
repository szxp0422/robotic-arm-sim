"""
robot_controller.py
Converts a 3D target position from the camera frame into joint commands
for a Franka Panda arm, and publishes them over ROS 2 for Isaac Sim to execute.

Architecture:
    3D point (camera frame) → world frame transform → IK solver → ROS 2 publisher

Requires:
    sudo apt install ros-humble-desktop
    pip install roboticstoolbox-python --break-system-packages
    pip install spatialmath-python --break-system-packages

Optional (better IK): pip install pinocchio
"""

import math
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Header
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    ROS_AVAILABLE = True
except ImportError:
    ROS_AVAILABLE = False
    print("[robot_controller] rclpy not found — install ROS 2 Humble")

try:
    import roboticstoolbox as rtb
    from spatialmath import SE3
    RTB_AVAILABLE = True
except ImportError:
    RTB_AVAILABLE = False
    print("[robot_controller] roboticstoolbox not found — "
          "install with: pip install roboticstoolbox-python")


# ── Camera-to-world transform ─────────────────────────────────────────────────
# This is the rigid transform from the camera frame (where YOLO+stereo gives
# us object positions) to the robot's world/base frame.
#
# You will need to MEASURE THIS for your physical setup. For a tabletop
# demo where the cameras are mounted above and behind the arm:
#   - X axis points forward (away from robot)
#   - Y axis points left
#   - Z axis points up
#
# The values below are example placeholders for cameras 50cm above and
# 30cm behind the arm base, looking down-forward at 30 degrees.

CAMERA_TO_WORLD = np.array([
    # 3x3 rotation + 3x1 translation in homogeneous form
    [1.0,  0.0,            0.0,           -0.30],   # x: cam behind robot
    [0.0,  math.cos(0.52),-math.sin(0.52), 0.0 ],   # tilted down 30°
    [0.0,  math.sin(0.52), math.cos(0.52), 0.50],   # z: cam above robot
    [0.0,  0.0,            0.0,            1.0 ],
], dtype=float)


def camera_to_world(point_cam: tuple) -> np.ndarray:
    """Transform a 3D point from camera frame to world frame."""
    p_h = np.array([point_cam[0], point_cam[1], point_cam[2], 1.0])
    p_w = CAMERA_TO_WORLD @ p_h
    return p_w[:3]


# ── Inverse kinematics ────────────────────────────────────────────────────────
@dataclass
class IKResult:
    joints:  list   # 7 joint angles for Panda
    success: bool
    error:   str = ""


class FrankaIK:
    """
    Inverse kinematics for the Franka Panda 7-DOF arm using Robotics Toolbox.
    """
    def __init__(self):
        if not RTB_AVAILABLE:
            raise RuntimeError(
                "Robotics Toolbox not installed. Run: "
                "pip install roboticstoolbox-python")
        # Built-in Panda model from roboticstoolbox
        self.robot = rtb.models.Panda()
        # Home position — a safe starting pose
        self.q_home = self.robot.qr  # ready position
        self.q_last = self.q_home.copy()

    def solve(self, target_world: np.ndarray,
              approach: str = "top") -> IKResult:
        """
        Compute joint angles to reach target_world (x, y, z) in metres.
        approach='top' means gripper points downward (good for pick-up).
        """
        # Build target pose: position + orientation
        if approach == "top":
            # End-effector pointing down (-Z), with X forward
            T_target = SE3.Trans(*target_world) * SE3.Rx(math.pi)
        else:
            T_target = SE3.Trans(*target_world)

        # Approach pose — 10cm above target for safe descent
        T_pre = SE3.Trans(target_world[0], target_world[1],
                          target_world[2] + 0.10) * SE3.Rx(math.pi)

        # Solve from last known joint state for continuity
        sol_pre = self.robot.ikine_LM(T_pre, q0=self.q_last)
        if not sol_pre.success:
            return IKResult(joints=[], success=False,
                            error="pre-grasp IK failed")
        self.q_last = sol_pre.q
        return IKResult(joints=list(sol_pre.q), success=True)


# ── ROS 2 publisher ───────────────────────────────────────────────────────────
class RobotCommander:
    """
    Publishes joint trajectories to ROS 2 topic that Isaac Sim subscribes to.
    """
    JOINT_NAMES = [f"panda_joint{i+1}" for i in range(7)]

    def __init__(self, topic: str = "/joint_trajectory",
                 node_name: str = "robot_commander"):
        if not ROS_AVAILABLE:
            raise RuntimeError("rclpy not installed")
        if not rclpy.ok():
            rclpy.init()
        self.node = Node(node_name)
        self.pub  = self.node.create_publisher(
            JointTrajectory, topic, 10)
        # Wait a moment for publisher to register
        time.sleep(0.5)

    def send_joints(self, joints: list,
                    duration_sec: float = 2.0) -> None:
        """Publish a joint trajectory command."""
        traj = JointTrajectory()
        traj.joint_names = list(self.JOINT_NAMES)

        point = JointTrajectoryPoint()
        point.positions = list(joints)
        point.velocities = [0.0] * 7
        point.time_from_start.sec     = int(duration_sec)
        point.time_from_start.nanosec = int((duration_sec % 1.0) * 1e9)
        traj.points = [point]
        traj.header.stamp = self.node.get_clock().now().to_msg()

        self.pub.publish(traj)
        print(f"[ROS2] Published trajectory: "
              f"{[f'{j:.2f}' for j in joints]}")

    def shutdown(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


# ── High-level API ────────────────────────────────────────────────────────────
class RobotController:
    """Combines IK solver and ROS 2 publisher into one easy-to-use class."""
    def __init__(self, use_ros: bool = True):
        self.ik       = FrankaIK()
        self.use_ros  = use_ros and ROS_AVAILABLE
        if self.use_ros:
            self.commander = RobotCommander()
        else:
            self.commander = None
            print("[RobotController] running in dry-run mode (no ROS)")

    def move_to(self, target_camera: tuple) -> bool:
        """
        High-level: take a 3D point in camera frame and move the arm to it.
        Returns True on success.
        """
        # 1. Transform camera → world
        target_world = camera_to_world(target_camera)
        print(f"[RobotController] camera {target_camera} → "
              f"world ({target_world[0]:.2f}, {target_world[1]:.2f}, "
              f"{target_world[2]:.2f})")

        # Safety check — refuse targets above 1.2m or below the table
        if target_world[2] < 0.0 or target_world[2] > 1.2:
            print(f"[RobotController] target Z={target_world[2]:.2f} "
                  "outside safe range, refusing")
            return False
        # Reach distance check (Panda's reach is ~0.85m)
        reach = math.sqrt(target_world[0]**2 + target_world[1]**2)
        if reach > 0.85:
            print(f"[RobotController] target out of reach "
                  f"({reach:.2f}m > 0.85m)")
            return False

        # 2. Solve IK
        result = self.ik.solve(target_world, approach="top")
        if not result.success:
            print(f"[RobotController] IK failed: {result.error}")
            return False

        # 3. Publish to ROS 2
        if self.commander:
            self.commander.send_joints(result.joints, duration_sec=2.5)
        else:
            print(f"[DRY-RUN] would send joints: "
                  f"{[f'{j:.2f}' for j in result.joints]}")
        return True

    def home(self) -> None:
        """Send arm to home position."""
        if self.commander:
            self.commander.send_joints(
                list(self.ik.q_home), duration_sec=3.0)

    def shutdown(self) -> None:
        if self.commander:
            self.commander.shutdown()


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Demo: pretend we detected a bottle 30cm in front of the camera
    controller = RobotController(use_ros=False)  # dry-run for testing
    success = controller.move_to((0.10, -0.05, 0.45))
    print(f"\nResult: {'success' if success else 'failure'}")
    controller.shutdown()