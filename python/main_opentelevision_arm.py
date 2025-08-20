#!/usr/bin/env python3
import argparse
import logging
import time
import threading
from dataclasses import dataclass
import sys
from typing import Union
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
import rby1_sdk as rby

# === TeleVision / ngrok imports ===
from pathlib import Path
import yaml
from multiprocessing import shared_memory, Queue, Event
from TeleVision import OpenTeleVision, VuerPreprocessor

import meshcat
import meshcat.geometry as g
from pytransform3d import rotations

ALIGN = np.array(
    [
        [0, 0, 1],  # x' =  +z
        [-1, 0, 0],  # y' =  -x
        [0, -1, 0],  # z' =  -y
    ],
    dtype=float,
)

ALIGN4 = np.eye(4)
ALIGN4[:3, :3] = ALIGN


# --- Meshcat wrist visualizer (simple, no IsaacGym) ---
class WristVisualizer3D:
    """
    Draws a moving triad at a given 4x4 pose.
    You can pass a fixed parent transform (parent_T) to place this viz somewhere else.
    """

    def __init__(self, vis, path: str, size: float = 0.12, parent_T: np.ndarray | None = None):
        self.node = vis[path]
        # a triad with axis length ~ size
        self.node.set_object(g.triad(scale=size))
        self.parent_T = np.eye(4) if parent_T is None else parent_T

    def update(self, T: np.ndarray):
        # T is a 4x4 pose in its own world; we render at parent_T @ T
        self.node.set_transform(self.parent_T @ T)


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)-8s - %(message)s")

T_conv = np.array(
    [
        [0, 0, 1, 0],
        [-1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, 0, 1],
    ]
)

X_RANGE = [0.17, 0.23]
Y_RANGE = [-0.5, -0.25]
Z_RANGE = [0.9, 1.2]
MIN_RANGE = np.array([X_RANGE[0], Y_RANGE[0], Z_RANGE[0]])
MAX_RANGE = np.array([X_RANGE[1], Y_RANGE[1], Z_RANGE[1]])


D2R = np.pi / 180  # Degree to Radian conversion factor
RESET_TIME = 3.0


@dataclass(frozen=True)
class Settings:
    dt: float = 0.1
    T_hand_offset: np.ndarray = np.eye(4)


class SystemContext:
    robot_model: Union[rby.Model_A, rby.Model_M] = None


class AppState:
    """Tiny state: joint positions + right controller pose + streaming flags."""

    def __init__(self):
        self.joint_positions = np.array([], dtype=float)

        self.have_controller = False
        self.right_controller_current_pose = np.eye(4)
        self.right_controller_current_pose_tv = np.eye(4)
        self.right_controller_start_pose = None
        self.right_ee_start_pose = None

        self.is_streaming = False
        self.kb_start = False
        self.kb_end = False

    def __repr__(self):
        return (
            f"AppState(joint_positions={self.joint_positions}, "
            f"have_controller={self.have_controller}, "
            f"right_controller_current_pose={self.right_controller_current_pose}, "
            f"right_controller_start_pose={self.right_controller_start_pose}, "
            f"right_ee_start_pose={self.right_ee_start_pose}, "
            f"is_streaming={self.is_streaming}, "
            f"kb_start={self.kb_start}, "
            f"kb_end={self.kb_end})"
        )


STATE = AppState()  # global small state


def robot_state_callback(robot_state: rby.RobotState_A):
    STATE.joint_positions = robot_state.position


def connect_rby1(address: str, model: str = "a", no_head: bool = False):
    logging.info(f"Attempting to connect to RB-Y1... (Address: {address}, Model: {model})")
    robot = rby.create_robot(address, model)

    if not robot.connect():
        logging.critical("Failed to connect to RB-Y1. Exiting.")
        exit(1)
    logging.info("Successfully connected to RB-Y1.")

    servo_pattern = "^(?!head_).*" if no_head else ".*"
    if not robot.is_power_on(servo_pattern):
        logging.info("Power is OFF. Turning ON…")
        if not robot.power_on(servo_pattern):
            logging.critical("Failed to power on.")
            exit(1)

    if not robot.is_servo_on(".*"):
        logging.info("Servo is OFF. Turning ON…")
        if not robot.servo_on(".*"):
            logging.critical("Failed to turn on servo.")
            exit(1)

    cm_state = robot.get_control_manager_state().state
    if cm_state in (
        rby.ControlManagerState.State.MajorFault,
        rby.ControlManagerState.State.MinorFault,
    ):
        logging.warning(f"Control Manager in Fault: {cm_state.name}. Resetting…")
        if not robot.reset_fault_control_manager():
            logging.critical("Failed to reset Control Manager.")
            exit(1)

    if not robot.enable_control_manager(unlimited_mode_enabled=True):
        logging.critical("Failed to enable Control Manager.")
        exit(1)
    logging.info("Control Manager enabled (Unlimited Mode: enabled).")

    SystemContext.robot_model = robot.model()
    robot.start_state_update(robot_state_callback, 1 / Settings.dt)

    return robot


def pose7_to_T(pose7: np.ndarray) -> np.ndarray:
    """[x,y,z,qx,qy,qz,qw] -> 4x4"""
    T = np.eye(4, dtype=float)
    T[:3, :3] = R.from_quat(pose7[3:7]).as_matrix()
    T[:3, 3] = pose7[0:3]
    return T


# ---------- TeleVision (ngrok) adapter ----------
class NgrokTeleop:
    """
    Minimal adapter that yields right hand 6D pose from TeleVision via ngrok.
    """

    def __init__(self, config_file_path: str):
        self.resolution = (720, 1280)
        self.crop_w = 0
        self.crop_h = 0
        self.resolution_cropped = (
            self.resolution[0] - self.crop_h,
            self.resolution[1] - 2 * self.crop_w,
        )
        img_shape = (self.resolution_cropped[0], 2 * self.resolution_cropped[1], 3)

        self.shm = shared_memory.SharedMemory(
            create=True, size=int(np.prod(img_shape)) * np.uint8().itemsize
        )
        _ = np.ndarray(img_shape, dtype=np.uint8, buffer=self.shm.buf)

        image_queue = Queue()
        toggle_streaming = Event()

        self.tv = OpenTeleVision(
            self.resolution_cropped, self.shm.name, image_queue, toggle_streaming, ngrok=True
        )
        self.processor = VuerPreprocessor()

        self.cfg = {}
        if config_file_path and Path(config_file_path).exists():
            with Path(config_file_path).open("r") as f:
                self.cfg = yaml.safe_load(f) or {}

    def step(self) -> np.ndarray:
        _, _, right_wrist_mat, _, _ = self.processor.process(self.tv)

        R_tv = right_wrist_mat[:3, :3]
        p_tv = right_wrist_mat[:3, 3]
        pose7 = np.concatenate(
            [
                p_tv,
                R.from_matrix(R_tv).as_quat(),
            ]
        )
        return pose7


def keyboard_listener():
    print("Keyboard: type 's' + Enter to START, 'e' + Enter to END & RESET")
    while True:
        try:
            line = sys.stdin.readline()
            if not line:
                break
            cmd = line.strip().lower()
            if cmd == "s":
                STATE.kb_start = True
            elif cmd == "e":
                STATE.kb_end = True
        except Exception as ex:
            logging.error(f"keyboard_listener error: {ex}")
            break


def reset_safe_pose(robot: Union[rby.Robot_A, rby.Robot_M]):
    """
    One-shot BODY JointImpedance reset.
    """
    if robot.get_control_manager_state().control_state != rby.ControlManagerState.ControlState.Idle:
        robot.cancel_control()
    if not robot.wait_for_control_ready(2000):
        logging.warning("Control not ready; skip reset.")
        return

    model = SystemContext.robot_model
    names = list(model.robot_joint_names)
    torso_idx = list(getattr(model, "torso_idx", []))
    right_arm_idx = list(getattr(model, "right_arm_idx", []))
    left_arm_idx = list(getattr(model, "left_arm_idx", []))

    if len(torso_idx) != 6 or len(right_arm_idx) != 7 or len(left_arm_idx) != 7:
        logging.error(
            f"Unexpected group sizes: torso={len(torso_idx)}, right={len(right_arm_idx)}, left={len(left_arm_idx)}"
        )
        return

    torso_names = [names[i] for i in torso_idx]
    q_body = np.zeros(6 + 7 + 7, dtype=float)

    def set_torso(jname: str, val: float):
        try:
            q_body[torso_names.index(jname)] = val
        except ValueError:
            logging.warning(f"[reset] joint '{jname}' not found in torso group.")

    set_torso("torso_1", 0.5)
    set_torso("torso_2", -1.0)
    set_torso("torso_3", 0.5)

    # Right arm ready pose — radians directly
    # (0°, -15°, 0°, -120°, 0°, 70°, 0°) → (0.0, -0.261799, 0.0, -2.094395, 0.0, 1.221730, 0.0)
    """
    set_torso("right_arm_1", 0.0)
    set_torso("right_arm_2", -0.261799)  # -15°
    set_torso("right_arm_3", 0.0)
    set_torso("right_arm_4", -2.094395)  # -120°
    set_torso("right_arm_5", 0.0)
    set_torso("right_arm_6", 1.221730)  # 70°
    set_torso("right_arm_7", 0.0)
    """

    if STATE.joint_positions.size:
        q_full = STATE.joint_positions
        q_body[6:13] = [q_full[i] for i in right_arm_idx]

    body_cmd = (
        rby.JointImpedanceControlCommandBuilder()
        .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(1))
        .set_position(q_body.tolist())
        .set_stiffness([400.0] * 6 + [60.0] * 7 + [60.0] * 7)
        .set_torque_limit([500.0] * 6 + [30.0] * 7 + [30.0] * 7)
        .set_minimum_time(2)
    )
    top = rby.ComponentBasedCommandBuilder().set_body_command(body_cmd)
    robot.send_command(rby.RobotCommandBuilder().set_command(top)).get()

    robot.cancel_control()
    robot.wait_for_control_ready(1000)
    logging.info("Reset done: torso=[0.5,-1.0,0.5,0,0,0], left=0, right=current.")


def pose_to_se3(position, rotation_quat):
    T = np.eye(4)
    T[:3, :3] = R.from_quat(rotation_quat).as_matrix()
    T[:3, 3] = position
    return T


def start_teleop_poller(teleop: NgrokTeleop):
    """Background poller that updates the controller SE(3) pose."""

    def _run():
        while True:
            try:
                pose7 = teleop.step()
                if pose7 is None or not np.isfinite(pose7).all():
                    time.sleep(0.01)
                    continue

                # Get raw pose from TeleVision
                position = pose7[0:3]
                rotation_quat = pose7[3:7]
                T_raw = pose_to_se3(position, rotation_quat)
                T_aligned = T_conv.T @ T_raw @ T_conv

                STATE.right_controller_current_pose_tv = T_raw  # raw Quest/TV pose
                STATE.right_controller_current_pose = T_aligned  # aligned pose for control
                STATE.have_controller = True
            except Exception as e:
                logging.error(f"TeleVision poll error: {e}")
                time.sleep(0.05)

    threading.Thread(target=_run, daemon=True).start()


def main(args: argparse.Namespace):
    logging.info("=== Minimal ngrok/TeleVision → Right Arm Teleop ===")
    logging.info(f"RB-Y1 gRPC Address : {args.rby1}")
    logging.info(f"RB-Y1 Model        : {args.rby1_model}")
    logging.info(f"TeleVision config  : {args.teleop_config}")

    robot = connect_rby1(args.rby1, args.rby1_model, args.no_head)

    teleop = NgrokTeleop(args.teleop_config)
    start_teleop_poller(teleop)

    threading.Thread(target=keyboard_listener, daemon=True).start()

    dyn_robot = robot.get_dynamics()
    dyn_state = dyn_robot.make_state(
        ["base", "link_right_arm_6"],
        SystemContext.robot_model.robot_joint_names,
    )
    base_idx, right_ee_idx = 0, 1

    stream = None
    next_tick = time.monotonic()
    prev_right_T = None
    right_T = None
    DELTA_POS = np.array([0.0, 0.0, 0.0])

    # vis = meshcat.Visualizer().open()
    # vis.delete()

    T_left = np.eye(4)
    T_left[:3, 3] = [-0.5, 0.0, 0.0]
    T_right = np.eye(4)
    T_right[:3, 3] = [0.5, 0.0, 0.0]

    # raw_viz = WristVisualizer3D(vis, "tv/raw_wrist", size=0.12, parent_T=T_left)
    # target_viz = WristVisualizer3D(vis, "rb/target_wrist", size=0.12, parent_T=T_right)

    while True:
        now = time.monotonic()
        if now < next_tick:
            time.sleep(next_tick - now)
        next_tick += Settings.dt

        if STATE.kb_start:
            STATE.kb_start = False
            reset_safe_pose(robot)
            if STATE.joint_positions.size:
                dyn_state.set_q(STATE.joint_positions.copy())
                dyn_robot.compute_forward_kinematics(dyn_state)
                STATE.right_ee_start_pose = dyn_robot.compute_transformation(
                    dyn_state, base_idx, right_ee_idx
                )
            else:
                STATE.right_ee_start_pose = np.eye(4)

            if STATE.have_controller:
                STATE.right_controller_start_pose = STATE.right_controller_current_pose.copy()
            else:
                STATE.right_controller_start_pose = np.eye(4)

            STATE.is_streaming = True
            stream = None
            logging.info("START streaming (relative to current right EE & current controller).")

        if STATE.kb_end:
            STATE.kb_end = False
            STATE.is_streaming = False
            if stream is not None:
                try:
                    stream.cancel()
                except Exception:
                    pass
                stream = None
            reset_safe_pose(robot)
            logging.info("END streaming and reset.")

        if not STATE.is_streaming:
            continue

        if not STATE.have_controller or STATE.joint_positions.size == 0:
            continue

        if stream is None:
            if robot.wait_for_control_ready(0):
                logging.info("Control ready. Creating command stream...")
                stream = robot.create_command_stream()
                logging.info(f"Command stream created. Stream: {stream}")

        if stream is None:
            continue

        try:
            # === LOGIC NOW MATCHES OFFICIAL VERSION ===
            # 1. Calculate relative motion in controller's (aligned) frame
            diff = (
                np.linalg.inv(STATE.right_controller_start_pose)
                @ STATE.right_controller_current_pose
            )
            # 2. Create the 90-degree rotation transform
            T_global2start = np.identity(4)
            T_global2start[:3, :3] = R.from_euler("y", 90, degrees=True).as_matrix()

            # 3. Rotate the relative motion
            diff_global = T_global2start @ diff @ T_global2start.T

            # 4. Apply the rotated motion to the robot's start pose
            right_T = STATE.right_ee_start_pose @ diff_global

            # Update visualizers
            # raw_viz.update(STATE.right_controller_current_pose_tv)
            sent_T = right_T @ np.linalg.inv(Settings.T_hand_offset)
            # target_viz.update(sent_T)

            # (Optional) Get current robot pose for logging
            robot_state = robot.get_state()
            dyn_state.set_q(robot_state.position)
            dyn_robot.compute_forward_kinematics(dyn_state)
            current_right_T = dyn_robot.compute_transformation(dyn_state, 0, 2)
            logging.info(f"Target Right EE Pose: {right_T[:3, 3]}")

            right_T[0, 3] = np.clip(right_T[0, 3], 0.17, 0.23)
            right_T[1, 3] = np.clip(right_T[1, 3], -0.5, -0.25)
            right_T[2, 3] = np.clip(right_T[2, 3], 0.9, 1.2)

            # Build and send the command
            right_builder = (
                rby.CartesianImpedanceControlCommandBuilder()
                .set_command_header(
                    rby.CommandHeaderBuilder().set_control_hold_time(Settings.dt * 10)
                )
                .set_minimum_time(Settings.dt * 1.01)
                .set_joint_stiffness([80, 80, 80, 80, 80, 80, 40])
                .set_joint_torque_limit([30] * 7)
                .add_joint_limit("right_arm_3", -2.6, -0.5)
                .add_joint_limit("right_arm_5", 0.2, 1.9)
                .set_stop_joint_position_tracking_error(0)
                .set_stop_orientation_tracking_error(0)
                .set_reset_reference(False)
            )
            right_builder.add_target(
                "base",
                "link_right_arm_6",
                right_T @ np.linalg.inv(Settings.T_hand_offset),
                2,
                np.pi * 2,
                20,
                np.pi * 80,
            )

            ctrl_builder = rby.BodyComponentBasedCommandBuilder().set_right_arm_command(
                right_builder
            )

            # Send the single, correct command
            stream.send_command(
                rby.RobotCommandBuilder().set_command(
                    rby.ComponentBasedCommandBuilder().set_body_command(ctrl_builder)
                )
            )

        except Exception as e:
            logging.error(e)
            if not robot.enable_control_manager(unlimited_mode_enabled=True):
                logging.critical("Failed to enable Control Manager.")
                exit(1)
            stream = None


def parse_args():
    p = argparse.ArgumentParser(description="Minimal RB-Y1 Teleop via ngrok/TeleVision (Right Arm)")
    p.add_argument("--rby1", default="192.168.30.1:50051", type=str, help="gRPC address of RB-Y1")
    p.add_argument("--rby1_model", default="a", type=str, help="RB-Y1 model type")
    p.add_argument(
        "--teleop_config",
        type=str,
        default="config.yml",  # Point to a generic config file
        help="TeleVision YAML config",
    )
    p.add_argument("--no_head", action="store_true", help="Do not control head (unused)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
