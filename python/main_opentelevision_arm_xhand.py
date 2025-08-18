#!/usr/bin/env python3
import argparse
import logging
import time
import threading
from dataclasses import dataclass
import sys
from typing import Union
import numpy as np
from scipy.spatial.transform import Rotation as R
import rby1_sdk as rby
from pathlib import Path
from collections import deque

# === TeleVision / ngrok imports ===
from pathlib import Path
import yaml
from multiprocessing import shared_memory, Queue, Event
from TeleVision import OpenTeleVision, VuerPreprocessor

# Hand retargeting & hardware
from TeleVision.teleop.constants_vuer import tip_indices
from dex_retargeting.retargeting_config import RetargetingConfig
from TeleVision.xhand.xhand_2f_gripper import XHandController

# Optional viz (kept for future use)
# import meshcat
# import meshcat.geometry as g
# from pytransform3d import rotations


# ===================== Global transforms & limits =====================
T_conv = np.array(
    [
        [0, 0, 1, 0],
        [-1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, 0, 1],
    ],
    dtype=float,
)

X_RANGE = [0.17, 0.23]
Y_RANGE = [-0.5, -0.25]
Z_RANGE = [0.85, 1.2]


def avg_quaternion(quats: np.ndarray) -> np.ndarray:
    if len(quats) == 1:
        q = quats[0]
        return q / np.linalg.norm(q)
    A = np.zeros((4, 4))
    for q in quats:
        qn = q / (np.linalg.norm(q) + 1e-12)
        A += np.outer(qn, qn)
    _, eigvecs = np.linalg.eigh(A)
    q_avg = eigvecs[:, -1]
    q_avg /= np.linalg.norm(q_avg) + 1e-12
    if q_avg[3] < 0:  # keep a consistent hemisphere
        q_avg = -q_avg
    return q_avg


# ===================== Tunables =====================
@dataclass(frozen=True)
class Settings:
    dt: float = 0.05  # 20 FPS for both arm & hand
    T_hand_offset: np.ndarray = np.eye(4)


# ===================== System Context & App State =====================
class SystemContext:
    robot_model: Union[rby.Model_A, rby.Model_M] = None


class AppState:
    """Tiny state: joint positions + right controller pose + hand qpos + flags."""

    def __init__(self):
        # Robot state
        self.joint_positions = np.array([], dtype=float)

        # Controller / Teleop state
        self.have_controller = False
        self.right_controller_current_pose = np.eye(4)
        self.right_controller_current_pose_tv = np.eye(4)
        self.right_controller_start_pose = None
        self.right_ee_start_pose = None

        # Hand state
        self.right_hand_qpos = None  # 12-dim for XHand
        self._hand_opened_once = False

        # Smoothing buffers (moving average over last 5 commands)
        self.arm_pos_buf = deque(maxlen=5)  # 3D position
        self.arm_quat_buf = deque(maxlen=5)  # orientation as XYZW quaternion
        self.hand_buf = deque(maxlen=5)  # 12-D finger joints

        # Flow control
        self.is_streaming = False
        self.kb_start = False
        self.kb_end = False

    def __repr__(self):
        return (
            f"AppState(joint_positions.shape={self.joint_positions.shape}, "
            f"have_controller={self.have_controller}, is_streaming={self.is_streaming})"
        )


STATE = AppState()  # global small state


# ===================== RB-Y1 wiring =====================
def robot_state_callback(robot_state: rby.RobotState_A):
    STATE.joint_positions = robot_state.position


def connect_rby1(address: str, model: str = "a", no_head: bool = False):
    logging.info(f"Attempting to connect to RB-Y1... (Address: {address}, Model: {model})")
    robot = rby.create_robot(address, model)

    if not robot.connect():
        logging.critical("Failed to connect to RB-Y1. Exiting.")
        sys.exit(1)
    logging.info("Successfully connected to RB-Y1.")

    servo_pattern = "^(?!head_).*" if no_head else ".*"
    if not robot.is_power_on(servo_pattern):
        logging.info("Power is OFF. Turning ON…")
        if not robot.power_on(servo_pattern):
            logging.critical("Failed to power on.")
            sys.exit(1)

    if not robot.is_servo_on(".*"):
        logging.info("Servo is OFF. Turning ON…")
        if not robot.servo_on(".*"):
            logging.critical("Failed to turn on servo.")
            sys.exit(1)

    cm_state = robot.get_control_manager_state().state
    if cm_state in (
        rby.ControlManagerState.State.MajorFault,
        rby.ControlManagerState.State.MinorFault,
    ):
        logging.warning(f"Control Manager in Fault: {cm_state.name}. Resetting…")
        if not robot.reset_fault_control_manager():
            logging.critical("Failed to reset Control Manager.")
            sys.exit(1)

    if not robot.enable_control_manager(unlimited_mode_enabled=True):
        logging.critical("Failed to enable Control Manager.")
        sys.exit(1)
    logging.info("Control Manager enabled (Unlimited Mode: enabled).")

    SystemContext.robot_model = robot.model()
    robot.start_state_update(robot_state_callback, 1 / Settings.dt)

    return robot


# ===================== Teleop adapter (shared for arm & hand) =====================
class TeleopAdapter:
    """One OpenTeleVision + one Preprocessor feeding BOTH the arm & the hand."""

    def __init__(self, config_file_path: str, hand_cfg_path: str | None):
        # === TV buffers ===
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

        # Optional YAML (unused by adapter itself but kept for parity)
        self.cfg = {}
        if config_file_path and Path(config_file_path).exists():
            with Path(config_file_path).open("r") as f:
                self.cfg = yaml.safe_load(f) or {}

        # === Hand retargeting ===
        self.hand_retarget = None
        if hand_cfg_path:
            assets_dir = Path(__file__).resolve().parent / "TeleVision" / "assets"
            if not assets_dir.exists():
                raise FileNotFoundError(f"URDF assets not found at {assets_dir}")
            RetargetingConfig.set_default_urdf_dir(str(assets_dir))
            with Path(hand_cfg_path).open("r") as f:
                hand_cfg = yaml.safe_load(f)
            right_retargeting_config = RetargetingConfig.from_dict(hand_cfg["right"])
            self.hand_retarget = right_retargeting_config.build()

    def step(self):
        """Return raw TV wrist pose (4x4) AND hand qpos (12) if available."""
        # processor.process returns: head_mat, _, right_wrist_mat, _, right_hand_mat
        head_mat, _, right_wrist_mat, _, right_hand_mat = self.processor.process(self.tv)

        T_raw = np.eye(4)
        T_raw[:3, :3] = right_wrist_mat[:3, :3]
        T_raw[:3, 3] = right_wrist_mat[:3, 3]

        qpos = None
        if self.hand_retarget is not None and right_hand_mat is not None:
            try:
                tips = right_hand_mat[tip_indices]
                qpos = self.hand_retarget.retarget(tips)
                if not np.all(np.isfinite(qpos)):
                    qpos = None
            except Exception as e:
                logging.warning(f"Hand retargeting failed: {e}")
                qpos = None

        return T_raw, qpos


def start_teleop_poller(adapter: TeleopAdapter):
    """Background poller that updates controller SE(3) pose AND hand qpos."""

    def _run():
        while True:
            try:
                T_raw, qpos = adapter.step()

                # Align pose for control (same logic as previous single-arm script)
                T_aligned = T_conv.T @ T_raw @ T_conv

                STATE.right_controller_current_pose_tv = T_raw
                STATE.right_controller_current_pose = T_aligned
                STATE.have_controller = True

                STATE.right_hand_qpos = qpos  # may be None
            except Exception as e:
                logging.error(f"TeleVision poll error: {e}")
                time.sleep(0.01)

    threading.Thread(target=_run, daemon=True).start()


# ===================== Utilities =====================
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
    """Torso ready, RIGHT arm → ready pose, LEFT kept; then hard-release so streaming can start immediately."""
    HOLD_TIME_S = 0.0  # no hold after move
    MOVE_TIME_S = 0.8  # quick move to reduce “cling”
    try:
        # Ensure Idle before sending the reset move
        cm = robot.get_control_manager_state()
        if cm.control_state != rby.ControlManagerState.ControlState.Idle:
            robot.cancel_control()
        if not robot.wait_for_control_ready(2000):
            logging.warning("Control not ready; skip reset.")
            return

        # Groups
        model = robot.model()
        names = list(model.robot_joint_names)
        torso_idx = list(getattr(model, "torso_idx", []))
        right_arm_idx = list(getattr(model, "right_arm_idx", []))
        left_arm_idx = list(getattr(model, "left_arm_idx", []))
        head_idx = list(getattr(model, "head_idx", []))

        if len(torso_idx) != 6 or len(right_arm_idx) != 7 or len(left_arm_idx) != 7:
            logging.error(
                f"Unexpected group sizes: torso={len(torso_idx)}, right={len(right_arm_idx)}, left={len(left_arm_idx)}"
            )
            return

        torso_names = [names[i] for i in torso_idx]

        # Build [torso(6), right(7), left(7)]
        q_body = np.zeros(6 + 7 + 7, dtype=float)

        def set_torso(jname: str, val: float):
            try:
                q_body[torso_names.index(jname)] = val
            except ValueError:
                logging.warning(f"[reset] torso joint '{jname}' not found in {torso_names}")

        # Torso ready (rad)
        set_torso("torso_1", 0.5)
        set_torso("torso_2", -1.0)
        set_torso("torso_3", 0.5)

        # RIGHT arm ready (rad)
        RIGHT_READY_RAD = np.array(
            [0.261799, -0.261799, 0.0, -1.894395, 0.0, 0.122173, 0.0], dtype=float
        )
        q_body[6:13] = RIGHT_READY_RAD

        # LEFT arm keep current
        try:
            q_full = robot.get_state().position
            if q_full is None or len(q_full) <= max(left_arm_idx):
                raise RuntimeError("robot.get_state().position unavailable/short")
            q_body[13:20] = [q_full[i] for i in left_arm_idx]
        except Exception as e:
            logging.warning(f"[reset] Could not read current left arm; leaving zeros: {e}")

        # Move with LOWER stiffness and NO hold, so it won't keep “grabbing”
        body_cmd = (
            rby.JointImpedanceControlCommandBuilder()
            .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(HOLD_TIME_S))
            .set_position(q_body.tolist())
            .set_stiffness([200.0] * 6 + [35.0] * 7 + [35.0] * 7)  # softer to avoid cling
            .set_torque_limit([500.0] * 6 + [30.0] * 7 + [30.0] * 7)
            .set_minimum_time(MOVE_TIME_S)
        )
        builder = rby.ComponentBasedCommandBuilder().set_body_command(body_cmd)

        # Optional head zero (if present)
        if head_idx:
            q_head = [0.0, 0.6]
            head_cmd = (
                rby.JointPositionCommandBuilder()
                .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(HOLD_TIME_S))
                .set_position(q_head)
                .set_minimum_time(MOVE_TIME_S)
            )
            builder = builder.set_head_command(head_cmd)

        # Execute reset move
        robot.send_command(rby.RobotCommandBuilder().set_command(builder)).get()

        # HARD RELEASE so you can take over immediately
        robot.cancel_control()  # drop any lingering hold
        robot.wait_for_control_ready(2000)  # ensure CM = Idle
        time.sleep(0.05)  # tiny settle
        robot.enable_control_manager(unlimited_mode_enabled=True)  # ready for new stream now
        logging.info("Reset done & fully released — safe to start streaming commands immediately.")

    except Exception as e:
        logging.error(f"reset_safe_pose failed: {e}")


# ===================== Main loop =====================
def main(args: argparse.Namespace):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)-8s - %(message)s")
    logging.info("=== RB-Y1 + XHand Teleop via ngrok/TeleVision (Right Arm + Right Hand) ===")
    logging.info(f"RB-Y1 gRPC Address : {args.rby1}")
    logging.info(f"RB-Y1 Model        : {args.rby1_model}")
    logging.info(f"TeleVision config  : {args.teleop_config}")
    logging.info(f"Hand YAML          : {args.hand_config}")
    logging.info(f"XHand serial       : {args.hand_serial}")

    # --- Robot connection ---
    robot = connect_rby1(args.rby1, args.rby1_model, args.no_head)

    # --- Teleop (shared) ---
    adapter = TeleopAdapter(args.teleop_config, args.hand_config)
    start_teleop_poller(adapter)

    # --- Keyboard ---
    threading.Thread(target=keyboard_listener, daemon=True).start()

    # --- Dynamics handles for FK ---
    dyn_robot = robot.get_dynamics()
    dyn_state = dyn_robot.make_state(
        ["base", "link_right_arm_6"],
        SystemContext.robot_model.robot_joint_names,
    )

    # --- XHand ---
    hand = None
    try:
        hand = XHandController(comport=args.hand_serial) if args.hand_serial else None
    except Exception as e:
        logging.error(f"Failed to open XHandController on {args.hand_serial}: {e}")
        hand = None

    stream = None
    next_tick = time.monotonic()

    try:
        while True:
            now = time.monotonic()
            if now < next_tick:
                time.sleep(next_tick - now)
            next_tick += Settings.dt

            if STATE.kb_start:
                STATE.kb_start = False
                reset_safe_pose(robot)

                # Establish start frames
                if STATE.joint_positions.size:
                    dyn_state.set_q(STATE.joint_positions.copy())
                    dyn_robot.compute_forward_kinematics(dyn_state)
                    STATE.right_ee_start_pose = dyn_robot.compute_transformation(dyn_state, 0, 1)
                else:
                    STATE.right_ee_start_pose = np.eye(4)

                STATE.right_controller_start_pose = (
                    STATE.right_controller_current_pose.copy()
                    if STATE.have_controller
                    else np.eye(4)
                )

                STATE.is_streaming = True
                stream = None
                STATE._hand_opened_once = False
                # Clear smoothing buffers at session start
                STATE.arm_pos_buf.clear()
                STATE.arm_quat_buf.clear()
                STATE.hand_buf.clear()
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
                # Open hand once
                if hand is not None:
                    try:
                        hand.grasp([0.0] * 12)
                    except Exception:
                        pass
                reset_safe_pose(robot)
                logging.info("END streaming and reset.")

            if not STATE.is_streaming:
                continue

            if not STATE.have_controller or STATE.joint_positions.size == 0:
                continue

            # Ensure stream
            if stream is None and robot.wait_for_control_ready(0):
                logging.info("Control ready. Creating command stream…")
                stream = robot.create_command_stream()
                logging.info("Command stream created.")

            if stream is None:
                continue

            # ===================== ARM CONTROL =====================
            try:
                # 1) Relative motion in controller frame
                diff = (
                    np.linalg.inv(STATE.right_controller_start_pose)
                    @ STATE.right_controller_current_pose
                )
                # 2) Rotate 90 deg about Y in global (same as your official version)
                T_global2start = np.identity(4)
                T_global2start[:3, :3] = R.from_euler("y", 90, degrees=True).as_matrix()
                diff_global = T_global2start @ diff @ T_global2start.T

                # 3) Apply to robot start pose
                right_T = STATE.right_ee_start_pose @ diff_global

                # 4) Clamp workspace
                right_T[0, 3] = np.clip(right_T[0, 3], X_RANGE[0], X_RANGE[1])
                right_T[1, 3] = np.clip(right_T[1, 3], Y_RANGE[0], Y_RANGE[1])
                right_T[2, 3] = np.clip(right_T[2, 3], Z_RANGE[0], Z_RANGE[1])

                # 5) Build and send arm command (with smoothing)
                T_cmd = right_T @ np.linalg.inv(Settings.T_hand_offset)

                # Extract current pos/quat
                pos = T_cmd[:3, 3].copy()
                quat = R.from_matrix(T_cmd[:3, :3]).as_quat()  # XYZW

                # Push into buffers if finite
                if np.isfinite(pos).all() and np.isfinite(quat).all():
                    STATE.arm_pos_buf.append(pos)
                    STATE.arm_quat_buf.append(quat)

                # Compute averages (fallback to current if buffers just started)
                pos_stack = np.vstack(STATE.arm_pos_buf) if len(STATE.arm_pos_buf) else pos[None]
                quat_stack = (
                    np.vstack(STATE.arm_quat_buf) if len(STATE.arm_quat_buf) else quat[None]
                )
                pos_avg = pos_stack.mean(axis=0)
                quat_avg = avg_quaternion(quat_stack)

                # Rebuild smoothed pose
                T_avg = np.eye(4)
                T_avg[:3, :3] = R.from_quat(quat_avg).as_matrix()
                T_avg[:3, 3] = pos_avg

                # 5) Build and send arm command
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
                    T_avg,
                    2,
                    np.pi * 2,
                    20,
                    np.pi * 80,
                )

                ctrl_builder = rby.BodyComponentBasedCommandBuilder().set_right_arm_command(
                    right_builder
                )

                stream.send_command(
                    rby.RobotCommandBuilder().set_command(
                        rby.ComponentBasedCommandBuilder().set_body_command(ctrl_builder)
                    )
                )
            except Exception as e:
                logging.error(f"Arm command error: {e}")
                if not robot.enable_control_manager(unlimited_mode_enabled=True):
                    logging.critical("Failed to enable Control Manager.")
                    sys.exit(1)
                stream = None

            # ===================== HAND CONTROL =====================
            if hand is not None:
                try:
                    if STATE.right_hand_qpos is not None:
                        vec = np.array(
                            [float(STATE.right_hand_qpos[i]) for i in range(12)], dtype=float
                        )
                        if np.isfinite(vec).all():
                            STATE.hand_buf.append(vec)
                        stack = np.vstack(STATE.hand_buf) if len(STATE.hand_buf) else vec[None]
                        cmd_avg = stack.mean(axis=0)
                        hand.grasp(cmd_avg.tolist())
                        STATE._hand_opened_once = False
                    else:
                        if not STATE._hand_opened_once:
                            hand.grasp([0.0] * 12)  # open once on loss
                            STATE._hand_opened_once = True
                except Exception as e:
                    logging.error(f"Hand command error: {e}")

    except KeyboardInterrupt:
        logging.info("Interrupted by user.")
    finally:
        try:
            if stream is not None:
                stream.cancel()
        except Exception:
            pass
        try:
            if hand is not None:
                hand.close()
        except Exception:
            pass
        try:
            robot.cancel_control()
            robot.wait_for_control_ready(1000)
        except Exception:
            pass
        logging.info("Shutdown complete.")


# ===================== CLI =====================
def parse_args():
    p = argparse.ArgumentParser(
        description="Merged RB-Y1 arm + XHand teleop via OpenTeleVision (20 FPS)"
    )
    p.add_argument("--rby1", default="192.168.30.1:50051", type=str, help="gRPC address of RB-Y1")
    p.add_argument("--rby1_model", default="a", type=str, help="RB-Y1 model type")
    p.add_argument(
        "--teleop_config",
        type=str,
        default="config.yml",
        help="TeleVision YAML config (optional)",
    )
    p.add_argument(
        "--hand_config",
        type=str,
        default=str(
            Path(
                "/home/aloha/RB_Y1_workspace/rby1-examples-vr-teleop/python/TeleVision/teleop/xhand.yml"
            )
        ),
        help="Hand retargeting YAML (expects a 'right' section)",
    )
    p.add_argument(
        "--hand_serial",
        type=str,
        default="/dev/ttyUSB0",
        help="Serial port for XHandController (set empty to disable hand)",
    )
    p.add_argument("--no_head", action="store_true", help="Do not control head (unused)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
