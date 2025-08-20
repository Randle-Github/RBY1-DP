#!/usr/bin/env python3
import argparse
import logging
import time
import threading
from dataclasses import dataclass
import sys
from typing import Union, Optional
import numpy as np
from scipy.spatial.transform import Rotation as R
import rby1_sdk as rby
from pathlib import Path
from collections import deque
import h5py
import json
import datetime
import os

# === TeleVision / ngrok imports ===
from multiprocessing import shared_memory, Queue, Event
from TeleVision import OpenTeleVision, VuerPreprocessor

# Hand retargeting & hardware
from TeleVision.teleop.constants_vuer import tip_indices
from dex_retargeting.retargeting_config import RetargetingConfig
from TeleVision.xhand.xhand_2f_gripper import XHandController

# === aria imports ===
import aria.sdk as aria
import cv2
import numpy as np
from aria_utils.common import quit_keypress, update_iptables

from projectaria_tools.core.sensor_data import ImageDataRecord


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

# Workspace clamps (meters)
X_RANGE = [0.17, 0.23]
Y_RANGE = [-0.5, -0.25]
Z_RANGE = [0.8, 1.2]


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
    if q_avg[3] < 0:
        q_avg = -q_avg
    return q_avg


# ===================== Tunables =====================
@dataclass(frozen=True)
class Settings:
    dt: float = 0.05  # 20 Hz
    T_hand_offset: np.ndarray = np.eye(4)


# ===================== System Context & App State =====================
class SystemContext:
    robot_model: Union[rby.Model_A, rby.Model_M, None] = None


class AppState:
    """
    Joint positions + controller pose + hand qpos + flags & smoothing.
    """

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

        # Smoothing buffers
        self.arm_pos_buf = deque(maxlen=5)  # 3D
        self.arm_quat_buf = deque(maxlen=5)  # XYZW
        self.hand_buf = deque(maxlen=5)  # 12-D

        # Flow control (s/e/f)
        self.agent_state = "idle"  # "idle" | "start" | "recording" | "stop" | "delete"

        # Keyboard triggers
        self.kb_start = False  # 's'
        self.kb_end = False  # 'e'
        self.kb_delete = False  # 'f'

    def __repr__(self):
        return (
            f"AppState(joint_positions.shape={self.joint_positions.shape}, "
            f"have_controller={self.have_controller}, agent_state={self.agent_state})"
        )


STATE = AppState()  # global state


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

    def __init__(self, config_file_path: str, hand_cfg_path: Optional[str]):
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

        # Optional YAML
        self.cfg = {}
        if config_file_path and Path(config_file_path).exists():
            with Path(config_file_path).open("r") as f:
                self.cfg = json.loads(json.dumps(__import__("yaml").safe_load(f) or {}))

        # === Hand retargeting ===
        self.hand_retarget = None
        if hand_cfg_path:
            assets_dir = Path(__file__).resolve().parent / "TeleVision" / "assets"
            if not assets_dir.exists():
                raise FileNotFoundError(f"URDF assets not found at {assets_dir}")
            RetargetingConfig.set_default_urdf_dir(str(assets_dir))
            with Path(hand_cfg_path).open("r") as f:
                hand_cfg = __import__("yaml").safe_load(f)
            right_retargeting_config = RetargetingConfig.from_dict(hand_cfg["right"])
            self.hand_retarget = right_retargeting_config.build()

    def step(self):
        """Return raw TV wrist pose (4x4) AND hand qpos (12) if available."""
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

                # Align pose for control
                T_aligned = T_conv.T @ T_raw @ T_conv

                STATE.right_controller_current_pose_tv = T_raw
                STATE.right_controller_current_pose = T_aligned
                STATE.have_controller = True

                STATE.right_hand_qpos = qpos  # may be None
            except Exception as e:
                logging.error(f"TeleVision poll error: {e}")
                time.sleep(0.01)

    threading.Thread(target=_run, daemon=True).start()


# ===================== Simple HDF5 Demo Logger =====================
class H5EpisodeLogger:
    """
    Minimal, robust step-wise HDF5 writer with extendable datasets.
    Structure:
      /meta: attrs (json) + datasets (timestamps, success)
      /obs/{joint_positions, right_arm_joint_positions, right_ee_pose_4x4, controller_pose_4x4, hand_qpos}
      /action/{right_cmd_pos, right_cmd_quat_xyzw, hand_cmd_qpos}
    All datasets are (T, *) with compression.
    """

    def __init__(self, root_dir: Path):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.f: Optional[h5py.File] = None
        self.t = 0

    def _create_dset(self, grp, name, shape_tail, dtype=np.float32):
        maxshape = (None,) + shape_tail
        return grp.create_dataset(
            name,
            shape=(0,) + shape_tail,
            maxshape=maxshape,
            dtype=dtype,
            chunks=(1,) + shape_tail,
            compression="gzip",
            compression_opts=4,
        )

    def start(self, env_args: dict):
        # Create new file name with timestamp
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self.root_dir / f"episode_{ts}.hdf5"
        self.f = h5py.File(out_path, "w")
        self.t = 0

        # Meta
        meta = self.f.create_group("meta")
        meta.attrs["env_args"] = json.dumps(env_args)
        meta.create_dataset("timestamps", shape=(0,), maxshape=(None,), dtype=np.float64)
        meta.create_dataset("success", shape=(1,), dtype=np.int8)  # filled at end
        meta["success"][0] = -1  # unknown

        # Obs / Action groups
        obs = self.f.create_group("obs")
        act = self.f.create_group("action")

        # Observations
        n_joints = len(SystemContext.robot_model.robot_joint_names)
        self._create_dset(obs, "joint_positions", (n_joints,))
        right_arm_len = len(getattr(SystemContext.robot_model, "right_arm_idx", []))
        self._create_dset(obs, "right_arm_joint_positions", (right_arm_len,))
        self._create_dset(obs, "right_ee_pose_4x4", (4, 4))
        self._create_dset(obs, "controller_pose_4x4", (4, 4))
        self._create_dset(obs, "hand_qpos", (12,))

        # Actions
        self._create_dset(act, "right_cmd_pos", (3,))
        self._create_dset(act, "right_cmd_quat_xyzw", (4,))
        self._create_dset(act, "hand_cmd_qpos", (12,))

        self.f.flush()

    def _append_row(self, dset, row):
        dset.resize((self.t + 1,) + dset.shape[1:])
        dset[self.t] = row

    def step(
        self,
        timestamp: float,
        obs_dict: dict,
        act_dict: dict,
    ):
        if self.f is None:
            return
        # timestamps
        ts_d = self.f["/meta/timestamps"]
        ts_d.resize((self.t + 1,))
        ts_d[self.t] = timestamp

        # obs
        ogrp = self.f["/obs"]
        self._append_row(ogrp["joint_positions"], obs_dict["joint_positions"])
        self._append_row(ogrp["right_arm_joint_positions"], obs_dict["right_arm_joint_positions"])
        self._append_row(ogrp["right_ee_pose_4x4"], obs_dict["right_ee_pose_4x4"])
        self._append_row(ogrp["controller_pose_4x4"], obs_dict["controller_pose_4x4"])
        self._append_row(ogrp["hand_qpos"], obs_dict["hand_qpos"])

        # action
        agrp = self.f["/action"]
        self._append_row(agrp["right_cmd_pos"], act_dict["right_cmd_pos"])
        self._append_row(agrp["right_cmd_quat_xyzw"], act_dict["right_cmd_quat_xyzw"])
        self._append_row(agrp["hand_cmd_qpos"], act_dict["hand_cmd_qpos"])

        self.t += 1
        self.f.flush()

    def end(self, success: bool):
        if self.f is None:
            return
        self.f["/meta/success"][0] = 1 if success else 0
        self.f.flush()
        self.f.close()
        self.f = None


# ===================== Utilities =====================
def keyboard_listener():
    print("Keyboard: 's' + Enter = START, 'e' + Enter = END & SAVE, 'f' + Enter = END & DELETE")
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
            elif cmd == "f":
                STATE.kb_delete = True
        except Exception as ex:
            logging.error(f"keyboard_listener error: {ex}")
            break


def build_reset_command(robot: Union[rby.Robot_A, rby.Robot_M]) -> rby.ComponentBasedCommandBuilder:
    """Builds a reset command for the robot."""
    # Ensure the control manager is idle before sending a body command
    cm = robot.get_control_manager_state()
    if cm.control_state != rby.ControlManagerState.ControlState.Idle:
        robot.cancel_control()
    if not robot.wait_for_control_ready(2000):
        logging.warning("Control not ready; skip reset.")
        return

    # Groups & names
    model = robot.model()
    names = list(model.robot_joint_names)
    torso_idx = list(getattr(model, "torso_idx", []))
    right_arm_idx = list(getattr(model, "right_arm_idx", []))
    left_arm_idx = list(getattr(model, "left_arm_idx", []))
    head_idx = list(getattr(model, "head_idx", []))  # expects ['head_0','head_1'] in order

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
            # torso slots are 0..5 in q_body
            q_body[torso_names.index(jname)] = val
        except ValueError:
            logging.warning(f"[reset] torso joint '{jname}' not found in {torso_names}")

    # Torso ready (radians)
    set_torso("torso_1", 0.5)
    set_torso("torso_2", -1.0)
    set_torso("torso_3", 0.5)

    # --- Right arm → READY POSE (radians) ---
    # Use your provided numbers (verify they are what you intend):
    #   [ +15°,  -15°, 0°,  ~-108.6°, 0°,  ~7°, 0° ]
    RIGHT_READY_RAD = np.array(
        [0.261799, -0.261799, 0.0, -1.894395, 0.0, 0.122173, 0.0], dtype=float
    )
    q_body[6:13] = RIGHT_READY_RAD

    # --- Left arm → keep current joints ---
    try:
        q_full = robot.get_state().position
        if q_full is None or len(q_full) <= max(left_arm_idx):
            raise RuntimeError("robot.get_state().position unavailable/short")
        q_body[13:20] = [q_full[i] for i in left_arm_idx]
    except Exception as e:
        logging.warning(f"[reset] Could not read current left arm; leaving zeros: {e}")

    # Body (torso+arms) command
    body_cmd = (
        rby.JointImpedanceControlCommandBuilder()
        .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(HOLD_TIME_S))
        .set_position(q_body.tolist())
        .set_stiffness([400.0] * 6 + [60.0] * 7 + [60.0] * 7)
        .set_torque_limit([500.0] * 6 + [30.0] * 7 + [30.0] * 7)
        .set_minimum_time(MOVE_TIME_S)
    )
    builder = rby.ComponentBasedCommandBuilder().set_body_command(body_cmd)

    # Head zero (if present)
    if head_idx:
        # Zero pan, slight upward tilt as you specified (adjust if your head convention differs)
        q_head = [0.0, 0.6]
        head_cmd = (
            rby.JointPositionCommandBuilder()
            .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(HOLD_TIME_S))
            .set_position(q_head)
            .set_minimum_time(MOVE_TIME_S)
        )
        builder = builder.set_head_command(head_cmd)

    return builder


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
    logging.info("=== RB-Y1 + XHand Teleop (Right Arm + Right Hand) with s/e/f + HDF5 logging ===")
    logging.info(f"RB-Y1 gRPC Address : {args.rby1}")
    logging.info(f"RB-Y1 Model        : {args.rby1_model}")
    logging.info(f"TeleVision config  : {args.teleop_config}")
    logging.info(f"Hand YAML          : {args.hand_config}")
    logging.info(f"XHand serial       : {args.hand_serial}")
    logging.info(f"Save dir           : {args.save_dir}")

    # --- Robot connection ---
    robot = connect_rby1(args.rby1, args.rby1_model, args.no_head)

    # --- Teleop (shared) ---
    adapter = TeleopAdapter(args.teleop_config, args.hand_config)
    start_teleop_poller(adapter)

    # --- Keyboard ---
    threading.Thread(target=keyboard_listener, daemon=True).start()

    # --- Aria Streaming Start ---
    aria.set_log_level(aria.Level.Info)
    device_client = aria.DeviceClient()
    client_config = aria.DeviceClientConfig()
    device_client.set_client_config(client_config)
    device = device_client.connect()
    streaming_manager = device.streaming_manager
    streaming_config = aria.StreamingConfig()
    streaming_config.profile_name = "profile18"
    streaming_config.streaming_interface = aria.StreamingInterface.Usb
    streaming_config.security_options.use_ephemeral_certs = True
    streaming_manager.streaming_config = streaming_config
    streaming_manager.start_streaming()

    # -- Aria Streaming Subscriptions --
    # update_iptables()
    streaming_client = aria.StreamingClient()
    config = streaming_client.subscription_config
    config.subscriber_data_type = aria.StreamingDataType.Rgb | aria.StreamingDataType.Slam
    config.message_queue_size[aria.StreamingDataType.Rgb] = 1
    config.message_queue_size[aria.StreamingDataType.Slam] = 1
    options = aria.StreamingSecurityOptions()
    options.use_ephemeral_certs = True
    config.security_options = options
    streaming_client.subscription_config = config

    class StreamingClientObserver:
        def __init__(self):
            self.images = {}

        def on_image_received(self, image: np.array, record: ImageDataRecord):
            self.images[record.camera_id] = image

    observer = StreamingClientObserver()
    streaming_client.set_streaming_client_observer(observer)
    print("Start listening to image data")
    streaming_client.subscribe()
    # rgb_window = "Aria RGB"
    # slam_window = "Aria SLAM"
    # cv2.namedWindow(rgb_window, cv2.WINDOW_NORMAL)
    # cv2.resizeWindow(rgb_window, 1024, 1024)
    # cv2.setWindowProperty(rgb_window, cv2.WND_PROP_TOPMOST, 1)
    # cv2.moveWindow(rgb_window, 50, 50)
    # cv2.namedWindow(slam_window, cv2.WINDOW_NORMAL)
    # cv2.resizeWindow(slam_window, 480 * 2, 640)
    # cv2.setWindowProperty(slam_window, cv2.WND_PROP_TOPMOST, 1)
    # cv2.moveWindow(slam_window, 1100, 50)

    # --- Dynamics handles for FK ---
    dyn_robot = robot.get_dynamics()
    dyn_state = dyn_robot.make_state(
        ["base", "link_right_arm_6"],
        SystemContext.robot_model.robot_joint_names,
    )

    # Right arm indices (for proprio split)
    right_arm_idx = list(getattr(SystemContext.robot_model, "right_arm_idx", []))

    # --- XHand ---
    hand = None
    try:
        hand = XHandController(comport=args.hand_serial) if args.hand_serial else None
    except Exception as e:
        logging.error(f"Failed to open XHandController on {args.hand_serial}: {e}")
        hand = None

    # --- HDF5 logger ---
    save_root = Path(args.save_dir).expanduser() / datetime.date.today().isoformat()
    logger = H5EpisodeLogger(save_root)

    # --- Env args meta (parity with your Panda script) ---
    ENV_ARGS = {
        "env_name": "EnvRealRB-Y1",
        "type": 4,
        "lang": "",
        "env_kwargs": {
            "controller_type": "CARTESIAN_IMPEDANCE",
            "control_freq": int(1.0 / Settings.dt),
            "use_visualizer": False,
            "has_gripper": hand is not None,
            "gripper_type": "xhand",  # (informational)
        },
    }

    stream = None
    next_tick = time.monotonic()

    # For logging the last command actually sent
    last_cmd_pos = np.zeros(3, dtype=float)
    last_cmd_quat = np.array([0, 0, 0, 1], dtype=float)
    last_hand_cmd = np.zeros(12, dtype=float)

    try:
        while True:
            now = time.monotonic()
            if now < next_tick:
                time.sleep(next_tick - now)
            next_tick += Settings.dt

            # --------------- s/e/f -> state machine ---------------
            if STATE.kb_start and STATE.agent_state == "idle":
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

                # Start recording
                logger.start(ENV_ARGS)

                # Clear smoothing
                STATE.arm_pos_buf.clear()
                STATE.arm_quat_buf.clear()
                STATE.hand_buf.clear()

                STATE._hand_opened_once = False
                STATE.agent_state = "recording"
                stream = None
                logging.info("STATE: start -> recording")

            if STATE.kb_end and STATE.agent_state in ("recording", "start"):
                STATE.kb_end = False
                STATE.agent_state = "stop"
                logging.info("STATE: stop (save)")

            if STATE.kb_delete and STATE.agent_state in ("recording", "start"):
                STATE.kb_delete = False
                STATE.agent_state = "delete"
                logging.info("STATE: delete (discard)")

            # --------------- handle stop/delete ---------------
            if STATE.agent_state in ("stop", "delete"):
                # Stop streaming/control
                try:
                    if stream is not None:
                        stream.cancel()
                except Exception:
                    pass
                stream = None

                # Open hand once for safety
                if hand is not None:
                    try:
                        hand.grasp([0.0] * 12)
                    except Exception:
                        pass

                # Save or discard
                if STATE.agent_state == "stop":
                    logger.end(success=True)
                    logging.info("Episode saved (success=True).")
                else:
                    logger.end(success=False)
                    # Remove the file if failure requested
                    logging.info("Episode saved (success=False). (You can filter later.)")

                reset_safe_pose(robot)
                STATE.agent_state = "idle"
                logging.info("STATE: idle")
                continue  # next loop

            # --------------- idle / recording guard ---------------
            if STATE.agent_state != "recording":
                continue
            if not STATE.have_controller or STATE.joint_positions.size == 0:
                continue

            # Ensure stream alive
            if stream is None and robot.wait_for_control_ready(0):
                logging.info("Control ready. Creating command stream…")
                stream = robot.create_command_stream()
                logging.info("Command stream created.")

            if stream is None:
                continue

            # ===================== ARM CONTROL =====================
            try:
                # Relative motion in controller frame
                diff = (
                    np.linalg.inv(STATE.right_controller_start_pose)
                    @ STATE.right_controller_current_pose
                )
                # Rotate 90 deg about Y in global
                T_global2start = np.identity(4)
                T_global2start[:3, :3] = R.from_euler("y", 90, degrees=True).as_matrix()
                diff_global = T_global2start @ diff @ T_global2start.T

                # Apply to robot start pose
                right_T = STATE.right_ee_start_pose @ diff_global

                # Clamp workspace
                right_T[0, 3] = np.clip(right_T[0, 3], X_RANGE[0], X_RANGE[1])
                right_T[1, 3] = np.clip(right_T[1, 3], Y_RANGE[0], Y_RANGE[1])
                right_T[2, 3] = np.clip(right_T[2, 3], Z_RANGE[0], Z_RANGE[1])

                # Hand offset
                T_cmd = right_T @ np.linalg.inv(Settings.T_hand_offset)

                # Extract & smooth
                pos = T_cmd[:3, 3].copy()
                quat = R.from_matrix(T_cmd[:3, :3]).as_quat()  # XYZW

                if np.isfinite(pos).all() and np.isfinite(quat).all():
                    STATE.arm_pos_buf.append(pos)
                    STATE.arm_quat_buf.append(quat)

                pos_stack = np.vstack(STATE.arm_pos_buf) if len(STATE.arm_pos_buf) else pos[None]
                quat_stack = (
                    np.vstack(STATE.arm_quat_buf) if len(STATE.arm_quat_buf) else quat[None]
                )
                pos_avg = pos_stack.mean(axis=0)
                quat_avg = avg_quaternion(quat_stack)

                # Build smoothed pose
                T_avg = np.eye(4)
                T_avg[:3, :3] = R.from_quat(quat_avg).as_matrix()
                T_avg[:3, 3] = pos_avg

                # Send command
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

                # Keep last commanded action for logging
                last_cmd_pos = pos_avg.astype(np.float32)
                last_cmd_quat = quat_avg.astype(np.float32)

            except Exception as e:
                logging.error(f"Arm command error: {e}")
                if not robot.enable_control_manager(unlimited_mode_enabled=True):
                    logging.critical("Failed to enable Control Manager.")
                    sys.exit(1)
                stream = None
                continue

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
                        last_hand_cmd = cmd_avg.astype(np.float32)
                    else:
                        if not STATE._hand_opened_once:
                            hand.grasp([0.0] * 12)  # open once on loss
                            STATE._hand_opened_once = True
                            last_hand_cmd = np.zeros(12, dtype=np.float32)
                except Exception as e:
                    logging.error(f"Hand command error: {e}")

            # ===================== PROPRIO + OBS PACK & LOG =====================
            try:
                # FK for current EE pose
                if STATE.joint_positions.size:
                    dyn_state.set_q(STATE.joint_positions.copy())
                    dyn_robot.compute_forward_kinematics(dyn_state)
                    right_ee_pose = dyn_robot.compute_transformation(dyn_state, 0, 1)  # 4x4
                else:
                    right_ee_pose = np.eye(4)

                # Right arm joint slice if available
                if STATE.joint_positions.size and right_arm_idx:
                    right_arm_q = np.array(
                        [STATE.joint_positions[i] for i in right_arm_idx], dtype=np.float32
                    )
                else:
                    right_arm_q = np.zeros((len(right_arm_idx),), dtype=np.float32)

                # Controller pose (aligned) as 4x4
                controller_pose = STATE.right_controller_current_pose.copy()

                # Hand qpos (observed)
                hand_qpos_obs = (
                    np.array(STATE.right_hand_qpos, dtype=np.float32)
                    if STATE.right_hand_qpos is not None
                    else np.zeros(12, dtype=np.float32)
                )
                rgb_image = np.zeros((640, 640, 3), dtype=np.uint8)
                if aria.CameraId.Rgb in observer.images:
                    rgb_image = np.rot90(observer.images[aria.CameraId.Rgb], -1)
                    rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
                    cv2.resize(rgb_image, (640, 640))
                    # cv2.imshow(rgb_window, rgb_image)
                    # del observer.images[aria.CameraId.Rgb]
                # if (
                #     aria.CameraId.Slam1 in observer.images
                #     and aria.CameraId.Slam2 in observer.images
                # ):
                #     slam1_image = np.rot90(observer.images[aria.CameraId.Slam1], -1)
                #     slam2_image = np.rot90(observer.images[aria.CameraId.Slam2], -1)
                #     cv2.imshow(slam_window, np.hstack((slam1_image, slam2_image)))
                #     del observer.images[aria.CameraId.Slam1]
                #     del observer.images[aria.CameraId.Slam2]

                obs = {
                    "joint_positions": (
                        STATE.joint_positions.astype(np.float32)
                        if STATE.joint_positions.size
                        else np.zeros(SystemContext.robot_model.dof_count, dtype=np.float32)
                    ),
                    "right_arm_joint_positions": right_arm_q,
                    "right_ee_pose_4x4": right_ee_pose.astype(np.float32),
                    "controller_pose_4x4": controller_pose.astype(np.float32),
                    "hand_qpos": hand_qpos_obs,
                    "rgb_image": rgb_image,  # (H,W,3) uint8
                }

                act = {
                    "right_cmd_pos": last_cmd_pos,
                    "right_cmd_quat_xyzw": last_cmd_quat,
                    "hand_cmd_qpos": (
                        last_hand_cmd if hand is not None else np.zeros(12, dtype=np.float32)
                    ),
                }

                logger.step(timestamp=time.time(), obs_dict=obs, act_dict=act)

            except Exception as e:
                logging.error(f"Logging error: {e}")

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
        # If user kills during recording, mark as failure (file still useful)
        if STATE.agent_state == "recording":
            try:
                logger.end(success=False)
            except Exception:
                pass
        logging.info("Shutdown complete.")


# ===================== CLI =====================
def parse_args():
    p = argparse.ArgumentParser(description="RB-Y1 + XHand teleop with s/e/f and HDF5 logging")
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
    p.add_argument(
        "--save_dir",
        type=str,
        default="~/RB_Y1_workspace/datasets/rby1_teleop",
        help="Root directory to save HDF5 episodes",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
