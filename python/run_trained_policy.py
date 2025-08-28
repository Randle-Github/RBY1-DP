#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run a trained policy on RB-Y1 with XHand + ARIA egocentric camera (20 Hz)

This version re-implements the rollout to **match the correct Franka rollout logic**
(temporal ensembling, interpolation, and re-inference cadence) while keeping your
RB-Y1 teleoperation I/O (state callback + dynamics FK + Cartesian Impedance stream)
and **only ARIA egocentric** images. No replays anywhere.

Key alignments to the Franka code (run_trained_policy_v1.py):
- Use **temporal ensembling** with decay `alpha=0.8` over cached predictions.
- Re-infer actions every **inference_frequency = 32** steps (your “query_frequency”).
- `pred_action_horizon = 32` by default.
- Linear **interpolation** between consecutive actions with `interpolate_horizon`.
- Actions are produced in **axis-angle** orientation; converted to **quaternion** before control.
- Images are **resized to 320×180 and /255.0** in obs preprocessing (egocentric only).

RB-Y1 specifics preserved from teleop:
- 20 Hz control (`Settings.dt=0.05`).
- State via `start_state_update` callback → **dynamics FK** for `base→link_right_arm_6`.
- Streaming commands via **CartesianImpedanceControlCommandBuilder** with your same
  stiffness/limits/soft joint windows and a one-shot `reset_reference` latch.
- Workspace clamps: X∈[-0.05,0.85], Y∈[-0.65,0], Z∈[0.83,1.2].
- XHand 12-DoF command; we expose a scalar **gripper_position** to the policy as
  the mean of the 12-DoF command, normalized to [-1,1] exactly as described below.

"""

from __future__ import annotations
import os
import time
import pickle
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Deque, List
from collections import deque
from types import SimpleNamespace

import numpy as np
import cv2
import json
from scipy.spatial.transform import Rotation as R

import torch
import tyro

# --- Policy loading (robomimic) ---
import robomimic.utils.torch_utils as TorchUtils
from robomimic.algo import RolloutPolicy
import robomimic.utils.file_utils as FileUtils
from robomimic.envs.env_base import EnvBase  # for assert parity

# --- Robot & hand ---
import rby1_sdk as rby
from pathlib import Path

# Hand (same as teleop)
try:
    from TeleVision.xhand.xhand_2f_gripper import XHandController
    HAS_XHAND = True
except Exception:
    XHandController = None  # type: ignore
    HAS_XHAND = False

# === ARIA imports (teleop style) ===
import aria.sdk as aria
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

X_RANGE = [-0.05, 0.85]
Y_RANGE = [-0.65, -0.0]
Z_RANGE = [0.83, 1.2]


# ===================== Utilities =====================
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


def quat_to_axis_angle(q_wxyz: np.ndarray) -> np.ndarray:
    """Franka helper: [w,x,y,z] → axis-angle."""
    q_scipy = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
    rot = R.from_quat(q_scipy)
    return rot.as_rotvec()


def axis_angle_to_quat(axis_angle: np.ndarray) -> np.ndarray:
    """Franka helper: axis-angle → quaternion [w,x,y,z]."""
    rot = R.from_rotvec(axis_angle)
    q_scipy = rot.as_quat()  # [x,y,z,w]
    return np.array([q_scipy[3], q_scipy[0], q_scipy[1], q_scipy[2]])


# ===================== Tunables =====================
@dataclass(frozen=True)
class Settings:
    dt: float = 0.05  # 20 Hz
    T_hand_offset: np.ndarray = np.eye(4)


# ===================== System Context & State =====================
class SystemContext:
    robot_model: Optional[object] = None


class AppState:
    def __init__(self):
        self.joint_positions = np.array([], dtype=float)
        # smoothing history (2)
        self.arm_pos_buf: Deque[np.ndarray] = deque(maxlen=2)
        self.arm_quat_buf: Deque[np.ndarray] = deque(maxlen=2)
        # obs history
        self.img_hist: Deque[np.ndarray] = deque(maxlen=2)
        self.prop_hist: Deque[np.ndarray] = deque(maxlen=2)
        # last commands for logging/obs
        self.last_hand_cmd = np.zeros(12, dtype=np.float32)

STATE = AppState()


# ===================== RB-Y1 wiring (teleop style) =====================
def robot_state_callback(robot_state: rby.RobotState_A):
    STATE.joint_positions = robot_state.position


def connect_rby1(address: str, model: str = "a", no_head: bool = False):
    robot = rby.create_robot(address, model)
    if not robot.connect():
        raise RuntimeError("Failed to connect to RB-Y1")

    servo_pattern = "^(?!head_).*" if no_head else ".*"
    if not robot.is_power_on(servo_pattern):
        if not robot.power_on(servo_pattern):
            raise RuntimeError("Failed to power on.")
    if not robot.is_servo_on(".*"):
        if not robot.servo_on(".*"):
            raise RuntimeError("Failed to turn on servo.")

    cm_state = robot.get_control_manager_state().state
    if cm_state in (
        rby.ControlManagerState.State.MajorFault,
        rby.ControlManagerState.State.MinorFault,
    ):
        if not robot.reset_fault_control_manager():
            raise RuntimeError("Failed to reset Control Manager.")

    if not robot.enable_control_manager(unlimited_mode_enabled=True):
        raise RuntimeError("Failed to enable Control Manager.")

    SystemContext.robot_model = robot.model()
    robot.start_state_update(robot_state_callback, 1 / Settings.dt)
    return robot


def reset_safe_pose(robot: rby.Robot):
    HOLD_TIME_S = 1.0
    MOVE_TIME_S = 1.2
    cm = robot.get_control_manager_state()
    if cm.control_state != rby.ControlManagerState.ControlState.Idle:
        robot.cancel_control()
    if not robot.wait_for_control_ready(2000):
        return

    model = robot.model()
    names = list(model.robot_joint_names)
    torso_idx = list(getattr(model, "torso_idx", []))
    right_arm_idx = list(getattr(model, "right_arm_idx", []))
    left_arm_idx = list(getattr(model, "left_arm_idx", []))

    q_body = np.zeros(6 + 7 + 7, dtype=float)
    torso_names = [names[i] for i in torso_idx]

    def set_torso(jname: str, val: float):
        if jname in torso_names:
            q_body[torso_names.index(jname)] = val

    set_torso("torso_1", 0.5)
    set_torso("torso_2", -1.0)
    set_torso("torso_3", 0.5)

    RIGHT_READY = np.array([0.261799, -0.261799, 0.0, -1.894395, 0.0, 0.122173, 0.0])
    q_body[6:13] = RIGHT_READY

    try:
        q_full = robot.get_state().position
        q_body[13:20] = [q_full[i] for i in left_arm_idx]
    except Exception:
        pass

    body_cmd = (
        rby.JointImpedanceControlCommandBuilder()
        .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(HOLD_TIME_S))
        .set_position(q_body.tolist())
        .set_stiffness([200.0] * 6 + [35.0] * 7 + [35.0] * 7)
        .set_torque_limit([500.0] * 6 + [30.0] * 7 + [30.0] * 7)
        .set_minimum_time(MOVE_TIME_S)
    )
    comp = rby.ComponentBasedCommandBuilder().set_body_command(body_cmd)
    robot.send_command(rby.RobotCommandBuilder().set_command(comp)).get()

    deadline = time.time() + MOVE_TIME_S + HOLD_TIME_S + 0.3
    while time.time() < deadline:
        try:
            cm = robot.get_control_manager_state()
            if cm.control_state == rby.ControlManagerState.ControlState.Idle:
                break
        except Exception:
            pass
        time.sleep(0.05)


# ===================== ARIA streaming (teleop style) =====================
class AriaObserver:
    def __init__(self):
        self.images = {}

    def on_image_received(self, image: np.ndarray, record: ImageDataRecord):
        self.images[record.camera_id] = image


def start_aria_streaming():
    # Keep everything alive in a single context object
    ctx = SimpleNamespace()

    aria.set_log_level(aria.Level.Info)

    ctx.device_client = aria.DeviceClient()
    ctx.device_client.set_client_config(aria.DeviceClientConfig())
    ctx.device = ctx.device_client.connect()

    ctx.streaming_manager = ctx.device.streaming_manager
    ctx.streaming_config = aria.StreamingConfig()
    ctx.streaming_config.profile_name = "profile18"
    ctx.streaming_config.streaming_interface = aria.StreamingInterface.Usb
    ctx.streaming_config.security_options.use_ephemeral_certs = True
    ctx.streaming_manager.streaming_config = ctx.streaming_config
    ctx.streaming_manager.start_streaming()

    ctx.streaming_client = aria.StreamingClient()
    cfg = ctx.streaming_client.subscription_config
    cfg.subscriber_data_type = aria.StreamingDataType.Rgb | aria.StreamingDataType.Slam
    cfg.message_queue_size[aria.StreamingDataType.Rgb] = 1
    cfg.message_queue_size[aria.StreamingDataType.Slam] = 1
    sec = aria.StreamingSecurityOptions()
    sec.use_ephemeral_certs = True
    cfg.security_options = sec
    ctx.streaming_client.subscription_config = cfg

    ctx.observer = AriaObserver()
    ctx.streaming_client.set_streaming_client_observer(ctx.observer)
    ctx.streaming_client.subscribe()

    return ctx  # <-- return the WHOLE context, not just the observer


def read_aria_image_1024(observer) -> np.ndarray:
    # Prefer RGB; fall back to any available stream
    if hasattr(aria, "CameraId") and aria.CameraId.Rgb in observer.images:
        img_bgr = observer.images[aria.CameraId.Rgb]
    elif observer.images:
        img_bgr = next(iter(observer.images.values()))
    else:
        return np.zeros((1024, 1024, 3), dtype=np.uint8)

    img_bgr = np.rot90(img_bgr, -1)                 # same orientation as your teleop
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(img_rgb, (1024, 1024))



# ===================== Dynamics (FK like teleop) =====================
class DynFK:
    def __init__(self, robot: rby.Robot):
        self.dyn_robot = robot.get_dynamics()
        self.dyn_state = self.dyn_robot.make_state(
            ["base", "link_right_arm_6"],
            SystemContext.robot_model.robot_joint_names,
        )

    def eef_pose(self) -> np.ndarray:
        if STATE.joint_positions.size:
            self.dyn_state.set_q(STATE.joint_positions.copy())
            self.dyn_robot.compute_forward_kinematics(self.dyn_state)
            T = self.dyn_robot.compute_transformation(self.dyn_state, 0, 1)
        else:
            T = np.eye(4)
        return T


# ===================== Env wrapper (policy-facing) =====================
class RBY1PolicyEnv:
    def __init__(self, robot: rby.Robot, dyn: DynFK, aria_observer: AriaObserver, xhand: Optional[XHandController]):
        self.robot = robot
        self.dyn = dyn
        self.observer = aria_observer
        self.xhand = xhand
        self.dt = Settings.dt
        self._stream = None
        self._reset_latch = True

    def get_observation(self) -> Dict[str, np.ndarray]:
        # ARIA image (uint8), later downsample & /255 in obs_preprocess
        img = read_aria_image_1024(self.observer).astype(np.uint8)

        # EEF pos+quat(xyzw)
        T = self.dyn.eef_pose()
        eef_pos = T[:3, 3].astype(np.float32)                                  # (3,)
        eef_quat_xyzw = R.from_matrix(T[:3, :3]).as_quat().astype(np.float32)  # (4,)

        # XHand 12-DoF (fallback to zeros)
        if self.xhand is not None and isinstance(STATE.last_hand_cmd, np.ndarray) and STATE.last_hand_cmd.size == 12:
            xhand_q12 = STATE.last_hand_cmd.astype(np.float32)                  # (12,)
        else:
            xhand_q12 = np.zeros(12, dtype=np.float32)

        eef_pose = np.concatenate([eef_pos, eef_quat_xyzw, xhand_q12], axis=0) # (19,)
        return {
            "egocentric_image": img,   # (1024,1024,3) uint8
            "eef_pose": eef_pose,      # (19,) float32 = 3+4+12
        }


    def reset(self):
        reset_safe_pose(self.robot)
        STATE.arm_pos_buf.clear()
        STATE.arm_quat_buf.clear()
        STATE.img_hist.clear()
        STATE.prop_hist.clear()
        # warm-up 2-step history (optional; policy uses obs_horizon=2)
        for _ in range(2):
            obs = self.get_observation()
            STATE.img_hist.append(obs["egocentric_image"])  # 1024×1024×3
            STATE.prop_hist.append(obs["eef_pose"])

    def _ensure_stream(self):
        if self._stream is None:
            if not self.robot.wait_for_control_ready(2000):
                raise RuntimeError("Control not ready")
            self._stream = self.robot.create_command_stream()

    def step(self, action: List[float]):
        # For API compatibility if someone calls env.step directly (not used in our loop)
        action = np.array(action, dtype=float)
        pos = action[0:3]
        quat_wxyz = action[3:7]
        # Convert [w,x,y,z] → xyzw for scipy
        quat_xyzw = np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
        T_cmd = np.eye(4)
        T_cmd[:3, :3] = R.from_quat(quat_xyzw).as_matrix()
        T_cmd[:3, 3] = pos
        self._step_cartesian(T_cmd)
        return self.get_observation(), {}

    def _step_cartesian(self, T_cmd: np.ndarray):
        # clamp
        p = T_cmd[:3, 3].copy()
        p[0] = np.clip(p[0], X_RANGE[0], X_RANGE[1])
        p[1] = np.clip(p[1], Y_RANGE[0], Y_RANGE[1])
        p[2] = np.clip(p[2], Z_RANGE[0], Z_RANGE[1])
        T_cmd = T_cmd.copy()
        T_cmd[:3, 3] = p

        self._ensure_stream()

        hold_time = self.dt * 10.0
        min_time = self.dt * 1.01
        JOINT_ERR_STOP = 0.0
        ORI_ERR_STOP_RAD = 0.0
        
        print(p)

        right_builder = (
            rby.CartesianImpedanceControlCommandBuilder()
            .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(hold_time))
            .set_minimum_time(min_time)
            .set_joint_stiffness([80, 80, 80, 80, 80, 80, 40])
            .set_joint_torque_limit([30] * 7)
            .add_joint_limit("right_arm_3", -2.6, 0.1)
            .add_joint_limit("right_arm_5", 0.1, 1.9)
            .set_stop_joint_position_tracking_error(JOINT_ERR_STOP)
            .set_stop_orientation_tracking_error(ORI_ERR_STOP_RAD)
            .set_reset_reference(self._reset_latch)
        )
        right_builder.add_target(
            "base", "link_right_arm_6", T_cmd, 2.0, np.pi * 2.0, 20.0, np.pi * 80.0
        )
        body = rby.BodyComponentBasedCommandBuilder().set_right_arm_command(right_builder)
        comp = rby.ComponentBasedCommandBuilder().set_body_command(body)
        self._stream.send_command(rby.RobotCommandBuilder().set_command(comp))
        self._reset_latch = False

    def close(self):
        try:
            if self._stream is not None:
                self._stream.cancel()
        except Exception:
            pass
        try:
            self.robot.cancel_control()
            self.robot.wait_for_control_ready(1000)
        except Exception:
            pass



# Use 256x256 egocentric images and keep only {egocentric_image, eef_pose}
IMG_SIZE = 256

def obs_preprocess(obs: Dict[str, np.ndarray], gripper_type: str) -> Dict[str, np.ndarray]:
    img = obs["egocentric_image"]                       # (1024,1024,3) uint8
    eef = obs["eef_pose"].astype(np.float32)            # (19,) float32  = 3+4+12

    # Resize to 256x256 and normalize to [0,1]
    img_256 = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    img_256 = (img_256.astype(np.float32) / 255.0)      # (256,256,3) float32

    return {
        "egocentric_image": img_256,  # (256,256,3) float32 in [0,1]
        "eef_pose": eef,              # (19,) float32
    }


# ===================== CLI & Main =====================
@dataclass
class Args:
    checkpoint_path: str
    norm_path: str
    horizon: int = 10000
    temp_agg: bool = True
    pred_action_horizon: int = 32
    inference_frequency: int = 32
    interpolate_horizon: int = 2

    # RB-Y1
    rby1: str = "192.168.30.1:50051"
    rby1_model: str = "a"
    no_head: bool = True

    # XHand
    hand_serial: str = "/dev/ttyUSB0"
    disable_hand: bool = False

    # Save directory (unused here)
    save_dir: str = "~/RB_Y1_workspace/datasets/rby1_rollout"

    # Gripper type label for preprocessing branch
    gripper_type: str = "xhand"  # {xhand, robotiq, umi}

# replace the 3s warm-up with:
def wait_for_first_frame(obs, timeout=20.0):
    t0 = time.time()
    have = False
    while time.time() - t0 < timeout:
        if getattr(aria, "CameraId", None) and aria.CameraId.Rgb in obs.images:
            have = True
            break
        if obs.images:  # any camera arrived; accept it for bootstrapping
            have = True
            break
        time.sleep(0.02)
    return have

def main(args: Args):
    # Load policy & (optionally) stats
    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    _, ckpt_dict = FileUtils.algo_name_from_checkpoint(ckpt_path=args.checkpoint_path)
    policy, ckpt_dict = FileUtils.policy_from_checkpoint(
        ckpt_dict=ckpt_dict, device=device, verbose=True
    )
    if args.norm_path and args.norm_path.lower() != "none":
        with open(args.norm_path, "r") as f:
            s = json.load(f)  # expects {"action_absolute": {"offset": [[...]], "scale": [[...]]}}
        off = np.asarray(s["action_absolute"]["offset"], dtype=np.float32)  # shape [1, 19]
        scl = np.asarray(s["action_absolute"]["scale"],  dtype=np.float32)  # shape [1, 19]
        policy.action_normalization_stats = {"action_absolute": {"offset": off, "scale": scl}}
        policy.obs_normalization_stats = None
        # >>> ADD: flatten to 1D for per-element de-normalization
        action_offset = off.reshape(-1).astype(np.float32)   # (19,)
        action_scale  = scl.reshape(-1).astype(np.float32)   # (19,)

    # Hardware
    robot = connect_rby1(args.rby1, args.rby1_model, args.no_head)

    # --- Aria Streaming (same as your teleop; note the .copy()) ---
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

    streaming_client = aria.StreamingClient()
    config = streaming_client.subscription_config
    config.subscriber_data_type = aria.StreamingDataType.Rgb | aria.StreamingDataType.Slam
    config.message_queue_size[aria.StreamingDataType.Rgb] = 2  # a bit more slack
    config.message_queue_size[aria.StreamingDataType.Slam] = 1
    options = aria.StreamingSecurityOptions()
    options.use_ephemeral_certs = True
    config.security_options = options
    streaming_client.subscription_config = config

    class StreamingClientObserver:
        def __init__(self):
            self.images = {}

        def on_image_received(self, image: np.ndarray, record: ImageDataRecord):
            self.images[record.camera_id] = image.copy()  # IMPORTANT: copy the frame

    aria_observer = StreamingClientObserver()
    streaming_client.set_streaming_client_observer(aria_observer)
    streaming_client.subscribe()

    if not wait_for_first_frame(aria_observer, timeout=20.0):
        print("[Aria] No frame within 20s; still continuing, but images may be zeros until ARIA comes up.")

    dyn = DynFK(robot)


    xhand = None
    if not args.disable_hand and HAS_XHAND and args.hand_serial:
        try:
            xhand = XHandController(comport=args.hand_serial)
        except Exception as e:
            print(f"[XHand] open failed: {e}")
            xhand = None

    # pass the observer that lives inside the kept context
    env = RBY1PolicyEnv(robot, dyn, aria_observer, xhand)

    # Rollout init
    policy.start_episode()
    env.reset()

    # Cached sequence from the most recent policy call
    last_upsampled_seq: Optional[np.ndarray] = None
    last_pred_step: int = -10**9
    next_tick = time.monotonic()

    for step_t in range(args.horizon):
        # 20 Hz pacing
        now = time.monotonic()
        if now < next_tick:
            time.sleep(next_tick - now)
        next_tick += Settings.dt

        # 1) Observation
        obs = env.get_observation()
        obs = obs_preprocess(obs, args.gripper_type)

        # 2) Policy inference ONLY every args.inference_frequency steps
        if step_t % args.inference_frequency == 0:
            new_action_seq = policy(ob=obs, goal=None, obs_horizon=2)  # (T, 19)
            if isinstance(new_action_seq, torch.Tensor):
                new_action_seq = new_action_seq.detach().cpu().numpy()
            print(new_action_seq[:,:3])
            exit()
            # Linear interpolation between consecutive actions
            T = new_action_seq.shape[0]
            segs = []
            for i in range(T - 1):
                seg = np.linspace(
                    new_action_seq[i],
                    new_action_seq[i + 1],
                    num=args.interpolate_horizon,
                    endpoint=False,
                    dtype=np.float32,
                )
                segs.append(seg)
            segs.append(new_action_seq[-1][None, :].astype(np.float32))
            last_upsampled_seq = np.concatenate(segs, axis=0)  # (T_upsampled, 19)
            last_pred_step = step_t

        # If we still don't have a sequence, wait
        if last_upsampled_seq is None:
            continue

        # 3) Execute the appropriate element from the cached sequence
        offset = step_t - last_pred_step
        if offset < 0:
            continue
        idx = min(offset, last_upsampled_seq.shape[0] - 1)
        action_norm = last_upsampled_seq[idx].astype(np.float32)  # (19,)

        # 4) De-normalize full 19-D action
        #    (assumes you've already defined action_scale, action_offset earlier as 1-D shape (19,))
        a = action_norm * action_scale + action_offset  # (19,)

        # 5) Clamp position to workspace
        a[0] = np.clip(a[0], X_RANGE[0], X_RANGE[1])
        a[1] = np.clip(a[1], Y_RANGE[0], Y_RANGE[1])
        a[2] = np.clip(a[2], Z_RANGE[0], Z_RANGE[1])

        # 6) Arm: quaternion XYZW
        pos = a[0:3].astype(np.float32)
        quat_xyzw = a[3:7].astype(np.float32)
        n = float(np.linalg.norm(quat_xyzw))
        quat_xyzw = quat_xyzw / (n + 1e-12)

        # Build transform and send (no extra smoothing)
        T_cmd = np.eye(4, dtype=np.float32)
        T_cmd[:3, :3] = R.from_quat(quat_xyzw).as_matrix()  # scipy expects XYZW
        T_cmd[:3, 3] = pos
        env._step_cartesian(T_cmd)  # (clamps again inside)

        # 7) XHand: last 12 dims [7:19], clipped to [0,1]
        cmd12 = np.clip(a[7:19], 0.0, 1.0).astype(np.float32)
        STATE.last_hand_cmd = cmd12
        xhand.grasp(STATE.last_hand_cmd.tolist())

    # Cleanup
    env.close()
    if xhand is not None:
        try:
            xhand.close()
        except Exception:
            pass




if __name__ == "__main__":
    args = tyro.cli(Args)
    main(args)



'''
python run_trained_policy.py \
  --checkpoint_path /home/aloha/RB_Y1_workspace/rby1-examples-vr-teleop/model_epoch_300.pth \
  --norm_path /home/aloha/RB_Y1_workspace/rby1-examples-vr-teleop/action_stats.json
'''
