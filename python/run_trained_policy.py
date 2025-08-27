#!/usr/bin/env python3
"""
RB-Y1 HDF5 REPLAY (20 Hz) — reuses teleop logic & parameters

- SAME safe pose reset (方案 A：等待完成，不立刻 cancel)
- SAME workspace clamps & Cartesian impedance streaming params
- Reads targets from HDF5:
    action/action_absolute: (T, 19) = pos(3) + quat_xyzw(4) + xhand(12)
    obs/eef_pose         : (T, 19) (fallback/diagnostics; not used for commands)
- Ignores camera / TeleVision
- Optional XHand replay (from action_absolute[:, 7:19])

Default HDF5 path:
  /home/aloha/RB_Y1_workspace/datasets/rby1_teleop/2025-08-21/episode_20250821_153909.hdf5
"""

import argparse
import logging
import time
import sys
from dataclasses import dataclass
from typing import Union, Optional

import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R
import rby1_sdk as rby

# ===================== Global transforms & limits (SAME as teleop) =====================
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
X_RANGE = [0.0, 0.8]
Y_RANGE = [-0.6, -0.05]
Z_RANGE = [0.83, 1.2]


# ===================== Tunables (SAME) =====================
@dataclass(frozen=True)
class Settings:
    dt: float = 0.05  # 20 Hz
    T_hand_offset: np.ndarray = np.eye(4)


# ===================== System Context (SAME) =====================
class SystemContext:
    robot_model: Union[rby.Model_A, rby.Model_M, None] = None


# ===================== RB-Y1 wiring (REUSED) =====================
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
    # State callback not needed for replay; we keep updates disabled to reduce traffic.
    return robot


# ===================== Safe pose reset (方案 A：等待完成，不立刻 cancel) =====================
def reset_safe_pose(robot: Union[rby.Robot_A, rby.Robot_M]):
    """Torso ready, RIGHT arm → ready pose, LEFT kept; wait for completion (no immediate cancel)."""
    HOLD_TIME_S = 1.0
    MOVE_TIME_S = 1.2
    try:
        cm = robot.get_control_manager_state()
        if cm.control_state != rby.ControlManagerState.ControlState.Idle:
            robot.cancel_control()
        if not robot.wait_for_control_ready(2000):
            logging.warning("Control not ready; skip reset.")
            return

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

        # Body command — softer to avoid cling
        body_cmd = (
            rby.JointImpedanceControlCommandBuilder()
            .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(HOLD_TIME_S))
            .set_position(q_body.tolist())
            .set_stiffness([200.0] * 6 + [35.0] * 7 + [35.0] * 7)
            .set_torque_limit([500.0] * 6 + [30.0] * 7 + [30.0] * 7)
            .set_minimum_time(MOVE_TIME_S)
        )
        builder = rby.ComponentBasedCommandBuilder().set_body_command(body_cmd)

        # Optional head zero
        if head_idx:
            q_head = [0.0, 0.6]
            head_cmd = (
                rby.JointPositionCommandBuilder()
                .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(HOLD_TIME_S))
                .set_position(q_head)
                .set_minimum_time(MOVE_TIME_S)
            )
            builder = builder.set_head_command(head_cmd)

        # Execute and wait for completion
        robot.send_command(rby.RobotCommandBuilder().set_command(builder)).get()

        deadline = time.time() + MOVE_TIME_S + HOLD_TIME_S + 0.3
        while time.time() < deadline:
            try:
                cm = robot.get_control_manager_state()
                if cm.control_state == rby.ControlManagerState.ControlState.Idle:
                    break
            except Exception:
                pass
            time.sleep(0.05)

        logging.info("Reset done — completed without forced cancel; ready to start stream.")
    except Exception as e:
        logging.error(f"reset_safe_pose failed: {e}")


# ===================== HDF5 loader =====================
def load_episode(h5_path: str):
    f = h5py.File(h5_path, "r")
    # Expect shape (T, 19) = pos(3) + quat_xyzw(4) + xhand(12)
    eef_pose = f["/obs/eef_pose"]  # fallback/diag
    action_abs = f["/action/action_absolute"]  # primary source
    T = action_abs.shape[0]
    if action_abs.shape[1] < 19:
        raise ValueError("action_absolute must be shape (T, 19): pos(3)+quat(4)+xhand(12).")
    logging.info(f"[H5] steps={T}, action_dim={action_abs.shape[1]}, eef_dim={eef_pose.shape[1]}")
    return f, eef_pose, action_abs, T


# ===================== Replay core (reuses teleop streaming params) =====================
def run_replay(
    robot,
    eef_pose,  # unused for commands; kept for parity/diagnostics
    action_abs,  # (T, 19) -> pos, quat, xhand
    steps: int,
    hand: Optional["XHandController"],
):

    # Match teleop timing & controller params
    hold_time = Settings.dt * 10.0
    min_time = Settings.dt * 1.01
    JOINT_ERR_STOP = 0.0
    ORI_ERR_STOP_RAD = 0.0

    if not robot.wait_for_control_ready(2000):
        logging.error("Control not ready to start streaming.")
        return
    stream = robot.create_command_stream()
    right_reset_latch = True

    next_tick = time.monotonic()
    LOG_EVERY = int(max(1, round(1.0 / Settings.dt)))
    clamp_hit = np.array([0, 0, 0], dtype=int)

    try:
        for t in range(steps):
            now = time.monotonic()
            if now < next_tick:
                time.sleep(next_tick - now)
            next_tick += Settings.dt

            # --- Parse action_absolute ---
            row = action_abs[t]
            pos = np.array(row[0:3], dtype=float)
            quat = np.array(row[3:7], dtype=float)  # xyzw
            # xhand (optional)
            xhand_q12 = np.array(row[7:19], dtype=float)

            # Clamp workspace (SAME)
            pre = pos.copy()
            pos[0] = np.clip(pos[0], X_RANGE[0], X_RANGE[1])
            pos[1] = np.clip(pos[1], Y_RANGE[0], Y_RANGE[1])
            pos[2] = np.clip(pos[2], Z_RANGE[0], Z_RANGE[1])
            clamp_hit += (pre != pos).astype(int)

            # SE(3) target
            T_cmd = np.eye(4)
            T_cmd[:3, :3] = R.from_quat(quat).as_matrix()
            T_cmd[:3, 3] = pos

            # Streaming command (SAME style/limits)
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
                .set_reset_reference(right_reset_latch)
            )
            right_builder.add_target(
                "base", "link_right_arm_6", T_cmd, 2.0, np.pi * 2.0, 20.0, np.pi * 80.0
            )

            body_comp = rby.BodyComponentBasedCommandBuilder().set_right_arm_command(right_builder)
            comp = rby.ComponentBasedCommandBuilder().set_body_command(body_comp)
            # (No head command during replay)

            stream.send_command(rby.RobotCommandBuilder().set_command(comp))
            right_reset_latch = False

            # XHand replay from action_absolute
            if hand is not None:
                try:
                    hand.grasp(xhand_q12.tolist())
                except Exception as e:
                    logging.error(f"[XHand] send error at t={t}: {e}")

            if t % LOG_EVERY == 0:
                logging.info(f"[replay] t={t}/{steps} | clamp_hit={tuple(clamp_hit.tolist())}")

    except KeyboardInterrupt:
        logging.info("Replay interrupted by user.")
    finally:
        try:
            if stream is not None:
                stream.cancel()
        except Exception:
            pass


# ===================== Optional XHand =====================
try:
    from TeleVision.xhand.xhand_2f_gripper import XHandController

    HAS_XHAND = True
except Exception:
    HAS_XHAND = False
    XHandController = None  # type: ignore


# ===================== CLI / Main =====================
def parse_args():
    ap = argparse.ArgumentParser(description="RB-Y1 HDF5 replay (20 Hz) reusing teleop logic.")
    ap.add_argument("--rby1", default="192.168.30.1:50051", type=str, help="gRPC address of RB-Y1")
    ap.add_argument("--rby1_model", default="a", type=str, help="RB-Y1 model type")
    ap.add_argument(
        "--h5",
        default="/home/aloha/RB_Y1_workspace/datasets/rby1_teleop/2025-08-21/episode_20250821_153909.hdf5",
        help="HDF5 episode to replay",
    )
    ap.add_argument("--hand_serial", default="/dev/ttyUSB0", help="XHand serial (empty to disable)")
    ap.add_argument("--no_head", action="store_true", help="Do not control head (unused here)")
    return ap.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)-8s - %(message)s")

    # Connect & reset to same safe pose
    robot = connect_rby1(args.rby1, args.rby1_model, args.no_head)
    reset_safe_pose(robot)

    # Load HDF5
    h5f, eef_pose, action_abs, steps = load_episode(args.h5)

    # Optional XHand
    hand = None
    if HAS_XHAND and args.hand_serial:
        try:
            hand = XHandController(comport=args.hand_serial)
            logging.info(f"[XHand] opened on {args.hand_serial}")
        except Exception as e:
            logging.error(f"[XHand] open failed on {args.hand_serial}: {e}")
            hand = None

    # Replay
    try:
        run_replay(robot, eef_pose, action_abs, steps, hand)
    finally:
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
        try:
            h5f.close()
        except Exception:
            pass
        logging.info("Replay shutdown complete.")


if __name__ == "__main__":
    main()
