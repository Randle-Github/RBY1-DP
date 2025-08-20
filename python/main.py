import argparse
import logging
import time
import threading
from dataclasses import dataclass
from typing import Union

import numpy as np
from scipy.spatial.transform import Rotation as R
import rby1_sdk as rby

from pathlib import Path
import yaml
from multiprocessing import shared_memory, Queue, Event

from TeleVision import OpenTeleVision, VuerPreprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)-8s - %(message)s")


# ---------- Settings ----------
@dataclass(frozen=True)
class Settings:
    dt: float = 0.05  # 20 Hz
    HOLD_SEC: float = 6.0
    MIN_TIME: float = dt

    # right arm impedance
    right_joint_stiffness = [80, 80, 80, 80, 80, 80, 40]
    right_joint_torque_limit = [30] * 7

    # optional limits
    right_limits = [
        ("right_arm_3", -2.6, -0.5),
        ("right_arm_5", 0.2, 1.9),
    ]

    # tool transform (flange->tool)
    T_hand_offset = np.eye(4, dtype=float)


# ---------- Robot state ----------
class SystemContext:
    robot_model: Union[rby.Model_A, rby.Model_M] = None
    joint_positions: np.ndarray = np.array([], dtype=float)


def robot_state_callback(robot_state: rby.RobotState_A):
    SystemContext.joint_positions = robot_state.position


# ---------- RB-Y1 connect ----------
def connect_rby1(address: str, model: str = "a"):
    logging.info(f"Connecting RB-Y1 … ({address}, model={model})")
    robot = rby.create_robot(address, model)
    if not robot.connect():
        logging.critical("Failed to connect.")
        raise SystemExit(1)

    if not robot.is_power_on(".*"):
        logging.warning("Power is OFF → turning ON …")
        if not robot.power_on(".*"):
            logging.critical("Power on failed.")
            raise SystemExit(1)

    if not robot.is_servo_on(".*"):
        logging.warning("Servo is OFF → turning ON …")
        if not robot.servo_on(".*"):
            logging.critical("Servo on failed.")
            raise SystemExit(1)

    cm_state = robot.get_control_manager_state().state
    if cm_state in (
        rby.ControlManagerState.State.MajorFault,
        rby.ControlManagerState.State.MinorFault,
    ):
        logging.warning(f"CM Fault: {cm_state.name} → reset …")
        if not robot.reset_fault_control_manager():
            logging.critical("Reset CM failed.")
            raise SystemExit(1)

    if not robot.enable_control_manager(unlimited_mode_enabled=True):
        logging.critical("Enable CM failed.")
        raise SystemExit(1)

    SystemContext.robot_model = robot.model()
    robot.start_state_update(robot_state_callback, 1.0 / Settings.dt)
    logging.info("RB-Y1 connected and state stream started.")
    return robot


# ---------- TeleVision (ngrok) adapter ----------
class NgrokTeleop:
    """
    Minimal adapter that yields right hand 6D pose [x,y,z,qx,qy,qz,qw] from TeleVision via ngrok.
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

    def step(self):
        _, _, right_wrist_mat, _, _ = self.processor.process(self.tv)

        R_tv = right_wrist_mat[:3, :3]
        p_tv = right_wrist_mat[:3, 3]

        # Frame remap: TV {x:right,y:up,z:fwd} -> RB {x:fwd,y:left,z:up}
        p_rb = np.array([p_tv[2], p_tv[1], -p_tv[0]], dtype=float)

        R_tv2rb = R.from_euler("xyz", [0, -90, 0], degrees=True).as_matrix()
        R_rb = R_tv2rb @ R_tv

        quat_xyzw = R.from_matrix(R_rb).as_quat()
        pose7 = np.concatenate([p_rb, quat_xyzw]).astype(float)
        return pose7


# ---------- helpers ----------
def pose7_to_T(pose7: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = R.from_quat(pose7[3:7]).as_matrix()
    T[:3, 3] = pose7[0:3]
    return T


def move_to_ready_pose(robot: Union[rby.Robot_A, rby.Robot_M]):
    """
    main_official-style one-shot JointImpedance init, using BODY order:
      [torso(6)] + [right(7)] + [left(7)].
    All joints = 0 except: torso_1 = 0.5, torso_2 = -1.0, torso_3 = 0.5.
    """
    # Ensure control is idle / ready
    if robot.get_control_manager_state().control_state != rby.ControlManagerState.ControlState.Idle:
        robot.cancel_control()
    if not robot.wait_for_control_ready(2000):
        logging.warning("Control not ready; skip homing.")
        return

    model = SystemContext.robot_model
    names = list(model.robot_joint_names)

    torso_idx = list(getattr(model, "torso_idx", []))
    right_arm_idx = list(getattr(model, "right_arm_idx", []))
    left_arm_idx = list(getattr(model, "left_arm_idx", []))

    if len(torso_idx) != 6 or len(right_arm_idx) != 7 or len(left_arm_idx) != 7:
        logging.error(
            f"Unexpected BODY group sizes: torso={len(torso_idx)}, right={len(right_arm_idx)}, left={len(left_arm_idx)} (expected 6/7/7)."
        )
        return

    torso_names = [names[i] for i in torso_idx]

    # BODY target vector
    q_body = np.zeros(6 + 7 + 7, dtype=float)

    # set torso_1..3 inside torso block (q_body[0..5])
    def set_torso(jname: str, val: float):
        try:
            q_body[torso_names.index(jname)] = val
        except ValueError:
            logging.warning(f"[init] '{jname}' not found in torso group; skipping.")

    set_torso("torso_1", 0.5)
    set_torso("torso_2", -1.0)
    set_torso("torso_3", 0.5)

    # one-shot impedance (same pattern as main_official)
    body_cmd = (
        rby.JointImpedanceControlCommandBuilder()
        .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(1))
        .set_position(q_body.tolist())
        .set_stiffness([400.0] * 6 + [60.0] * 7 + [60.0] * 7)
        .set_torque_limit([500.0] * 6 + [30.0] * 7 + [30.0] * 7)
        .set_minimum_time(2)
    )

    top = rby.ComponentBasedCommandBuilder().set_body_command(body_cmd)

    logging.info(f"[init] torso names: {torso_names}")
    logging.info(f"[init] torso setpoints: {q_body[0:6].tolist()}")

    robot.send_command(rby.RobotCommandBuilder().set_command(top)).get()
    # Return to idle so streaming can start cleanly
    robot.cancel_control()
    robot.wait_for_control_ready(1000)
    logging.info("Init pose done (torso_1=0.5, torso_2=-1.0, torso_3=0.5; arms 0).")


# ---------- main ----------
def main(args: argparse.Namespace):
    teleop = NgrokTeleop(args.teleop_config)
    robot = connect_rby1(args.rby1, args.rby1_model)

    # Init at launch
    move_to_ready_pose(robot)

    # Wait for 's' / 'e'
    key = input("Press 's' + Enter to start, 'e' + Enter to quit: ").strip().lower()
    if key != "s":
        # go home before exit
        move_to_ready_pose(robot)
        return

    stop_event = threading.Event()

    def stdin_waiter(ev: threading.Event):
        try:
            while not ev.is_set():
                s = input().strip().lower()
                if s == "e":
                    ev.set()
                    break
        except Exception:
            ev.set()

    threading.Thread(target=stdin_waiter, args=(stop_event,), daemon=True).start()

    stream = None
    last_stream_fail_time = 0.0
    RECONNECT_BACKOFF = 0.5
    logging.info("Teleop (right arm only) running. Press 'e' + Enter to stop.")

    next_tick = time.monotonic()

    try:
        while not stop_event.is_set():
            now = time.monotonic()
            if now < next_tick:
                time.sleep(next_tick - now)
            next_tick += Settings.dt

            # (re)open stream
            if stream is None:
                if (time.monotonic() - last_stream_fail_time) < RECONNECT_BACKOFF:
                    continue
                if robot.wait_for_control_ready(500):
                    try:
                        stream = robot.create_command_stream()
                        logging.info("Command stream created.")
                    except Exception as e:
                        logging.error(f"create_command_stream failed: {e}")
                        last_stream_fail_time = time.monotonic()
                        stream = None
                        continue
                else:
                    continue

            # pose from TeleVision
            try:
                pose7 = teleop.step()
                if pose7 is None or not np.isfinite(pose7).all():
                    continue

                # Debug print of right EEF XYZ (target)
                logging.info(
                    f"Right EEF target position: x={pose7[0]:.4f}, y={pose7[1]:.4f}, z={pose7[2]:.4f}"
                )

                T_target = pose7_to_T(pose7)
            except Exception as e:
                logging.error(f"TeleVision step error: {e}")
                continue

            # send right-arm Cartesian impedance
            try:
                right_arm_cmd = (
                    rby.CartesianImpedanceControlCommandBuilder()
                    .set_command_header(
                        rby.CommandHeaderBuilder().set_control_hold_time(Settings.HOLD_SEC)
                    )
                    .set_minimum_time(Settings.MIN_TIME)
                    .set_joint_stiffness(Settings.right_joint_stiffness)
                    .set_joint_torque_limit(Settings.right_joint_torque_limit)
                    .set_stop_joint_position_tracking_error(0)
                    .set_stop_orientation_tracking_error(0)
                    .set_reset_reference(False)
                )
                for name, lo, hi in Settings.right_limits:
                    right_arm_cmd = right_arm_cmd.add_joint_limit(name, lo, hi)

                right_arm_cmd = right_arm_cmd.add_target(
                    "base",
                    "link_right_arm_6",
                    T_target @ np.linalg.inv(Settings.T_hand_offset),
                    2,  # pos priority
                    np.pi * 2,  # pos weight
                    20,  # ori priority
                    np.pi * 80,  # ori weight
                )

                body_cmd = rby.BodyComponentBasedCommandBuilder().set_right_arm_command(
                    right_arm_cmd
                )
                top_cmd = rby.ComponentBasedCommandBuilder().set_body_command(body_cmd)
                stream.send_command(rby.RobotCommandBuilder().set_command(top_cmd))

            except Exception as e:
                logging.error(f"send_command error: {e}")
                try:
                    if stream is not None:
                        stream.cancel()
                except Exception:
                    pass
                try:
                    robot.cancel_control()
                except Exception:
                    pass
                last_stream_fail_time = time.monotonic()
                stream = None
                continue

    except KeyboardInterrupt:
        logging.info("KeyboardInterrupt received.")
    finally:
        # Always home on stop (press 'e' or exception)
        try:
            move_to_ready_pose(robot)
        except Exception as e:
            logging.warning(f"Failed to home on exit: {e}")

        try:
            if stream is not None:
                stream.cancel()
        except Exception:
            pass

        logging.info("Teleop stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RB-Y1 TeleVision Right-Arm Teleop (ngrok)")
    parser.add_argument("--rby1", type=str, default="192.168.30.1:50051", help="RB-Y1 gRPC address")
    parser.add_argument("--rby1_model", type=str, default="a", help="RB-Y1 model (a/m)")
    parser.add_argument(
        "--teleop_config",
        type=str,
        default="/home/aloha/RB_Y1_workspace/rby1-examples-vr-teleop/python/TeleVision/teleop/xhand.yml",
        help="TeleVision YAML config",
    )
    args = parser.parse_args()
    main(args)
