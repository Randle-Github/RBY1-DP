#!/usr/bin/env python3
"""
Minimal reset:
- Torso -> ready pose (radians)
- Arms  -> keep current joints
- Head  -> zero (head_0, head_1) if present
- One command; move_time=2s, hold_time=1s; then exit
"""
import argparse
import time
import sys
import logging
import numpy as np
from typing import Union
import rby1_sdk as rby


MOVE_TIME_S = 2
HOLD_TIME_S = 1


def connect_rby1(address: str, model: str = "a"):
    logging.info(f"Connecting RB-Y1 at {address} (model={model}) …")
    robot = rby.create_robot(address, model)
    if not robot.connect():
        logging.critical("Failed to connect.")
        sys.exit(1)

    if not robot.is_power_on(".*"):
        logging.info("Power OFF → ON …")
        if not robot.power_on(".*"):
            logging.critical("Failed power_on.")
            sys.exit(1)
    if not robot.is_servo_on(".*"):
        logging.info("Servo OFF → ON …")
        if not robot.servo_on(".*"):
            logging.critical("Failed servo_on.")
            sys.exit(1)

    cm_state = robot.get_control_manager_state().state
    if cm_state in (
        rby.ControlManagerState.State.MajorFault,
        rby.ControlManagerState.State.MinorFault,
    ):
        logging.warning(f"Control Manager fault: {cm_state.name} → reset …")
        if not robot.reset_fault_control_manager():
            logging.critical("Failed to reset Control Manager.")
            sys.exit(1)

    if not robot.enable_control_manager(unlimited_mode_enabled=True):
        logging.critical("Failed to enable Control Manager.")
        sys.exit(1)

    logging.info("Connected and control manager enabled.")
    return robot


def reset_safe_pose(robot: Union[rby.Robot_A, rby.Robot_M]):
    """Torso ready, arms kept, head zeroed (if present)."""
    # Ensure control ready
    if robot.get_control_manager_state().control_state != rby.ControlManagerState.ControlState.Idle:
        robot.cancel_control()

    # Groups & names
    model = robot.model()
    names = list(model.robot_joint_names)
    torso_idx = list(getattr(model, "torso_idx", []))
    right_arm_idx = list(getattr(model, "right_arm_idx", []))
    left_arm_idx = list(getattr(model, "left_arm_idx", []))
    head_idx = list(getattr(model, "head_idx", []))  # expects ['head_0','head_1'] order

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

    # Torso ready (radians)
    set_torso("torso_1", 0.5)
    set_torso("torso_2", -1.0)
    set_torso("torso_3", 0.5)

    # --- Right arm → READY POSE (radians) ---
    # RIGHT_READY_RAD = np.array([0.0, -0.261799, 0.0, -2.094395, 0.0, 1.221730, 0.0], dtype=float)
    RIGHT_READY_RAD = np.array(
        [0.261799, -0.261799, 0.0, -1.894395, 0.0, 0.1221730, 0.0], dtype=float
    )
    q_body[6:13] = RIGHT_READY_RAD

    # --- Left arm → keep current (only LEFT here; do NOT overwrite right) ---
    try:
        q_full = robot.get_state().position
        q_body[13:20] = [q_full[i] for i in left_arm_idx]
    except Exception as e:
        logging.warning(f"[reset] Could not read current left arm; leaving zeros: {e}")

    # Body command (hold=1s, move=2s)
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
        q_head = [0.0, 0.6]
        head_cmd = (
            rby.JointPositionCommandBuilder()
            .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(HOLD_TIME_S))
            .set_position(q_head)
            .set_minimum_time(MOVE_TIME_S)
        )
        builder = builder.set_head_command(head_cmd)

    # Send
    robot.send_command(rby.RobotCommandBuilder().set_command(builder)).get()

    # Release
    robot.cancel_control()
    # robot.wait_for_control_ready(1)
    logging.info("Reset done: torso ready; arms kept; head zeroed.")


def main():
    ap = argparse.ArgumentParser(description="Simple reset (torso ready, arms kept, head zero)")
    ap.add_argument("--rby1", default="192.168.30.1:50051")
    ap.add_argument("--rby1_model", default="a")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    robot = connect_rby1(args.rby1, args.rby1_model)
    for i in range(10):
        reset_safe_pose(robot)
        print(i)


if __name__ == "__main__":
    main()
