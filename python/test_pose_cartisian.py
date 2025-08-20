#!/usr/bin/env python3
# cartesian_right_with_torso_debug.py
import argparse, sys, time, logging
from typing import Union
import numpy as np
from scipy.spatial.transform import Rotation as R
import rby1_sdk as rby

MOVE_TIME_S = 2.0  # like your reset
HOLD_TIME_S = 2.0  # >= MOVE_TIME_S for single-shot
SEED_REFERENCE = True  # seed once per call

# Box center (your numbers)
X_RANGE = (0.17, 0.23)
Y_RANGE = (-0.50, -0.25)
Z_RANGE = (0.90, 1.20)
CENTER = np.array(
    [(X_RANGE[0] + X_RANGE[1]) / 2, (Y_RANGE[0] + Y_RANGE[1]) / 2, (Z_RANGE[0] + Z_RANGE[1]) / 2],
    dtype=float,
)

RIGHT_EE_LINK = "link_right_arm_6"
TORSO_LINK = "link_torso_5"

# === same gains/limits/thresholds you used ===
TORSO_STIFF = [400.0] * 6
TORSO_TLIM = [500.0] * 6
RIGHT_STIFF = [80, 80, 80, 80, 80, 80, 40]
RIGHT_TLIM = [30] * 7

# same joint limits as in your official code
RIGHT_LIMITS = [("right_arm_3", -2.6, -0.5), ("right_arm_5", 0.2, 1.9)]
TORSO_LIMITS = [("torso_1", -0.523598776, 1.3), ("torso_2", -2.617993878, -0.2)]

# your stop thresholds were 0 in the original
STOP_POS_ERR = 0
STOP_ORI_ERR = 0


class Settings:
    T_hand_offset = np.eye(4, dtype=float)  # you had identity for this test


def connect_rby1(addr: str, model: str):
    logging.info(f"Connecting RB-Y1 at {addr} (model={model}) …")
    robot = rby.create_robot(addr, model)
    if not robot.connect():
        sys.exit("connect failed")
    if not robot.is_power_on(".*"):
        if not robot.power_on(".*"):
            sys.exit("power_on failed")
    if not robot.is_servo_on(".*"):
        if not robot.servo_on(".*"):
            sys.exit("servo_on failed")
    st = robot.get_control_manager_state().state
    if st in (rby.ControlManagerState.State.MajorFault, rby.ControlManagerState.State.MinorFault):
        if not robot.reset_fault_control_manager():
            sys.exit("cm reset failed")
    if not robot.enable_control_manager(unlimited_mode_enabled=True):
        sys.exit("enable cm failed")
    return robot


def fk(robot, dyn, state):
    q = robot.get_state().position
    state.set_q(np.asarray(q, dtype=float))
    dyn.compute_forward_kinematics(state)
    return dyn.compute_transformation(state, 0, 1)


def build_cmd(T_torso, T_right, seed_ref: bool):
    # --- Torso builder (matches your non-whole-body path) ---
    torso = (
        rby.CartesianImpedanceControlCommandBuilder()
        .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(HOLD_TIME_S))
        .set_minimum_time(MOVE_TIME_S)
        .set_joint_stiffness(TORSO_STIFF)
        .set_joint_torque_limit(TORSO_TLIM)
        .add_joint_limit(*TORSO_LIMITS[0])
        .add_joint_limit(*TORSO_LIMITS[1])
        .set_stop_joint_position_tracking_error(STOP_POS_ERR)
        .set_stop_orientation_tracking_error(STOP_ORI_ERR)
        .set_stop_joint_position_tracking_error(STOP_POS_ERR)
        .set_reset_reference(seed_ref)
    )
    torso.add_target("base", TORSO_LINK, T_torso, 1, np.pi * 0.5, 10, np.pi * 20)

    # --- Right-arm builder (exactly like your right_builder) ---
    right = (
        rby.CartesianImpedanceControlCommandBuilder()
        .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(HOLD_TIME_S))
        .set_minimum_time(MOVE_TIME_S)
        .set_joint_stiffness(RIGHT_STIFF)
        .set_joint_torque_limit(RIGHT_TLIM)
        .add_joint_limit(*RIGHT_LIMITS[0])
        .add_joint_limit(*RIGHT_LIMITS[1])
        .set_stop_joint_position_tracking_error(STOP_POS_ERR)
        .set_stop_orientation_tracking_error(STOP_ORI_ERR)
        .set_stop_joint_position_tracking_error(STOP_POS_ERR)
        .set_reset_reference(seed_ref)
    )
    # apply hand offset like in your code
    T_right_cmd = T_right @ np.linalg.inv(Settings.T_hand_offset)
    right.add_target("base", RIGHT_EE_LINK, T_right_cmd, 2, np.pi * 2, 20, np.pi * 80)

    body = (
        rby.BodyComponentBasedCommandBuilder().set_torso_command(torso).set_right_arm_command(right)
    )
    return rby.RobotCommandBuilder().set_command(
        rby.ComponentBasedCommandBuilder().set_body_command(body)
    )


def one_cartesian_reset(robot: Union[rby.Robot_A, rby.Robot_M]):
    # ensure Idle
    if robot.get_control_manager_state().control_state != rby.ControlManagerState.ControlState.Idle:
        robot.cancel_control()

    dyn = robot.get_dynamics()

    # states matching your indexing style
    st_torso = dyn.make_state(["base", TORSO_LINK], robot.model().robot_joint_names)
    st_right = dyn.make_state(["base", RIGHT_EE_LINK], robot.model().robot_joint_names)

    # current poses
    T_torso_now = fk(robot, dyn, st_torso)  # keep torso where it is
    T_right_now = fk(robot, dyn, st_right)
    R_right_now = T_right_now[:3, :3].copy()

    # targets
    T_torso_tgt = T_torso_now.copy()  # lock torso
    T_right_tgt = np.eye(4)
    T_right_tgt[:3, :3] = R_right_now
    T_right_tgt[:3, 3] = CENTER

    pos_err_before = float(np.linalg.norm(T_right_now[:3, 3] - CENTER))
    logging.info("[EE] pos_err before = %.3f m", pos_err_before)

    # build & send
    cmd = build_cmd(T_torso_tgt, T_right_tgt, seed_ref=SEED_REFERENCE)
    fut = robot.send_command(cmd)
    try:
        fut.get(timeout=MOVE_TIME_S + 1.0)
    except Exception:
        pass

    # allow motion to develop, then measure
    time.sleep(MOVE_TIME_S + 0.2)
    T_right_after = fk(robot, dyn, st_right)
    pos_err_after = float(np.linalg.norm(T_right_after[:3, 3] - CENTER))
    logging.info("[EE] pos_err after  = %.3f m", pos_err_after)

    # release (like your reset)
    try:
        robot.cancel_control()
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser("Right-arm Cartesian reset WITH torso (no stream)")
    ap.add_argument("--rby1", default="192.168.30.1:50051")
    ap.add_argument("--rby1_model", default="a")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    robot = connect_rby1(args.rby1, args.rby1_model)

    for i in range(3):
        one_cartesian_reset(robot)
        print(i)


if __name__ == "__main__":
    main()
