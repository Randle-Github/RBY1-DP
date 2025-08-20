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
import socket

# === TeleVision / ngrok imports ===
from pathlib import Path
import yaml
from multiprocessing import shared_memory, Queue, Event
from TeleVision import OpenTeleVision, VuerPreprocessor

# Hand retargeting & hardware
from TeleVision.teleop.constants_vuer import tip_indices
from dex_retargeting.retargeting_config import RetargetingConfig
from TeleVision.xhand.xhand_2f_gripper import XHandController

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
    if q_avg[3] < 0:
        q_avg = -q_avg
    return q_avg

# ===================== Tunables =====================
@dataclass(frozen=True)
class Settings:
    dt: float = 0.05  # 20 FPS for both arm & hand
    T_hand_offset: np.ndarray = np.eye(4)
    # Add network tuning parameters
    connection_timeout: float = 5.0
    stream_retry_delay: float = 0.5
    max_stream_retries: int = 3

# ===================== System Context & App State =====================
class SystemContext:
    robot_model: Union[rby.Model_A, rby.Model_M] = None

class AppState:
    """State management with enhanced debugging info."""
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
        self.right_hand_qpos = None
        self._hand_opened_once = False
        
        # Smoothing buffers
        self.arm_pos_buf = deque(maxlen=5)
        self.arm_quat_buf = deque(maxlen=5)
        self.hand_buf = deque(maxlen=5)
        
        # Flow control
        self.is_streaming = False
        self.kb_start = False
        self.kb_end = False
        
        # Debug info
        self.last_command_time = 0
        self.command_count = 0
        self.stream_failures = 0
        self.connection_status = "disconnected"

    def __repr__(self):
        return (
            f"AppState(joint_positions.shape={self.joint_positions.shape}, "
            f"have_controller={self.have_controller}, is_streaming={self.is_streaming}, "
            f"connection={self.connection_status}, cmd_count={self.command_count})"
        )

STATE = AppState()

# ===================== Network Diagnostics =====================
def check_network_connectivity(address: str) -> bool:
    """Check if we can reach the robot's IP address."""
    try:
        host, port = address.split(':')
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(2)
        result = sock.connect_ex((host, int(port)))
        sock.close()
        return result == 0
    except Exception as e:
        logging.error(f"Network connectivity check failed: {e}")
        return False

def diagnose_connection(robot):
    """Comprehensive connection diagnostics."""
    diagnostics = {
        "connected": False,
        "power_on": False,
        "servo_on": False,
        "control_manager_enabled": False,
        "control_ready": False,
        "can_stream": False
    }
    
    try:
        # Check basic connection
        diagnostics["connected"] = robot.is_connected() if hasattr(robot, 'is_connected') else True
        
        # Check power state
        diagnostics["power_on"] = robot.is_power_on(".*")
        
        # Check servo state
        diagnostics["servo_on"] = robot.is_servo_on(".*")
        
        # Check control manager
        cm_state = robot.get_control_manager_state()
        diagnostics["control_manager_enabled"] = (
            cm_state.state == rby.ControlManagerState.State.Enabled
        )
        
        # Check if ready for control
        diagnostics["control_ready"] = robot.wait_for_control_ready(100)
        
        # Test stream creation capability
        try:
            test_stream = robot.create_command_stream()
            if test_stream:
                test_stream.cancel()
                diagnostics["can_stream"] = True
        except Exception as e:
            logging.warning(f"Stream test failed: {e}")
            diagnostics["can_stream"] = False
            
    except Exception as e:
        logging.error(f"Diagnostics failed: {e}")
    
    return diagnostics

# ===================== RB-Y1 Connection with Enhanced Error Handling =====================
def robot_state_callback(robot_state: rby.RobotState_A):
    STATE.joint_positions = robot_state.position
    STATE.connection_status = "receiving_state"

def connect_rby1(address: str, model: str = "a", no_head: bool = False):
    logging.info(f"=== RB-Y1 Connection Debug ===")
    logging.info(f"Address: {address}, Model: {model}")
    
    # First check network connectivity
    if not check_network_connectivity(address):
        logging.error(f"Cannot reach robot at {address}. Check WiFi connection and IP.")
        logging.info("Troubleshooting tips:")
        logging.info("1. Ensure robot WiFi hotspot is active")
        logging.info("2. Check if your device is connected to robot's WiFi")
        logging.info("3. Verify IP address and port are correct")
        sys.exit(1)
    
    logging.info("Network connectivity confirmed ✓")
    
    # Create robot instance
    robot = rby.create_robot(address, model)
    
    # Connect with timeout
    logging.info("Attempting connection...")
    if not robot.connect():
        logging.critical("Failed to connect. Possible causes:")
        logging.critical("1. Another client might be connected")
        logging.critical("2. Robot control manager might need reset")
        logging.critical("3. Firewall blocking connection")
        sys.exit(1)
    logging.info("Successfully connected ✓")
    STATE.connection_status = "connected"
    
    # Power on with verification
    servo_pattern = "^(?!head_).*" if no_head else ".*"
    if not robot.is_power_on(servo_pattern):
        logging.info("Power OFF. Turning ON...")
        if not robot.power_on(servo_pattern):
            logging.critical("Failed to power on")
            sys.exit(1)
        time.sleep(1)  # Wait for power stabilization
    logging.info("Power ON ✓")
    
    # Servo on with verification
    if not robot.is_servo_on(".*"):
        logging.info("Servo OFF. Turning ON...")
        if not robot.servo_on(".*"):
            logging.critical("Failed to turn on servo")
            sys.exit(1)
        time.sleep(1)  # Wait for servo stabilization
    logging.info("Servo ON ✓")
    
    # Control Manager check and reset
    cm_state = robot.get_control_manager_state().state
    logging.info(f"Control Manager State: {cm_state.name}")
    
    if cm_state in (
        rby.ControlManagerState.State.MajorFault,
        rby.ControlManagerState.State.MinorFault,
    ):
        logging.warning(f"Control Manager in Fault. Resetting...")
        if not robot.reset_fault_control_manager():
            logging.critical("Failed to reset Control Manager")
            sys.exit(1)
        time.sleep(1)
    
    # Enable control manager with multiple attempts
    for attempt in range(3):
        if robot.enable_control_manager(unlimited_mode_enabled=True):
            logging.info("Control Manager enabled (Unlimited Mode) ✓")
            break
        logging.warning(f"Enable attempt {attempt + 1} failed, retrying...")
        time.sleep(1)
    else:
        logging.critical("Failed to enable Control Manager after 3 attempts")
        sys.exit(1)
    
    # Run diagnostics
    logging.info("Running connection diagnostics...")
    diag = diagnose_connection(robot)
    for key, value in diag.items():
        status = "✓" if value else "✗"
        logging.info(f"  {key}: {status}")
    
    if not diag["can_stream"]:
        logging.warning("Stream creation test failed. This might cause issues later.")
        logging.info("Attempting workaround...")
        # Try to reset control manager again
        robot.cancel_control()
        time.sleep(0.5)
        robot.enable_control_manager(unlimited_mode_enabled=True)
    
    # Set up state callback
    SystemContext.robot_model = robot.model()
    robot.start_state_update(robot_state_callback, 1 / Settings.dt)
    
    return robot

# ===================== Enhanced Stream Management =====================
def create_stream_with_retry(robot, max_retries=3):
    """Create command stream with retry logic."""
    for attempt in range(max_retries):
        try:
            # Ensure control is ready
            if not robot.wait_for_control_ready(2000):
                logging.warning(f"Control not ready on attempt {attempt + 1}")
                robot.cancel_control()
                time.sleep(0.5)
                robot.enable_control_manager(unlimited_mode_enabled=True)
                continue
            
            # Try to create stream
            stream = robot.create_command_stream()
            if stream:
                logging.info(f"Stream created successfully on attempt {attempt + 1}")
                STATE.stream_failures = 0
                return stream
            
        except Exception as e:
            logging.error(f"Stream creation attempt {attempt + 1} failed: {e}")
            
        time.sleep(Settings.stream_retry_delay)
    
    STATE.stream_failures += 1
    logging.error(f"Failed to create stream after {max_retries} attempts")
    return None

# ===================== Project Aria Integration (Placeholder) =====================
class AriaImageStreamer:
    """Placeholder for Project Aria USB ethernet streaming."""
    def __init__(self, usb_ip="192.168.0.1"):
        self.usb_ip = usb_ip
        logging.info(f"Aria streamer initialized for IP: {usb_ip}")
        # TODO: Implement actual Aria streaming logic
        
    def get_frame(self):
        # Placeholder - implement actual Aria frame capture
        return None

# ===================== Modified Teleop Adapter =====================
class TeleopAdapter:
    """Enhanced adapter with debugging and Aria support."""
    def __init__(self, config_file_path: str, hand_cfg_path: str | None, use_ngrok: bool = False):
        # Resolution setup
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
        
        # Use ngrok parameter properly
        self.tv = OpenTeleVision(
            self.resolution_cropped, self.shm.name, image_queue, toggle_streaming, 
            ngrok=use_ngrok
        )
        self.processor = VuerPreprocessor()
        
        # Load config
        self.cfg = {}
        if config_file_path and Path(config_file_path).exists():
            with Path(config_file_path).open("r") as f:
                self.cfg = yaml.safe_load(f) or {}
        
        # Hand retargeting setup
        self.hand_retarget = None
        if hand_cfg_path:
            assets_dir = Path(__file__).resolve().parent / "TeleVision" / "assets"
            if not assets_dir.exists():
                logging.warning(f"URDF assets not found at {assets_dir}")
            else:
                RetargetingConfig.set_default_urdf_dir(str(assets_dir))
                with Path(hand_cfg_path).open("r") as f:
                    hand_cfg = yaml.safe_load(f)
                right_retargeting_config = RetargetingConfig.from_dict(hand_cfg["right"])
                self.hand_retarget = right_retargeting_config.build()
        
        self.last_successful_read = 0

    def step(self):
        """Get controller pose and hand qpos with error handling."""
        try:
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
                    logging.debug(f"Hand retargeting failed: {e}")
                    qpos = None
            
            self.last_successful_read = time.time()
            return T_raw, qpos
            
        except Exception as e:
            # Only log if we haven't logged recently
            if time.time() - self.last_successful_read > 5:
                logging.error(f"TeleVision step error: {e}")
            return np.eye(4), None

def start_teleop_poller(adapter: TeleopAdapter):
    """Enhanced background poller with connection monitoring."""
    def _run():
        error_count = 0
        while True:
            try:
                T_raw, qpos = adapter.step()
                
                # Process pose
                T_aligned = T_conv.T @ T_raw @ T_conv
                
                STATE.right_controller_current_pose_tv = T_raw
                STATE.right_controller_current_pose = T_aligned
                STATE.have_controller = True
                STATE.right_hand_qpos = qpos
                
                error_count = 0
                
            except Exception as e:
                error_count += 1
                if error_count % 100 == 0:  # Log every 100 errors
                    logging.error(f"Teleop poll error (count: {error_count}): {e}")
                time.sleep(0.01)
    
    threading.Thread(target=_run, daemon=True).start()

# ===================== Utilities =====================
def keyboard_listener():
    print("\n=== KEYBOARD CONTROLS ===")
    print("'s' + Enter : START streaming")
    print("'e' + Enter : END streaming & reset")
    print("'d' + Enter : Show diagnostics")
    print("========================\n")
    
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
            elif cmd == "d":
                print(f"\n=== DIAGNOSTICS ===")
                print(f"State: {STATE}")
                print(f"Commands sent: {STATE.command_count}")
                print(f"Stream failures: {STATE.stream_failures}")
                print(f"==================\n")
        except Exception as ex:
            logging.error(f"keyboard_listener error: {ex}")
            break

def reset_safe_pose(robot: Union[rby.Robot_A, rby.Robot_M]):
    """Reset to safe pose with enhanced error handling."""
    HOLD_TIME_S = 0.0
    MOVE_TIME_S = 0.8
    
    try:
        # Cancel any active control
        robot.cancel_control()
        time.sleep(0.2)
        
        # Wait for control ready
        if not robot.wait_for_control_ready(3000):
            logging.warning("Control not ready for reset, forcing...")
            robot.enable_control_manager(unlimited_mode_enabled=True)
            time.sleep(0.5)
            if not robot.wait_for_control_ready(2000):
                logging.error("Cannot get control ready for reset")
                return
        
        # Get model info
        model = robot.model()
        names = list(model.robot_joint_names)
        torso_idx = list(getattr(model, "torso_idx", []))
        right_arm_idx = list(getattr(model, "right_arm_idx", []))
        left_arm_idx = list(getattr(model, "left_arm_idx", []))
        head_idx = list(getattr(model, "head_idx", []))
        
        if len(torso_idx) != 6 or len(right_arm_idx) != 7 or len(left_arm_idx) != 7:
            logging.error(f"Unexpected joint group sizes")
            return
        
        torso_names = [names[i] for i in torso_idx]
        q_body = np.zeros(6 + 7 + 7, dtype=float)
        
        def set_torso(jname: str, val: float):
            try:
                q_body[torso_names.index(jname)] = val
            except ValueError:
                logging.warning(f"Torso joint '{jname}' not found")
        
        # Set positions
        set_torso("torso_1", 0.5)
        set_torso("torso_2", -1.0)
        set_torso("torso_3", 0.5)
        
        RIGHT_READY_RAD = np.array(
            [0.261799, -0.261799, 0.0, -1.894395, 0.0, 0.122173, 0.0], dtype=float
        )
        q_body[6:13] = RIGHT_READY_RAD
        
        # Keep left arm current position
        try:
            q_full = robot.get_state().position
            if q_full is not None and len(q_full) > max(left_arm_idx):
                q_body[13:20] = [q_full[i] for i in left_arm_idx]
        except Exception as e:
            logging.warning(f"Could not read left arm position: {e}")
        
        # Build and send command
        body_cmd = (
            rby.JointImpedanceControlCommandBuilder()
            .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(HOLD_TIME_S))
            .set_position(q_body.tolist())
            .set_stiffness([200.0] * 6 + [35.0] * 7 + [35.0] * 7)
            .set_torque_limit([500.0] * 6 + [30.0] * 7 + [30.0] * 7)
            .set_minimum_time(MOVE_TIME_S)
        )
        builder = rby.ComponentBasedCommandBuilder().set_body_command(body_cmd)
        
        # Add head if present
        if head_idx:
            q_head = [0.0, 0.6]
            head_cmd = (
                rby.JointPositionCommandBuilder()
                .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(HOLD_TIME_S))
                .set_position(q_head)
                .set_minimum_time(MOVE_TIME_S)
            )
            builder = builder.set_head_command(head_cmd)
        
        # Execute
        robot.send_command(rby.RobotCommandBuilder().set_command(builder)).get()
        
        # Release control
        robot.cancel_control()
        robot.wait_for_control_ready(2000)
        time.sleep(0.05)
        robot.enable_control_manager(unlimited_mode_enabled=True)
        
        logging.info("Reset complete - ready for streaming")
        
    except Exception as e:
        logging.error(f"Reset failed: {e}")

# ===================== Main Loop with Enhanced Error Handling =====================
def main(args: argparse.Namespace):
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s - %(levelname)-8s - %(message)s"
    )
    
    logging.info("=== RB-Y1 + XHand Teleoperation System ===")
    logging.info(f"Robot Address      : {args.rby1}")
    logging.info(f"Robot Model        : {args.rby1_model}")
    logging.info(f"TeleVision Config  : {args.teleop_config}")
    logging.info(f"Hand Config        : {args.hand_config}")
    logging.info(f"XHand Serial       : {args.hand_serial}")
    logging.info(f"Use ngrok          : {args.use_ngrok}")
    logging.info(f"Aria USB IP        : {args.aria_ip}")
    logging.info("==========================================\n")
    
    # Connect to robot
    robot = connect_rby1(args.rby1, args.rby1_model, args.no_head)
    
    # Initialize teleoperation
    adapter = TeleopAdapter(args.teleop_config, args.hand_config, args.use_ngrok)
    start_teleop_poller(adapter)
    
    # Initialize Aria streamer if requested
    aria_streamer = None
    if args.aria_ip:
        aria_streamer = AriaImageStreamer(args.aria_ip)
    
    # Start keyboard listener
    threading.Thread(target=keyboard_listener, daemon=True).start()
    
    # Initialize dynamics
    dyn_robot = robot.get_dynamics()
    dyn_state = dyn_robot.make_state(
        ["base", "link_right_arm_6"],
        SystemContext.robot_model.robot_joint_names,
    )
    
    # Initialize XHand
    hand = None
    if args.hand_serial:
        try:
            hand = XHandController(comport=args.hand_serial)
            logging.info(f"XHand connected on {args.hand_serial}")
        except Exception as e:
            logging.error(f"XHand connection failed: {e}")
            hand = None
    
    stream = None
    next_tick = time.monotonic()
    status_print_time = time.time()
    
    try:
        while True:
            now = time.monotonic()
            if now < next_tick:
                time.sleep(next_tick - now)
            next_tick += Settings.dt
            
            # Print status periodically
            if time.time() - status_print_time > 5:
                logging.info(f"Status: {STATE.connection_status}, Streaming: {STATE.is_streaming}, "
                           f"Commands: {STATE.command_count}, Failures: {STATE.stream_failures}")
                status_print_time = time.time()
            
            # Handle START command
            if STATE.kb_start:
                STATE.kb_start = False
                reset_safe_pose(robot)
                
                # Initialize reference frames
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
                STATE.arm_pos_buf.clear()
                STATE.arm_quat_buf.clear()
                STATE.hand_buf.clear()
                STATE.command_count = 0
                
                logging.info("STREAMING STARTED")
            
            # Handle END command
            if STATE.kb_end:
                STATE.kb_end = False
                STATE.is_streaming = False
                
                if stream is not None:
                    try:
                        stream.cancel()
                    except Exception:
                        pass
                    stream = None
                
                if hand is not None:
                    try:
                        hand.grasp([0.0] * 12)
                    except Exception:
                        pass
                
                reset_safe_pose(robot)
                logging.info("STREAMING ENDED")
            
            if not STATE.is_streaming:
                continue
            
            if not STATE.have_controller or STATE.joint_positions.size == 0:
                continue
            
            # Create or recreate stream if needed
            if stream is None:
                logging.info("Creating command stream...")
                stream = create_stream_with_retry(robot, Settings.max_stream_retries)
                if stream is None:
                    logging.error("Cannot create stream. Retrying in 1 second...")
                    time.sleep(1)
                    continue
            
            # ===================== ARM CONTROL =====================
            try:
                # Calculate relative motion
                diff = (
                    np.linalg.inv(STATE.right_controller_start_pose)
                    @ STATE.right_controller_current_pose
                )
                
                # Apply rotation transformation
                T_global2start = np.identity(4)
                T_global2start[:3, :3] = R.from_euler("y", 90, degrees=True).as_matrix()
                diff_global = T_global2start @ diff @ T_global2start.T
                
                # Calculate target pose
                right_T = STATE.right_ee_start_pose @ diff_global
                
                # Clamp to workspace
                right_T[0, 3] = np.clip(right_T[0, 3], X_RANGE[0], X_RANGE[1])
                right_T[1, 3] = np.clip(right_T[1, 3], Y_RANGE[0], Y_RANGE[1])
                right_T[2, 3] = np.clip(right_T[2, 3], Z_RANGE[0], Z_RANGE[1])
                
                # Apply hand offset
                T_cmd = right_T @ np.linalg.inv(Settings.T_hand_offset)
                
                # Extract and smooth
                pos = T_cmd[:3, 3].copy()
                quat = R.from_matrix(T_cmd[:3, :3]).as_quat()
                
                if np.isfinite(pos).all() and np.isfinite(quat).all():
                    STATE.arm_pos_buf.append(pos)
                    STATE.arm_quat_buf.append(quat)
                
                pos_stack = np.vstack(STATE.arm_pos_buf) if len(STATE.arm_pos_buf) else pos[None]
                quat_stack = np.vstack(STATE.arm_quat_buf) if len(STATE.arm_quat_buf) else quat[None]
                pos_avg = pos_stack.mean(axis=0)
                quat_avg = avg_quaternion(quat_stack)
                
                # Build smoothed pose
                T_avg = np.eye(4)
                T_avg[:3, :3] = R.from_quat(quat_avg).as_matrix()
                T_avg[:3, 3] = pos_avg
                
                # Build command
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
                
                # Send command
                stream.send_command(
                    rby.RobotCommandBuilder().set_command(
                        rby.ComponentBasedCommandBuilder().set_body_command(ctrl_builder)
                    )
                )
                
                STATE.command_count += 1
                STATE.last_command_time = time.time()
                
            except Exception as e:
                logging.error(f"Arm command error: {e}")
                logging.info("Attempting to recreate stream...")
                
                # Try to recover
                try:
                    if stream:
                        stream.cancel()
                except:
                    pass
                    
                stream = None
                robot.cancel_control()
                time.sleep(0.5)
                
                if not robot.enable_control_manager(unlimited_mode_enabled=True):
                    logging.error("Failed to re-enable control manager")
                    STATE.is_streaming = False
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
                    else:
                        if not STATE._hand_opened_once:
                            hand.grasp([0.0] * 12)
                            STATE._hand_opened_once = True
                except Exception as e:
                    logging.debug(f"Hand command error: {e}")
    
    except KeyboardInterrupt:
        logging.info("\nShutdown initiated by user")
    finally:
        # Cleanup
        logging.info("Cleaning up...")
        
        if stream is not None:
            try:
                stream.cancel()
            except:
                pass
        
        if hand is not None:
            try:
                hand.close()
            except:
                pass
        
        try:
            robot.cancel_control()
            robot.wait_for_control_ready(1000)
        except:
            pass
        
        logging.info("Shutdown complete")

# ===================== CLI =====================
def parse_args():
    p = argparse.ArgumentParser(
        description="RB-Y1 + XHand teleoperation via Meta Quest/OpenTeleVision"
    )
    p.add_argument("--rby1", default="192.168.30.1:50051", type=str, 
                   help="gRPC address of RB-Y1 (WiFi hotspot IP)")
    p.add_argument("--rby1_model", default="a", type=str, help="RB-Y1 model type")
    p.add_argument("--teleop_config", type=str, default="config.yml",
                   help="TeleVision YAML config")
    p.add_argument("--hand_config", type=str,
                   default="/home/aloha/RB_Y1_workspace/rby1-examples-vr-teleop/python/TeleVision/teleop/xhand.yml",
                   help="Hand retargeting YAML")
    p.add_argument("--hand_serial", type=str, default="/dev/ttyUSB0",
                   help="Serial port for XHandController")
    p.add_argument("--no_head", action="store_true", help="Do not control head")
    p.add_argument("--use_ngrok", action="store_true", 
                   help="Use ngrok for remote access (disable for local WiFi)")
    p.add_argument("--aria_ip", type=str, default="",
                   help="Project Aria USB ethernet IP (optional)")
    p.add_argument("--debug", action="store_true", help="Enable debug logging")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    main(args)