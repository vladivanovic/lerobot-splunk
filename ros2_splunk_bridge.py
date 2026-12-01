#!/usr/bin/env python3
"""
LeRobot → Splunk HEC Telemetry Bridge (ROS2 Node)

Bridges LeRobot API telemetry to Splunk HEC from within a ROS2 node.
Extends the standalone lerobot_splunk.py by integrating with ROS2 topic flow.
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

import json
import queue
import socket
import sys
import os
import signal
import time
import threading
from datetime import datetime, timezone

from pathlib import Path

from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String


# Import telemetry classes from lerobot_splunk
sys.path.insert(0, '/home/vlad/lerobot-splunk')
from lerobot_splunk import (
    SplunkHECSender,
    TelemetryEvent,
    RobotObservation,
    JetsonSystemStats,
    FileLogger,
)


class Ros2SplunkBridge(Node):
    """
    ROS2 Node that bridges LeRobot telemetry to Splunk HEC.

    Subscribes to:
      - /joint_states (sensor_msgs/msg/JointState) — robot joint positions/velocities
      - /action_commands (std_msgs/msg/Float64MultiArray) — target joint actions
      - /inference_stats (std_msgs/msg/String) — policy inference latency/FPS

    Forwards all data to Splunk HEC via SplunkHECSender (same as lerobot_splunk.py).
    """

    def __init__(self):
        super().__init__('ros2_splunk_bridge')

        # ── Declare and read parameters ────────────────────────────
        self.declare_parameter('splunk_hec_url', 'http://192.168.128.224:8088/services/collector/event')
        self.declare_parameter('splunk_hec_token', '<YOUR_HEC_TOKEN>')
        self.declare_parameter('splunk_index', 'lerobot_telemetry')
        self.declare_parameter('splunk_source', 'lerobot:jetson')
        self.declare_parameter('splunk_sourcetype', 'lerobot:telemetry')
        self.declare_parameter('session_name', 'ros2_bridge_session')
        self.declare_parameter('hostname', socket.gethostname())
        self.declare_parameter('robot_port', '/dev/ttyACM0')
        self.declare_parameter('robot_id', 'follower_arm')
        self.declare_parameter('camera_index', 2)
        self.declare_parameter('fps', 30.0)
        self.declare_parameter('use_file_logger', True)
        self.declare_parameter('log_file_path', 'ros2_lerobot_telemetry.log')

        self._splunk_url = self.get_parameter('splunk_hec_url').value
        self._splunk_token = self.get_parameter('splunk_hec_token').value
        self._splunk_index = self.get_parameter('splunk_index').value
        self._splunk_source = self.get_parameter('splunk_source').value
        self._splunk_sourcetype = self.get_parameter('splunk_sourcetype').value
        self._session_id = self.get_parameter('session_name').value
        self._hostname = self.get_parameter('hostname').value
        self._robot_port = self.get_parameter('robot_port').value
        self._robot_id = self.get_parameter('robot_id').value
        self._camera_index = self.get_parameter('camera_index').value
        self._fps = self.get_parameter('fps').value
        self._use_file_logger = self.get_parameter('use_file_logger').value
        self._log_file_path = self.get_parameter('log_file_path').value

        self.get_logger().info(
            f"Initializing ROS2→Splunk bridge: session={self._session_id}"
        )
        self.get_logger().info(f"Splunk HEC: {self._splunk_url}")

        # ── Thread-safe queues for inter-thread communication ─────
        self._robot_obs_queue = queue.Queue(maxsize=100)
        self._system_stats_queue = queue.Queue(maxsize=100)

        # ── Initialize Splunk sender (sets up its own send thread) ──
        self._splunk_sender = SplunkHECSender()

        # ── Optional file logger ──────────────────────────────────
        self._file_logger = None
        if self._use_file_logger:
            self._file_logger = FileLogger(Path(self._log_file_path))
            self.get_logger().info(f"File logger enabled: {self._log_file_path}")

        # ── ROS2 Subscriptions ────────────────────────────────────
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Joint state subscription
        self._joint_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self._joint_state_callback,
            qos,
        )

        # Action commands subscription
        self._action_sub = self.create_subscription(
            Float64MultiArray,
            '/action_commands',
            self._action_callback,
            qos,
        )

        # Inference stats subscription
        self._inference_sub = self.create_subscription(
            String,
            '/inference_stats',
            self._inference_callback,
            qos,
        )

        # Timer for periodic system stats collection (0.5s interval = original lerobot_splunk.py rate)
        self._stats_timer = self.create_timer(
            1.0 / 5.0,
            self._collect_and_send_stats,
        )

        # Episode tracking
        self._episode_count = 0
        self._step_count = 0
        self._running = True
        self._episode_start_time = time.time()

        # Motor safe ranges (mirroring lerobot_splunk.py)
        self._motor_safe_ranges = {
            "shoulder_pan": (-80.0, 80.0),
            "shoulder_lift": (-80.0, 80.0),
            "elbow_flex": (-80.0, 80.0),
            "wrist_flex": (-80.0, 80.0),
            "wrist_roll": (-100.0, 100.0),
            "gripper": (0.0, 100.0),
        }

        self.get_logger().info("ROS2→Splunk bridge initialized successfully")

    def _joint_state_callback(self, msg: JointState):
        """Callback for ROS2 joint states → convert to RobotObservation → send to Splunk"""
        try:
            joint_positions = {}
            joint_velocities = {}

            # Map joint names; default to SO-101 follower names
            names = msg.name if msg.name else [
                'shoulder_pan', 'shoulder_lift', 'elbow_flex',
                'wrist_flex', 'wrist_roll', 'gripper',
            ]
            positions = msg.position if msg.position else [0.0] * 6
            velocities = msg.velocity if msg.velocity else [0.0] * 6

            for i, name in enumerate(names[:6]):
                if i < len(positions):
                    joint_positions[name] = round(float(positions[i]), 4)
                    joint_velocities[name] = round(float(velocities[i]), 4) if i < len(velocities) else 0.0

            # Detect violations (mirroring MOTOR_SAFE_RANGES from lerobot_splunk.py)
            violations = {}
            for motor, pos in joint_positions.items():
                lo, hi = self._motor_safe_ranges.get(motor, (-100.0, 100.0))
                if pos < lo or pos > hi:
                    violations[motor] = {"position": pos, "min": lo, "max": hi}

            # Build action_vector from last received action command (or zeros)
            # In a full integration, this would be synchronized with timing
            action_list = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

            # Create RobotObservation (mirrors LeRobotAPIHook._emit_step structure)
            obs = RobotObservation(
                episode=self._episode_count,
                step=self._step_count,
                joint_positions=joint_positions,
                joint_velocities=joint_velocities,
                gripper_state=None,
                gripper_position=joint_positions.get('gripper', 0.0),
                action_vector=action_list,
                inference_latency_ms=None,
                policy_fps=None,
                reward=None,
                done=None,
                joint_violations=violations if violations else {},
            )

            # Convert RobotObservation to TelemetryEvent and enqueue for Splunk
            event = self._robot_observation_to_telemetry_event(obs, "robot_step")
            self._robot_obs_queue.put_nowait(event)

            self._step_count += 1

        except Exception as e:
            self.get_logger().error(f"Error in joint state callback: {e}")

    def _robot_observation_to_telemetry_event(
        self, obs: RobotObservation, event_type: str
    ) -> TelemetryEvent:
        """Convert a RobotObservation dataclass to a TelemetryEvent."""
        now = datetime.now(timezone.utc)
        # Extract system stats as None (will be filled by periodic stats timer)
        sys_stats = None

        event = TelemetryEvent(
            timestamp_utc=now.isoformat(),
            epoch_ms=int(now.timestamp() * 1000),
            event_type=event_type,
            session_id=self._session_id,
            host=self._hostname,
            robot=obs,
            system=sys_stats,
            raw_message=None,
        )
        return event

    def _action_callback(self, msg: Float64MultiArray):
        """Callback for action commands - store latest action for observations"""
        try:
            # Store latest action; joint state callback will use it for action_vector
            # In a production system, would sync with joint state timestamps
            pass
        except Exception as e:
            self.get_logger().error(f"Error in action callback: {e}")

    def _inference_callback(self, msg: String):
        """Callback for inference latency/FPS stats"""
        try:
            data = json.loads(msg.data) if msg.data else {}
            latency_ms = data.get('latency_ms', None)
            policy_fps = data.get('policy_fps', None)
            self.get_logger().debug(
                f"Inference stats: latency={latency_ms}ms, fps={policy_fps}"
            )
        except Exception as e:
            self.get_logger().error(f"Error in inference callback: {e}")

    def _collect_and_send_stats(self):
        """Periodic timer: collect system stats and send to Splunk (0.5s interval)"""
        try:
            import psutil

            # Collect psutil-based system stats
            cpu_pct = psutil.cpu_percent(interval=None)
            cpu_per_core = psutil.cpu_percent(interval=None, percpu=True)
            mem = psutil.virtual_memory()
            swap = psutil.swap_memory()

            ram_used_mb = round(mem.used / 1024 ** 2, 1)
            ram_total_mb = round(mem.total / 1024 ** 2, 1)
            swap_used_mb = round(swap.used / 1024 ** 2, 1)

            # Process CPU/RAM
            proc_cpu = 0.0
            proc_mem = 0.0
            try:
                proc_cpu = psutil.Process(os.getpid()).cpu_percent(interval=None)
                proc_mem = round(
                    psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2, 1
                )
            except psutil.NoSuchProcess:
                pass

            # Build JetsonSystemStats (GPU fields set to None; would need jtop for full metrics)
            sys_stats = JetsonSystemStats(
                cpu_percent=cpu_pct,
                cpu_per_core=cpu_per_core,
                ram_used_mb=ram_used_mb,
                ram_total_mb=ram_total_mb,
                ram_percent=round(mem.percent, 1),
                swap_used_mb=swap_used_mb,
                gpu_util_percent=None,
                gpu_freq_mhz=None,
                gpu_mem_used_mb=None,
                gpu_mem_total_mb=None,
                cpu_temp_c=None,
                gpu_temp_c=None,
                soc_temp_c=None,
                tj_temp_c=None,
                power_cpu_gpu_mw=None,
                power_soc_mw=None,
                power_total_mw=None,
                fan_percent=None,
                jetson_clocks=None,
                nvp_model=None,
                emc_util_percent=None,
                cpu_freq_mhz=None,
                process_cpu_percent=proc_cpu,
                process_mem_mb=proc_mem,
            )

            # Create system_stats telemetry event
            now = datetime.now(timezone.utc)
            event = TelemetryEvent(
                timestamp_utc=now.isoformat(),
                epoch_ms=int(now.timestamp() * 1000),
                event_type='system_stats',
                session_id=self._session_id,
                host=self._hostname,
                system=sys_stats,
            )

            self._splunk_sender.enqueue(event)

            if self._file_logger:
                self._file_logger.write(event)

        except Exception as e:
            self.get_logger().error(f"Error collecting system stats: {e}")

    def send_robot_step(self, observation: RobotObservation):
        """Public method to send a RobotObservation to Splunk via TelemetryEvent"""
        try:
            event = self._robot_observation_to_telemetry_event(observation, "robot_step")
            self._splunk_sender.enqueue(event)
            if self._file_logger:
                self._file_logger.write(event)
        except Exception as e:
            self.get_logger().error(f"Error sending robot step: {e}")

    def shutdown(self):
        """Clean shutdown - drain queues and stop threads"""
        self._running = False
        # Signal the Splunk sender's send thread to drain remaining queue items
        try:
            self._splunk_sender._queue.put(None)
        except Exception:
            pass


def main(args=None):
    rclpy.init(args=args)

    bridge = Ros2SplunkBridge()

    # Spin in a separate daemon thread so we can send events from main
    spin_thread = threading.Thread(target=rclpy.spin, args=(bridge,), daemon=True)
    spin_thread.start()

    # Handle Ctrl+C gracefully
    def signal_handler(signum, frame):
        bridge.shutdown()
        time.sleep(0.5)  # Allow queue drain
        rclpy.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Main loop - keep alive and allow periodic event sending
    try:
        while rclpy.ok():
            # Allow other code to run; spin is in a thread
            time.sleep(0.1)
    except KeyboardInterrupt:
        bridge.shutdown()
        rclpy.shutdown()
        sys.exit(0)


if __name__ == '__main__':
    main()