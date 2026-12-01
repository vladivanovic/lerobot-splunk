# Isaac Sim + ROS2 + GR00T: SO-101 Arm Integration Guide

## Overview

This guide walks you through integrating your **physical SO-101 robot arm** with **NVIDIA Isaac Sim** and **NVIDIA GR00T N1.5** for sim-to-real training loops.

**Purpose:**
- Use Isaac Sim for reinforcement learning data collection (sim)
- Deploy GR00T policies on SO-101 hardware (real)
- ROS2 acts as the bridge between sim and real

---

## Prerequisites

### Hardware
```
- SO-101 robot arm (with motor drivers)
- 3-axis camera for depth/RGB feed
- Serial connection (USB-to-UART)
```

### Software
```
- ROS2 Humble (installed on Orin/Jetson control unit)
- Isaac Sim 4.1+ (Windows/macOS for sim dev)
- LeRobot repository
- NVIDIA GR00T SDK (download from https://developer.nvidia.com/gr00t)
```

---

## Part 1: ROS2 Integration with SO-101 (Physical Arm)

### 1.1 Publish Joint States & Commands

**Location:** `/home/vlad/lerobot` (or your local LeRobot workspace)

**Command** (source ROS2 first):
```bash
source /opt/ros/humble/setup.bash
python -m lerobot.main \
  --task simple_pick_and_place \
  --robot-config so101 \
  --policy-orchestration gr00t \
  --num-episodes 5
```

**Topics to publish/subscribe:**

| ROS2 Topic | Direction | Type | Description |
|------------|-----------|------|-------------|
| `/so101/joint_states` | Broadcast | JointState | 6 joint positions + velocities |
| `/so101/joint_commands` | Subscriber | Geometry_msgs/Twist | Target joint velocities |
| `/so101/grasp_target` | Broadcast | PoseStamped | Grasp position for task |

**Python snippet** (publisher for commands):
```python
#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64

class SO101CommandPublisher(Node):
    def __init__(self):
        super().__init__('so101_command_pub')
        self.command_pub = self.create_publisher(Twist, 'so101/joint_commands', 10)
        
    def run(self):
        while rclpy.ok():
            cmd = Twist()
            cmd.linear.z = 0.1  # Example: lift gripper
            cmd.angular.x = 0.0
            cmd.angular.y = 0.0
            cmd.angular.z = 0.0
            self.command_pub.publish(cmd)
            rclpy.spin_once(self, timeout_sec=0.1)
```

### 1.2 Camera Integration

**Add camera to ROS2:**
```python
import cv2
from vision_msgs.msg import CameraInfo, Image
from sensor_msgs.msg import CompressedImage

class ArducamPublisher(Node):
    def __init__(self):
        super().__init__('arducam_pub')
        self.depth_pub = self.create_publisher(CompressedImage, '/depth/image_raw', 10)
        self.color_pub = self.create_publisher(CompressedImage, '/rgb/image_raw', 10)
```

---

## Part 2: ROS2 Bridge in Isaac Sim

### 2.1 Install ROS2 Bridge in Isaac Sim

1. **Open Isaac Sim → Asset Explorer → Extensions**
2. Search and install: `Isaac Sim ROS2 Bridge`
3. Enable in **Edit → Preferences → ROS2**

### 2.2 Configure Bridge Settings

**Edit → Preferences → ROS2:**
```python
# ROS2 Settings
ros2_host = "192.168.128.196"  # Your Orin IP
ros2_port = 9090
topic_prefix = "ros2_topics"
```

### 2.3 Create Action Graph for SO-101 Control

**In Isaac Sim Python:**
```python
from omni.isaac.core.articulations import ArticulationFromUsd
from omni.isaac.core.utils.prims import prim_get_path
from omni.isaac.isaacsim.ros2_bridge import ROS2Bridge

def create_so101_action_graph():
    """
    Creates an action graph to control SO-101 arm joints via ROS2 topics.
    """
    
    # 1. Load robot USD (SO-101 model)
    robot_stage_path = "/World/robot/usd/so_101_arm.usd"
    
    # 2. Create ArticulationController
    articulation = ArticulationFromUsd(robot_stage_path)
    
    # 3. Setup ROS2 bridge nodes
    
    # Subscribe to ROS2 joint commands topic (your /so101/joint_commands)
    controller = ROS2Bridge(
        name="SO101Controller",
        subscribe_joint_state=True,
        publish_joint_state=False,
    )
    
    # Define joint mappings
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    
    # 4. Action Graph Nodes (add to graph builder)
    nodes = [
        # Subscribe to joint commands topic
        {
            "id": "command_sub",
            "node_type": "ROS2SubscriberNode",
            "node_data": {
                "topic": "so101/joint_commands",
                "topic_name": "so101/joint_commands"
            }
        },
        # Publish transformed commands to robot
        {
            "id": "joint_publisher",
            "node_type": "ROS2PublisherNode",
            "node_data": {
                "topic": "/so101/joint_commands",
                "topic_name": "/so101/joint_commands"
            }
        }
    ]
    
    return articulation, nodes
```

### 2.4 Environment Setup

**Add camera to USD scene:**
```python
from omni.isaac.core.envs import Environment

def setup_so101_env():
    """
    Set up SO-101 environment with camera, target objects.
    """
    
    # Add camera prim to USD
    camera_prim_path = "/World/ArducamCamera"
    add_prim_from_reference(camera_prim_path, "/Assets/Cameras/Arducam.usd")
    
    # Place target (e.g., lego block)
    target_prim_path = "/World/target/lego_block"
    add_prim_from_reference(target_prim_path, "/World/object/diffuse_box.usd")
    
    return Environment(stage_units_in_meters=1.0)
```

---

## Part 3: GR00T N1.5 Integration

### 3.1 Load GR00T Policy

**Python (Isaac Sim):**
```python
import gr00t.n15 as gr00t_n15
import torch

def load_gr00t_policy(policy_path):
    """
    Load GR00T N1.5 policy for SO-101.
    """
    
    # Load pretrained policy
    policy = gr00t_n15.load_policy(
        checkpoint_path=policy_path,
        device="cuda"
    )
    
    return policy
```

### 3.2 Policy Inference Loop

```python
def predict_action(policy, observation_dict, device="cuda"):
    """
    Run GR00T inference: observation → joint commands.
    """
    
    # observation_dict keys (from camera):
    #   - observation/image
    #   - observation/depth
    #   - observation/pixel_coords (grasp target)
    
    out_dict = policy.inference(observation_dict)
    
    # Extract joint actions
    joint_actions = out_dict["actions"]  # [6] tensor
    joint_actions = joint_actions.cpu().numpy()
    
    return joint_actions
```

### 3.3 ROS2 to GR00T Pipeline

**Main control loop (Isaac Sim):**
```python
import time

class GR00TInferenceLoop:
    def __init__(self, policy, action_graph):
        self.policy = policy
        self.action_graph = action_graph
        self.device = "cuda"
        
    def run(self, max_steps=100):
        for i in range(max_steps):
            # 1. Capture observation from camera
            observation = self.action_graph.capture_observation()  # Depth + RGB
            
            # 2. Convert to tensor
            obs_dict = {
                "observation/image": torch.tensor(observation['image']),
                "observation/depth": torch.tensor(observation['depth']),
            }
            
            # 3. Run GR00T inference
            joint_actions = predict_action(self.policy, obs_dict, self.device)
            
            # 4. Publish to ROS2 via Isaac Sim bridge
            self.action_graph.publish_joint_commands(joint_actions)
            
            # 5. Step physics
            self.simulation_context.initialize_physics()
            self.simulation_context.step()
            
            print(f"Step {i}: joints={joint_actions}")
```

---

## Part 4: Sim-to-Real Deployment

### 4.1 ROS2 Bridge Configuration File

**`~/.ros2/ros2_bridge.yaml`:**
```yaml
ROS2BRIDGE_CONFIG:
  host: "192.168.128.196"
  port: 9090
  topic_prefix: "ros2_topics"
  subscribe_topics:
    - "/so101/joint_commands"
  publish_topics:
    - "/so101/joint_states"
```

### 4.2 Sync Sim to Real

**Steps:**
1. **Train/deduce policy in Isaac Sim** (50+ episodes)
2. **Export policy checkpoint** (`.pt` file via GR00T SDK)
3. **Transfer SO-101 control** to LeRobot Python runtime (your `/home/vlad/lerobot` workspace)
4. **Load policy** with:
   ```python
   from lerobot.common.envs.rlebot_policies import load_policy
   policy = load_policy(checkpoint_path="gr00t_policy.pt", policy_name="gr00t_n1.5")
   ```

---

## Troubleshooting

### Comm errors
```
Error: Connection refused on port 9090
Solution: `rosbridge_suite` must be running on `/home/vlad/.openclaw/workspace/path/to/env`
```

### Joint mismatch
```
Error: Joint count mismatch (expected 6, got 8)
Solution: Verify SO-101 USD file in Isaac Sim has exactly 6 joints.
```

---

## Part 5: Telemetry to Splunk (GR00T + ROS2 + Isaac Sim)

### 5.1 Architecture Overview

Most GR00T users capture telemetry using **OpenTelemetry** → **Collector** → **Splunk HEC**. However, the simplest approach for robotics is direct Splunk HEC from inference loops, similar to how LeRobot ACT pipelines do it.

**Common telemetry sources:**

| Source | What to Capture | Recommended Interval |
|--------|-----------------|---------------------|
| **GR00t Inference** | Latency, input/output tensors, step count | Every inference (10-50Hz) |
| **ROS2 Bridge** | Topic subs/pubs, message sizes, QoS drops | Every 5-10s |
| **Joint States** | 6 joint positions, velocities, current targets | Every 10ms (sim) or 20ms (real) |
| **Physics** | Isaac Sim step time, friction errors, collision events | Every physics step (60-240Hz) |
| **System** | GPU util, memory, PCIe bandwidth, Inference time | Every 1-5s |

### 5.2 Option A: OpenTelemetry + Splunk (Best for Production)

**Install OpenTelemetry SDK:**
```python
pip install opentelemetry-sdk opentelemetry-exporter-splunk-otel-python
```

**GR00t Inference Hook:**
```python
from opentelemetry import trace
from opentelemetry.exporter.splunk import SplunkExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

# Initialize
tracer_provider = TracerProvider()
splunk_exporter = SplunkExporter(  # Config with HEC token, endpoint
    endpoint="http://192.168.128.224:8088",
    token="***",
    index="lerobot_gr00t"
)
span_processor = BatchSpanProcessor(splunk_exporter)
tracer_provider.add_span_processor(span_processor)
trace.set_tracer_provider(tracer_provider)
tracer = trace.get_tracer(__name__)

# Hook inference function
def trace_gr00t_inference(obs_dict, target_joint_actions):
    with tracer.start_as_current_span("gr00t_inference") as span:
        span.set_attribute("gr00t.model_version", "N1.5")
        span.set_attribute("gr00t.embodiment", "so_101")
        
        # Capture input/output stats
        img_shape = obs_dict["image"].shape
        span.set_attribute("gr00t.input.image.height", img_shape[0])
        
        actions = target_joint_actions.cpu().numpy()
        span.set_attribute("gr00t.actions.j0", actions[0].item())
        span.set_attribute("gr00t.actions.j5", actions[5].item())
        
        # Add error flags (NaN, inf, out-of-range)
        if not np.isfinite(actions).all():
            span.set_status(trace.Status(trace.StatusCode.ERROR, "non-finite actions"))
```

### 5.3 Option B: Direct Splunk HEC from Inference Loop (Simpler)

**Similar to your `lerobot_splunk.py`, but GR00t-native:**

```python
#!/usr/bin/env python3
"""
GR00T + ROS2 + Isaac Sim → Splunk Telemetry
"""

import time
import json
import requests
from dataclasses import dataclass, asdict
from typing import Optional

SPLUNK_HEC_URL = "http://192.168.128.224:8088/services/collector/event"
SPLUNK_TOKEN = "***"
SPLUNK_INDEX = "lerobot_gr00t_v1"

class GR00tSplunkTelemetry:
    def __init__(self, batch_size=20, timeout=5):
        self.batch = []
        self.batch_size = batch_size
        self.timeout = timeout
        self.request_id = 0
        
    def enqueue(self, event):
        self.request_id += 1
        self.batch.append(event)
        self._maybe_flush()
        
    def _maybe_flush(self):
        if len(self.batch) >= self.batch_size:
            self.flush()
    
    def flush(self):
        if not self.batch:
            return
        
        try:
            for event in self.batch:
                payload = {
                    "source": "lerobot:gr00t:so_101",
                    "sourcetype": "lerobot:gr00t:inference",
                    "event": event
                }
                requests.post(SPLUNK_HEC_URL, 
                             data=json.dumps(payload),
                             headers={"Authorization": f"Splunk {SPLUNK_TOKEN}"},
                             timeout=self.timeout)
            self.batch = []
        except Exception as e:
            print(f"Splunk flush error: {e}")
    
    def emit_inference_events(self, policy_name, obs_dict, joint_actions, step, inference_time_ms):
        self.enqueue({
            "event_type": "gr00t_inference",
            "request_id": self.request_id,
            "timestamp": time.time(),
            "policy": policy_name,
            "step": step,
            "inference_latency_ms": inference_time_ms,
            "joint_actions": {f"j{i}": float(joint_actions[i]) for i in range(len(joint_actions))},
            "input_keys": list(obs_dict.keys())
        })
        
    def emit_simulation_event(self, sim_step, sim_time, physics_errors):
        self.enqueue({
            "event_type": "isaac_sim_step",
            "timestamp": time.time(),
            "sim_step": sim_step,
            "sim_time_s": sim_time,
            "physics_errors": physics_errors
        })

# Usage example!
def gr00t_inference_loop(gr00t_policy, splunk_sender, max_steps=500):
    splunk = GR00tSplunkTelemetry()
    
    for step in range(max_steps):
        # 1. Capture observation (depth + RGB)
        obs_dict = capture_observation_from_camera()
        
        # 2. Run GR00t inference
        start_time = time.perf_counter()
        joint_actions = gr00t_policy.inference(obs_dict)
        inference_time = (time.perf_counter() - start_time) * 1000
        
        # 3. Emit inference telemetry
        splunk.emit_inference_events(
            policy_name="GR00t-N1.5-SO101",
            obs_dict=obs_dict,
            joint_actions=joint_actions,
            step=step,
            inference_time_ms=inference_time
        )
        
        # 4. Publish to ROS2
        publish_joint_commands_to_ros2(joint_actions)
        
        # 5. Step physics
        sim_step, sim_time = physics_context.step()
        
        # 6. Simulate physics errors collection (simplified)
        physics_errors = collect_physics_collision_events()
        
        # 7. Emit simulation event
        splunk.emit_simulation_event(step, sim_time, physics_errors)
        
        print(f"Step {step}: inference={inference_time:.1f}ms")
    
    # 8. Final flush
    splunk.flush()
```

### 5.4 Option C: Reuse Existing `lerobot_splunk.py` with GR00t Hook

Since your existing code is solid, just hook GR00t into it:

```python
# In LeRobotSplunkBridge.run()
class GR00tTelemetryHook(self._hook):
    def __init__(self, parent_hook):
        self.parent = parent_hook
        self._policy = None
        
    def setup(self):
        # Load GR00t policy (pretrained SO-101 checkpoint)
        from gr00t import GR00T
        self._policy = GR00T(checkpoint_path="gr00t.so101.v1")
        
    def on_step(self, obs_dict, joint_actions, inference_time_ms):
        # Emit via your existing Splunk bridge
        robot_event = RobotObservation(
            episode = 0,
            step = self._step,
            action_vector = [float(ja) for ja in joint_actions],
            inference_latency_ms = inference_time_ms,
            joint_positions = {"j0": float(joint_actions[0]), "j1": float(joint_actions[1]), ...
        )
        event = TelemetryEvent(
            timestamp_utc = datetime.now(timezone.utc).isoformat(),
            epoch_ms = int(time.time() * 1000),
            event_type = "gr00t_inference",
            session_id = self._session_id,
            host = self._hostname,
            robot = robot_event
        )
        self._splunk.enqueue(event)
```

### 5.5 Recommended Splunk Search Queries

| Use Case | Search Query |
|----------|-------------|
| Track inference latency over time | `sourcetype=lerobot:gr00t:inference inference_latency_ms>200` |
| Find non-finite joints | `sourcetype=lerobot:gr00t:inference joint_actions.j0>100 or joint_actions.j0<-100` |
| Physics collision spikes | `sourcetype=isaac_sim_env collision_count>5` |
| Correlate inference errors with task failures | `sourcetype=lerobot:gr00t:inference AND sourcetype=isaac_sim_env success=false` |

### 5.6 Batch Processing & Queue Management

If running long training loops (1000+ episodes), you'll want to batch more aggressively:

```python
import queue

class SplunkQueue:
    def __init__(self, maxsize=1000):
        self.queue = queue.Queue(maxsize=maxsize)
        self.drain_thread = threading.Thread(target=self._drain_loop)
        self.drain_thread.daemon = True
        self.drain_thread.start()
        
    def _drain_loop(self):
        while True:
            try:
                event = self.queue.get(timeout=1)
                self._send_to_splunk(event)
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Drain error: {e}")
    
    def put(self, event):
        self.queue.put(event)
```

---

## Troubleshooting (Concluded)

### Comm errors
```
Error: Connection refused on port 9090
Solution: `rosbridge_suite` must be running on `/home/vlad/.openclaw/workspace/path/to/env`
```

### Joint mismatch
```
Error: Joint count mismatch (expected 6, got 8)
Solution: Verify SO-101 USD file in Isaac Sim has exactly 6 joints.
```

---

## References

- **NVIDIA GR00T Docs:** https://docs.nvidia.com/gr00t/latest/gr00t-docs.html
- **LeRobot SO-101:** https://huggingface.co/datasets/mooselab/SO-101-Datasets
- **Isaac Sim ROS2 Bridge:** https://docs.omniverse.nvidia.com/isaacsim/latest/setup/setup_ros2.html
