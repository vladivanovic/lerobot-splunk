<p align="center">
  <img alt="LeRobot, Hugging Face Robotics Library" src="./media/readme/lerobot-logo-thumbnail.png" width="100%">
</p>

<div align="center">

[![Tests](https://github.com/huggingface/lerobot/actions/workflows/latest_deps_tests.yml/badge.svg?branch=main)](https://github.com/huggingface/lerobot/actions/workflows/latest_deps_tests.yml?query=branch%3Amain)
[![Tests](https://github.com/huggingface/lerobot/actions/workflows/docker_publish.yml/badge.svg?branch=main)](https://github.com/huggingface/lerobot/actions/workflows/docker_publish.yml?query=branch%3Amain)
[![Python versions](https://img.shields.io/pypi/pyversions/lerobot)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/huggingface/lerobot/blob/main/LICENSE)
[![Status](https://img.shields.io/pypi/status/lerobot)](https://pypi.org/project/lerobot/)
[![Version](https://img.shields.io/pypi/v/lerobot)](https://pypi.org/project/lerobot/)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-v2.1-ff69b4.svg)](https://github.com/huggingface/lerobot/blob/main/CODE_OF_CONDUCT.md)
[![Discord](https://img.shields.io/badge/Discord-Join_Us-5865F2?style=flat&logo=discord&logoColor=white)](https://discord.gg/q8Dzzpym3f)

</div>

**LeRobot** aims to provide models, datasets, and tools for real-world robotics in PyTorch. The goal is to lower the barrier to entry so that everyone can contribute to and benefit from shared datasets and pretrained models.

🤗 A hardware-agnostic, Python-native interface that standardizes control across diverse platforms, from low-cost arms (SO-100) to humanoids.

🤗 A standardized, scalable LeRobotDataset format (Parquet + MP4 or images) hosted on the Hugging Face Hub, enabling efficient storage, streaming and visualization of massive robotic datasets.

🤗 State-of-the-art policies that have been shown to transfer to the real-world ready for training and deployment.

🤗 Comprehensive support for the open-source ecosystem to democratize physical AI.

## Quick Start

LeRobot can be installed directly from PyPI.

```bash
pip install lerobot
lerobot-info
```

> [!IMPORTANT]
> For detailed installation guide, please see the [Installation Documentation](https://huggingface.co/docs/lerobot/installation).

## Robots & Control

<div align="center">
  <img src="./media/readme/robots_control_video.webp" width="640px" alt="Reachy 2 Demo">
</div>

LeRobot provides a unified `Robot` class interface that decouples control logic from hardware specifics. It supports a wide range of robots and teleoperation devices.

```python
from lerobot.robots.myrobot import MyRobot

# Connect to a robot
robot = MyRobot(config=...)
robot.connect()

# Read observation and send action
obs = robot.get_observation()
action = model.select_action(obs)
robot.send_action(action)
```

**Supported Hardware:** SO100, LeKiwi, Koch, HopeJR, OMX, EarthRover, Reachy2, Gamepads, Keyboards, Phones, OpenARM, Unitree G1, reBot B601.

While these devices are natively integrated into the LeRobot codebase, the library is designed to be extensible. You can easily implement the Robot interface to utilize LeRobot's data collection, training, and visualization tools for your own custom robot.

For detailed hardware setup guides, see the [Hardware Documentation](https://huggingface.co/docs/lerobot/integrate_hardware).

## LeRobot Dataset

To solve the data fragmentation problem in robotics, we utilize the **LeRobotDataset** format.

- **Structure:** Synchronized MP4 videos (or images) for vision and Parquet files for state/action data.
- **HF Hub Integration:** Explore thousands of robotics datasets on the [Hugging Face Hub](https://huggingface.co/lerobot).
- **Tools:** Seamlessly delete episodes, split by indices/fractions, add/remove features, and merge multiple datasets.

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# Load a dataset from the Hub
dataset = LeRobotDataset("lerobot/aloha_mobile_cabinet")

# Access data (automatically handles video decoding)
episode_index=0
print(f"{dataset[episode_index]['action'].shape=}\n")
```

Learn more about it in the [LeRobotDataset Documentation](https://huggingface.co/docs/lerobot/lerobot-dataset-v3).

## SoTA Models

LeRobot implements state-of-the-art policies in pure PyTorch, covering Imitation Learning, Reinforcement Learning, Vision-Language-Action (VLA) models, World Models, and Reward Models, with more coming soon. It also provides you with the tools to instrument and inspect your training process.

<p align="center">
  <img alt="Gr00t Architecture" src="./media/readme/VLA_architecture.jpg" width="640px">
</p>

Training a policy is as simple as running a script configuration:

```bash
lerobot-train \
  --policy.type=act \
  --dataset.repo_id=lerobot/aloha_mobile_cabinet
```

| Category                   | Models                                                                                                                                                                                                                                                                                                                                                                                     |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Imitation Learning**     | [ACT](./docs/source/policy_act_README.md), [Diffusion](./docs/source/policy_diffusion_README.md), [VQ-BeT](./docs/source/policy_vqbet_README.md), [Multitask DiT Policy](./docs/source/policy_multi_task_dit_README.md)                                                                                                                                                                    |
| **Reinforcement Learning** | [HIL-SERL](./docs/source/hilserl.mdx), [TDMPC](./docs/source/policy_tdmpc_README.md) & QC-FQL (coming soon)                                                                                                                                                                                                                                                                                |
| **VLAs Models**            | [Pi0](./docs/source/pi0.mdx), [Pi0Fast](./docs/source/pi0fast.mdx), [Pi0.5](./docs/source/pi05.mdx), [GR00T N1.7](./docs/source/policy_groot_README.md), [SmolVLA](./docs/source/policy_smolvla_README.md), [XVLA](./docs/source/xvla.mdx), [EO-1](./docs/source/eo1.mdx), [MolmoAct2](./docs/source/molmoact2.mdx), [WALL-OSS](./docs/source/walloss.mdx), [EVO1](./docs/source/evo1.mdx) |
| **World Models**           | [VLA-JEPA](./docs/source/vla_jepa.mdx), [LingBot-VA](./docs/source/lingbot_va.mdx), [FastWAM](./docs/source/fastwam.mdx)                                                                                                                                                                                                                                                                   |
| **Reward Models**          | [SARM](./docs/source/sarm.mdx), [TOPReward](./docs/source/topreward.mdx), [Robometer](./docs/source/robometer.mdx)                                                                                                                                                                                                                                                                         |

Similarly to the hardware, you can easily implement your own policy & leverage LeRobot's data collection, training, and visualization tools, and share your model to the HF Hub.

For detailed policy setup guides, see the [Policy Documentation](https://huggingface.co/docs/lerobot/bring_your_own_policies). For GPU/RAM requirements and expected training time per policy, see the [Compute Hardware Guide](https://huggingface.co/docs/lerobot/hardware_guide).

## Inference & Evaluation

Evaluate your policies in simulation or on real hardware using the unified evaluation script. LeRobot supports standard benchmarks like **LIBERO**, **MetaWorld** and more to come.

```bash
# Evaluate a policy on the LIBERO benchmark
lerobot-eval \
  --policy.path=lerobot/pi0_libero_finetuned \
  --env.type=libero \
  --env.task=libero_object \
  --eval.n_episodes=10
```

Learn how to implement your own simulation environment or benchmark and distribute it from the HF Hub by following the [EnvHub Documentation](https://huggingface.co/docs/lerobot/envhub).

### Third-Party Hardware

Beyond the natively supported hardware, the community maintains a growing ecosystem of plugins for other robots, teleoperators, cameras, and sensors - UFACTORY xArm, Universal Robots UR5e, Franka, AgileX Piper, Trossen WidowX, ARX5, I2RT YAM, GELLO, SpaceMouse, Meta Quest, ROS 2 bridges, tactile and depth cameras, and more.

Plugins are auto-discovered by package name: LeRobot imports any installed package prefixed with `lerobot_robot_`, `lerobot_teleoperator_`, or `lerobot_camera_`. Install one and use the `type` it registers straight from the CLI:

```bash
pip install lerobot_robot_<name> lerobot_teleoperator_<name>

lerobot-record \
  --robot.type=<robot_name> \
  --teleop.type=<teleoperator_name> \
  --dataset.repo_id=${HF_USER}/my-dataset
```

Browse the full list in the [Third-Party Robots & Teleoperators](https://huggingface.co/docs/lerobot/main/third_party_robots) and [Third-Party Cameras & Sensors](https://huggingface.co/docs/lerobot/main/third_party_sensors) documentation.

## Resources

- **[Documentation](https://huggingface.co/docs/lerobot/index):** The complete guide to tutorials & API.
- **[Chinese Tutorials: LeRobot+SO-ARM101中文教程-同济子豪兄](https://zihao-ai.feishu.cn/wiki/space/7589642043471924447)** Detailed doc for assembling, teleoperate, dataset, train, deploy. Verified by Seed Studio and 5 global hackathon players.
- **[Discord](https://discord.gg/q8Dzzpym3f):** Join the `LeRobot` server to discuss with the community.
- **[X](https://x.com/LeRobotHF):** Follow us on X to stay up-to-date with the latest developments.
- **[Robot Learning Tutorial](https://huggingface.co/spaces/lerobot/robot-learning-tutorial):** A free, hands-on course to learn robot learning using LeRobot.
- **[T-Shirt Folding Experiment](https://huggingface.co/spaces/lerobot/robot-folding):** An end-to-end demonstration of folding t-shirts with LeRobot.
- **[LeLab](https://github.com/huggingface/leLab):** A web interface for LeRobot — teleoperate, calibrate, record datasets, replay, and train your SO arm from the browser, no CLI required.

## ROS2 + LeRobot → Splunk Telemetry Bridge

This project adds a ROS2 node that bridges LeRobot robot telemetry to Cisco Splunk HEC, enabling real-time monitoring of robot joint states, system metrics, and policy inference latency.

### Why Use This Bridge?

The standalone `lerobot_splunk.py` script works for single-robot runs, but a ROS2 node integration enables:

- **Simulation support**: Run in Gazebo/MoveIt2 and still stream telemetry to Splunk
- **Multiple models**: Plug in different LeRobot policies (ACT, SmolVLA, GR00T, etc.) and compare telemetry
- **ROS2-native workflow**: Integrate with existing `so101-ros-physical-ai` stack (teleop, recording, inference launch files)
- **Real-time monitoring**: See joint violations, GPU utilization, and policy FPS live in Splunk

### Architecture

```
ROS2 SO-101 Stack          LeRobot API          Splunk HEC
│                          │                   │
│  /joint_states ──────► │  Ros2SplunkBridge │──► TelemetryEvent ──► HEC
│  /action_commands     │                   │  (joint positions, actions, violations)
│  /inference_stats   │                   │
│                       │                   │
│  System stats (psutil) ──────►  system_stats event type
```

### Installation

1. **Source ROS2** (Jazzy):

```bash
source /opt/ros/jazzy/setup.bash
```

2. **Run the bridge node**:

```bash
ros2 run lerobot_splunk_bridge ros2_splunk_bridge \
  --ros-args -p splunk_hec_url:="http://<SPLUNK_HOST>:8088/services/collector/event" \
  --ros-args -p splunk_hec_token:="<YOUR_HEC_TOKEN>" \
  --ros-args -p session_name:="my_lerobot_session" \
  --ros-args -p robot_port:="/dev/ttyACM0" \
  --ros-args -p robot_id:="follower_arm" \
  --ros-args -p camera_index:=2 \
  --ros-args -p fps:=30.0
```

3. **Run your SO-101 ROS2 stack** (in a separate terminal):

```bash
ros2 launch so101_bringup teleop.launch.py
ros2 launch so101_bringup recording_session.launch.py \
  experiment_name:=pick_and_place \
  task:="Pick up the cube and place it in the container."
```

### Customization

#### Splunk Server Details

All parameters are ROS2 parameters,可在 launch 或命令行设置:

| Parameter | Default | Description |
|---|---|---|
| `splunk_hec_url` | `http://192.168.128.224:8088/services/collector/event` | Splunk HEC endpoint |
| `splunk_hec_token` | `<YOUR_HEC_TOKEN>` | Splunk Authentication token |
| `splunk_index` | `lerobot_telemetry` | Splunk index name |
| `splunk_source` | `lerobot:jetson` | Splunk source field |
| `splunk_sourcetype` | `lerobot:telemetry` | Splunk sourcetype field |

You can set these in the `ros2 run` command with `--ros-args -p parameter_name:=value`, or create a launch file:

```xml
<!-- /home/vlad/lerobot-splunk/launch/splunk_bridge.launch.py -->
<launch>
  <node name="ros2_splunk_bridge" pkg="lerobot_splunk_bridge" type="ros2_splunk_bridge.py">
    <parameter name="splunk_hec_url" value="http://my-splunk:8088/services/collector/event"/>
    <parameter name="splunk_hec_token" value="my-token-from-splunk"/>
    <parameter name="splunk_index" value="robot_telemetry"/>
    <parameter name="session_name" value="so101_simulation"/>
    <parameter name="robot_port" value="/dev/ttyACM0"/>
    <parameter name="robot_id" value="follower_arm"/>
    <parameter name="camera_index" value="2"/>
    <parameter name="fps" value="30.0"/>
  </node>
</launch>
```

#### Plugging in Different LeRobot Models

The bridge is model-agnostic — it forwards whatever LeRobot policy you're running. To test different models:

1. **ACT (default, fastest)**: ```bash
   lerobot-train --policy.type=act --policy.device=cuda
   ```

2. **SmolVLA (language-conditioned, multi-task)**:
   ```bash
   lerobot-train --policy.type=smolvla \
     --policy.freeze_vision_encoder=false \
     --policy.train_expert_only=false
   ```

3. **GR00T (NVIDIA's VLA)**:
   ```bash
   # Use the policy_server from so101-ros-physical-ai
   ros2 run policy_server policy_server --ros-args -p repo_id:="gr00t/so101"
   ```

4. **Custom policy**: Implement your own `lerobot_policy_<name>` package and register it:
   ```bash
   pip install lerobot_robot_<name>
   lerobot-record --robot.type=<robot_name> --dataset.repo_id=${HF_USER}/my-dataset
   ```

The bridge will automatically forward telemetry from whatever policy is active — no code changes needed.

#### Adding Custom System Metrics

The bridge currently collects CPU/RAM via `psutil`. To add GPU/jtop metrics (same as the original `lerobot_splunk.py`):

1. Install `jetson-stats`: ```pip install jetson-stats```
2. The `_collect_and_send_stats()` method can be extended to import `jtop` similarly to the original script
3. GPU metrics will appear in Splunk as part of the `system_stats` event, with fields like `gpu_util_percent`, `gpu_mem_used_mb`, etc.

### Example: Full Simulation + Inference Pipeline

```bash
# 1. Source ROS2
source /opt/ros/jazzy/setup.bash

# 2. Start the telemetry bridge
ros2 run lerobot_splunk_bridge ros2_splunk_bridge \
  --ros-args -p session_name:="so101_gr00t_test" \
  --ros-args -p splunk_hec_url:="http://192.168.128.224:8088/services/collector/event" \
  --ros-args -p splunk_hec_token:="<TOKEN>"

# 3. Launch SO-101 in simulation with Gazebo
ros2 launch so101_bringup simulator.launch.py hardware_type:=mock use_rviz:=false

# 4. Run GR00T inference on the simulated SO-101
ros2 launch so101_bringup inference.launch.py \
  use_inference:=true \
  repo_id:="legalaspro/act-so101-pick-place-cube-30hz-v1" \
  use_rerun:=true

# 5. Monitor in Splunk:
# - Index: robot_telemetry (or your custom index)
# - Sourcetype: lerobot:telemetry
# - Search for: event_type=robot_step OR event_type=system_stats
# - View joint violations, GPU utilization, policy FPS in real-time
```

### Splunk Dashboard Queries

After running the bridge, you can create these Splunk queries:

**Joint positions over time:**
```spl
index=lerobot_telemetry sourcetype=lerobot:telemetry event_type=robot_step
| table _time episode step shoulder_pan shoulder_lift elbow_flex wrist_flex wrist_roll gripper
| sort -_time
```

**Policy FPS & latency:**
```spl
index=lerobot_telemetry sourcetype=lerobot:telemetry event_type=robot_step
| stats avg(policy_fps) as avg_fps avg(inference_latency_ms) as avg_latency by episode
| sort -avg_fps
```

**System resource utilization:**
```spl
index=lerobot_telemetry sourcetype=lerobot:telemetry event_type=system_stats
| stats avg(cpu_percent) as avg_cpu p95(gpu_util_percent) as gpu_p95 by _time
| timechart span=30s avg_cpu gpu_p95
```

**Joint violations detection:**
```spl
index=lerobot_telemetry sourcetype=lerobot:telemetry event_type=robot_step
| mvexpand joint_violations
| table _time episode step motor position min max
| where isnotnull(motor)
```

## Citation

If you use LeRobot in your project, please cite the GitHub repository to acknowledge the ongoing development and contributors:

```bibtex
@misc{cadene2024lerobot,
    author = {Cadene, Remi and Alibert, Simon and Soare, Alexander and Gallouedec, Quentin and Zouitine, Adil and Palma, Steven and Kooijmans, Pepijn and Aractingi, Michel and Shukor, Mustafa and Aubakirova, Dana and Russi, Martino and Capuano, Francesco and Pascal, Caroline and Choghari, Jade and Meftah, Khalil and Ellerbach, Maxime and Moss, Jess and Wolf, Thomas},
    title = {LeRobot: State-of-the-art Machine Learning for Real-World Robotics in Pytorch},
    howpublished = "\url{https://github.com/huggingface/lerobot}",
    year = {2024}
}
```

If you are referencing our research or the academic paper, please also cite our ICLR publication:

<details>
<summary><b>ICLR 2026 Paper</b></summary>

```bibtex
@inproceedings{cadenelerobot,
  title={LeRobot: An Open-Source Library for End-to-End Robot Learning},
  author={Cadene, Remi and Alibert, Simon and Capuano, Francesco and Aractingi, Michel and Zouitine, Adil and Kooijmans, Pepijn and Choghari, Jade and Russi, Martino and Pascal, Caroline and Palma, Steven and Shukor, Mustafa and Moss, Jess and Soare, Alexander and Aubakirova, Dana and Lhoest, Quentin and Gallou\'edec, Quentin and Wolf, Thomas},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://arxiv.org/abs/2602.22818}
}
```

</details>

## Contribute

We welcome contributions from everyone in the community! To get started, please read our [CONTRIBUTING.md](https://github.com/huggingface/lerobot/blob/main/CONTRIBUTING.md) guide. Whether you're adding a new feature, improving documentation, or fixing a bug, your help and feedback are invaluable. We're incredibly excited about the future of open-source robotics and can't wait to work with you on what's next—thank you for your support!

<p align="center">
  <img alt="SO101 Video" src="./media/readme/so100_video.webp" width="640px">
</p>

<div align="center">
<sub>Built by the <a href="https://huggingface.co/lerobot">LeRobot</a> team at <a href="https://huggingface.co">Hugging Face</a> with ❤️</sub>
</div>
