# SO101 Gazebo → Real Simulation-to-Real Transfer

## Overview
SO101 simulator uses Feetech servo emulation in Gazebo with identical API to real hardware interface.

## Topic Mapping

| Topic | Type | Direction | Sim Source | Real Source |
|-------|------|-----------|------------|-------------|
| `/so101_follower/joint_states` | `sensor_msgs/JointState` | GZ → ROS | gz-ros2-control bridge | Feetech STS3215 |
| `/so101_follower/joint_commands` | `std_msgs/Float64MultiArray` | ROS → GZ | PD controller | Servo position setpoints |
| `/camera/top/image_raw` | `sensor_msgs/Image` | GZ → ROS | rgbd_camera | USB D435/D405 |
| `/camera/top/camera_info` | `sensor_msgs/CameraInfo` | GZ → ROS | sensor config | Camera intrinsic params |
| `/tf` | `tf2_msgs/TFMessage` | GZ → ROS | robot state publisher | Base → joints |
| `/clock` | `rosgraph_msgs/Clock` | GZ → ROS | simulation | Hardware |

## URDF Configuration
- **6-DOF joints**: Base + 5 articulated joints
- **Gripper**: Independent 7th joint (parallel gripper)
- **Meshes**: STL models loaded from `so101_description/meshes/`

## Simulation-Ready Features

- **Physics-based movement**: Gazebo Harmonic physics
- **Obstacle avoidance**: Simulated obstacles in workspace
- **Vision sensing**: RGBD camera with realistic depth noise
- **Gravity**: 9.81 m/s² (real-world gravity)

## Transfer Procedure

### 1. Build Simulation Environment
```bash
# Clone ROS2 repo
cd ~/ros2_ws/src
git clone https://github.com/legalaspro/so101-ros-physical-ai.git
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install

# Source workspace
source install/setup.bash
```

### 2. Start Gazebo Simulation
```bash
# Gazebo + RViz visualization
ros2 launch so101_bringup simulator.launch.py

# Controller: Forward (position-based control)
# Or trajectory controller (motion planning)
ros2 launch so101_moveit demo.launch.py
```

### 3. Record Simulation Episodes
```bash
# Record joint states + camera frames
ros2 bag record /joint_states /camera/top/image_raw /camera/top/camera_info -o bag/sim_episode

# Export to LeRobot format
ros2 bag to_lerobot bag/sim_episode --config ~/lerobot_vision_config.yaml --repo-id local/so101_sim_vla
```

### 4. Fine-Tune on Real Hardware
```bash
# Start real hardware with pre-trained policy
ros2 launch so101_bringup inference.launch.py hardware_type:=real

# Or teleop first to collect more data
ros2 launch so101_bringup teleop.launch.py
```

## Real Hardware Requirements

- **SO101 Follower Arm**: 6-DOF + gripper
- **Feetech STS3215 servos**: 6x servos (5 joints) + 1x gripper
- **USB camera**: D435 or D405 for RGBD sensing
- **ROS2 Jazzy**: Required for MoveIt2 + ros2_control integration

## Calibration Before Real Use
```bash
# Step 1: Motor setup (write servos to EEPROM)
so101_calibrate --mode=setup

# Step 2: Joint calibration
so101_calibrate --mode=joint

# Step 3: Create udev rules
sudo cp scripts/99-so101.rules /etc/udev/rules.d/
sudo udevadm control --reload

# Step 4: Verify device nodes exist
ls -la /dev/so101_leader /dev/so101_follower
```

## Simulation → Real Hooks

### Domain Randomization
Add noise to simulation to match real-world conditions:
- **Physics noise**: Random friction coefficients, restitution
- **Camera noise**: Add Gaussian blur to RGB, depth quantization noise
- **Actuator noise**: Random joint velocity limits, control delay

### Policy Transfer
1. **Train on sim only**: Fine-tune VLA with domain randomization
2. **Sim-to-real transfer**: Direct policy deployment
3. **Online adaptation**: Collect real episodes, retrain incrementally

## Documentation
- **URDF**: `so101_description/urdf/so101.urdf.xacro`
- **MoveIt config**: `so101_moveit_config/config/`
- **Controller**: `so101_moveit_config/config/so101_controller.yaml`
- **Calibration**: `so101_bringup/config/hardware/follower_joints.yaml`

## Quick Start
```bash
# 1. Sim + RViz
ros2 launch so101_bringup simulator.launch.py

# 2. Sim + Rerun
export SO101_RERUN_ENV_DIR=~/ros2_ws/src/so101-ros-physical-ai
ros2 launch so101_bringup simulator.launch.py use_rerun:=true

# 3. Record episode
ros2 bag record /joint_states /camera/top/image_raw -o bag/episode
```
