# SO101 Gazebo Simulation - Quick Start Guide

## Pre-Flight Checklist
- [ ] ROS2 workspace cloned: `~/ros2_ws/src/so101-ros-physical-ai`
- [ ] Gazebo Harmonic installed (compatible with ROS2 Jazzy)
- [ ] Feetech servos calibrated (if testing real hardware)
- [ ] USB-Camera connected (optional, for vision training)

## Step 1: Build Workspace
```bash
# Source environment
source ~/ros2_ws/install/setup.bash

# Build SO101 packages
colcon build --symlink-install --packages-select so101_bringup so101_description so101_moveit_config
```

## Step 2: Start Simulation
```bash
# Basic simulation (no GUI)
ros2 launch so101_bringup simulator.launch.py hardware_type:=mock

# With RViz visualization
ros2 launch so101_bringup simulator.launch.py hardware_type:=mock use_rviz:=true

# With Rerun (better visualization)
export SO101_RERUN_ENV_DIR=/home/vlad/.openclaw/workspace/so101-ros-physical-ai
ros2 launch so101_bringup simulator.launch.py hardware_type:=mock use_rerun:=true
```

## Step 3: Control the Arm
```bash
# Check joint states
ros2 topic echo /so101_follower/joint_states

# Position control (one joint)
ros2 topic pub /so101_follower/joint_commands std_msgs/msg/Float64MultiArray '{data: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]}' --rate 10

# Multi-joint trajectory
ros2 topic pub /so101_follower/joint_commands std_msgs/msg/Float64MultiArray '{data: [0.5, -0.5, 1.0, 0.5, -0.5, 0.0]}' --rate 10
```

## Step 4: Prepare for Real Hardware
```bash
# Sim to real transfer ready
# When you have SO101 hardware:
ros2 launch so101_bringup simulator.launch.py hardware_type:=real
# Change hardware_type:=mock to hardware_type:=real
```

## Simulation → Real Transfer
See `docs/sim_to_real_transfer.md` for detailed topic mappings.

## Isaac Sim Cleanup (SO101)
**Not applicable** - Isaac Sim cleanup was requested for LeRobot workspace only.

## LeRobot Integration
```bash
# Export SO101 simulation to LeRobot format
pixi run -e lerobot convert -- \
    --input-dir /path/to/episodes \
    --repo-id local/so101_sim_vla
```

## Key Topics to Monitor
- `/so101_follower/joint_states` - Joint positions
- `/so101_follower/joint_commands` - Position setpoints
- `/camera/top/image_raw` - RGB image
- `/camera/top/camera_info` - Camera parameters
- `/camera/top/depth/image_raw` - Depth image

## Quick Commands
```bash
# Teleop via keyboard
ros2 run so101_kinematics viser

# Record simulation episodes
ros2 bag record /joint_states /camera/top/image_raw -o bag/sim_$(date +%Y%m%d)

# Export to LeRobot format
pixi run -e lerobot convert -- --repo-id local/so101_sim_episodes

# Test MoveIt planning
ros2 launch so101_moveit demo.launch.py
```

## Notes
- Simulation uses mock hardware by default
- Change `hardware_type:=mock` to `hardware_type:=real` for real hardware
- Calibration required before real hardware use (see `docs/hardware.md`)
- MoveIt2 configured for 5-DOF trajectory planning
- SmolVLA/ACT policies supported via LeRobot integration

## Power Requirements (Real Hardware)
1. **Servo motors**: Feetech STS3215 (5x base servos + 1x gripper)
2. **USB devices**: `/dev/so101_leader`, `/dev/so101_follower`
3. **Camera**: D435/D405 USB 3.0
4. **Calibration**: One-time EEPROM write before use

## Hardware Setup
```bash
# Step 1: Motor setup (write EEPROM)
so101_calibrate --mode=setup

# Step 2: Joint calibration
so101_calibrate --mode=joint

# Step 3: Create udev rules
sudo cp /home/vlad/.openclaw/workspace/so101-ros-physical-ai/scripts/99-so101.rules /etc/udev/rules.d/
sudo udevadm control --reload

# Step 4: Verify devices
ls -la /dev/so101_*
```
