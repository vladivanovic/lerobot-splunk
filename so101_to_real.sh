#!/bin/bash
# SO101 Simulation → Real Hardware Transfer
# Follow this sequence to deploy simulation-trained policies to real SO101

set -e

echo "=== SO101 Simulation-to-Real Transfer ==="
echo ""

# Step 1: Build workspace
echo "Step 1: Building workspace..."
cd /home/vlad/ros2_ws
colcon build --symlink-install --packages-select so101_bringup so101_description so101_moveit_config feetech_ros2_driver
source install/setup.bash

# Step 2: Check device nodes
echo "Step 2: Verifying device nodes..."
ls -la /dev/so101_leader /dev/so101_follower 2>/dev/null || echo "Device nodes not found - see calibration docs"

# Step 3: Test simulation first
echo "Step 3: Validate Gazebo simulation..."
ros2 launch so101_bringup simulator.launch.py hardware_type:=mock use_rviz:=true &
SIM_PID=$!

# Step 4: Record simulation episodes
echo "Step 4: Recording simulation episodes..."
ros2 bag record /joint_states /camera/top/image_raw /camera/top/camera_info -o /home/vlad/lerobot-splunk/bags/sim_episodes_$$_$(date +%Y%m%d)
sleep 5

# Step 5: Export to LeRobot format
echo "Step 5: Converting to LeRobot format..."
# Requires Pixi environment (optional - you can run manually)
# cd /home/vlad/ros2_ws/src/so101-ros-physical-ai
# pixi run -e lerobot convert -- --repo-id local/so101_sim_vla

# Step 6: Teleoperate to collect real data
echo "Step 6: Teleoperate real hardware (when ready)..."
echo "Command: ros2 launch so101_bringup teleop.launch.py"

# Step 7: Train or infer policy
echo ""
echo "Step 7: Deploy trained policy..."
echo "Command: ros2 launch so101_bringup inference.launch.py hardware_type:=real"
echo "         pipi run -e lerobot infer -- --repo-id:='your-trained-repo'"

# Cleanup simulation
echo ""
echo "Cleaning up simulation..."
kill $SIM_PID 2>/dev/null || true

echo "Done. See docs/sim_to_real_transfer.md for full protocol."
