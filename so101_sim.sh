#!/bin/bash
# SO101 Gazebo Simulation Startup
# NVIDIA AGX Orin (Control Unit)
# This script launches Gazebo Harmonic simulation for SO101 follower arm

set -e

ROS_DISTRO=jazzy
WS_ROOT=/home/vlad/ros2_ws
SO101_WS=/home/vlad/ros2_ws/src/so101-ros-physical-ai

# Source ROS2
source /opt/ros/$ROS_DISTRO/setup.bash

# Source workspace (symlink or compiled)
if [ -d "$WS_ROOT/build" ]; then
    source "$WS_ROOT/install/setup.bash"
fi

echo "==== SO101 Gazebo Simulation Starting ===="
echo "URDF: so101_description/urdf/so101.urdf.xacro (6-DOF + gripper)"
echo "Control: Forward controller (position-based)"
echo ""

# Launch simulator with RViz
ros2 launch so101_bringup simulator.launch.py \
    hardware_type:=mock \
    use_rviz:=true \
    use_rerun:=false \
    follower_usb_port:=/dev/null

echo ""
echo "Press Ctrl+C to stop simulation"
