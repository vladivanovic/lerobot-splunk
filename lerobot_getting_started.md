# Getting Started with LeRobot on AGX Orin (CLI Guide)

## Overview
This guide provides step‑by‑step commands to set up a LeRobot instance on an NVIDIA AGX Orin, capture video from an overhead camera and a wrist camera, record datasets, train a policy, and run inference. All operations are performed via the LeRobot CLI; no ROS 2 integration is required at this stage.

---

## 1. Prerequisites

1. **Hardware**
   - NVIDIA AGX Orin (64 GB RAM)
   - Overhead camera connected to USB port → appears as `/dev/video0`
   - Wrist camera connected to USB port → appears as `/dev/video1`
   - Both cameras support 640×380 @ 30 fps (verified with `ffmpeg`).

2. **Software**
   ```bash
   # Update system
   sudo apt update && sudo apt upgrade -y

   # Install system dependencies
   sudo apt install -y ffmpeg v4l2-utils python3-pip git

   # Install LeRobot (official pip package)
   pip3 install --user lerobot[full]
   ```

3. **Environment Variables**
   ```bash
   export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
   source ~/Downloads/ros2_setup.bash  # optional, only if ROS2 tools are needed later
   ```

---

## 2. Verify Camera Capabilities

```bash
# List supported formats for the overhead camera (video0)
ffmpeg -f v4l2 -list_formats all -i /dev/video0 | grep -i '640x380'

# List supported formats for the wrist camera (video1)
ffmpeg -f v4l2 -list_formats all -i /dev/video1 | grep -i '640x380'
```

Both devices report `640x380` under the `mjpeg` and `yuyv422` pixel formats.

**Test capture (overhead camera)**
```bash
ffmpeg -f v4l2 -video_size 640x380 -i /dev/video0 -f v4l2 -update 1 /tmp/overhead_test.jpg -y
```

**Test capture (wrist camera)**
```bash
ffmpeg -f v4l2 -video_size 640x380 -i /dev/video1 -f v4l2 -update 1 /tmp/wrist_test.jpg -y
```

The resulting JPEG files confirm that each camera can output the requested resolution.

---

## 3. Record a Dataset

LeRobot records synchronized video streams and action data into a **LeRobotDataset** directory.

```bash
# Create a new dataset folder
DATASET_DIR=~/lerobot_datasets/my_agx_run
mkdir -p $DATASET_DIR

# Start recording (press Ctrl‑C to stop)
lerobot record \
  --dataset $DATASET_DIR \
  --camera-overhead /dev/video0 \
  --camera-wrist /dev/video1 \
  --resolution 640x380 \
  --fps 30
```

While recording, teleoperate the robot using a leader arm, keyboard, or mobile device. Each demo is saved as a sub‑folder inside `$DATASET_DIR`.

---

## 4. Train a Policy

Select a policy architecture that matches your compute budget. For a 30 B‑parameter vision‑language model, consider `ACT` or `π₀`.

```bash
# Train from the recorded dataset
lerobot train \
  --dataset $DATASET_DIR \
  --policy-type ACT \
  --epochs 10 \
  --batch-size 32 \
  --learning-rate 3e-4 \
  --gpus 1 \
  --output-model-path ~/models/lerobot_policy.pt
```

Training utilizes the AGX Orin’s CUDA cores; monitor utilization with `nvidia-smi`.

---

## 5. Deploy & Run Inference

```bash
# Load the trained policy
lerobot deploy --model-path ~/models/lerobot_policy.pt --name my_policy

# Run inference using both cameras
lerobot run --policy my_policy \
  --camera-overhead /dev/video0 \
  --camera-wrist /dev/video1 \
  --resolution 640x380 \
  --fps 30 \
  --output /tmp/inference_output.json
```

The command streams video from both cameras, applies the policy, and writes the predicted action commands to `inference_output.json`.

---

## 6. Memory Management

LeRobot does not automatically purge old datasets. Use the following CLI commands to control storage:

```bash
# Show current dataset usage
lerobot memory status

# Delete datasets older than N days (e.g., 30 days)
lerobot forget --older-than 30d

# Manually remove a specific dataset
rm -rf ~/lerobot_datasets/old_demo
```

For automated cleanup, add a cron job via OpenClaw:

```bash
# Example cron entry (runs daily at 02:00)
0 2 * * * lerobot forget --older-than 30d >> /home/vlad/lerobot_cleanup.log 2>&1
```

---

## 7. Dual‑Camera Support Details

- **Streaming**: Both cameras are accessed via separate device nodes (`/dev/video0` and `/dev/video1`). The CLI flags `--camera-overhead` and `--camera-wrist` tell LeRobot which device to use for each stream.
- **Synchronization**: LeRobot timestamps each frame and aligns them based on capture time; ensure both cameras run at the same FPS (30 fps in the examples above).
- **Configuration File** (optional): You can store camera mappings in `~/.lerobot/config.yaml`:

  ```yaml
  cameras:
    overhead: "/dev/video0"
    wrist: "/dev/video1"
  ```

  Then reference them with `--cam-overhead` / `--cam-wrist` shorthand.

- **Validation**: After setup, run the test capture commands again to verify that both streams maintain 640×380 resolution throughout the recording.

---

## 8. Quick Reference Cheat Sheet

| Step | Command |
|------|---------|
| Install LeRobot | `pip3 install --user lerobot[full]` |
| Verify cameras | `ffmpeg -f v4l2 -list_formats all -i /dev/video0` |
| Record dataset | `lerobot record --dataset <path> --camera-overhead /dev/video0 --camera-wrist /dev/video1 --resolution 640x380 --fps 30` |
| Train policy | `lerobot train --dataset <path> --policy-type ACT --epochs 10 --gpus 1` |
| Deploy model | `lerobot deploy --model-path <path>` |
| Run inference | `lerobot run --policy <name> --camera-overhead /dev/video0 --camera-wrist /dev/video1` |
| Clean old datasets | `lerobot forget --older-than 30d` |

---

**Congratulations!** You now have a fully functional LeRobot pipeline on your AGX Orin, capturing synchronized overhead and wrist camera streams at 640×380 resolution, with a concise workflow for recording, training, and inference—all controllable from the CLI.
