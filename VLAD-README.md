# Create isolated environment — avoids conflicts with system Python
conda create -n lerobot_gpu python=3.10 -y
conda activate lerobot_gpu

# Check your JetPack version first
sudo apt-cache show nvidia-jetpack | grep Version

# Download the correct PyTorch wheel for your JetPack version from:
# https://developer.download.nvidia.com/compute/redist/jp/

# Example install pattern (verify exact URL for your JetPack version):
pip install torch-*.whl torchvision-*.whl

cd ~
git clone https://github.com/huggingface/lerobot.git
cd lerobot

# Install with feetech motor support (SO101 uses Feetech servos)
pip install -e ".[feetech]"

# Verify install
python3 -c "import lerobot; print(lerobot.__version__)"

sudo pip3 install jetson-stats
sudo systemctl enable jtop.service
sudo systemctl start jtop.service

# Also install inside your conda env
conda activate lerobot_gpu
pip install jetson-stats

sudo usermod -aG dialout $USER
# Log out and back in for group change to take effect

# Or temporarily:
sudo chmod 666 /dev/ttyACM0

# List available cameras
python3 -c "
from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
print(OpenCVCamera.find_cameras())
"

# Or manually check devices
ls /dev/video*
v4l2-ctl --list-devices

python3 -c "
import cv2
cap = cv2.VideoCapture(2)  # adjust index
ret, frame = cap.read()
print('Camera OK' if ret else 'Camera FAILED', frame.shape if ret else '')
cap.release()
"

lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=follower_arm \
  --robot.cameras="{ front: {type: opencv, index_or_path: 2, width: 640, height: 360, fps: 30, fourcc: MJPG}}" \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=leader_arm \
  --display_data=true \
  --dataset.repo_id=YOUR_HF_USERNAME/lego-block-front-only \
  --dataset.single_task="Put lego brick into the plate box" \
  --dataset.num_episodes=50 \
  --dataset.episode_time_s=15 \
  --dataset.reset_time_s=15

  
# RECORDING ON THIS RIG: use record_dataset.py — it pins cameras to the
# camera_map by-id roles at 640x480 and derives the Cosmos3 640x360
# crop-contract copy (--crop-contract, the exact crop inference applies).
# The calibration id is 'vlad-lerobot' (NOT follower_arm — connect() then
# blocks on a missing calibration file).

# Check episode count and stats
python3 -c "
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset('YOUR_HF_USERNAME/lego-block-front-only')
print(f'Episodes: {ds.num_episodes}')
print(f'Total frames: {len(ds)}')
print(f'Features: {list(ds.features.keys())}')
"

huggingface-cli login  # one-time auth

# push_to_hub defaults to true in lerobot-record, but if you disabled it:
python3 -c "
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset('YOUR_HF_USERNAME/lego-block-front-only')
ds.push_to_hub()
"

lerobot-train \
  --dataset.repo_id=YOUR_HF_USERNAME/lego-block-front-only \
  --policy.type=act \
  --policy.device=cuda \
  --output_dir=outputs/train/lego-block-front-only \
  --job_name=lego-block-front-only \
  --steps=120000 \
  --batch_size=2 \
  --save_freq=10000 \
  --eval_freq=20000 \
  --wandb.enable=false

  # If wandb is enabled
# Visit https://wandb.ai/your-project

# Otherwise check logs directly
tail -f outputs/train/lego-block-front-only/train.log


lerobot-train \
  --config_path=outputs/train/lego-block-front-only/checkpoints/last/pretrained_model/train_config.json \
  --resume=true

lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=follower_arm \
  --robot.cameras="{ front: {type: opencv, index_or_path: 2, width: 640, height: 360, fps: 30, fourcc: MJPG}}" \
  --display_data=false \
  --dataset.repo_id=YOUR_HF_USERNAME/eval_lego-block-front-only \
  --dataset.single_task="Put lego brick into the plate box" \
  --dataset.num_episodes=5 \
  --dataset.episode_time_s=15 \
  --dataset.reset_time_s=15 \
  --policy.path=outputs/train/lego-block-front-only/checkpoints/last/pretrained_model

python3 LeRobot-to-Splunk.py


# ═══════════════════════════════════════════════════════════════════
# WHICH SCRIPT DO I RUN? (trained activities pick the runtime by policy)
# ═══════════════════════════════════════════════════════════════════
# Cosmos3-Edge checkpoint (trained activities, wave, teleop) — lerobot07 env:
#   env -u PYTHONPATH SPLUNK_HEC_TOKEN=<token> \
#     /home/vlad/venvs/lerobot07/bin/python agent_runtime_cosmos.py \
#     --policy-path <cosmos3_edge ckpt> [--warmup] \
#     [--enable-chunk-exec --exec-chunks N]   # flags: see Cosmos section below
# GR00T N1.7 checkpoint (trained activities) — OLD conda env (0.6.1):
#   env -u PYTHONPATH SPLUNK_HEC_TOKEN=<token> \
#     /home/vlad/miniconda3/envs/lerobot/bin/python agent_runtime.py \
#     --policy-path <gr00t ckpt>
#   agent_runtime.py is the frozen GR00T sibling: no chunk execution, no
#   teleop; zero-shot GR00T cannot drive the arm (needs a fine-tune first).
# No policy at all (scripted wave + hand teleop only): agent_runtime_cosmos.py
# with NO --policy-path, in the lerobot07 env.

# ── Cosmos3-Edge runtime (agent_runtime_cosmos.py) — once the downloads land ──
# Sibling of agent_runtime.py (GR00T): same audio -> router -> arm + Splunk
# telemetry, with a Cosmos3-Edge policy backend instead. Routing + checkpoint
# load fixes are in (commit b230b980).

# Prereqs:
# 1. A LeRobot-format checkpoint of type cosmos3_edge ON the AGX Orin.
#    The official lerobot/Cosmos3-Edge base is the one the script loads —
#    PROVEN on the Orin 2026-12-01 (1188/1188 tensors, action head included,
#    valid 6-dim actions). Its actions are UNTRAINED for SO-101 until
#    fine-tuned on SO-101 data: telemetry/dry-run + small-budget chunk-exec
#    only. NOT the local Cosmos3-Edge-Policy-SO101-init copy — different
#    lineage (type 'cosmos3', cosmos-framework schema), it does not load
#    through LeRobot at all. NOT the raw nvidia/Cosmos3-Edge weights
#    (not LeRobot format) and NOT the DROID policy.
# 2. LeRobot >= 0.7.0 in the env. cosmos3_edge only registers there; on
#    0.6.x PreTrainedConfig dies with "unknown type". Upgrade the checkout,
#    reinstall (pip install -e ".[feetech]"), expect the transformers pin
#    to move with it. Our fork's changes are all root-level files, so the
#    upgrade replays cleanly.
# 3. git pull  (agent_runtime_cosmos.py + fixes)

# Verify the upgrade + checkpoint before running anything:
python3 -c "from lerobot.policies.factory import get_policy_class; print(get_policy_class('cosmos3_edge'))"
python3 -c "from lerobot.configs.policies import PreTrainedConfig; c = PreTrainedConfig.from_pretrained('<ckpt>'); print(c.type)"
# second command must print: cosmos3_edge

# Smoke test 1 — scripted path only, no policy load, arm never moves:
env -u PYTHONPATH SPLUNK_HEC_TOKEN=<token> \
  /home/vlad/venvs/lerobot07/bin/python agent_runtime_cosmos.py \
  --dry-run --test-instruction "wave"

# Smoke test 2 — policy load + one inference chunk, still no arm movement
# (dry-run). Cameras DO open, by-id roles from camera_map.json; a camera
# delivering near-pure-black frames FAILS LOUDLY at open (open_camera
# guard — catches dead sensors AND accidentally-covered lenses; a merely
# dark scene usually stays above the ~1/255 threshold).
# Expect: [cosmos] camera OK lines, no ValueError, and a policy_step event
# in Splunk with backend=cosmos3_edge and a real inference latency.
env -u PYTHONPATH SPLUNK_HEC_TOKEN=<token> \
  /home/vlad/venvs/lerobot07/bin/python agent_runtime_cosmos.py \
  --dry-run --policy-path <ckpt> \
  --test-instruction "Put lego brick into the plate box"

# Live run — drop --dry-run. Arm connects and moves to the look-up pose;
# "wave" (voice or --test-instruction) runs the scripted choreography.
# --events-endpoint mirrors every TelemetryEvent to the camera page (WS).
env -u PYTHONPATH SPLUNK_HEC_TOKEN=<token> \
  /home/vlad/venvs/lerobot07/bin/python agent_runtime_cosmos.py \
  --policy-path <ckpt> --events-endpoint http://127.0.0.1:8765/event

# CHUNK EXECUTION (wired): the learned backend can now drive the arm.
#   --enable-chunk-exec   policy actions actually move the arm (default OFF
#                         = telemetry-only); keep --exec-chunks small (1-4)
#                         on first live runs, watch Splunk robot_step.
#   stop / freeze / halt  cancels mid-execution (voice, polled from the
#                         audio thread); home / rest also returns to pose.
#   --exec-chunks N       steps executed per chunk before re-observing.
#   --max-step-delta 25   safety guard (default 25 .pos units): a step whose
#                         commanded pose jumps any joint further than this
#                         from its current state is NOT sent; execution
#                         halts and the violation lands in Splunk
#                         (policy_step.robot.joint_violations).
#   --warmup              load the checkpoint + one throwaway inference at
#                         startup (pays the ~36s JIT cost up front; action
#                         discarded, policy queue reset). Add
#                         --warmup-task "<the real task>" to warm with the
#                         instruction you plan to run — a NEW task string
#                         appears to re-pay ~30s of JIT on first use
#                         (on-rig observation 2026-12-02; steady state
#                         after warmup measured ~1.2s/step).

# ── Tooling (lerobot07 env, repo root) ──────────────────────────────
#   rig_check.py          one-page rig readiness: LeRobot >= 0.7 +
#                         cosmos3_edge registered, camera_map roles resolve
#                         (--with-cameras also opens them), checkpoint type
#                         (--policy-path), HEC health, rig-state tests.
#   validate_dataset.py   dataset contract pre-flight BEFORE training:
#                         camera keys, crop feasibility, action/state dims,
#                         episode stats, sample-frame PNGs to eyeball.
#                         The old lego dataset should FAIL this — on purpose.
#   eval_checkpoint.py    offline sanity eval BETWEEN training and the arm:
#                         replays recorded episodes through a checkpoint
#                         (open-loop) and reports per-joint action RMSE.
#                         Compare checkpoints on the same episodes; the
#                         untrained base is the baseline.

# ── HAND TELEOP (hand_source.py + teleop_mode.py + hand_tracker.py) ──
# Voice keyword "follow my hand" (also: follow me / teleop / hand control /
# mirror my hand / track my hand) switches the COSMOS runtime into
# hand-following mode. Design after Jordaine777/so101-leap-teleop:
# relative "clutch" control — the wrist copies hand MOVEMENT from an
# anchor (never jumps to the hand); 3-joint IK places the wrist, hand
# pitch/roll drive wrist_flex/wrist_roll, pinch drives the gripper.
#   fist            toggles pause (arm freezes; gripper keeps its last
#                   command — it never drops a held object on pause,
#                   hand-loss, or mode exit)
#   hand lost       arm freezes until the hand reappears (re-anchors)
#   stop / sleep    ends the mode -> rest pose, gripper position preserved
# Entry sequence: wake first ('hey max' -> look-up pose lift -75 /
# elbow 45 / wrist_flex +15, YuNet face-find on the WRIST camera —
# the top BRIO looks down at the table and never sees a face), then
# bare commands for 20s ('wave', 'follow my hand', 'sleep'). Teleop
# entry skips face-find when already awake. Verified live 2027-01-02. Telemetry: policy_step events
# with backend=hand_teleop. NOTE (decided 2026-12-02): teleop is an
# application feature only — it is NOT used to record training datasets.
#
# Everything runs on the AGX Orin (arm, cameras, runtime, tracker).
# The tracker is a separate process — so the landmark engine can be
# swapped (MediaPipe now, TensorRT later) without touching the
# runtime — streaming HandState JSON over UDP (port 8791, loopback):
#   # MediaPipe: hand_tracker.py uses the current Tasks API
#   # (HandLandmarker, VIDEO mode) — no more 0.10.18 legacy pin.
#   # It needs the model bundle once:
#   #   ~/venvs/handtrack/bin/python hand_tracker.py --download-model \
#   #     --send-to 127.0.0.1   # fetches models/hand_landmarker.task
#   # Keep it in its OWN venv (~/venvs/handtrack) for now: whether
#   # current mediapipe still forces numpy<2 (which would break
#   # lerobot07) is unverified on the rig — check with a dry-run pip
#   # install before ever merging the envs.
#   #   /home/vlad/venvs/lerobot07/bin/python -m venv ~/venvs/handtrack
#   #   ~/venvs/handtrack/bin/pip install mediapipe opencv-python-headless
#   # terminal 1 (MediaPipe landmarks; --camera takes role names from
#   # camera_map.json, default wrist; --camera top = BRIO):
#   ~/venvs/handtrack/bin/python hand_tracker.py --send-to 127.0.0.1
#   # NOTE: BRIO top view is occluded by the arm; wrist tracking is a
#   # feedback loop. A third fixed side camera is the right geometry
#   # (parked 2027-01-02, spare Webex cam + powered hub). Start the
#   # tracker AFTER wake or it blocks face-find's wrist camera.
#   # ...or no camera/models — stream the scripted hand instead:
#   ~/venvs/handtrack/bin/python hand_tracker.py --simulate --send-to 127.0.0.1
#   # terminal 2: just run the runtime (default --hand-source udp):
#   /home/vlad/venvs/lerobot07/bin/python agent_runtime_cosmos.py
#   # full no-hardware rehearsal (one process, scripted hand):
#   /home/vlad/venvs/lerobot07/bin/python agent_runtime_cosmos.py \
#     --hand-source sim --dry-run --test-instruction "follow my hand"
# Runtime flags: --hand-source udp|sim, --hand-udp-port 8791,
# --teleop-rate-hz 30, --teleop-scale 0.5.
# Live teleop verified 2027-01-02 (udp + real hand). Sim remains the
# no-hardware rehearsal. Gripper empty, hand near the power.
#
# ON-RIG CALIBRATION (teleop_mode.py header — tune once, on hardware,
# same ritual as a SIGN/OFFSET table): POS_PER_RAD (.pos per radian;
# default 100/pi), JOINT_SIGNS (URDF vs LeRobot direction), AXIS_MAP
# (hand axis -> robot axis; flip an entry if a direction feels
# mirrored). FK/IK geometry is the official so101_new_calib.urdf chain;
# FK assumes .pos 0 == URDF zero (the new-calib design intent) — verify
# against a known pose. Off-rig logic tests: tests/test_teleop_mode.py
# (17 tests: landmark geometry, FK/IK round-trips, clutch/pause/lock).

# ═══════════════════════════════════════════════════════════════════
# REBUILD RECIPE (pinned, proven on the AGX — checked 2026-12-21)
# ═══════════════════════════════════════════════════════════════════
# Base: JetPack 7.2.2 / L4T R39.2.2, system torch 2.14.1+cu132.
# NEVER pip-install torch into a venv; always --system-site-packages.
# Do NOT rebuild from this repo's pyproject.toml — it is the fork base
# (0.6.2-era pins); the working env is PyPI lerobot in a venv.
#
# 1) Runtime env (lerobot07) — proven set:
#   python3 -m venv --system-site-packages ~/venvs/lerobot07
#   ~/venvs/lerobot07/bin/pip install "lerobot[feetech]==0.7.0" \
#       "transformers==5.22.2" "datasets==5.2.0" "pandas==3.1.2" \
#       "av==15.1.0" "numpy==2.2.6"
#   (numpy pin is load-bearing. lerobot 0.7.1 is out — Trackio logging
#   ON by default, Reachy2 dropped; if you take it, disable Trackio
#   and re-run rig_check + the sim dry-run before trusting it.)
#
# 2) Hand tracker env (handtrack) — current mediapipe, Tasks API:
#   /home/vlad/venvs/lerobot07/bin/python -m venv ~/venvs/handtrack
#   ~/venvs/handtrack/bin/pip install mediapipe opencv-python-headless
#   ~/venvs/handtrack/bin/python hand_tracker.py --download-model \
#       --send-to 127.0.0.1
#
# 3) Verify before moving the arm:
#   ~/venvs/lerobot07/bin/python rig_check.py --with-cameras
#   ~/venvs/lerobot07/bin/python agent_runtime_cosmos.py \
#       --hand-source sim --dry-run --test-instruction "follow my hand"
#   python3 tests/test_teleop_mode.py
#
# No vLLM anywhere in this stack (old venv torched; Cosmos and Molmo
# both run plain transformers). GR00T stays in the old conda env.

# ═══════════════════════════════════════════════════════════════════
# SERVICES (systemd --user; units in deploy/, installed via systemctl link)
# ═══════════════════════════════════════════════════════════════════
#   lerobot-camera-page    enabled at boot; passive page :8765 (token-free,
#                          cameras open lazily + idle-release after 10 s).
#   lerobot-runtime-cosmos installed but NOT auto-enabled (it moves the arm).
#     cp deploy/lerobot.env.example deploy/lerobot.env  # gitignored, fill token
#     systemctl --user start lerobot-runtime-cosmos
# Token lives ONLY in that env file / the shell environment.

# ═══════════════════════════════════════════════════════════════════
# POLICY TRAINING — exact commands (GR00T N1.7 + Cosmos3-Edge, 2026-12-01)
# ═══════════════════════════════════════════════════════════════════
# BEFORE EITHER RUN:
# 1. Camera capability — MEASURED 2026-12-01 (v4l2-ctl + real OpenCV captures):
#      top   = Logicool BRIO      -> /dev/video0 (RGB). 640x360 MJPG@30 OK,
#                                   640x480 MJPG@30 OK.  [video2 = same BRIO's
#                                   IR node: GREY 340x340 only — never use]
#      wrist = Arducam USB cam (Sonix/Microdia bridge chip 0c45:6366, serial
#              SN0001) -> /dev/video4. 640x480 MJPG@30 OK. NO 640x360 mode —
#              the driver SILENTLY falls back to 640x480 (no error); the
#              runtime detects this and center-crops to 640x360 automatically.
#      /dev/video0-3 = BRIO nodes, video4-5 = wrist. Enumeration CHANGED
#      (wrist used to be video0, top video2) and RESHUFFLES on every
#      reboot/re-plug — indices are never stored anywhere:
#      camera_map.json pins roles ("top"/"wrist") to /dev/v4l/by-id symlinks
#      (device-serial-pinned; stable across reboots AND port moves).
#      agent_runtime_cosmos.py resolves --camera-top/--camera-wrist through
#      it (defaults "top"/"wrist"; also accepts an int index or /dev path).
#      Hardware change: v4l2-ctl --list-devices, then edit camera_map.json.
#      NOTE: agent_runtime.py (GR00T runtime) is MIGRATED too: it takes
#      --camera-up/--camera-wrist role keys (defaults "up"/"wrist") resolved
#      through camera_map.json, opens via camera_utils.open_camera
#      (probe + crop + black-stream guard) at the GR00T 640x480 contract.
#      Contract per checkpoint:
#      Cosmos3 SO101      : keys 'top' + 'wrist' @ 640x360 — wrist cam can't
#                           do 640x360 natively. Record 640x480 and CENTER-CROP
#                           to 640x360 (keeps aspect; squashing 4:3->16:9 would
#                           poison the input distribution), or swap the wrist
#                           cam for one with 16:9 modes.
#      GR00T N1.7         : ALL cameras at ONE size 640x480 — SUPPORTED as-is
#                           (pass --camera-top 0 --camera-wrist 4).
#    The old lego-block-2cam-2 data (up/front/wrist, discontinued front cam)
#    matches NEITHER contract — do not reuse it for these trainings.
# 2. Datasets: /home/vlad/datasets/<name>. Models: /home/vlad/models/.
# 3. Smoke every command with --steps=3 first; read the log, then scale.
# 4. ALWAYS the systemd-run wrapper — the Hermes worker cgroup OOM-kills
#    training at ~4 GB (exit 137, silent, empty log).

# ── GR00T N1.7 (LoRA; validated end-to-end on this Orin) ─────────────
# env: miniconda3/envs/lerobot (lerobot 0.6.1 — the validated recipe env).
# The gated-tokenizer mirror (nvidia/Cosmos-Reason2-2B) is already in the HF
# cache; HF_HUB_OFFLINE=1 is required or it 403s on the gated repo.
# Measured: 0.6 s/step, 15.7 GB RSS @ LoRA r=32, batch 1, one 640x480 camera.
# Full fine-tune (drop the --peft.* flags) = different memory regime → rent.

cd /home/vlad/lerobot-splunk && systemd-run --user --scope -p MemoryMax=48G \
  env -u PYTHONPATH HF_HUB_OFFLINE=1 \
  /home/vlad/miniconda3/envs/lerobot/bin/lerobot-train \
  --policy.type=groot \
  --policy.base_model_path=/home/vlad/models/models--nvidia--GR00T-N1.7-3B/snapshots/2fc962b973bccdd5d8ce4f67cc63b264d6886495 \
  --policy.pretrained_path=/home/vlad/models/models--nvidia--GR00T-N1.7-3B/snapshots/2fc962b973bccdd5d8ce4f67cc63b264d6886495 \
  --policy.embodiment_tag=new_embodiment \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --peft.method_type=LORA --peft.r=32 \
  --peft.target_modules='["q_proj","k_proj","v_proj","o_proj"]' \
  --dataset.repo_id=<repo_id> --dataset.root=/home/vlad/datasets/<dataset_dir> \
  --batch_size=1 --steps=3 --save_freq=999 --log_freq=1 \
  --output_dir=outputs/train/gr00t-<name> --wandb.enable=false \
  > /home/vlad/.hermes/cache/scratch/gr00t-<name>.log 2>&1

# → adapter-only ckpt (~85 MB) at outputs/train/gr00t-<name>/checkpoints/<step>/pretrained_model/
# Monitor: tail -f /home/vlad/.hermes/cache/scratch/gr00t-<name>.log
# (always redirect to a file — piping through tail swallows output if killed)
# Log reading: updt_s is the real throughput (step 1 includes JIT warmup);
# empty log + exit 137 = cgroup kill, check syslog oom_memcg.

# ── Cosmos3-Edge → SO-101 (fine-tune the official lerobot base) ──────
# env: /home/vlad/venvs/lerobot07 — the ONLY env with cosmos3_edge registered
# (miniconda3/envs/lerobot is 0.6.1, groot only).
# CORRECTED 2026-12-02: the fine-tune base is the official
# lerobot/Cosmos3-Edge (type cosmos3_edge). The local
# Cosmos3-Edge-Policy-SO101-init copy is a different lineage (type
# 'cosmos3', cosmos-framework schema — only 33/68 fields shared) and
# lerobot-train in this env cannot use it.
# Base config defaults: chunk_size=16, n_action_steps=16, action + state
# dim 6; SO101 contract cameras 'top'+'wrist' @ 640x360.
# Cost anchor: official full FT ≈ 47 GB @ batch 32 on an 80 GB GPU. On the
# 64 GB AGX: tiny batch + freeze_vision_encoder + gradient_checkpointing, or
# rent (HF Jobs) and copy the checkpoint back.
# NOT yet smoke-tested — run the steps=3 pass and read the log before a real run.

# pre-flight (must print: cosmos3_edge; a local snapshot path works too)
/home/vlad/venvs/lerobot07/bin/python -c "from lerobot.configs.policies import PreTrainedConfig; print(PreTrainedConfig.from_pretrained('lerobot/Cosmos3-Edge').type)"

cd /home/vlad/lerobot-splunk && systemd-run --user --scope -p MemoryMax=48G \
  env -u PYTHONPATH \
  /home/vlad/venvs/lerobot07/bin/lerobot-train \
  --policy.path=lerobot/Cosmos3-Edge \
  --dataset.repo_id=<repo_id> --dataset.root=/home/vlad/datasets/<dataset_dir> \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.freeze_vision_encoder=true \
  --policy.gradient_checkpointing=true \
  --batch_size=1 --steps=3 --save_freq=999 --log_freq=1 \
  --output_dir=outputs/train/cosmos3-<name> --wandb.enable=false \
  > /home/vlad/.hermes/cache/scratch/cosmos3-<name>.log 2>&1

# First run fetches the tokenizer processor from HF (geonmin-kim repo) — run
# online; add HF_HUB_OFFLINE=1 only after one successful cached run.
# --policy.path loads the stored config (camera keys/sizes, chunk 16); any
# --policy.* flag above overrides it.

