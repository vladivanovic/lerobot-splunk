# STATE — LeRobot / SO-101
- Branch/commit: main (see git log); lerobot 0.7.0 in ~/venvs/lerobot07 (do not rebuild from pyproject)
- Verified: rig_check 9/9 on-rig 2 Dec 2026; hand teleop built, MediaPipe Tasks migration pushed 21 Dec
- Blocked: on-rig re-verify/calibration (POS_PER_RAD, JOINT_SIGNS, AXIS_MAP); no training datasets recorded; hand tracking will NOT record datasets
- Next: daylight hand test + calibration, then Cosmos 3 Edge runtime check
- Re-oriented 1 Jan 2027: lerobot 0.7.0 imports OK; checkpoints distinct - OFFICIAL base that loads in LeRobot: hub models--lerobot--Cosmos3-Edge (14G); models/Cosmos3-Edge-Policy-SO101-init (7.7G) is a different checkpoint, NOT the official base; rig NOT connected (no SO-101 serial on box) - daylight hand test + calibration blocked on hardware until rig plugged in
