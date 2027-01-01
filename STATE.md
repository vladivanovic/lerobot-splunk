# STATE — LeRobot / SO-101
- Branch/commit: main 7847346c (see git log); lerobot 0.7.0 in ~/venvs/lerobot07 (do not rebuild from pyproject)
- Verified: rig_check 9/9 on-rig 2 Dec 2026; hand teleop built, MediaPipe Tasks migration verified on-rig 21 Dec (14.4 Hz, model bundle cached, E2E udp dry-run PASS)
- Blocked: hand-in-frame tracker sanity (needs Vlad at rig) + teleop calibration (POS_PER_RAD, JOINT_SIGNS, AXIS_MAP); no training datasets recorded; hand tracking will NOT record datasets
- Next: daylight hand test + calibration, then Cosmos 3 Edge runtime check
- Rig CONNECTED (re-verified 21 Dec): /dev/ttyACM0 present, all 6 Feetech IDs 1-6 PONG (read-only ping, no motion); calibration file so_follower/vlad-lerobot.json exists. Daylight hand test + calibration UNBLOCKED on hardware side
- Re-oriented 1 Jan 2027: lerobot 0.7.0 imports OK; checkpoints distinct - OFFICIAL base that loads in LeRobot: hub models--lerobot--Cosmos3-Edge (14G); models/Cosmos3-Edge-Policy-SO101-init (7.7G) is a different checkpoint, NOT the official base. ("rig NOT connected" from 1 Jan was stale — bus verified live 21 Dec)
