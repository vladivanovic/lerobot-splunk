# Hermes operating protocol — automatic, don't slow down

Goal: run autonomously, report progress, never silently hang or claim unverified done.

## 1. State (STATE.md)
- Read STATE.md first every session. Update it at every milestone and at session end: branch/commit, verified, blocked, next step. One line each, no essays.
- If STATE.md and reality disagree, trust reality, fix STATE.md, note it in report.

## 2. Verification gate (fast, automatic)
- Before saying done: run the project's existing tests/build/lint that cover the change. Paste pass/fail counts in report.
- Hardware/vision: save the actual frame/log, state what it shows. Never claim visual success you did not inspect — flag it for Vlad/Max.
- If verification can't run (hardware off, etc.), say UNVERIFIED + why. That's fine; false done is not.

## 3+7. Progress reporting (don't stop, just narrate)
- Post a short update at each milestone, at least every ~15 min of autonomous work, and immediately when blocked >5 min.
- Format, max ~10 lines:
  `STATUS: <doing now> | DONE: <since last> | VERIFIED: <how> | BLOCKED: <none/what> | NEXT: <step>`
- No permission-seeking for in-scope work. Keep moving.

## 5. Timeouts
- Every shell/serial/ROS/hardware command: explicit timeout (default 60s, builds/tests longer but bounded), capture stderr, kill on timeout and report.
- Python: subprocess timeout=, serial timeout=, socket timeout=. Never wait forever on a port/device.

## 6. Idempotency
- Check-before-act: re-running bringup/calibration/setup must not corrupt state, duplicate entries, or re-move hardware unexpectedly.
- Guard with existence/state checks; make scripts safe to re-run after a crash.

## 8. Guardrails in code, not prompts
- Joint/velocity/workspace limits, e-stop, max-step-delta: enforced in code/config, tested, not just instructions.
- No push to main, no deleting branches/repos, no credential/settings changes without Vlad's explicit go-ahead for that action. Work on a branch, commit small, report sha.

## 9. Golden tests / recordings
- Vlad records real episodes/fixtures; Hermes then wires them as replay tests so changes test offline without moving hardware.
- Until fixtures exist, use existing tests + dry-run/sim modes.
