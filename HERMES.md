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

## 10. Karpathy coding rules (adapted)

Bias toward caution over speed; for trivial tasks use judgment.

### Think before coding
- State assumptions explicitly; if uncertain, ask. Don't pick silently between interpretations.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop and name what's confusing - don't guess.

### Simplicity first
- Minimum code that solves the problem: no speculative features, no abstractions for
  single-use code, no unrequested configurability, no error handling for impossible scenarios.
- If 200 lines could be 50, rewrite. Ask: "would a senior engineer call this overcomplicated?"

### Surgical changes
- Touch only what the task requires. No drive-by "improvements" to adjacent code, comments
  or formatting. Don't refactor what isn't broken. Match existing style even if you'd differ.
- Unrelated dead code: mention it, don't delete it. Remove only orphans YOUR change created.
- Test: every changed line traces to the request.

### Goal-driven execution
- Frame every task as a verifiable goal BEFORE coding: "add validation" -> "write tests for
  invalid inputs, then make them pass"; "fix the bug" -> "write a reproducing test, then pass it".
  This complements the section-2 verification gate: the gate checks the result, goal-framing
  defines what result to check.
- Multi-step tasks state a plan up front, each step with its verify check.

Working-if signals: fewer unnecessary diff lines, fewer overcomplication rewrites, questions
asked before implementation rather than after mistakes.
