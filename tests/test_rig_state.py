"""Rig-state guards: cheap, hardware-light invariants that catch the
regressions this rig has actually hit. Run with the miniconda env:

  /home/vlad/miniconda3/envs/lerobot/bin/python -m pytest tests/test_rig_state.py -q
"""
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def test_camera_map_roles_resolve_to_existing_by_id_links():
    """Indices reshuffle on reboot; roles MUST pin to /dev/v4l/by-id links
    that exist right now (a missing link = camera unplugged/renamed)."""
    import json
    cams = json.loads((REPO / "camera_map.json").read_text())
    assert {"top", "wrist"} <= set(cams), f"roles missing: {sorted(cams)}"
    for role, spec in cams.items():
        dev = spec["device"] if isinstance(spec, dict) else spec
        assert "/dev/v4l/by-id/" in str(dev), \
            f"{role} pins to {dev!r} — indices shift on reboot, use by-id"
        assert Path(str(dev).split("-video-index")[0]).exists() or Path(dev).exists(), \
            f"{role}: by-id link {dev} not present — camera unplugged?"


def test_no_hec_token_in_tracked_source():
    """The HEC token must come from the environment only. Guard against both
    the real token shape (UUID) and placeholder re-entry in tracked files."""
    token_shape = re.compile(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
    placeholder = re.compile(r"<[A-Za-z ]*TOKEN[A-Za-z ]*>")
    offenders = []
    for path in REPO.rglob("*.py"):
        rel = path.relative_to(REPO)
        if any(part in {".git", "datasets", "outputs", "docs"} for part in rel.parts):
            continue
        text = path.read_text(errors="ignore")
        for m in token_shape.finditer(text):
            # the HEC URL itself is fine; a UUID literal next to a token
            # variable is not
            line = text[:m.start()].rsplit("\n", 1)[-1].lower()
            if "token" in line and "environ" not in line and "get(" not in line:
                offenders.append(f"{rel}: hardcoded token-like literal")
                break
        if placeholder.search(text):
            offenders.append(f"{rel}: placeholder token re-introduced")
    assert not offenders, "HEC token hygiene violated:\n" + "\n".join(offenders)


def test_splunk_sender_requires_env_token():
    """Importing the bridge without SPLUNK_HEC_TOKEN must fail loudly at
    sender construction (loud > silent auth failure)."""
    import importlib
    import os
    import sys
    sys.path.insert(0, str(REPO))
    saved = os.environ.pop("SPLUNK_HEC_TOKEN", None)
    try:
        mod = importlib.import_module("lerobot_splunk")
        importlib.reload(mod)
        with pytest.raises(RuntimeError, match="SPLUNK_HEC_TOKEN"):
            mod.SplunkHECSender()
    finally:
        if saved is not None:
            os.environ["SPLUNK_HEC_TOKEN"] = saved


def test_cosmos_runtime_has_chunk_exec_and_control_words():
    """The chunk-exec / stop-home contract must stay present in the runtime."""
    src = (REPO / "agent_runtime_cosmos.py").read_text()
    for needle in ("--enable-chunk-exec", "--exec-chunks", "--events-endpoint",
                   "STOP_WORDS", "HOME_WORDS", "_execute_policy_chunks"):
        assert needle in src, f"runtime lost contract element: {needle}"


def test_camera_page_serves_contract_roles():
    """The page must resolve roles from camera_map.json (no hardcoded /dev)."""
    src = (REPO / "camera_page.py").read_text()
    assert "load_camera_map" in src, "page must use camera_map.json roles"
    assert "video0" not in src and "/dev/video" not in src, \
        "page hardcodes a /dev/video path — indices shift on reboot"
