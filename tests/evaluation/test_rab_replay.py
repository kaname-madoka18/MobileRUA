"""RAB 执行器重放清单、结果归一化与分歧审计测试。"""
import json
from pathlib import Path

import numpy as np
import pytest

from mobilerua.evaluation.rab.replay import (
    RecordedNativeTransport,
    audit_native_replay,
    extract_native_outcome,
    reference_manifest,
    replay_offline,
)
from mobilerua.transport.rab.files import write_json


def _dummy_obs(step: int, episode_id: str = "ep-001") -> dict:
    import base64
    import io
    from PIL import Image
    from mobilerua.robots.agibot_g1.model import STATE_NAMES

    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (12, 34, 56)).save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    joints = {name: 0.0 for name in STATE_NAMES}
    return {
        "episode_id": episode_id,
        "step": step,
        "image_step": step,
        "time_s": step * 0.05,
        "instruction": "Wait briefly.",
        "context": "",
        "joints": joints,
        "base_state": {
            "position_world_m": [0.0, 0.0, 0.0],
            "orientation_world_xyzw": [0.0, 0.0, 0.0, 1.0],
            "yaw_world_unwrapped_rad": 0.0,
            "linear_velocity_world_m_s": [0.0, 0.0, 0.0],
            "angular_velocity_world_rad_s": [0.0, 0.0, 0.0],
        },
        "images": {"head": png_b64, "left": png_b64, "right": png_b64},
    }


def test_extract_native_outcome_handles_all_three_schemas():
    room_closed = {
        "op": "closed",
        "result": {
            "status": "finished",
            "evaluation_valid": True,
            "step": 7726,
            "termination_reason": "all_targets_contacted",
            "native_outcome": {
                "scoreboard": {
                    "book": {"score": 1, "maximum_score": 1, "success": True},
                    "cap": {"score": 1, "maximum_score": 1, "success": True},
                }
            },
        },
    }
    r = extract_native_outcome(room_closed)
    assert r["success"] is True and r["score"] == 2.0 and r["maximum_score"] == 2.0

    cloth_closed = {
        "op": "closed",
        "result": {
            "schema": "openend.short_task.result.draft.v1",
            "task_name": "clear_tablecloth",
            "status": "finished",
            "success": True,
            "termination_reason": "success",
            "scores": {"total": 13.5, "maximum": 13.5},
        },
    }
    c = extract_native_outcome(cloth_closed)
    assert c["success"] is True and c["score"] == 13.5 and c["maximum_score"] == 13.5

    stage_closed = {
        "op": "closed",
        "result": {
            "schema": "openend.short_task.result.draft.v1",
            "task_name": "hang_cap",
            "status": "finished",
            "success": True,
            "termination_reason": "success",
            "stages": [
                {"name": "pickup", "score": 5.0, "maximum": 5.0},
                {"name": "hang", "score": 8.3, "maximum": 8.3},
            ],
        },
    }
    s = extract_native_outcome(stage_closed)
    assert s["success"] is True and s["score"] == pytest.approx(13.3)


def test_recorded_transport_detects_action_shape_and_values():
    ref = {
        "transport_exchanges": [
            {
                "sequence": "000001",
                "request": {"op": "execute_actions", "expected_step": 0, "actions": [[0.0] * 22]},
                "response": {"op": "result", "actions_executed": 1, "episode_finished": False},
            }
        ]
    }

    class _Inner:
        state = {"sequence": 0, "pending": None}
        def read(self):
            return {}

    tr = RecordedNativeTransport(_Inner(), ref)
    with pytest.raises(AssertionError, match="shape mismatch"):
        tr.exchange({"op": "execute_actions", "expected_step": 0, "actions": [[0.0] * 22, [0.0] * 22]})


def _write_wait_reference(task_dir, native_dir):
    import hashlib

    from mobilerua.robots.agibot_g1.model import COMMANDS

    limits = {n: [-3.14, 3.14] for n in COMMANDS}
    contract = {"control_hz": 20, "action_order": list(COMMANDS) + ["base_forward_m_s", "base_yaw_rate_rad_s"], "joint_limits": limits, "max_tool_steps": 100}
    ready = {"op": "ready", "contract": contract, "observation": _dummy_obs(0)}

    # Construct synthetic wait(0.1) reference (2 steps at 20Hz)
    write_json(native_dir / "deployment.json", {"task": "wait_smoke", "saved_episode": 1, "family": "room"})
    write_json(native_dir / "transport/ready.json", ready)
    write_json(task_dir / "controller/session.json", {"episode_id": "ep-001", "grasp_candidates": {}})
    write_json(
        task_dir / "controller/native_closed.private.json",
        {"op": "closed", "result": {"status": "finished", "success": True, "step": 2, "termination_reason": "success"}},
    )
    write_json(
        task_dir / "controller/primitives/0001/request.json",
        {"code": "robo.wait(0.1)", "observation_id": "id0", "step": 0},
    )
    write_json(
        task_dir / "controller/primitives/0001/result.json",
        {"ok": True, "reached": True, "status": "waited", "actual_steps": 2, "step_before": 0, "step_after": 2},
    )
    req_body = {
        "op": "execute_actions",
        "episode_id": "ep-001",
        "expected_step": 0,
        "actions": [[0.0] * 22, [0.0] * 22],
    }
    sha1 = hashlib.sha256(json.dumps(req_body, sort_keys=True).encode()).hexdigest()
    write_json(task_dir / "controller/transport/000001.request.json", {"sha256": sha1, "request": req_body})
    write_json(task_dir / "controller/transport/000001.response.json", {"sha256": sha1, "response": {"op": "result", "actions_executed": 2, "episode_finished": False, "observation": _dummy_obs(2)}})
    close_body = {"op": "close"}
    sha2 = hashlib.sha256(json.dumps(close_body, sort_keys=True).encode()).hexdigest()
    write_json(task_dir / "controller/transport/000002.request.json", {"sha256": sha2, "request": close_body})
    write_json(task_dir / "controller/transport/000002.response.json", {"sha256": sha2, "response": {"op": "closed", "result": {"status": "finished", "success": True}}})


@pytest.mark.parametrize("with_legacy", [False, True])
def test_reference_manifest_uses_local_native_directory(tmp_path, with_legacy):
    run = tmp_path / "runs/ep0"
    _write_wait_reference(run, run / "native")
    if with_legacy:
        old = tmp_path / "native/ep0"
        write_json(old / "deployment.json", {"task": "old", "saved_episode": 99, "family": "room"})
        write_json(old / "transport/ready.json", {"op": "ready", "observation": _dummy_obs(0, "old")})

    manifest = reference_manifest(run)
    assert manifest["saved_episode"] == 1
    assert manifest["ready"]["observation"]["episode_id"] == "ep-001"
    assert manifest["transport_exchanges"][0]["request"]["episode_id"] == "ep-001"


def test_incomplete_local_native_directory_does_not_borrow_a_mapped_recording(tmp_path):
    run = tmp_path / "runs/ep0"
    mapped = tmp_path / "archive"
    _write_wait_reference(run, mapped)
    write_json(run / "controller-settings.json", {"native_run": str(mapped)})
    assert Path(reference_manifest(run)["source_native_dir"]) == mapped

    (run / "native").mkdir()
    with pytest.raises(FileNotFoundError, match="deployment.json"):
        reference_manifest(run)


@pytest.mark.parametrize("log_dir", [None, "agent", "controller/agent", "controller/agent/recovery_01"])
def test_audit_checks_model_calls_in_the_replay_run(tmp_path, monkeypatch, log_dir):
    task = tmp_path / "tasks/ep0"
    _write_wait_reference(task, tmp_path / "native/ep0")
    call = '{"status": "completed"}\n'
    (task / "controller/agent").mkdir()
    (task / "controller/agent/calls.jsonl").write_text(call)
    reference = reference_manifest(task)

    run = tmp_path / "replay"
    _write_wait_reference(run, run / "native")
    write_json(run / "simulation/task.json", {"status": "released", "release_checks": [{}, {}]})
    monkeypatch.setattr(
        "mobilerua.evaluation.rab.replay.export_head_video", lambda *args, **kwargs: {"valid": True}
    )
    if log_dir:
        (run / log_dir).mkdir(parents=True)
        (run / log_dir / "calls.jsonl").write_text(call)

    audit = audit_native_replay(run, reference)
    assert audit["no_model_calls"] is (log_dir is None)
    assert audit["passed"] is (log_dir is None)


def test_reference_manifest_and_offline_replay_smoke(tmp_path):
    # Only run if local RobotAgentBench interfaces exist on this host
    import os
    env_sim = os.environ.get("RAB_SIMULATOR_SOURCE")
    sim_src = Path(env_sim) if env_sim else None
    if sim_src is None or not (sim_src / "src/robotagentbench").is_dir():
        pytest.skip("RobotAgentBench source not present")

    task_dir = tmp_path / "ref/tasks/ep0"
    _write_wait_reference(task_dir, tmp_path / "ref/native/ep0")
    manifest = reference_manifest(task_dir)
    audit = replay_offline(manifest, tmp_path / "out", simulator_source=sim_src)
    assert audit["passed"] is True
    assert audit["total_actions"] == 2
    assert audit["max_abs_action_diff"] == 0.0
