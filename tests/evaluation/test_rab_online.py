"""RAB 在线闭环审计与 reproduce.py 在线入口参数解析测试。"""
import json
from pathlib import Path
from PIL import Image

from mobilerua.evaluation.rab.online import audit_online_run
from mobilerua.transport.rab.files import write_json


def _write_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), (10, 20, 30)).save(path, format="PNG")


def test_audit_online_run_passes_with_complete_release_and_video(tmp_path):
    run = tmp_path / "online-run"
    ctrl = run / "controller"
    _write_png(ctrl / "inputs/000000_abcd/head.png")
    _write_png(ctrl / "inputs/000010_ef01/head.png")

    write_json(
        run / "reproduction-manifest.json",
        {
            "task": "select_snack",
            "saved_episode": 12,
            "family": "room",
            "commit": "deadbeef",
            "package_sha256": "abc",
            "chosen_gpu": {"host": "198.51.100.10", "gpu_uuid": "GPU-1", "physical_gpu": 0},
            "model": "gpt-6.2-sol",
            "effort": "medium",
        },
    )
    write_json(
        ctrl / "task_input.json",
        {
            "agent_backend": "codex_app_server",
            "skill_sha256": "314a7bf1",
        },
    )
    write_json(
        ctrl / "native_closed.private.json",
        {
            "op": "closed",
            "result": {
                "status": "finished",
                "step": 10,
                "termination_reason": "success",
                "native_outcome": {"score": 1.0, "maximum_score": 1.0, "success": True},
            },
        },
    )
    write_json(
        ctrl / "agent/agent.json",
        {"model": "gpt-6.2-sol", "effort": "medium", "ephemeral": True, "state": "released", "returncode": 0},
    )
    (ctrl / "agent/calls.jsonl").write_text(
        json.dumps({
            "status": "completed",
            "elapsed_seconds": 3.5,
            "model_usage": [{"totalTokens": 1200, "inputTokens": 1000, "cachedInputTokens": 400, "outputTokens": 200, "reasoningOutputTokens": 50}],
        }) + "\n",
        encoding="utf-8",
    )
    (ctrl / "agent/public_tools.jsonl").write_text(
        json.dumps({"tool": "segment", "success": True}) + "\n"
        + json.dumps({"tool": "triangulate", "success": True}) + "\n",
        encoding="utf-8",
    )
    write_json(ctrl / "primitives/0001/request.json", {"code": "robo.wait(0.5)"})
    write_json(ctrl / "primitives/0001/result.json", {"ok": True, "reached": True, "status": "waited", "phase": "wait", "actual_steps": 10})
    write_json(
        run / "simulation/task.json",
        {
            "status": "released",
            "release_checks": [
                {"remaining_cgroup_pids": [], "own_gpu_processes": []},
                {"remaining_cgroup_pids": [], "own_gpu_processes": []},
            ],
        },
    )

    audit = audit_online_run(run)
    assert audit["passed"] is True
    assert audit["all_agents_released"] is True
    assert audit["released"] is True
    assert audit["video"]["valid"] is True
    assert audit["video"]["decoded_frames"] == 2
    assert audit["call_metrics"]["total_tokens"] == 1200
    assert audit["call_metrics"]["uncached_input_tokens"] == 600
    assert audit["tool_metrics"]["sam_tool_calls"] == 1
    assert audit["primitive_metrics"]["primitives_submitted"] == 1


def test_audit_online_run_fails_if_not_released_or_failed_outcome(tmp_path):
    run = tmp_path / "failed-run"
    ctrl = run / "controller"
    _write_png(ctrl / "inputs/000000_abcd/head.png")
    write_json(run / "reproduction-manifest.json", {"task": "select_snack", "saved_episode": 12, "family": "room"})
    write_json(ctrl / "task_input.json", {"agent_backend": "codex_app_server"})
    write_json(
        ctrl / "native_closed.private.json",
        {"op": "closed", "result": {"status": "finished", "native_outcome": {"score": 0.0, "maximum_score": 1.0, "success": False}}},
    )
    write_json(ctrl / "agent/agent.json", {"model": "gpt-6.2-sol", "effort": "medium", "state": "released", "returncode": 0})
    (ctrl / "agent/calls.jsonl").write_text(json.dumps({"status": "completed", "elapsed_seconds": 1.0}) + "\n", encoding="utf-8")
    (ctrl / "agent/public_tools.jsonl").write_text("", encoding="utf-8")
    write_json(run / "simulation/task.json", {"status": "running", "release_checks": []})

    audit = audit_online_run(run)
    assert audit["passed"] is False
    assert audit["released"] is False
    assert audit["actual_outcome"]["success"] is False


def test_audit_online_run_accepts_shelf_pick_completed_status(tmp_path):
    run = tmp_path / "recovery-run"
    ctrl = run / "controller"
    _write_png(ctrl / "inputs/000000_abcd/head.png")
    write_json(
        run / "reproduction-manifest.json",
        {"task": "failure_recovery_shelf_drink", "saved_episode": 2, "family": "failure_recovery"},
    )
    write_json(ctrl / "task_input.json", {"agent_backend": "codex_app_server"})
    write_json(
        ctrl / "native_closed.private.json",
        {
            "op": "closed",
            "result": {
                "status": "completed",
                "score": 4,
                "maximum_score": 4,
                "success": True,
                "evaluation_valid": True,
            },
        },
    )
    write_json(ctrl / "agent/agent.json", {"model": "gpt-6.2-sol", "effort": "medium", "state": "released", "returncode": 0})
    (ctrl / "agent/calls.jsonl").write_text(json.dumps({"status": "completed", "elapsed_seconds": 2.0}) + "\n", encoding="utf-8")
    (ctrl / "agent/public_tools.jsonl").write_text("", encoding="utf-8")
    write_json(
        run / "simulation/task.json",
        {
            "status": "released",
            "release_checks": [
                {"remaining_cgroup_pids": [], "own_gpu_processes": []},
                {"remaining_cgroup_pids": [], "own_gpu_processes": []},
            ],
        },
    )

    audit = audit_online_run(run)
    assert audit["passed"] is True
    assert audit["actual_outcome"]["status"] == "completed"
    assert audit["actual_outcome"]["score"] == 4.0


def test_reproduce_run_cli_help_parses():
    import subprocess, sys
    repo_root = Path(__file__).resolve().parents[2]
    res = subprocess.run(
        [sys.executable, str(repo_root / "scripts/evaluation/rab/reproduce.py"), "run", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--task" in res.stdout and "--saved-episode" in res.stdout and "--sam-endpoint" in res.stdout
