"""Audit completed online closed-loop RAB rollouts without modifying native outcomes."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from mobilerua.evaluation.rab.replay import export_head_video, extract_native_outcome
from mobilerua.transport.rab.files import write_json


def _read_json_if_exists(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _collect_agent_sessions(agent_root: Path) -> list[dict]:
    if not agent_root.is_dir():
        return []
    sessions = []
    candidates = [agent_root / "agent.json"]
    candidates.extend(sorted(agent_root.glob("recovery_*/agent.json")))
    for path in candidates:
        data = _read_json_if_exists(path)
        if data is not None:
            sessions.append({"path": str(path), **data})
    return sessions


def _collect_call_metrics(agent_root: Path) -> dict:
    call_files = []
    if (agent_root / "calls.jsonl").is_file():
        call_files.append(agent_root / "calls.jsonl")
    call_files.extend(sorted(agent_root.glob("recovery_*/calls.jsonl")))

    total_calls = 0
    completed_calls = 0
    error_calls = 0
    elapsed_s = 0.0
    total_tokens = 0
    input_tokens = 0
    cached_input_tokens = 0
    output_tokens = 0
    reasoning_output_tokens = 0

    for cf in call_files:
        for line in cf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            total_calls += 1
            if rec.get("status") == "completed":
                completed_calls += 1
            else:
                error_calls += 1
            elapsed_s += float(rec.get("elapsed_seconds") or 0.0)
            for usage in rec.get("model_usage") or []:
                if not isinstance(usage, dict):
                    continue
                total_tokens += int(usage.get("totalTokens") or 0)
                input_tokens += int(usage.get("inputTokens") or 0)
                cached_input_tokens += int(usage.get("cachedInputTokens") or 0)
                output_tokens += int(usage.get("outputTokens") or 0)
                reasoning_output_tokens += int(usage.get("reasoningOutputTokens") or 0)

    return {
        "model_calls": total_calls,
        "completed_calls": completed_calls,
        "error_calls": error_calls,
        "model_elapsed_s": round(elapsed_s, 3),
        "total_tokens": total_tokens,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "uncached_input_tokens": max(0, input_tokens - cached_input_tokens),
        "output_tokens": output_tokens,
        "reasoning_output_tokens": reasoning_output_tokens,
    }


def _collect_tool_metrics(agent_root: Path) -> dict:
    tool_files = []
    if (agent_root / "public_tools.jsonl").is_file():
        tool_files.append(agent_root / "public_tools.jsonl")
    tool_files.extend(sorted(agent_root.glob("recovery_*/public_tools.jsonl")))

    counts: Counter[str] = Counter()
    errors = 0
    for tf in tool_files:
        for line in tf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            counts[str(rec.get("tool") or "unknown")] += 1
            if not rec.get("success", True):
                errors += 1
    return {
        "public_tool_calls": sum(counts.values()),
        "public_tool_errors": errors,
        "tool_counts": dict(sorted(counts.items())),
        "sam_tool_calls": int(counts.get("segment", 0) + counts.get("locate", 0)),
    }


def _collect_primitive_metrics(prim_root: Path) -> dict:
    if not prim_root.is_dir():
        return {
            "primitives_submitted": 0,
            "ok_primitives": 0,
            "failed_primitives": 0,
            "primitive_counts": {},
            "last_primitive": None,
        }
    counts: Counter[str] = Counter()
    ok_count = 0
    fail_count = 0
    last_item = None
    for entry in sorted(prim_root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        req = _read_json_if_exists(entry / "request.json") or {}
        res = _read_json_if_exists(entry / "result.json") or {}
        phase = str(res.get("phase") or "unknown")
        counts[phase] += 1
        if res.get("ok") is True:
            ok_count += 1
        else:
            fail_count += 1
        last_item = {
            "index": entry.name,
            "code": req.get("code"),
            "ok": res.get("ok"),
            "reached": res.get("reached"),
            "status": res.get("status"),
            "actual_steps": res.get("actual_steps"),
        }
    return {
        "primitives_submitted": sum(counts.values()),
        "ok_primitives": ok_count,
        "failed_primitives": fail_count,
        "primitive_counts": dict(sorted(counts.items())),
        "last_primitive": last_item,
    }


def audit_online_run(run_dir: str | Path) -> dict:
    """Audit a completed live online Codex RAB rollout without altering native outputs."""
    run = Path(run_dir).expanduser().resolve(strict=True)
    controller_dir = run / "controller"
    sim_task_path = run / "simulation" / "task.json"
    manifest = _read_json_if_exists(run / "reproduction-manifest.json") or {}

    closed_doc = _read_json_if_exists(controller_dir / "native_closed.private.json")
    if closed_doc is not None:
        actual_outcome = extract_native_outcome(closed_doc)
    else:
        actual_outcome = {
            "schema": None,
            "task_name": manifest.get("task"),
            "status": "missing_closed_record",
            "success": None,
            "score": None,
            "maximum_score": None,
            "step": None,
            "termination_reason": "native_closed_private_json_missing",
            "evaluation_valid": None,
        }

    task_input = _read_json_if_exists(controller_dir / "task_input.json") or {}
    agent_backend_ok = task_input.get("agent_backend") == "codex_app_server"

    agent_root = controller_dir / "agent"
    agent_sessions = _collect_agent_sessions(agent_root)
    all_agents_released = bool(agent_sessions) and all(
        s.get("state") == "released" and s.get("returncode") == 0 for s in agent_sessions
    )
    call_metrics = _collect_call_metrics(agent_root)
    tool_metrics = _collect_tool_metrics(agent_root)
    prim_metrics = _collect_primitive_metrics(controller_dir / "primitives")
    policy_limit = _read_json_if_exists(controller_dir / "policy_limit.json")
    policy_exception = _read_json_if_exists(controller_dir / "policy_exception.json")

    sim_task = _read_json_if_exists(sim_task_path) or {}
    release_checks = sim_task.get("release_checks") or []
    released = (
        sim_task.get("status") == "released"
        and len(release_checks) >= 2
        and all(
            not c.get("remaining_cgroup_pids") and not c.get("own_gpu_processes")
            for c in release_checks[-2:]
        )
    )

    try:
        video_info = export_head_video(controller_dir, run / "videos" / "observations.mp4", fps=20)
    except FileNotFoundError as exc:
        video_info = {"valid": False, "error": str(exc)}

    passed = bool(
        actual_outcome.get("status") in ("finished", "completed")
        and actual_outcome.get("success") is True
        and agent_backend_ok
        and all_agents_released
        and call_metrics["completed_calls"] >= 1
        and released
        and video_info.get("valid")
        and policy_exception is None
    )

    audit = {
        "schema_version": 1,
        "mode": "rab_native_online_codex",
        "task": manifest.get("task") or actual_outcome.get("task_name"),
        "saved_episode": manifest.get("saved_episode"),
        "family": manifest.get("family"),
        "commit": manifest.get("commit"),
        "package_sha256": manifest.get("package_sha256"),
        "chosen_gpu": manifest.get("chosen_gpu"),
        "model": agent_sessions[0].get("model") if agent_sessions else manifest.get("model"),
        "effort": agent_sessions[0].get("effort") if agent_sessions else manifest.get("effort"),
        "agent_backend": task_input.get("agent_backend"),
        "skill_sha256": task_input.get("skill_sha256"),
        "agent_sessions": len(agent_sessions),
        "all_agents_released": all_agents_released,
        "call_metrics": call_metrics,
        "tool_metrics": tool_metrics,
        "primitive_metrics": prim_metrics,
        "policy_limit": policy_limit,
        "policy_exception": policy_exception,
        "actual_outcome": actual_outcome,
        "released": released,
        "video": video_info,
        "passed": passed,
    }
    write_json(run / "online-audit.json", audit)
    return audit
