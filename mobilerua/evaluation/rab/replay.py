"""Freeze, replay, and audit recorded RAB primitive submissions without model calls."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from mobilerua.commands.rab.protocol import validate_motion
from mobilerua.envs.rab.executor import Executor, MOTIONS
from mobilerua.runtime.rab.session import Session
from mobilerua.transport.rab.files import write_json


_PREVIEW_CANDIDATE_KEYS = (
    "grasp_id",
    "arm",
    "xyz",
    "pregrasp_xyz",
    "lift_xyz",
    "quaternion",
    "frame",
    "preview_status",
    "observation_id",
    "before_object_point",
    "motion_options",
    "failed_in_this_episode",
    "estimated_sim_seconds",
)


def map_nas_to_local(path: str | Path) -> Path:
    from mobilerua.config.rab import local_path
    return Path(local_path(path))


def extract_native_outcome(closed_doc: dict) -> dict:
    """Normalize success, score, steps, and termination reason across RAB task schemas."""
    res = closed_doc.get("result") if isinstance(closed_doc.get("result"), dict) else closed_doc
    outcome = res.get("native_outcome") if isinstance(res.get("native_outcome"), dict) else {}
    schema = res.get("schema")
    status = res.get("status")
    evaluation_valid = res.get("evaluation_valid")
    termination_reason = res.get("termination_reason") or res.get("reason") or status
    task_name = res.get("task_name")
    steps = res.get("step") if "step" in res else res.get("steps")
    if steps is None and "step" in outcome:
        steps = outcome.get("step")

    score = res.get("score")
    max_score = res.get("maximum_score") or res.get("max_score")
    success = res.get("success")

    scores = res.get("scores")
    if isinstance(scores, dict) and "total" in scores:
        score = float(scores["total"])
        max_score = float(scores.get("maximum", max_score or 0.0))
    elif score is None and isinstance(res.get("stages"), list):
        stage_scores = [s for s in res["stages"] if isinstance(s, dict) and "maximum" in s]
        if stage_scores:
            score = float(sum(float(s.get("score", 0.0)) for s in stage_scores))
            max_score = float(sum(float(s.get("maximum", 0.0)) for s in stage_scores))
    elif score is None and isinstance(outcome, dict):
        if "score" in outcome:
            score = outcome.get("score")
            max_score = outcome.get("maximum_score") or outcome.get("max_score")
            if success is None:
                success = outcome.get("success")
        elif isinstance(outcome.get("scoreboard"), dict):
            sb = outcome["scoreboard"]
            if sb and all(isinstance(v, dict) for v in sb.values()):
                score = float(sum(float(v.get("score", 0.0)) for v in sb.values()))
                max_score = float(sum(float(v.get("maximum_score", 0.0)) for v in sb.values()))
                if success is None:
                    success = all(bool(v.get("success")) for v in sb.values())

    return {
        "schema": schema,
        "task_name": task_name,
        "status": status,
        "success": bool(success) if success is not None else None,
        "score": float(score) if score is not None else None,
        "maximum_score": float(max_score) if max_score is not None else None,
        "step": int(steps) if steps is not None else None,
        "termination_reason": termination_reason,
        "evaluation_valid": evaluation_valid,
    }


def _resolve_native_dir(task_dir: Path) -> Path:
    # A partial run must not borrow native artifacts from a same-named legacy task.
    local = task_dir / "native"
    if local.is_dir():
        return local
    sibling = task_dir.parents[1] / "native" / task_dir.name
    if sibling.is_dir():
        return sibling
    cs_path = task_dir / "controller-settings.json"
    if cs_path.is_file():
        cs = json.loads(cs_path.read_text())
        if cs.get("native_run"):
            mapped = map_nas_to_local(cs["native_run"])
            if mapped.is_dir():
                return mapped
    raise FileNotFoundError(f"Cannot locate native run directory for {task_dir}")


def _seed_preview_candidates(session_data: dict) -> dict:
    seeded = {}
    for gid, candidate in (session_data.get("grasp_candidates") or {}).items():
        if not isinstance(candidate, dict):
            continue
        item = {k: deepcopy(candidate[k]) for k in _PREVIEW_CANDIDATE_KEYS if k in candidate}
        item["seeded_preview_only"] = True
        seeded[gid] = item
    return seeded


def reference_manifest(task_dir: str | Path) -> dict:
    """Load and verify a completed reference RAB controller/native task directory."""
    task_path = Path(task_dir).expanduser().resolve(strict=True)
    native_path = _resolve_native_dir(task_path)
    controller_path = task_path / "controller"

    deploy_bytes = (native_path / "deployment.json").read_bytes()
    deployment = json.loads(deploy_bytes)
    ready_bytes = (native_path / "transport" / "ready.json").read_bytes()
    ready = json.loads(ready_bytes)
    if ready.get("op") != "ready":
        raise ValueError(f"Expected ready.json op=='ready' in {native_path}")

    closed_bytes = (controller_path / "native_closed.private.json").read_bytes()
    closed = json.loads(closed_bytes)
    if closed.get("op") != "closed":
        raise ValueError(f"Expected native_closed op=='closed' in {controller_path}")

    session_data = json.loads((controller_path / "session.json").read_text())

    primitives = []
    prim_root = controller_path / "primitives"
    for entry in sorted(prim_root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        req = json.loads((entry / "request.json").read_text())
        res = json.loads((entry / "result.json").read_text())
        code = req["code"]
        validate_motion(code, robot_type=Executor, motions=MOTIONS)
        primitives.append({
            "index": entry.name,
            "code": code,
            "sha256": hashlib.sha256(code.encode()).hexdigest(),
            "observation_id": req.get("observation_id"),
            "step": req.get("step"),
            "result": res,
        })
    if not primitives:
        raise ValueError(f"No primitive submissions found in {prim_root}")

    transport_exchanges = []
    tr_root = controller_path / "transport"
    action_chunks = []
    for req_file in sorted(tr_root.glob("*.request.json"), key=lambda p: p.name):
        seq = req_file.name.removesuffix(".request.json")
        resp_file = tr_root / f"{seq}.response.json"
        if not resp_file.is_file():
            raise FileNotFoundError(f"Missing response file for transport {seq}")
        req_env = json.loads(req_file.read_text())
        resp_env = json.loads(resp_file.read_text())
        request_body = req_env["request"]
        expected_digest = hashlib.sha256(
            json.dumps(request_body, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        if req_env.get("sha256") != expected_digest:
            raise ValueError(f"Transport request sha256 mismatch at {req_file}")
        if request_body.get("op") == "execute_actions":
            arr = np.asarray(request_body["actions"], dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 22 or not np.isfinite(arr).all():
                raise ValueError(f"Invalid 22-DoF actions in {req_file}")
            action_chunks.append(arr)
        transport_exchanges.append({
            "sequence": seq,
            "request": request_body,
            "response": resp_env["response"],
        })

    expected_outcome = extract_native_outcome(closed)
    total_actions = int(sum(chunk.shape[0] for chunk in action_chunks))
    return {
        "schema_version": 1,
        "mode": "rab_primitive_replay",
        "source_task_dir": str(task_path),
        "source_native_dir": str(native_path),
        "source_deployment_sha256": hashlib.sha256(deploy_bytes).hexdigest(),
        "source_ready_sha256": hashlib.sha256(ready_bytes).hexdigest(),
        "source_closed_sha256": hashlib.sha256(closed_bytes).hexdigest(),
        "task": deployment["task"],
        "saved_episode": int(deployment["saved_episode"]),
        "family": deployment["family"],
        "expected_outcome": expected_outcome,
        "expected_action_count": total_actions,
        "ready": ready,
        "seeded_grasp_candidates": _seed_preview_candidates(session_data),
        "primitives": primitives,
        "transport_exchanges": transport_exchanges,
    }


class RecordedNativeTransport:
    """Drop-in replay transport verifying generated 22-DoF action chunks against recorded inputs."""

    def __init__(self, inner_transport, reference: dict):
        self._inner = inner_transport
        self._exchanges = reference["transport_exchanges"]
        self._cursor = 0
        self.records: list[dict] = []
        self.state = inner_transport.state

    def read(self):
        return self._inner.read()

    def exchange(self, request: dict) -> dict:
        if self._cursor >= len(self._exchanges):
            raise RuntimeError(
                f"Replay exceeded recorded transport exchanges ({len(self._exchanges)}) on op={request.get('op')}"
            )
        ref = self._exchanges[self._cursor]
        ref_req = ref["request"]
        if request.get("op") != ref_req.get("op"):
            raise AssertionError(
                f"Transport op mismatch at #{self._cursor + 1}: got {request.get('op')}, expected {ref_req.get('op')}"
            )
        rec = {
            "sequence": self._cursor + 1,
            "op": request.get("op"),
            "expected_step_match": request.get("expected_step") == ref_req.get("expected_step"),
        }
        if request.get("op") == "execute_actions":
            actual_arr = np.asarray(request["actions"], dtype=np.float64)
            ref_arr = np.asarray(ref_req["actions"], dtype=np.float64)
            if actual_arr.shape != ref_arr.shape:
                raise AssertionError(
                    f"Action shape mismatch at exchange #{self._cursor + 1}: "
                    f"got {actual_arr.shape}, expected {ref_arr.shape}"
                )
            diff = np.abs(actual_arr - ref_arr)
            rec.update(
                rows=int(actual_arr.shape[0]),
                max_abs_diff=float(diff.max()) if actual_arr.size else 0.0,
                exact_equal=bool(np.array_equal(actual_arr, ref_arr)),
            )
        self.records.append(rec)
        self._cursor += 1
        return deepcopy(ref["response"])


def replay_offline(
    reference: dict,
    output_dir: str | Path,
    *,
    simulator_source: str | Path,
    calibration_path: str | Path | None = None,
) -> dict:
    """Deterministically replay a recorded RAB episode offline without GPU or model calls."""
    run = Path(output_dir).expanduser().resolve()
    run.mkdir(parents=True, exist_ok=False)
    transport_dir = run / "transport"
    transport_dir.mkdir()
    write_json(transport_dir / "ready.json", reference["ready"])

    cal_file = (
        Path(calibration_path)
        if calibration_path is not None
        else Path(__file__).resolve().parents[2]
        / "robots/agibot_g1/assets/robot_calibration.json"
    )
    write_json(
        run / "deployment.local.json",
        {
            "transport": str(transport_dir),
            "transport_timeout_s": 60,
            "family": reference["family"],
            "remote_controller": False,
            "robot_calibration": str(cal_file.resolve()),
            "simulator_source": str(Path(simulator_source).resolve()),
        },
    )

    session = Session(run)
    recorder = RecordedNativeTransport(session.transport, reference)
    session.transport = recorder
    if reference.get("seeded_grasp_candidates"):
        session.state["grasp_candidates"] = deepcopy(reference["seeded_grasp_candidates"])
        session.record()

    executor = Executor(session)
    primitive_checks = []
    for item in reference["primitives"]:
        if session.state["finished"]:
            break
        actual_result = executor.submit(item["code"], session.state["observation_id"])
        ref_result = item["result"]
        fields_match = all(
            actual_result.get(k) == ref_result.get(k)
            for k in ("ok", "reached", "status", "actual_steps", "step_before", "step_after")
        )
        primitive_checks.append({
            "index": item["index"],
            "code": item["code"],
            "ok": actual_result.get("ok"),
            "expected_ok": ref_result.get("ok"),
            "status": actual_result.get("status"),
            "expected_status": ref_result.get("status"),
            "actual_steps": actual_result.get("actual_steps"),
            "expected_steps": ref_result.get("actual_steps"),
            "fields_match": fields_match,
        })

    if not session.state["closed"]:
        session.exchange({"op": "close"})

    action_records = [r for r in recorder.records if r["op"] == "execute_actions"]
    max_abs_diff = max((r["max_abs_diff"] for r in action_records), default=0.0)
    total_actions = sum(r["rows"] for r in action_records)
    all_steps_matched = all(r["expected_step_match"] for r in recorder.records)
    all_prims_matched = (
        len(primitive_checks) == len(reference["primitives"])
        and all(p["fields_match"] for p in primitive_checks)
    )
    all_exchanges_consumed = len(recorder.records) == len(reference["transport_exchanges"])

    audit = {
        "mode": "offline_deterministic_replay",
        "task": reference["task"],
        "saved_episode": reference["saved_episode"],
        "family": reference["family"],
        "primitives_submitted": len(primitive_checks),
        "primitives_expected": len(reference["primitives"]),
        "all_primitives_matched": all_prims_matched,
        "exchanges_executed": len(recorder.records),
        "exchanges_expected": len(reference["transport_exchanges"]),
        "all_exchanges_consumed": all_exchanges_consumed,
        "all_steps_matched": all_steps_matched,
        "total_actions": total_actions,
        "expected_actions": reference["expected_action_count"],
        "max_abs_action_diff": max_abs_diff,
        "exact_action_bytes": all(r["exact_equal"] for r in action_records),
        "passed": bool(
            all_prims_matched
            and all_exchanges_consumed
            and all_steps_matched
            and total_actions == reference["expected_action_count"]
            and max_abs_diff <= 1e-12
        ),
        "primitive_checks": primitive_checks,
        "exchange_records": recorder.records,
    }
    write_json(run / "offline-replay-audit.json", audit)
    return audit


def export_head_video(controller_dir: Path, destination: Path, fps: int = 20) -> dict:
    """Encode sequential controller/inputs/*/head.png into an MP4 video and verify frame count."""
    import imageio.v2 as iio

    inputs_dir = controller_dir / "inputs"
    frames = []
    for folder in sorted(inputs_dir.iterdir(), key=lambda p: p.name):
        img_path = folder / "head.png"
        if img_path.is_file():
            frames.append(img_path)
    if not frames:
        raise FileNotFoundError(f"No head.png frames found under {inputs_dir}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with iio.get_writer(destination, fps=fps, codec="libx264", macro_block_size=1) as writer:
        for frame_path in frames:
            writer.append_data(iio.imread(frame_path))
    reader = iio.get_reader(destination)
    decoded_frames = 0
    try:
        for _ in reader:
            decoded_frames += 1
    finally:
        reader.close()
    return {
        "video_path": str(destination),
        "fps": fps,
        "input_frames": len(frames),
        "decoded_frames": decoded_frames,
        "duration_s": round(decoded_frames / float(fps), 3),
        "valid": decoded_frames == len(frames) and destination.is_file(),
    }


def _collect_actions_from_transport(transport_dir: Path) -> tuple[np.ndarray, list[dict]]:
    chunks = []
    requests = []
    for req_file in sorted(transport_dir.glob("*.request.json"), key=lambda p: p.name):
        body = json.loads(req_file.read_text())["request"]
        requests.append(body)
        if body.get("op") == "execute_actions":
            arr = np.asarray(body["actions"], dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 22 or not np.isfinite(arr).all():
                raise ValueError(f"Non-finite or malformed 22-DoF actions in {req_file}")
            chunks.append(arr)
    combined = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 22), dtype=np.float64)
    return combined, requests


def audit_native_replay(run_dir: str | Path, reference: dict) -> dict:
    """Audit a live native RAB replay directory without modifying native results."""
    run = Path(run_dir).expanduser().resolve(strict=True)
    controller_dir = run / "controller"
    sim_task_path = run / "simulation" / "task.json"

    closed_path = controller_dir / "native_closed.private.json"
    closed_doc = json.loads(closed_path.read_text())
    actual_outcome = extract_native_outcome(closed_doc)

    # Collect submitted primitives
    prim_root = controller_dir / "primitives"
    submitted = []
    if prim_root.is_dir():
        for entry in sorted(prim_root.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            req = json.loads((entry / "request.json").read_text())
            res = json.loads((entry / "result.json").read_text())
            submitted.append({"index": entry.name, "code": req["code"], "result": res})

    expected_codes = [item["code"] for item in reference["primitives"]]
    actual_codes = [item["code"] for item in submitted]
    sequence_matches = actual_codes == expected_codes
    prefix_matches = len(actual_codes) <= len(expected_codes) and actual_codes == expected_codes[: len(actual_codes)]

    # Action comparison against reference
    actual_actions, _ = _collect_actions_from_transport(controller_dir / "transport")
    ref_chunks = [
        np.asarray(ex["request"]["actions"], dtype=np.float64)
        for ex in reference["transport_exchanges"]
        if ex["request"].get("op") == "execute_actions"
    ]
    ref_actions = np.concatenate(ref_chunks, axis=0) if ref_chunks else np.zeros((0, 22), dtype=np.float64)
    overlap = min(len(actual_actions), len(ref_actions))
    first_diff_idx = None
    first_diff_max = None
    prefix_max_abs = 0.0
    exact_rows = 0
    if overlap > 0:
        diff = np.abs(actual_actions[:overlap] - ref_actions[:overlap])
        row_max = diff.max(axis=1)
        exact_rows = int(np.sum(row_max == 0.0))
        prefix_max_abs = float(row_max.max())
        nonzero = np.where(row_max > 0.0)[0]
        if len(nonzero) > 0:
            first_diff_idx = int(nonzero[0])
            first_diff_max = float(row_max[first_diff_idx])

    # Check the controller's sessions (including recovery) and legacy run-level logs.
    no_model_calls = all(
        not log.read_text().strip()
        for root in (controller_dir / "agent", run / "agent")
        for log in root.rglob("calls.jsonl")
    )

    # Release checks
    sim_task = json.loads(sim_task_path.read_text()) if sim_task_path.is_file() else {}
    release_checks = sim_task.get("release_checks") or []
    released = (
        sim_task.get("status") == "released"
        and len(release_checks) >= 2
        and all(
            not c.get("remaining_cgroup_pids") and not c.get("own_gpu_processes")
            for c in release_checks[-2:]
        )
    )

    video_info = export_head_video(controller_dir, run / "videos" / "observations.mp4", fps=20)
    expected_outcome = reference["expected_outcome"]
    native_success_matches = (
        actual_outcome["success"] is True and expected_outcome["success"] is True
    )
    passed = bool(
        prefix_matches
        and actual_outcome.get("status") in ("finished", "completed")
        and native_success_matches
        and no_model_calls
        and released
        and video_info["valid"]
    )
    audit = {
        "mode": "native_simulator_replay",
        "task": reference["task"],
        "saved_episode": reference["saved_episode"],
        "family": reference["family"],
        "primitives_submitted": len(actual_codes),
        "primitives_expected": len(expected_codes),
        "sequence_matches": sequence_matches,
        "prefix_matches": prefix_matches,
        "actual_actions": int(len(actual_actions)),
        "expected_actions": int(len(ref_actions)),
        "action_overlap": overlap,
        "exact_matching_action_rows": exact_rows,
        "overlap_max_abs_diff": prefix_max_abs,
        "first_action_diff_row": first_diff_idx,
        "first_action_diff_max_abs": first_diff_max,
        "actual_outcome": actual_outcome,
        "expected_outcome": expected_outcome,
        "native_success_matches": native_success_matches,
        "no_model_calls": no_model_calls,
        "released": released,
        "video": video_info,
        "passed": passed,
    }
    write_json(run / "native-replay-audit.json", audit)
    return audit
