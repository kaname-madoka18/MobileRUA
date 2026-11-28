"""RAB Codex prompt-construction, tool-schema, kinematics, and wire-protocol parity auditor (zero model calls)."""
from __future__ import annotations

import difflib
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import textwrap
import zipfile

from mobilerua.commands.rab.protocol import validate_motion
from mobilerua.envs.rab.executor import Executor, MOTIONS
from mobilerua.robots.agibot_g1.model import G1Model, TCP
from mobilerua.perception.rab.calibrated_rays import project
from mobilerua.policies.rab import codex as rab_codex
from mobilerua.policies.rab.app_server import AppServerAgent
from mobilerua.transport.rab.files import write_json


_POLICY_SOURCE_MAPPING = (
    ("src/agent/app_server.py", "mobilerua/policies/rab/app_server.py", False),
    ("src/benchmarks/rab/agent/codex.py", "mobilerua/policies/rab/codex.py", False),
    ("src/benchmarks/rab/agent/posture_feedback.py", "mobilerua/policies/rab/posture_feedback.py", False),
    ("src/benchmarks/rab/agent/wait_feedback.py", "mobilerua/policies/rab/wait_feedback.py", False),
    ("src/benchmarks/rab/tasks/skill/general.md", "mobilerua/policies/rab/assets/skills/general.md", True),
)

_IMAGE_ROLE_SETS = (
    ("head", "left", "right", "navigation"),
    ("head", "left", "right"),
)

_CALIBRATION_IGNORE_KEYS = {"source_asset"}


def _normalize_text(text: str) -> str:
    return text.replace("\r\r\n", "\n").replace("\r\n", "\n").replace("\r", "\n")


def _non_import_diff_lines(upstream_text: str, local_text: str, upstream_label: str, local_label: str) -> list[str]:
    a = _normalize_text(upstream_text).splitlines()
    b = _normalize_text(local_text).splitlines()
    diff = list(difflib.unified_diff(a, b, fromfile=upstream_label, tofile=local_label, lineterm=""))
    changed = []
    for line in diff:
        if not line.startswith(("+", "-")) or line.startswith(("+++", "---")):
            continue
        body = line[1:].strip()
        if not body or body.startswith(("import ", "from ")):
            continue
        changed.append(line)
    return changed


def _check_policy_source_parity(zf: zipfile.ZipFile, repo_root: Path, active_sources: list[str] | None = None) -> dict:
    """Compare archive sources/source-* policy & skill files referenced by checked episodes against MobileRUA."""
    names = set(zf.namelist())
    all_source_groups = sorted({
        n.split("/")[1]
        for n in names
        if n.startswith("sources/source-") and len(n.split("/")) >= 3
    })
    if not all_source_groups:
        raise FileNotFoundError("Archive contains no sources/source-* snapshots")
    source_groups = sorted(set(active_sources) & set(all_source_groups)) if active_sources else all_source_groups
    if not source_groups:
        source_groups = all_source_groups

    skill_path = repo_root / "mobilerua/policies/rab/assets/skills/general.md"
    skill_bytes = skill_path.read_bytes()
    local_skill_sha256 = hashlib.sha256(skill_bytes).hexdigest()

    results = []
    all_passed = True
    for group in source_groups:
        for up_rel, local_rel, exact_text in _POLICY_SOURCE_MAPPING:
            zip_entry = f"sources/{group}/{up_rel}"
            local_file = repo_root / local_rel
            if zip_entry not in names:
                all_passed = False
                results.append({"source": group, "upstream": up_rel, "local": local_rel, "passed": False, "error": "missing_in_zip"})
                continue
            if not local_file.is_file():
                all_passed = False
                results.append({"source": group, "upstream": up_rel, "local": local_rel, "passed": False, "error": "missing_in_repo"})
                continue
            up_text = zf.read(zip_entry).decode("utf-8", errors="replace")
            loc_text = local_file.read_text(encoding="utf-8")
            if exact_text:
                up_norm = _normalize_text(up_text).splitlines()
                loc_norm = _normalize_text(loc_text).splitlines()
                diff = list(difflib.unified_diff(up_norm, loc_norm, fromfile=zip_entry, tofile=local_rel, lineterm=""))
                passed = len(diff) == 0
                if not passed:
                    all_passed = False
                results.append({
                    "source": group,
                    "upstream": up_rel,
                    "local": local_rel,
                    "exact_text_match": passed,
                    "diff_lines": len(diff),
                    "passed": passed,
                })
            else:
                non_import = _non_import_diff_lines(up_text, loc_text, zip_entry, local_rel)
                passed = len(non_import) == 0
                if not passed:
                    all_passed = False
                results.append({
                    "source": group,
                    "upstream": up_rel,
                    "local": local_rel,
                    "non_import_diff_lines": len(non_import),
                    "sample_diff": non_import[:10],
                    "passed": passed,
                })
    return {
        "passed": all_passed,
        "source_groups": source_groups,
        "all_archive_source_groups": all_source_groups,
        "local_general_skill_sha256": local_skill_sha256,
        "checks": results,
    }


def _reconstruct_raw_status(filtered_status: dict, task_input: dict, images: dict) -> dict:
    """Reconstruct pre-filter status so codex.decision_status() can be tested end-to-end."""
    raw_candidates = {}
    for gid, meta in filtered_status.get("grasp_candidate_index", {}).items():
        raw_candidates[gid] = {
            "grasp_id": gid,
            "arm": meta.get("arm"),
            "stage": meta.get("stage"),
            "grasp_verified": meta.get("grasp_verified"),
            "observation_id": "__prior_observation__",
        }
    for gid, cand in filtered_status.get("grasp_candidates", {}).items():
        raw_candidates[gid] = cand

    raw_status = {}
    for k, v in filtered_status.items():
        if k == "grasp_candidate_index":
            continue
        raw_status[k] = raw_candidates if k == "grasp_candidates" else v
    raw_status["instruction"] = task_input["instruction"]
    raw_status["context"] = task_input.get("context", "")
    raw_status["images"] = images
    return raw_status


def _max_numeric_diff(a, b) -> float:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return float("inf")
        return max((_max_numeric_diff(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return float("inf")
        return max((_max_numeric_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    return 0.0 if a == b else float("inf")


def _find_thread_start_reply(rpc_lines: list[str]) -> dict | None:
    for line in rpc_lines:
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("id") == 2 and "result" in obj:
            return obj["result"]
    return None


def _mock_codex_script() -> str:
    return textwrap.dedent("""\
        #!/usr/bin/env python3
        import json
        import os
        import sys
        from pathlib import Path

        record_path = Path(os.environ["MOCK_CODEX_LOG"])
        turn_idx = 0
        for raw in sys.stdin:
            msg = json.loads(raw)
            with record_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(msg, ensure_ascii=False) + "\\n")
            method = msg.get("method")
            req_id = msg.get("id")
            if method == "initialize":
                reply = {"id": req_id, "result": {"serverInfo": {"name": "mock-codex", "version": "1"}}}
            elif method == "initialized":
                continue
            elif method == "thread/start":
                reply = {
                    "id": req_id,
                    "result": {
                        "thread": {"id": "mock-thread-1", "ephemeral": True},
                        "model": msg["params"]["model"],
                        "modelProvider": "openai",
                    },
                }
            elif method == "turn/start":
                turn_idx += 1
                tid = f"mock-turn-{turn_idx}"
                sys.stdout.write(json.dumps({"id": req_id, "result": {"turn": {"id": tid}}}) + "\\n")
                sys.stdout.flush()
                if turn_idx == 1:
                    # Trigger a rab_public read-only tool call on turn 1
                    obs_id = None
                    for item in msg["params"]["input"]:
                        if item.get("type") == "text" and "\\n当前 observation_id：" in item.get("text", ""):
                            tail = item["text"].split("\\n当前 observation_id：", 1)[1]
                            obs_id = tail.split("\\n", 1)[0]
                            break
                    tool_req = {
                        "id": 900 + turn_idx,
                        "method": "item/tool/call",
                        "params": {
                            "threadId": msg["params"]["threadId"],
                            "turnId": tid,
                            "callId": f"mock-call-{turn_idx}",
                            "namespace": "rab_public",
                            "tool": "control_spec",
                            "arguments": {"observation_id": obs_id},
                        },
                    }
                    sys.stdout.write(json.dumps(tool_req) + "\\n")
                    sys.stdout.flush()
                    tool_resp = json.loads(sys.stdin.readline())
                    with record_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({"tool_response": tool_resp}, ensure_ascii=False) + "\\n")
                usage = {"total": {"totalTokens": 100 * turn_idx}, "last": {"totalTokens": 100, "inputTokens": 90, "cachedInputTokens": 0, "cacheWriteInputTokens": 0, "outputTokens": 10, "reasoningOutputTokens": 4}}
                sys.stdout.write(json.dumps({"method": "thread/tokenUsage/updated", "params": {"turnId": tid, "tokenUsage": usage}}) + "\\n")
                sys.stdout.write(json.dumps({
                    "method": "turn/completed",
                    "params": {
                        "turn": {
                            "id": tid,
                            "status": "completed",
                            "items": [{"type": "agentMessage", "phase": "final_answer", "text": "robo.wait(0.1)"}],
                        }
                    },
                }) + "\\n")
                sys.stdout.flush()
                continue
            elif method == "thread/unsubscribe":
                reply = {"id": req_id, "result": {"status": "unsubscribed"}}
            else:
                reply = {"id": req_id, "result": {}}
            sys.stdout.write(json.dumps(reply) + "\\n")
            sys.stdout.flush()
    """)


def verify_wire_protocol(
    *,
    task_source: dict,
    observation: dict,
    model: str = "gpt-6.2-sol",
    effort: str = "medium",
) -> dict:
    """Exercise real AppServerAgent wire serialization against a local mock stdio executable (zero network)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        mock_bin = root / "mock_codex.py"
        mock_bin.write_text(_mock_codex_script(), encoding="utf-8")
        mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)
        log_file = root / "mock_rpc.jsonl"

        tool_calls = []

        def handler(_obs, namespace, name, arguments):
            tool_calls.append({"namespace": namespace, "tool": name, "arguments": arguments})
            return {"ok": True, "echo_tool": name}

        # Write tiny placeholder PNG files for localImage entries
        img_paths = {}
        for role in observation["images"]:
            img = root / f"{role}.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")
            img_paths[role] = str(img)
        obs = {
            "prompt": observation["prompt"],
            "observation_id": observation["observation_id"],
            "images": img_paths,
            "input_sha256": observation.get("input_sha256"),
            "image_sha256": observation.get("image_sha256"),
        }

        sam_instructions = rab_codex.policy_instructions(True, task_source)
        sam_tools = rab_codex.tools(sam_available=True)
        nosam_instructions = rab_codex.policy_instructions(False, task_source)
        nosam_tools = rab_codex.tools(sam_available=False)

        options = {
            "executable": str(mock_bin),
            "model": model,
            "effort": effort,
            "event_idle_timeout_s": 30,
        }
        old_env = os.environ.get("MOCK_CODEX_LOG")
        os.environ["MOCK_CODEX_LOG"] = str(log_file)
        agent_dir = root / "agent"
        try:
            agent = AppServerAgent(
                agent_dir,
                options,
                instructions=sam_instructions,
                tools=sam_tools,
                tool_handler=handler,
            )
            try:
                reply1 = agent.decide(obs, timeout=30, feedback=None)
                reply2 = agent.decide(obs, timeout=30, feedback="Expected robo.<name>(...)")
            finally:
                agent.close()
        finally:
            if old_env is None:
                os.environ.pop("MOCK_CODEX_LOG", None)
            else:
                os.environ["MOCK_CODEX_LOG"] = old_env

        sent_records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        init_req = next(r for r in sent_records if r.get("method") == "initialize")
        thread_req = next(r for r in sent_records if r.get("method") == "thread/start")
        turns = [r for r in sent_records if r.get("method") == "turn/start"]
        tool_replies = [r for r in sent_records if "tool_response" in r]
        unsub_req = next(r for r in sent_records if r.get("method") == "thread/unsubscribe")
        agent_meta = json.loads((agent_dir / "agent.json").read_text(encoding="utf-8"))

        tp = thread_req["params"]
        expected_cfg = {
            "features": {
                "shell_tool": False,
                "multi_agent": False,
                "plugins": False,
                "apps": False,
                "view_image": False,
                "code_mode_host": False,
                "browser_use": False,
                "computer_use": False,
                "sleep_tool": False,
            },
            "web_search": "disabled",
            "project_doc_max_bytes": 0,
            "memories": {"use_memories": True, "generate_memories": False},
            "model_reasoning_effort": effort,
        }

        expected_t1 = [{"type": "text", "text": obs["prompt"] + "\n当前 observation_id：" + obs["observation_id"]}]
        for role, p in img_paths.items():
            expected_t1.extend([{"type": "text", "text": "当前图像：" + role}, {"type": "localImage", "path": p}])
        expected_t2 = [
            {
                "type": "text",
                "text": obs["prompt"]
                + "\n当前 observation_id："
                + obs["observation_id"]
                + "\n上一次返回未通过原语校验：Expected robo.<name>(...)",
            }
        ]
        for role, p in img_paths.items():
            expected_t2.extend([{"type": "text", "text": "当前图像：" + role}, {"type": "localImage", "path": p}])

        checks = {
            "initialize_experimental_api": init_req["params"].get("capabilities") == {"experimentalApi": True},
            "thread_model": tp.get("model") == model,
            "thread_ephemeral": tp.get("ephemeral") is True,
            "thread_approval_policy": tp.get("approvalPolicy") == "never",
            "thread_sandbox": tp.get("sandbox") == "read-only",
            "thread_environments_empty": tp.get("environments") == [],
            "thread_base_instructions_exact": tp.get("baseInstructions") == sam_instructions,
            "thread_dynamic_tools_exact": tp.get("dynamicTools") == sam_tools and len(sam_tools) == 17,
            "thread_nosam_tools_count": len(nosam_tools) == 15 and "SAM3 分割服务未配置" in nosam_instructions,
            "thread_config_exact": tp.get("config") == expected_cfg,
            "turn1_effort": turns[0]["params"].get("effort") == effort,
            "turn1_inputs_exact": turns[0]["params"].get("input") == expected_t1,
            "turn2_feedback_inputs_exact": turns[1]["params"].get("input") == expected_t2,
            "tool_call_dispatched": len(tool_calls) == 1 and tool_calls[0]["tool"] == "control_spec",
            "tool_reply_input_text": (
                len(tool_replies) == 1
                and tool_replies[0]["tool_response"]["result"]["success"] is True
                and tool_replies[0]["tool_response"]["result"]["contentItems"][0]["type"] == "inputText"
            ),
            "unsubscribe_sent": unsub_req["params"].get("threadId") == "mock-thread-1",
            "agent_released": agent_meta.get("state") == "released",
            "replies_received": reply1 == "robo.wait(0.1)" and reply2 == "robo.wait(0.1)",
        }
        return {"passed": all(checks.values()), "checks": checks}


def audit_prompt_archive(
    archive_path: str | Path,
    output_dir: str | Path,
    *,
    calibration_path: str | Path | None = None,
    repo_root: str | Path | None = None,
    group: str = "eval_medium_100",
    expected_model: str = "gpt-6.2-sol",
    expected_effort: str = "medium",
) -> dict:
    """Verify RAB Codex prompt-construction, tool schema, kinematics, and wire protocol parity over an archive."""
    archive = Path(archive_path).expanduser().resolve(strict=True)
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    root = Path(repo_root).expanduser().resolve() if repo_root else Path(__file__).resolve().parents[3]
    cal_file = (
        Path(calibration_path).expanduser().resolve(strict=True)
        if calibration_path
        else (root / "mobilerua/robots/agibot_g1/assets/robot_calibration.json").resolve(strict=True)
    )
    local_cal = json.loads(cal_file.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as cal_tmp, zipfile.ZipFile(archive) as zf:
        g1_model = G1Model(Path(cal_tmp) / "robot", str(cal_file))
        names = set(zf.namelist())
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        episodes = [e for e in manifest["episodes"] if e.get("group") == group]
        if not episodes:
            raise ValueError(f"No episodes found for group {group!r} in {archive}")
        active_sources = sorted({e["source"] for e in episodes if e.get("source")})
        source_check = _check_policy_source_parity(zf, root, active_sources=active_sources)
        local_skill_sha = source_check["local_general_skill_sha256"]

        all_tool_schemas = {t["name"]: t for t in rab_codex.tools(sam_available=True)}
        ep_reports = []
        wire_sample = None

        total_inputs = 0
        exact_prompt_matches = 0
        total_calls = 0
        completed_calls = 0
        validate_ok = 0
        format_retry_cases = []
        total_tools = 0
        unknown_tool_calls = 0
        tool_schema_errors = 0
        max_public_state_diff = 0.0
        max_tcp_pixel_diff = 0.0
        cal_numeric_mismatches = 0

        for ep in episodes:
            prefix = ep["path"] + "/"
            ti = json.loads(zf.read(prefix + "task_input.json").decode("utf-8"))
            skill_sha_match = ti.get("skill_sha256") == local_skill_sha
            skill_text_match = _normalize_text(ti.get("skill", "")) == _normalize_text(
                (root / "mobilerua/policies/rab/assets/skills/general.md").read_text(encoding="utf-8")
            )
            instr_sam = rab_codex.policy_instructions(True, ti)
            instr_nosam = rab_codex.policy_instructions(False, ti)
            instructions_assembled = (
                ti["instruction"] in instr_sam
                and ti["skill"] in instr_sam
                and (not ti.get("context") or ti["context"] in instr_sam)
                and "SAM3 分割服务未配置" in instr_nosam
            )

            ag = json.loads(zf.read(prefix + "agent/agent.json").decode("utf-8"))
            agent_meta_ok = (
                ag.get("backend") == "codex_app_server"
                and ag.get("model") == expected_model
                and ag.get("effort") == expected_effort
                and ag.get("ephemeral") is True
            )

            rpc_lines = zf.read(prefix + "agent/rpc_events.jsonl").decode("utf-8").splitlines()
            ts_reply = _find_thread_start_reply(rpc_lines)
            thread_rpc_ok = bool(
                ts_reply
                and ts_reply.get("model") == expected_model
                and ts_reply.get("reasoningEffort") == expected_effort
                and ts_reply.get("approvalPolicy") == "never"
                and (ts_reply.get("sandbox") or {}).get("type") == "readOnly"
                and (ts_reply.get("sandbox") or {}).get("networkAccess") is False
                and (ts_reply.get("thread") or {}).get("ephemeral") is True
            )

            # Calibration numeric parity
            ep_cal_entry = prefix + "robot_calibration.json"
            cal_ok = True
            if ep_cal_entry in names:
                ep_cal = json.loads(zf.read(ep_cal_entry).decode("utf-8"))
                clean_local = {k: v for k, v in local_cal.items() if k not in _CALIBRATION_IGNORE_KEYS}
                clean_ep = {k: v for k, v in ep_cal.items() if k not in _CALIBRATION_IGNORE_KEYS}
                if clean_local != clean_ep:
                    cal_ok = False
                    cal_numeric_mismatches += 1

            # Inputs & decision_status byte-for-byte parity
            ai_files = sorted(
                n for n in names
                if n.startswith(prefix + "inputs/") and "/agent_input_" in n and n.endswith(".json")
            )
            ep_inputs = 0
            ep_exact_prompts = 0
            ep_step0_ps_diff = 0.0
            ep_step0_tp_diff = 0.0
            ep_public_align_ok = True

            for idx, aif in enumerate(ai_files):
                total_inputs += 1
                ep_inputs += 1
                ai = json.loads(zf.read(aif).decode("utf-8"))
                if wire_sample is None:
                    wire_sample = (ti, ai)
                if tuple(ai.get("images", {}).keys()) not in _IMAGE_ROLE_SETS:
                    ep_public_align_ok = False

                num = int(aif.rsplit("agent_input_", 1)[1].split(".")[0])
                sep = "\n当前公开状态与反馈：\n"
                if sep not in ai["prompt"]:
                    continue
                head, body = ai["prompt"].split(sep, 1)
                st = json.loads(body)
                if head != f"回合：{st['episode_id']}；请求：{num + 1}":
                    continue

                pub_path = aif.rsplit("/", 1)[0] + "/public.json"
                pub = json.loads(zf.read(pub_path).decode("utf-8"))
                if (
                    pub["episode_id"] != st["episode_id"]
                    or pub["step"] != st["step"]
                    or pub["time_s"] != st["time_s"]
                    or any(k in st for k in ("instruction", "context", "images"))
                ):
                    ep_public_align_ok = False

                raw_st = _reconstruct_raw_status(st, ti, ai["images"])
                re_st = rab_codex.decision_status(raw_st)
                re_prompt = f"回合：{st['episode_id']}；请求：{num + 1}\n当前公开状态与反馈：\n" + json.dumps(
                    re_st, ensure_ascii=False
                )
                if re_prompt == ai["prompt"]:
                    exact_prompt_matches += 1
                    ep_exact_prompts += 1

                if idx == 0:
                    re_ps = g1_model.state(pub)
                    sizes = st["image_dimensions_wh"]
                    re_tp = {
                        arm: {
                            cam: project(g1_model.intrinsic(cam, *sizes[cam]), g1_model.camera(pub, cam), g1_model.fk(pub, link)[:3, 3])
                            for cam in sizes
                        }
                        for arm, link in TCP.items()
                    }
                    ep_step0_ps_diff = _max_numeric_diff(re_ps, st["public_state"])
                    ep_step0_tp_diff = _max_numeric_diff(re_tp, st["tcp_pixels"])
                    max_public_state_diff = max(max_public_state_diff, ep_step0_ps_diff)
                    max_tcp_pixel_diff = max(max_tcp_pixel_diff, ep_step0_tp_diff)

            # Calls & retries parity
            call_files = sorted(n for n in names if n.startswith(prefix + "agent/") and n.endswith("calls.jsonl"))
            calls_by_obs: dict[str, list[dict]] = {}
            ep_calls = 0
            ep_bad_without_retry = 0
            for cf in call_files:
                for line in zf.read(cf).decode("utf-8").splitlines():
                    if not line.strip():
                        continue
                    total_calls += 1
                    ep_calls += 1
                    rec = json.loads(line)
                    calls_by_obs.setdefault(rec.get("observation_id", ""), []).append(rec)
                    if rec.get("status") == "completed" and rec.get("response"):
                        completed_calls += 1
                        code = rec["response"].strip()
                        try:
                            validate_motion(code, robot_type=Executor, motions=MOTIONS)
                            validate_ok += 1
                        except (SyntaxError, ValueError) as exc:
                            format_retry_cases.append({
                                "episode_dir": ep["path"],
                                "observation_id": rec.get("observation_id"),
                                "rejected_response": code,
                                "error": str(exc),
                            })
            # Verify every rejected response had a subsequent recorded turn on same observation_id
            for bad_case in format_retry_cases:
                if bad_case["episode_dir"] == ep["path"]:
                    seq = calls_by_obs.get(bad_case["observation_id"], [])
                    if len(seq) < 2:
                        ep_bad_without_retry += 1

            # Public tool calls schema parity
            tool_files = sorted(n for n in names if n.startswith(prefix + "agent/") and n.endswith("public_tools.jsonl"))
            ep_tools = 0
            ep_tool_errors = 0
            for tf in tool_files:
                for line in zf.read(tf).decode("utf-8").splitlines():
                    if not line.strip():
                        continue
                    total_tools += 1
                    ep_tools += 1
                    rec = json.loads(line)
                    tname = rec.get("tool")
                    if tname not in all_tool_schemas:
                        unknown_tool_calls += 1
                        ep_tool_errors += 1
                        continue
                    if rec.get("success") is True and isinstance(rec.get("arguments"), dict):
                        schema = all_tool_schemas[tname]["inputSchema"]
                        args = rec["arguments"]
                        allowed = set(schema["properties"].keys())
                        required = set(schema.get("required", []))
                        if (set(args.keys()) - allowed) or (required - set(args.keys())):
                            tool_schema_errors += 1
                            ep_tool_errors += 1

            ep_passed = bool(
                skill_sha_match
                and skill_text_match
                and instructions_assembled
                and agent_meta_ok
                and thread_rpc_ok
                and cal_ok
                and ep_public_align_ok
                and ep_inputs > 0
                and ep_exact_prompts == ep_inputs
                and ep_step0_ps_diff <= 1e-12
                and ep_step0_tp_diff <= 1e-11
                and ep_bad_without_retry == 0
                and ep_tool_errors == 0
            )
            ep_reports.append({
                "id": ep["id"],
                "task": ep["task"],
                "episode": ep["episode"],
                "source": ep["source"],
                "inputs": ep_inputs,
                "exact_prompts": ep_exact_prompts,
                "calls": ep_calls,
                "tools": ep_tools,
                "step0_public_state_max_diff": ep_step0_ps_diff,
                "step0_tcp_pixels_max_diff": ep_step0_tp_diff,
                "passed": ep_passed,
            })

        if wire_sample is None:
            raise RuntimeError("No agent_input JSON found to run wire-protocol verification")
        wire_check = verify_wire_protocol(
            task_source=wire_sample[0],
            observation=wire_sample[1],
            model=expected_model,
            effort=expected_effort,
        )

    episodes_jsonl = output / "prompt-parity-episodes.jsonl"
    episodes_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ep_reports) + "\n",
        encoding="utf-8",
    )

    all_eps_passed = all(r["passed"] for r in ep_reports)
    passed = bool(
        source_check["passed"]
        and wire_check["passed"]
        and all_eps_passed
        and exact_prompt_matches == total_inputs
        and cal_numeric_mismatches == 0
        and unknown_tool_calls == 0
        and tool_schema_errors == 0
        and max_public_state_diff <= 1e-12
        and max_tcp_pixel_diff <= 1e-11
    )

    summary = {
        "schema_version": 1,
        "mode": "rab_prompt_construction_parity",
        "archive": str(archive),
        "group": group,
        "expected_model": expected_model,
        "expected_effort": expected_effort,
        "episodes_checked": len(ep_reports),
        "episodes_passed": sum(1 for r in ep_reports if r["passed"]),
        "inputs_checked": total_inputs,
        "prompts_exact_match": exact_prompt_matches,
        "calls_checked": total_calls,
        "completed_calls": completed_calls,
        "validator_passed_calls": validate_ok,
        "format_error_retries_in_archive": format_retry_cases,
        "public_tools_checked": total_tools,
        "unknown_tool_calls": unknown_tool_calls,
        "tool_schema_errors": tool_schema_errors,
        "calibration_numeric_mismatches": cal_numeric_mismatches,
        "step0_public_state_max_abs_diff": max_public_state_diff,
        "step0_tcp_pixels_max_abs_diff": max_tcp_pixel_diff,
        "source_parity": source_check,
        "wire_protocol": wire_check,
        "redaction_boundary": {
            "redacted_fields": ["skill_path", "input_sources.skill_source", "cwd"],
            "recorded_input_sha256_is_pre_redaction": True,
            "note": "Post-redaction paths are preserved consistently; server hidden context and compressed summaries are outside zip logs.",
        },
        "episodes_report": str(episodes_jsonl),
        "passed": passed,
    }
    write_json(output / "prompt-parity-summary.json", summary)
    return summary
