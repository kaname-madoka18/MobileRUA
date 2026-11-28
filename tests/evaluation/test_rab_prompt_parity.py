"""RAB Codex 提示词构造一致性、工具模式与协议链路单元测试（零模型调用）。"""
import hashlib
import json
from pathlib import Path
import zipfile

from mobilerua.evaluation.rab.prompt_parity import audit_prompt_archive, verify_wire_protocol
from mobilerua.policies.rab import codex as rab_codex


def _sample_task_source(repo_root: Path) -> dict:
    skill = (repo_root / "mobilerua/policies/rab/assets/skills/general.md").read_text(encoding="utf-8")
    return {
        "instruction": "Touch the red mug with either gripper.",
        "context": "Household context: keep objects steady.",
        "skill": skill,
        "skill_sha256": hashlib.sha256(
            (repo_root / "mobilerua/policies/rab/assets/skills/general.md").read_bytes()
        ).hexdigest(),
    }


def test_policy_instructions_and_tools_sam_toggle():
    repo_root = Path(__file__).resolve().parents[2]
    src = _sample_task_source(repo_root)

    with_sam = rab_codex.policy_instructions(True, src)
    without_sam = rab_codex.policy_instructions(False, src)
    assert src["instruction"] in with_sam
    assert src["context"] in with_sam
    assert src["skill"] in with_sam
    assert "SAM3 分割服务未配置" not in with_sam
    assert "SAM3 分割服务未配置" in without_sam

    tools_sam = rab_codex.tools(sam_available=True)
    tools_nosam = rab_codex.tools(sam_available=False)
    assert len(tools_sam) == 17
    assert len(tools_nosam) == 15
    assert {"segment", "locate"} == {t["name"] for t in tools_sam} - {t["name"] for t in tools_nosam}
    for tool in tools_sam:
        assert tool["namespace"] == "rab_public"
        schema = tool["inputSchema"]
        assert "observation_id" in schema["required"]
        assert schema["additionalProperties"] is False


def test_decision_status_filters_old_candidates_into_index():
    status = {
        "episode_id": "ep-1",
        "observation_id": "ep-1:10:abc",
        "step": 10,
        "instruction": "Pick cup",
        "context": "ctx",
        "images": {"head": "/tmp/h.png"},
        "grasp_candidates": {
            "g0": {"grasp_id": "g0", "arm": "left", "stage": "previewed", "grasp_verified": None, "observation_id": "ep-1:0:old"},
            "g1": {"grasp_id": "g1", "arm": "right", "stage": "previewed", "grasp_verified": None, "observation_id": "ep-1:1:old"},
            "g2": {"grasp_id": "g2", "arm": "right", "stage": "previewed", "grasp_verified": None, "observation_id": "ep-1:2:old"},
            "g3": {"grasp_id": "g3", "arm": "right", "stage": "previewed", "grasp_verified": None, "observation_id": "ep-1:3:old"},
            "g4": {"grasp_id": "g4", "arm": "right", "stage": "previewed", "grasp_verified": None, "observation_id": "ep-1:10:abc"},
        },
    }
    filtered = rab_codex.decision_status(status)
    assert not any(k in filtered for k in ("images", "instruction", "context"))
    assert list(filtered["grasp_candidates"].keys()) == ["g1", "g2", "g3", "g4"]
    assert filtered["grasp_candidate_index"] == {
        "g0": {"arm": "left", "stage": "previewed", "grasp_verified": None}
    }


def test_wire_protocol_with_mock_app_server():
    repo_root = Path(__file__).resolve().parents[2]
    src = _sample_task_source(repo_root)
    obs = {
        "prompt": "回合：ep-1；请求：1\n当前公开状态与反馈：\n{}",
        "observation_id": "ep-1:0:deadbeef",
        "images": {"head": "h.png", "left": "l.png", "right": "r.png", "navigation": "n.png"},
        "input_sha256": "0" * 64,
        "image_sha256": {"head": "a", "left": "b", "right": "c", "navigation": "d"},
    }
    res = verify_wire_protocol(task_source=src, observation=obs)
    assert res["passed"] is True, res


def test_audit_prompt_archive_synthetic_zip(tmp_path):
    from mobilerua.robots.agibot_g1.model import G1Model, STATE_NAMES, TCP
    from mobilerua.perception.rab.calibrated_rays import project

    repo_root = Path(__file__).resolve().parents[2]
    cal_path = repo_root / "mobilerua/robots/agibot_g1/assets/robot_calibration.json"
    g1_model = G1Model(tmp_path / "robot", str(cal_path))

    src = _sample_task_source(repo_root)
    ep_id = "synth-ep-001"
    obs_id = f"{ep_id}:0:0123456789abcdef"
    pub0 = {
        "episode_id": ep_id,
        "step": 0,
        "time_s": 0.0,
        "instruction": src["instruction"],
        "context": src["context"],
        "image_step": 0,
        "joints": {name: 0.0 for name in STATE_NAMES},
        "base_state": {
            "position_world_m": [0.0, 0.0, 0.0],
            "orientation_world_xyzw": [0.0, 0.0, 0.0, 1.0],
            "yaw_world_unwrapped_rad": 0.0,
            "linear_velocity_world_m_s": [0.0, 0.0, 0.0],
            "angular_velocity_world_rad_s": [0.0, 0.0, 0.0],
        },
    }
    sizes = {"head": [640, 480], "left": [640, 480], "right": [640, 480]}
    tcp_pixels = {
        arm: {
            cam: project(g1_model.intrinsic(cam, *sizes[cam]), g1_model.camera(pub0, cam), g1_model.fk(pub0, link)[:3, 3])
            for cam in sizes
        }
        for arm, link in TCP.items()
    }
    raw_status = {
        "episode_id": ep_id,
        "observation_id": obs_id,
        "step": 0,
        "time_s": 0.0,
        "instruction": src["instruction"],
        "context": src["context"],
        "images": {"head": "h.png", "left": "l.png", "right": "r.png"},
        "public_state": g1_model.state(pub0),
        "grasp_candidates": {},
        "image_dimensions_wh": sizes,
        "tcp_pixels": tcp_pixels,
    }
    prompt = f"回合：{ep_id}；请求：1\n当前公开状态与反馈：\n" + json.dumps(
        rab_codex.decision_status(raw_status), ensure_ascii=False
    )
    agent_input = {
        "prompt": prompt,
        "images": {"head": "a/h.png", "left": "a/l.png", "right": "a/r.png"},
        "observation_id": obs_id,
        "input_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "image_sha256": {"head": "h", "left": "l", "right": "r"},
    }

    ep_rel = "eval_medium_100/episodes/001_synth_ep0"
    zip_path = tmp_path / "synth.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for up_rel, local_rel in (
            ("src/agent/app_server.py", "mobilerua/policies/rab/app_server.py"),
            ("src/benchmarks/rab/agent/codex.py", "mobilerua/policies/rab/codex.py"),
            ("src/benchmarks/rab/agent/posture_feedback.py", "mobilerua/policies/rab/posture_feedback.py"),
            ("src/benchmarks/rab/agent/wait_feedback.py", "mobilerua/policies/rab/wait_feedback.py"),
            ("src/benchmarks/rab/tasks/skill/general.md", "mobilerua/policies/rab/assets/skills/general.md"),
        ):
            zf.writestr(f"sources/source-01/{up_rel}", (repo_root / local_rel).read_text(encoding="utf-8"))
        zf.writestr("manifest.json", json.dumps({"episodes": [{"group": "eval_medium_100", "id": "001", "task": "synth", "episode": 0, "source": "source-01", "path": ep_rel}]}))
        zf.writestr(f"{ep_rel}/task_input.json", json.dumps(src, ensure_ascii=False))
        zf.writestr(f"{ep_rel}/robot_calibration.json", cal_path.read_text(encoding="utf-8"))
        zf.writestr(f"{ep_rel}/agent/agent.json", json.dumps({"backend": "codex_app_server", "model": "gpt-6.2-sol", "effort": "medium", "ephemeral": True}))
        zf.writestr(
            f"{ep_rel}/agent/rpc_events.jsonl",
            json.dumps({"id": 2, "result": {"model": "gpt-6.2-sol", "reasoningEffort": "medium", "approvalPolicy": "never", "sandbox": {"type": "readOnly", "networkAccess": False}, "thread": {"ephemeral": True}}}) + "\n",
        )
        zf.writestr(
            f"{ep_rel}/agent/calls.jsonl",
            "\n".join([
                json.dumps({"observation_id": obs_id, "status": "completed", "response": "robo.bad_call(1)"}),
                json.dumps({"observation_id": obs_id, "status": "completed", "response": "robo.wait(0.1)"}),
            ]) + "\n",
        )
        zf.writestr(
            f"{ep_rel}/agent/public_tools.jsonl",
            json.dumps({"tool": "control_spec", "success": True, "arguments": {"observation_id": obs_id}}) + "\n",
        )
        zf.writestr(f"{ep_rel}/inputs/000000_01234567/public.json", json.dumps(pub0, ensure_ascii=False))
        zf.writestr(f"{ep_rel}/inputs/000000_01234567/agent_input_0000.json", json.dumps(agent_input, ensure_ascii=False))

    summary = audit_prompt_archive(zip_path, tmp_path / "parity-out", repo_root=repo_root)
    assert summary["passed"] is True
    assert summary["episodes_passed"] == 1
    assert summary["prompts_exact_match"] == 1
    assert summary["public_tools_checked"] == 1
    assert len(summary["format_error_retries_in_archive"]) == 1
