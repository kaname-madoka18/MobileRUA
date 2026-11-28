"""Regression tests for the B1K sandboxed cell execution runtime."""
from __future__ import annotations

import importlib.util
import io
import pytest
from PIL import Image

from mobilerua.commands.b1k.cell_runtime import ArmToolkit, EpisodeFinished, Ledger
from mobilerua.commands.b1k.robot import BehaviorRobot


def _png_bytes(color=(10, 20, 30)):
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeBackend:
    def __init__(self):
        self.calls = []
        self._steps = 10
        self._solved = False
        self.cancelled = False

    def _envelope(self, inner):
        arm = {
            "joints": [0.0] * 7,
            "tcp_pos": [0.2, 0.3, 0.9],
            "eef_pos": [0.2, 0.3, 0.9],
            "approach": [1.0, 0.0, 0.0],
            "opening": 1.0,
            "width_m": 0.08,
            "holding": False,
        }
        return {
            "step": self._steps,
            "terminated": self._solved,
            "truncated": False,
            "state": {
                "step": self._steps,
                "task": "demo_task",
                "base_pose": [0.0, 0.0, 0.0],
                "trunk": [0.0, 0.0, 0.0, 0.0],
                "left": arm,
                "right": dict(arm, eef_pos=[0.2, -0.3, 0.9], tcp_pos=[0.2, -0.3, 0.9]),
                "tracking_status": "tracking",
                "torso_status": {},
            },
            "log": {"result": inner},
        }

    def execute_tool(self, name, input_dict):
        self.calls.append((name, dict(input_dict)))
        if name == "view_env_state":
            return self._envelope({})
        if name == "wait":
            self._steps += int(input_dict.get("max_steps", 1))
            return self._envelope({"ok": True, "reached": True, "status": "completed"})
        return self._envelope({"ok": True, "reached": True, "status": "completed"})

    def solved(self):
        return self._solved

    def artifact(self, name, step=-1):
        return _png_bytes()

    def env_steps(self):
        return self._steps

    def cancel(self):
        self.cancelled = True


def test_cell_runtime_persistent_namespace_ledger_and_sandbox(tmp_path):
    backend = _FakeBackend()
    ledger = Ledger()
    robo = BehaviorRobot(backend, ledger=ledger)
    toolkit = ArmToolkit(
        robo,
        arm="cells",
        workspace=tmp_path / "cells",
        images="on-demand",
        feedback="rich",
        max_turns=None,
    )

    assert importlib.util.find_spec("mobilerua.commands.b1k.pyrualean") is None
    assert [spec["name"] for spec in toolkit.get_tools_spec()] == ["python", "finish"]

    res1 = toolkit.execute_tool("python", {"code": "x = 2 + 3\nprint('ok')\nx"})
    assert res1.result["cell"] == 1
    assert res1.result["value"] == "5"
    assert res1.result["stdout"] == "ok\n"
    assert res1.result["moved"] is False

    res2 = toolkit.execute_tool(
        "python",
        {"code": "robo.show('head')\nres = robo.wait(5)\nres.status, x"},
    )
    assert res2.result["cell"] == 2
    assert res2.result["moved"] is True
    assert res2.result["env_steps"] == 5
    assert res2.result["value"] == "('completed', 5)"
    assert res2.result["images"] == ["head.png"]
    assert len(res2.images) == 1
    assert ledger.stateful_calls() == 1

    res_blocked = toolkit.execute_tool("python", {"code": "obj.__globals__"})
    assert "SandboxError:" in res_blocked.result["exception"]

    res_import = toolkit.execute_tool("python", {"code": "import os"})
    assert "ImportError:" in res_import.result["exception"]


def test_episode_finished_bypasses_exception_handler_and_program_arm_rejected(tmp_path):
    assert issubclass(EpisodeFinished, BaseException)
    assert not issubclass(EpisodeFinished, Exception)

    backend = _FakeBackend()
    backend._solved = True
    robo = BehaviorRobot(backend)
    toolkit = ArmToolkit(robo, arm="cells", workspace=tmp_path / "cells")

    res = toolkit.execute_tool(
        "python",
        {
            "code": (
                "try:\n"
                "    robo.wait(1)\n"
                "    robo.wait(1)\n"
                "except Exception:\n"
                "    caught = True\n"
            )
        },
    )
    assert res.result["episode_finished"] == "terminated"

    with pytest.raises(ValueError, match="arm must be one of"):
        ArmToolkit(robo, arm="program", workspace=tmp_path / "unused")
