"""AgiBot G1 静态模型、URDF 导出、FK 与 22 维原生环境边界测试。"""
import numpy as np
import pytest

from mobilerua import create_environment
from mobilerua.robots.agibot_g1.model import ARMS, COMMANDS, G1Model, STATE_NAMES, TCP


class _DummyEnv:
    def __init__(self):
        self.actions = []

    def reset(self, *args, **kwargs):
        return {"step": 0}

    def step(self, action):
        self.actions.append(list(action))
        return {"step": len(self.actions)}


def test_agibot_g1_model_urdf_fk_and_self_collision(tmp_path):
    assert len(COMMANDS) == 20
    assert len(STATE_NAMES) == 34
    assert len(ARMS["left"]) == 7
    assert len(ARMS["right"]) == 7
    cal = (
        __import__("pathlib").Path(__file__).resolve().parents[2]
        / "mobilerua/robots/agibot_g1/assets/robot_calibration.json"
    )
    model = G1Model(tmp_path / "g1", calibration=cal)
    assert (tmp_path / "g1/g1.urdf").is_file()
    obs = {
        "joints": {name: 0.0 for name in STATE_NAMES},
        "base_state": {
            "position_world_m": [0.0, 0.0, 0.0],
            "orientation_world_xyzw": [0.0, 0.0, 0.0, 1.0],
        },
    }
    left_pose = model.fk(obs, TCP["left"], frame="base")
    right_pose = model.fk(obs, TCP["right"], frame="base")
    assert left_pose.shape == (4, 4)
    assert right_pose.shape == (4, 4)
    assert left_pose[1, 3] > 0.0
    assert right_pose[1, 3] < 0.0
    # Neutral zero posture is self-collision free
    assert model.self_collision.overlaps(obs["joints"]) == {}
    assert model.self_collision.path(obs["joints"], ARMS["left"], [np.zeros(7)]) is None


def test_rab_native_env_enforces_22_dim_actions():
    inner = _DummyEnv()
    env = create_environment("rab", native_env=inner)
    assert env.reset()["step"] == 0
    assert env.step(np.zeros(22, dtype=np.float32))["step"] == 1
    assert env.applied_steps == 1
    with pytest.raises(ValueError, match="22-value"):
        env.step(np.zeros(27, dtype=np.float32))
