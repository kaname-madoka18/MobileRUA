"""Verify first-party R1 Pro tool resolution, control alias, and B1K primitive validation."""
from pathlib import Path

import pytest

from mobilerua.commands.b1k.protocol import MOTIONS, validate_action
from mobilerua.commands.b1k.r1_pro_tools import NAVIGATION_NAMES, TOOL_NAMES, tool_module, tool_spec
from mobilerua.manipulation.b1k.r1_pro_control import R1ProControl, RoboHarnessControl
from mobilerua.robots.r1_pro.control.model import URDF as R1_PRO_URDF


def test_first_party_r1_pro_tools_and_control():
    root = Path(__file__).resolve().parents[2]
    if not R1_PRO_URDF.is_file() or not (root / 'mobilerua/robots/r1_pro/geometry/assets/r1pro_gripper_geometry_3mm.npz').is_file():
        pytest.skip('External R1 Pro asset bundle not bound; run mobilerua.robots.r1_pro.asset_cache bind')
    assert R1ProControl is RoboHarnessControl
    assert R1_PRO_URDF.is_file()
    assert len(TOOL_NAMES) == 21
    assert len(MOTIONS) == 28
    assert 'navigate_to' in NAVIGATION_NAMES
    for name in TOOL_NAMES:
        mod = tool_module(name)
        assert mod.__name__.startswith('mobilerua.robots.r1_pro.tools.')
        schema, desc = tool_spec(name)
        assert isinstance(schema, dict) and isinstance(desc, str)


def test_b1k_protocol_accepts_core_primitives():
    samples = [
        "robo.adjust_height(upward=0.05)",
        "robo.adjust_pitch(degree=10.0)",
        "robo.adjust_left_eef_pose_in_head_frame(x=0.02)",
        "robo.navigate_to([1.0, 2.0, 0.0])",
        "robo.retreat(distance=0.25)",
        "robo.open_gripper('left')",
        "robo.reset_body()",
        "robo.wait(10)",
    ]
    for line in samples:
        assert validate_action(line)
