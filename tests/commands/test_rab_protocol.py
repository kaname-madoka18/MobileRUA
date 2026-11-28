"""RAB 原语字面量白名单与语法拒绝测试。"""
import pytest

from mobilerua.commands.rab.protocol import validate_motion
from mobilerua.envs.rab.executor import Executor, MOTIONS


def test_rab_motion_whitelist_accepts_all_14_primitives():
    samples = [
        "robo.move_to([0.1, 0.2, 0.8], arm='left')",
        "robo.move_delta([0.0, 0.0, 0.05], arm='right', frame='map')",
        "robo.set_gripper('left', robo.OPEN)",
        "robo.set_gripper('right', robo.CLOSE, grasp_id='abc123')",
        "robo.set_gripper_position('left', 0.4)",
        "robo.set_head(yaw=0.1, pitch=-0.2)",
        "robo.set_body_height(0.15)",
        "robo.set_body_pitch(0.1)",
        "robo.set_body_pose(height=0.2, pitch=0.1)",
        "robo.set_joint_positions({'idx01_body_joint1': 0.1})",
        "robo.home(arm='both')",
        "robo.navigate_to([1.0, 2.0])",
        "robo.navigate_arrow([10, 10], [20, 20])",
        "robo.retreat(distance=0.2)",
        "robo.drive_base(forward=0.1, seconds=1.0)",
        "robo.wait(1.0)",
    ]
    for code in samples:
        name = validate_motion(code, robot_type=Executor, motions=MOTIONS)
        assert name in MOTIONS


@pytest.mark.parametrize(
    "bad_code",
    [
        "import os",
        "robo.move_to([0.1, 0.2, 0.8])\nrobo.wait(1)",
        "robo.unknown_motion()",
        "robo.move_to([1 + 1, 0, 0])",
        "move_to([0, 0, 0])",
    ],
)
def test_rab_motion_rejects_non_literal_or_unknown_calls(bad_code):
    with pytest.raises((SyntaxError, ValueError)):
        validate_motion(bad_code, robot_type=Executor, motions=MOTIONS)
