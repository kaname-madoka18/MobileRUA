"""RoboHarness R1Pro controller layout, expressed in named public fields."""
from mobilerua.robots.r1_pro.control.model import ACTION_NAMES, ACTION_SLICES, PROPRIO_SLICES, FINGER_INDICES, validate_action

ACTION_DIM = 27
PROPRIO_DIM = 65
ARM_DOF = 8
BODY_ACTION_INDICES = tuple(range(3, 15)) + tuple(range(17, 25))
BASE_ACTION_INDICES = (0, 1, 2)
FINGER_ACTION_INDICES = tuple(FINGER_INDICES)
GRIPPER_EFFORT_LIMIT_N = 20.0
ROBOT_PROFILE = 'r1pro_8dof_hf250'
# User-approved navigation measurement tolerance: rad for revolute joints,
# metres for prismatic fingers. It never changes state or physical limits.
NAVIGATION_JOINT_POSITION_TOLERANCE = 1e-3


def validate_native_action(action):
    """Use the target robot's existing finite, joint and effort limits."""
    import numpy as np
    return validate_action(np.asarray(action).tolist())
