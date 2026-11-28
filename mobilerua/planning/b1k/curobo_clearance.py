"""R1Pro native optimizer clearance defaults."""
from mobilerua.planning.b1k.common.curobo_clearance import configure_native_clearance

MARGIN_M = .001
WEIGHT_SCALE = 10.
LINKS = tuple(f'{arm}_arm_link{i}' for arm in ('left','right') for i in range(1,8)) + (
    'torso_link2','torso_link3','torso_link4') + tuple(
    f'{arm}_gripper_finger_link{i}' for arm in ('left','right') for i in (1,2))


def configure_optimizer_clearance(planner):
    return configure_native_clearance(planner, links=LINKS, margin_m=MARGIN_M, weight_scale=WEIGHT_SCALE)
