"""Interrupt a divergent command using acknowledged public joint feedback."""
from mobilerua.planning.rab.body import LIFT_JOINT, LIFT_TOLERANCE
from mobilerua.robots.agibot_g1.model import COMMANDS


GRIPPERS = ('idx41_gripper_l_outer_joint1', 'idx81_gripper_r_outer_joint1')


def joint_tolerance(name):
    return LIFT_TOLERANCE if name == LIFT_JOINT else .04


def tracking_feedback(observation, targets, limits):
    issues = []
    for name in COMMANDS:
        # A blocked gripper can be the intended contact; closure has its own
        # measured-aperture and visual checks.
        if name in GRIPPERS:
            continue
        actual, target = float(observation['joints'][name]), float(targets[name])
        low, high = limits[name]
        tolerance = joint_tolerance(name)
        outside = max(low - actual, actual - high, 0.)
        error = actual - target
        # Ordinary lag still uses the trajectory follower's settling logic.
        # Eight arrival tolerances or a measured limit violation is a failed
        # tracking sample, not a reason to keep driving the remaining path.
        if abs(error) > 8*tolerance or outside > tolerance:
            issues.append(dict(joint=name, unit='m' if name == LIFT_JOINT else 'rad',
                measured=actual, commanded=target, error=error,
                limits=[low, high], outside_limit=outside))
    if not issues:
        return None
    return dict(step=observation['step'], status='tracking_diverged', issues=issues,
        source='current public joint positions and acknowledged command targets',
        guidance='The current primitive stopped at this acknowledged sample. Inspect the new '
                 'images and joint errors, then choose a smaller movement, lower speed_scale, '
                 'or a different approach. Other motion interfaces remain available; '
                 'waiting alone does not repair a blocked posture. '
                 'Unrequested joints retain their acknowledged targets during this fault. '
                 'For an out-of-limit measured joint, preview_joints and set_joint_positions '
                 'accept legal explicit targets and first attempt measured boundary recovery; '
                 'worsening or stalled recovery returns control for a new decision.')


class TrackingDeviation(ValueError):
    def __init__(self, feedback):
        self.feedback = feedback
        names = ', '.join(item['joint'] for item in feedback['issues'])
        super().__init__(f"Joint tracking diverged at step {feedback['step']}: {names}. "
                         'Read joint_tracking and replan from the current observation.')
