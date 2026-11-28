"""Explicit G1 lift motion using the existing native joint trajectory player."""
import numpy as np
from mobilerua.manipulation.rab.kinematic_trajectory import sample_waypoints

LIFT_JOINT = 'idx01_body_joint1'
LIFT_VELOCITY = .06  # metres / second
LIFT_ACCELERATION = .12  # metres / second squared
LIFT_TOLERANCE = .005  # measured metres


def lift_plan(observation, height, joint_limits):
    height = float(height)
    low, high = joint_limits[LIFT_JOINT]
    if not np.isfinite(height) or not low <= height <= high:
        raise ValueError('Body height must be within native lift limits in metres')
    current = float(observation['joints'][LIFT_JOINT])
    if not np.isfinite(current) or not low-LIFT_TOLERANCE <= current <= high+LIFT_TOLERANCE:
        raise ValueError('Measured body height outside native lift limits')
    # Project only the initial command onto the native limit, as at admission.
    # Preserve the measured feedback, including tiny limit overshoot.
    command_start = float(np.clip(current, low, high))
    return dict(status='planned', planner_backend='g1_body_lift', dt=.05,
                joint_names=[LIFT_JOINT], joint_units={LIFT_JOINT: 'm'},
                joint_tolerances={LIFT_JOINT: LIFT_TOLERANCE},
                trajectory=sample_waypoints([[command_start], [height]], dt=.05,
                    velocity=LIFT_VELOCITY, acceleration=LIFT_ACCELERATION).tolist())


def lift_seconds(delta):
    return max(1.875*abs(delta)/LIFT_VELOCITY,
               (5.774*abs(delta)/LIFT_ACCELERATION)**.5) + .5
