"""Named access to all G1 native command joints, in their physical units."""
from copy import deepcopy
import numpy as np
from mobilerua.manipulation.rab.kinematic_trajectory import sample_waypoints
from mobilerua.robots.agibot_g1.model import COMMANDS, TCP
from mobilerua.planning.rab.body import LIFT_JOINT, LIFT_VELOCITY, LIFT_ACCELERATION, LIFT_TOLERANCE

PITCH_JOINT = 'idx02_body_joint2'
BODY_JOINTS = (LIFT_JOINT, PITCH_JOINT)


def hand_motion_preview(model, observation, plan, held=None):
    """Sample both TCP paths from public FK, without inferring scene clearance."""
    indices = np.unique(np.linspace(0, len(plan['trajectory'])-1,
                                   min(9, len(plan['trajectory'])), dtype=int))
    result = {}
    for side, link in TCP.items():
        start = model.fk(observation, link)[:3, 3]
        samples = []
        synthetic = deepcopy(observation)
        if held is not None:synthetic['joints'].update(held)
        for index in indices:
            synthetic['joints'].update(zip(plan['joint_names'], plan['trajectory'][index]))
            xyz = model.fk(synthetic, link)[:3, 3]
            samples.append(dict(trajectory_step=int(index), xyz=xyz.tolist()))
        result[side] = dict(start_xyz=start.tolist(), samples=samples,
            maximum_sampled_displacement_m=max(float(np.linalg.norm(np.asarray(s['xyz'])-start)) for s in samples))
    return dict(frame='map', source='current measured joints and public robot FK',
                collision_checking=False, hands=result)


def timing(speed_scale):
    speed_scale = float(speed_scale)
    if not np.isfinite(speed_scale) or not 0 < speed_scale <= 1:
        raise ValueError('speed_scale must be in (0, 1], relative to existing trajectory speeds')
    return speed_scale


def targets_in_bounds(targets, limits, allowed=COMMANDS):
    if not isinstance(targets, dict) or not targets or not set(targets) <= set(allowed):
        raise ValueError('Supply a nonempty mapping of active command joint names to positions')
    result = {n: float(v) for n, v in targets.items()}
    for n, value in result.items():
        if not np.isfinite(value) or not limits[n][0] <= value <= limits[n][1]:
            raise ValueError('Target outside native joint limits: '+n)
    return result


def sample_joints(waypoints, names, speed_scale=1., velocity_limits=None):
    speed_scale = timing(speed_scale)
    velocity_limits = velocity_limits or {}
    velocities = np.array([min(LIFT_VELOCITY if n == LIFT_JOINT else .8,
                              velocity_limits.get(n, .5 if n == PITCH_JOINT else float('inf')))
                           for n in names])
    accelerations = np.array([LIFT_ACCELERATION if n == LIFT_JOINT else 2. for n in names])
    # Normalize mixed metres/radians before applying the shared scalar sampler.
    return sample_waypoints(np.asarray(waypoints)/velocities, dt=.05, velocity=speed_scale,
        acceleration=float(np.min(accelerations/velocities))*speed_scale**2)*velocities


def joint_plan(observation, targets, limits, speed_scale=1., velocity_limits=None):
    targets = targets_in_bounds(targets, limits)
    timing(speed_scale)
    names = [n for n in COMMANDS if n in targets]
    units = {n: 'm' if n == LIFT_JOINT else 'rad' for n in names}
    tolerances = {n: LIFT_TOLERANCE if n == LIFT_JOINT else .04 for n in names}
    current = np.array([observation['joints'][n] for n in names], float)
    bounds = np.array([limits[n] for n in names], float)
    eps = np.array([tolerances[n] for n in names])
    if not np.isfinite(current).all():
        raise ValueError('Measured command joints must be finite')
    outside = (current < bounds[:, 0]-eps) | (current > bounds[:, 1]+eps)
    # As for lift admission, project the initial command only, not feedback.
    start = np.clip(current, bounds[:, 0], bounds[:, 1])
    end = np.array([targets[n] for n in names])
    trajectory = sample_joints([start, end], names, speed_scale, velocity_limits)
    trajectory[0], trajectory[-1] = start, end
    result = dict(status='planned', planner_backend='g1_named_joints', dt=.05,
        joint_names=names, joint_units=units, joint_tolerances=tolerances,
        trajectory=trajectory.tolist(), speed_scale=float(speed_scale), collision_checking=False)
    if outside.any():
        result['recovery'] = dict(measured_start=dict(zip(names,current.tolist())),
            outside_joints=[n for n,bad in zip(names,outside) if bad],
            guidance='First hold the nearest legal boundary and measure convergence. '
                'The requested trajectory runs only after recovery. Observations and native limits stay unchanged.')
    return result
