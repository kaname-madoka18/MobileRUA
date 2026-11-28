"""Named R1Pro joint goals and native profiles; no simulator state writes."""
import math
from numbers import Real

import numpy as np

from mobilerua.robots.r1_pro.kinematics import URDFKinematics


JOINT_SLOTS = dict(zip(URDFKinematics.TRUNK_JOINTS, range(57,61)))
JOINT_SLOTS.update(zip(URDFKinematics.ARM_JOINTS['left'], range(3,11)))
JOINT_SLOTS.update(zip(URDFKinematics.ARM_JOINTS['right'], range(30,38)))
PROFILE_PREFIX = 'joint_state:'


def positions_request(positions, *, joints=None):
    if not isinstance(positions, dict) or not positions:
        raise ValueError('positions must be a nonempty joint-name to radians dictionary')
    result = {}
    for name, value in positions.items():
        if name not in JOINT_SLOTS:
            raise ValueError('Unsupported direct-state joint: ' + str(name))
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError('Joint positions must be finite numbers in radians: ' + name)
        value = float(value)
        if joints is not None and not joints[name].lower <= value <= joints[name].upper:
            raise ValueError('Joint position outside public URDF limits: ' + name)
        result[name] = value
    return result


def settle_count(value):
    if type(value) is not int or not 1 <= value <= 120:
        raise ValueError('settle_steps must be an integer from 1 to 120')
    return value


def named_positions(proprio, names=JOINT_SLOTS):
    q = np.asarray(proprio, float)
    if q.shape != (65,) or not np.isfinite(q).all():
        raise ValueError('Expected finite proprio[65]')
    return {name: float(q[JOINT_SLOTS[name]]) for name in names}


def replace_positions(proprio, positions):
    q = np.asarray(proprio, float).copy()
    for name, value in positions_request(positions).items():
        q[JOINT_SLOTS[name]] = value
    return q


def joint_profile(names):
    names = tuple(names)
    if not names or len(set(names)) != len(names) or not set(names) <= JOINT_SLOTS.keys():
        raise ValueError('Expected distinct named torso/arm joints')
    return PROFILE_PREFIX + ','.join(n for n in JOINT_SLOTS if n in names)


def profile_joints(profile):
    if not profile.startswith(PROFILE_PREFIX):
        raise ValueError('Expected a native named-joint profile')
    names = tuple(profile[len(PROFILE_PREFIX):].split(','))
    if joint_profile(names) != profile:
        raise ValueError('Noncanonical native named-joint profile')
    return names
