"""B1K's mirrored forehand roll convention, in public API degrees."""
import math
import numpy as np


FOREHAND_ROLL_DEGREES = {'left': (-180., 0.), 'right': (0., 180.)}


def forehand_roll(roll, arm):
    """Fold an explicit roll by half turns; preserve in-range endpoints.

    A half turn swaps the gripper's up direction while retaining its forward
    axis and opening plane. Public primitives use degrees, so pi is 180 here.
    """
    if roll is None:
        return None
    low, high = FOREHAND_ROLL_DEGREES[arm]
    angle = float(roll)
    if low <= angle <= high:
        return angle
    angle = math.remainder(angle, 360.)
    if angle < low:
        angle += 180.
    elif angle > high:
        angle -= 180.
    return angle


def target_roll_degrees(rotation):
    """Map-frame roll about tool forward, using the map/base zero-roll basis.

    At a vertical approach yaw is undefined; use map yaw=0 for that pole.
    Round only numerical noise at the shared half-turn endpoints.
    """
    direction, axis = np.asarray(rotation)[:, 2], np.asarray(rotation)[:, 0]
    horizontal = math.hypot(direction[0], direction[1])
    yaw = math.atan2(direction[1], direction[0]) if horizontal > 1e-12 else 0.
    pitch = math.atan2(-direction[2], horizontal)
    zero = -np.array([math.sin(pitch)*math.cos(yaw),
                      math.sin(pitch)*math.sin(yaw), math.cos(pitch)])
    roll = math.degrees(math.atan2(np.dot(axis, np.cross(direction, zero)), np.dot(axis, zero)))
    if abs(roll) < 1e-10:
        return 0.
    if abs(abs(roll)-180.) < 1e-10:
        return math.copysign(180., roll)
    return roll


def forehand_target(rotation, arm):
    """Fold an already resolved EEF target while retaining its forward axis."""
    before = target_roll_degrees(rotation)
    after = forehand_roll(before, arm)
    resolved = np.array(rotation, dtype=float, copy=True)
    if abs(after-before) > 90.:
        resolved[:, :2] *= -1.
    return resolved, before, after
