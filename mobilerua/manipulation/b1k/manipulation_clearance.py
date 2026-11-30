"""Numerical allowance for an explicitly requested tiny posture in unknown volume.

No simulator, map mutation, or physical safety claim. The caller must enforce
one opt-in preparation per agent decision, a 30-step cap and immediate review.
"""
import numbers
import numpy as np


def assess_bounded_posture(checker, proprio, pose, posture, held_objects, report):
    limits = dict(max_joint_delta=.02, sum_joint_delta=.04,
                  max_capsule_endpoint_motion=.02, unknown_volume=.01)
    result = dict(allowed=False, reason='', limits=limits, max_joint_delta=None,
                  sum_joint_delta=None, max_capsule_endpoint_motion=None,
                  unknown_volume=None, physically_verified=False)

    def reject(reason):
        result['reason'] = reason
        return result

    try:
        if not isinstance(report, dict) or report.get('status') != 'unknown':
            return reject('requires_unknown_report')
        volume = report.get('unknown_volume_m3')
        if isinstance(volume, bool) or not isinstance(volume, numbers.Real) or not np.isfinite(volume) or volume < 0:
            return reject('invalid_unknown_volume')
        result['unknown_volume'] = float(volume)
        if volume > limits['unknown_volume']:
            return reject('unknown_volume_exceeds_limit')
        if held_objects is not None and (not isinstance(held_objects, (list, tuple)) or len(held_objects)):
            return reject('requires_empty_hands')
        if not isinstance(posture, dict) or not posture or set(posture) - {'trunk', 'left', 'right'}:
            return reject('invalid_posture')
        start = np.asarray(pose, dtype=float)
        if start.shape != (3,) or not np.isfinite(start).all():
            return reject('invalid_pose')
        current = checker._posture(proprio)
        goal = {k: np.asarray(posture.get(k, v), dtype=float) for k, v in current.items()}
        checker._validate(current)
        checker._validate(goal)
        delta = np.concatenate([np.abs(goal[k] - current[k]) for k in ('trunk', 'left', 'right')])
        if not np.isfinite(delta).all():
            return reject('invalid_joint_delta')
        result['max_joint_delta'] = float(delta.max())
        result['sum_joint_delta'] = float(delta.sum())
        if result['max_joint_delta'] > limits['max_joint_delta']:
            return reject('joint_delta_exceeds_limit')
        if result['sum_joint_delta'] > limits['sum_joint_delta']:
            return reject('joint_sum_exceeds_limit')
        before = checker._capsules(current, start, [])
        after = checker._capsules(goal, start, [])
        if not before or len(before) != len(after):
            return reject('invalid_capsule_correspondence')
        motions = []
        for old, new in zip(before, after):
            if len(old) != 4 or len(new) != 4 or old[0] != new[0]:
                return reject('invalid_capsule_correspondence')
            for cap in (old, new):
                radius = float(cap[3])
                if not np.isfinite(radius) or radius <= 0:
                    return reject('invalid_capsule')
            if old[3] != new[3]:
                return reject('invalid_capsule_correspondence')
            for a, b in zip(old[1:3], new[1:3]):
                a, b = np.asarray(a, float), np.asarray(b, float)
                if a.shape != (3,) or b.shape != (3,) or not np.isfinite(a).all() or not np.isfinite(b).all():
                    return reject('invalid_capsule')
                motions.append(float(np.linalg.norm(b-a)))
        result['max_capsule_endpoint_motion'] = max(motions)
        if not np.isfinite(max(motions)) or max(motions) > limits['max_capsule_endpoint_motion']:
            return reject('capsule_endpoint_motion_exceeds_limit')
        result.update(allowed=True, reason='bounded_unknown_preparation_not_physically_verified')
        return result
    except Exception as exc:
        return reject('invalid_input_or_fk: ' + type(exc).__name__ + ': ' + str(exc))
