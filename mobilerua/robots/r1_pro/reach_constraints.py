"""Request-start body-side and inward approach constraints for arm targets."""
import numpy as np


ROUND_OFF_TOLERANCE = 1e-9


def reach_target_constraints(arm, target_map, map_from_base, approach_map=None):
    """Evaluate the resolved target without modifying it or the native path.

    The tolerance only absorbs floating-point noise at the coordinate planes:
    metres for the target, unit-vector components for the approach. An omitted
    approach preserves the native orientation-free contract.
    """
    if arm not in ('left', 'right'):
        raise ValueError('Reach target requires left or right arm')
    transform, target = np.asarray(map_from_base, float), np.asarray(target_map, float)
    if transform.shape != (4, 4) or target.shape != (3,) or not np.isfinite(transform).all() or not np.isfinite(target).all():
        raise ValueError('Reach target requires a finite map target and base transform')
    local = transform[:3, :3].T @ (target - transform[:3, 3])
    violations = []
    side = 1. if arm == 'left' else -1.
    if side * local[1] < -ROUND_OFF_TOLERANCE:
        violations.append('target_body_side')
    direction = None
    if approach_map is not None:
        approach = np.asarray(approach_map, float)
        if approach.shape != (3,) or not np.isfinite(approach).all() or np.linalg.norm(approach) == 0.:
            raise ValueError('Reach approach must be a finite nonzero direction')
        direction = transform[:3, :3].T @ (approach / np.linalg.norm(approach))
        if direction[0] < -ROUND_OFF_TOLERANCE:
            violations.append('approach_forward')
        if side * direction[1] > ROUND_OFF_TOLERANCE:
            violations.append('approach_inward')
    return dict(valid=not violations, violations=violations, arm=arm,
                reference='request_start_base_link', target_base_xyz=local.tolist(),
                map_from_start_base=transform.tolist(),
                approach_base_xyz=None if direction is None else direction.tolist(),
                orientation_checked=approach_map is not None,
                round_off_tolerance=ROUND_OFF_TOLERANCE,
                scope='resolved target only; native trajectory is not constrained to a half-space')


def require_reach_target(report):
    """Reject an invalid parameter set before planning, retaining its evidence."""
    if not report['valid']:
        raise ValueError('reach_target_constraints: ' + ','.join(report['violations'])
                         + '; arm=' + report['arm']
                         + '; target_base_xyz=' + str(report['target_base_xyz'])
                         + '; approach_base_xyz=' + str(report['approach_base_xyz']))
