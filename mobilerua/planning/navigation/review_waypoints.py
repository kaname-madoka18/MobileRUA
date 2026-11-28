"""Metric waypoint sampling; returned poses remain authoritative and ordered."""
import numpy as np

MAX_SPACING_M = .6


def densify_waypoints(start, waypoints, spacing=MAX_SPACING_M):
    """Retain every supplied pose; insert only straight SE(2) interpolation."""
    result = [np.asarray(start, float)]
    for index,target in enumerate(np.asarray(waypoints, float).reshape(-1, 3)):
        if index==0 and np.array_equal(target,result[0]):
            continue  # Merge only the implicit start, preserving the supplied pose.
        previous = result[-1]
        delta = target - previous
        delta[2] = np.arctan2(np.sin(delta[2]), np.cos(delta[2]))
        count = max(1, int(np.ceil(np.linalg.norm(delta[:2]) / spacing-1e-12)))
        result.extend(previous + delta * fraction/count for fraction in range(1, count))
        result.append(target.copy())
    return np.asarray(result)


def sample_route(poses, spacing=MAX_SPACING_M):
    """Expose a sparse editable proposal rather than hundreds of spline knots."""
    poses = np.asarray(poses, float).reshape(-1, 3)
    if len(poses) < 2:
        return poses.copy()
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1))]
    if arc[-1] < 1e-8:
        return poses[[0, -1]].copy()
    ticks = np.r_[np.arange(0., arc[-1], spacing), arc[-1]]
    coordinates = poses.copy(); coordinates[:, 2] = np.unwrap(coordinates[:, 2])
    sampled = np.column_stack([np.interp(ticks, arc, coordinates[:, i]) for i in range(3)])
    sampled[0] = poses[0]; sampled[-1] = poses[-1]
    return densify_waypoints(sampled[0], sampled[1:], spacing)
