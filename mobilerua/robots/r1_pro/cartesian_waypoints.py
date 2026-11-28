"""Public Cartesian action chunks: controlled point and EEF wxyz orientation."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from mobilerua.envs.b1k.profile import TCP_OFFSET_EEF_M


def waypoint_values(value):
    points = np.asarray(value, dtype=float)
    if points.ndim != 2 or not len(points) or points.shape[1] != 7 or not np.isfinite(points).all():
        raise ValueError('waypoints must be finite [[x,y,z,qw,qx,qy,qz], ...]')
    norms = np.linalg.norm(points[:, 3:], axis=1)
    if np.any(norms < 1e-12):
        raise ValueError('Waypoint EEF quaternion must be nonzero (wxyz)')
    points = points.copy()
    points[:, 3:] /= norms[:, None]
    return points.tolist()


def measured_waypoint(kin, q, map_base, arm, fingertip=False):
    q = np.asarray(q, float)
    sl = slice(3,11) if arm == 'left' else slice(30,38)
    eef = map_base @ kin.eef_fk(arm, q[57:61], q[sl])
    if fingertip:
        fs = slice(26,28) if arm == 'left' else slice(53,55)
        position = (map_base @ kin.fingertip_fk(arm, q[57:61], q[sl], q[fs]))[:3, 3]
    else:
        position = eef[:3, 3] + TCP_OFFSET_EEF_M * eef[:3, 2]
    return np.r_[position, Rotation.from_matrix(eef[:3, :3]).as_quat(scalar_first=True)]


def control_frame(kin, q, map_base, arm, fingertip, name):
    if name == 'map':
        return np.eye(4)
    if name == 'base':
        return map_base.copy()
    if name != 'eef':
        raise ValueError('frame must be map, base, or eef')
    point = measured_waypoint(kin, q, map_base, arm, fingertip)
    tf = np.eye(4)
    tf[:3, :3] = Rotation.from_quat(point[3:], scalar_first=True).as_matrix()
    tf[:3, 3] = point[:3]
    return tf


def transform_waypoints(points, transform):
    points = np.asarray(waypoint_values(points))
    rotations = Rotation.from_matrix(transform[:3, :3]) * Rotation.from_quat(points[:, 3:], scalar_first=True)
    return np.column_stack((points[:, :3] @ transform[:3, :3].T + transform[:3, 3],
                            rotations.as_quat(scalar_first=True)))


def densify_cartesian(start, points, spacing=.30):
    result = [np.asarray(start, float)]
    for index, target in enumerate(np.asarray(waypoint_values(points))):
        previous = result[-1]
        if index == 0 and np.allclose(target, previous, atol=1e-12, rtol=0):
            continue
        count = max(1, int(np.ceil(np.linalg.norm(target[:3] - previous[:3]) / spacing - 1e-12)))
        fractions = np.arange(1, count) / count
        if len(fractions):
            rotation = Slerp([0., 1.], Rotation.from_quat([previous[3:], target[3:]], scalar_first=True))
            result.extend(np.column_stack((previous[:3] + fractions[:, None] * (target[:3] - previous[:3]),
                                           rotation(fractions).as_quat(scalar_first=True))))
        result.append(target.copy())
    return np.asarray(result)


def sample_native_waypoints(points, spacing=.30):
    """Keep actual native FK poses, with at most spacing travelled per hop."""
    points = np.asarray(waypoint_values(points))
    indices = [0]
    travelled = 0.
    for index in range(1, len(points)):
        distance = float(np.linalg.norm(points[index, :3] - points[index - 1, :3]))
        if travelled + distance > spacing and index - 1 > indices[-1]:
            indices.append(index - 1)
            travelled = 0.
        travelled += distance
    if indices[-1] != len(points) - 1:
        indices.append(len(points) - 1)
    return densify_cartesian(points[0], points[indices[1:]]) if len(indices) > 1 else points[:1]
