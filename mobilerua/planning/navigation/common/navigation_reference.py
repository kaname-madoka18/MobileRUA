"""Navigation at the chassis centre; sensing and native actions use base_link."""
import numpy as np


def matrix(pose):
    """Public planar base pose as a homogeneous map transform."""
    x,y,a=np.asarray(pose)[:3];c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s,0,x],[s,c,0,y],[0,0,1,0],[0,0,0,1]],float)




def shift_pose(pose, offset_xy):
    """Pose of a rigidly attached reference point in the same map frame."""
    pose, offset = np.asarray(pose, float), np.asarray(offset_xy, float)
    if (pose.shape[-1] != 3 or offset.shape != (2,)
            or not np.isfinite(pose).all() or not np.isfinite(offset).all()):
        raise ValueError('Expected finite planar poses and a fixed XY offset')
    out = pose.copy()
    c, s = np.cos(pose[..., 2]), np.sin(pose[..., 2])
    out[..., 0] += c*offset[0]-s*offset[1]
    out[..., 1] += s*offset[0]+c*offset[1]
    return out


def base_velocity(reference_velocity, offset_xy):
    """Convert a twist at the reference point into the native base_link twist."""
    velocity, offset = np.asarray(reference_velocity, float), np.asarray(offset_xy, float)
    out = velocity.copy()
    out[..., 0] += velocity[..., 2]*offset[1]
    out[..., 1] -= velocity[..., 2]*offset[0]
    return out


def reference_velocity(base_twist, offset_xy):
    return base_velocity(base_twist, -np.asarray(offset_xy, float))


def navigation_pose(nav):
    return shift_pose(nav.pose, getattr(nav, 'reference_offset_xy', np.zeros(2)))


def navigation_path_to_base(path, base_pose, offset_xy):
    """Fixed-heading path conversion for legacy local body checks."""
    points = np.asarray(path, float)
    offset = shift_pose(base_pose, offset_xy)[:2]-np.asarray(base_pose)[:2]
    return points-offset

"""Compatibility exports; implementation belongs to its benchmark package."""
_COMPAT_EXPORTS = {'footprint_center': 'mobilerua.planning.navigation.navigation_reference'}
def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)
