"""Use RAB's public XYZW base orientation without a visual SLAM estimate."""
import numpy as np
from mobilerua.robots.agibot_g1.kinematics import _quat_xyzw, _homogeneous


def map_from_base(position, quaternion_xyzw):
    position = np.asarray(position, float)
    quaternion = np.asarray(quaternion_xyzw, float)
    if (position.shape != (3,) or quaternion.shape != (4,)
            or not np.isfinite(position).all() or not np.isfinite(quaternion).all()
            or np.linalg.norm(quaternion) <= 1e-12):
        raise ValueError('Expected finite public base position and nonzero XYZW quaternion')
    return _homogeneous(_quat_xyzw(quaternion), position)
