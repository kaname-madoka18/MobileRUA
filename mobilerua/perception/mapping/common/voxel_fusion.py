"""Robot-neutral helpers with lazy compatibility exports for benchmark bindings."""
import numpy as np

def frozen_body_filter(capsules, map_from_base):
    """Immutable CPU query evidence; never calls the live Navigator."""
    base = np.asarray(map_from_base, float).copy()
    caps = [(a.copy(), b.copy(), float(r)) for a, b, r in capsules]
    bound=max((max(np.linalg.norm(a[:2]),np.linalg.norm(b[:2]))+r for a,b,r in caps),default=0.)
    def body(points):
        p = (np.asarray(points, float).reshape(-1, 3)-base[:3, 3])@base[:3, :3]
        result = np.zeros(len(p), bool)
        near = np.flatnonzero(np.linalg.norm(p[:, :2], axis=1) <= bound)
        for a, b, radius in caps:
            ab = b-a
            f = np.clip((p[near]-a)@ab/max(1e-8, float(ab@ab)), 0, 1)
            result[near] |= np.sum((p[near]-(a+f[:, None]*ab))**2, axis=1) <= radius**2
        return result
    return body


_COMPAT_EXPORTS = {'robot_capsules': 'mobilerua.perception.mapping.voxel_fusion', 'DenseVoxelFusion': 'mobilerua.perception.mapping.voxel_fusion', 'annotations': 'mobilerua.perception.mapping.voxel_fusion', 'time': 'mobilerua.perception.mapping.voxel_fusion', 'centers_from_gripper_transforms': 'mobilerua.perception.mapping.voxel_fusion', 'GRIPPER_EXCLUSION_RADIUS_M': 'mobilerua.perception.mapping.voxel_fusion'}

def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)
