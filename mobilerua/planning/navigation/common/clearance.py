"""Sensor-map swept capsule checks; no simulator or global-pose dependency."""
from __future__ import annotations
import math
import numpy as np


def _resolution_xyz(value):
    size = np.asarray(value, float)
    if size.ndim == 0:
        size = np.repeat(size, 3)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError('Invalid voxel resolution: positive scalar or XYZ dimensions required')
    return size


def _voxel_size(voxels):
    size = getattr(voxels, 'resolution_xyz', None)
    return _resolution_xyz(voxels.resolution if size is None else size)

"""Compatibility exports; implementation belongs to its benchmark package."""
_COMPAT_EXPORTS = {'TraversabilityChecker': 'mobilerua.planning.navigation.clearance'}
def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)
