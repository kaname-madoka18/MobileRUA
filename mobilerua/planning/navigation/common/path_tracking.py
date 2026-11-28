"""Stable A* route following with forward preference and explicit reverse mode.

No simulator access. A returned velocity is in the current base frame and is
valid for one control period only. Callers own an immutable, coherent map view
for the duration of ``step`` and increment map_version on any map change.
"""
from __future__ import annotations

import json
import math
import time
import numpy as np
from mobilerua.planning.navigation.common.heading_control import HEADING_MODES, HeadingPreference, rollout_twist
from mobilerua.planning.navigation.common.navigation_reference import shift_pose, base_velocity, navigation_path_to_base


def segment_is_safe(grid, safe, start, end):
    """Exact closed-cell supercover of a segment against the inflated 2-D mask.

    A segment touching a blocked cell edge/corner is conservatively rejected.
    This does not interpolate unobserved space into free space.
    """
    a = (np.asarray(start, float)[:2] - grid.origin) / grid.config.resolution
    b = (np.asarray(end, float)[:2] - grid.origin) / grid.config.resolution
    if not np.isfinite([a, b]).all():
        return False
    bounds = np.array([safe.shape[1], safe.shape[0]])
    if np.any(np.minimum(a, b) < 0) or np.any(np.maximum(a, b) >= bounds):
        return False
    d = b-a
    lo = np.floor(np.minimum(a, b)-1e-10).astype(int)
    hi = np.floor(np.maximum(a, b)+1e-10).astype(int)
    # Slab intersection for every candidate cell, including corner touches.
    for y in range(lo[1], hi[1]+1):
        for x in range(lo[0], hi[0]+1):
            enter, leave = 0., 1.
            for axis, cell in enumerate((x, y)):
                if abs(d[axis]) < 1e-14:
                    if a[axis] < cell-1e-10 or a[axis] > cell+1+1e-10:
                        enter, leave = 1., 0.
                        break
                else:
                    t0, t1 = (cell-a[axis])/d[axis], (cell+1-a[axis])/d[axis]
                    enter, leave = max(enter, min(t0, t1)), min(leave, max(t0, t1))
            if enter <= leave+1e-10:
                if not (0 <= y < safe.shape[0] and 0 <= x < safe.shape[1]) or not safe[y, x]:
                    return False
    return True

"""Compatibility exports; implementation belongs to its benchmark package."""
_COMPAT_EXPORTS = {'StablePathTracker': 'mobilerua.planning.navigation.path_tracking'}
def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)
