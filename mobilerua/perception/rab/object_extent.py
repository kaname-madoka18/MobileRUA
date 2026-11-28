# Copyright 2026 PyRUA-Lean Contributors.
# Apache-2.0; see LICENSES/Apache-2.0.txt.
# Modified for MobileRUA: support height is explicit, no robot-axis convention.
"""Object extents from RGB silhouette surface points; PyRUA-Lean fdf6e87."""
from __future__ import annotations
import math
from typing import Any
import numpy as np

FOOTPRINT_CELL_M = 0.002

LONG_FOOTPRINT = 1.4

FOOTPRINT_TRIM = 0.5

FOOT_M = 0.003

FOOT_MIN_HEIGHT_M = 0.012

SLICE_M = 0.01

ROUND_MIN_RADIUS_M = 0.008

ROUND_MAX_RADIUS_M = 0.12

ROUND_FIT = 0.04

ROUND_MIN_ARC_DEG = 100.0

ROUND_AXIS_M = 0.006

def _cells(xy: np.ndarray, cell: float = FOOTPRINT_CELL_M) -> np.ndarray:
    """One point per occupied grid cell (the mean of the points in it): the footprint with
    the same weight everywhere."""

    _, cell_of, count = np.unique(
        np.floor(xy / cell).astype(np.int64), axis=0, return_inverse=True, return_counts=True
    )
    cell_of = cell_of.reshape(-1)
    sums = np.stack([np.bincount(cell_of, weights=xy[:, i]) for i in (0, 1)], axis=1)
    return sums / count[:, None]

def _footprint(xy: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """A footprint's rectangle: the heading of its long side (degrees from +x, -90 .. 90), its
    length and width, and its centre.

    Every occupied cell counts once, so the answer does not depend on how densely each part
    of the object was seen.  A footprint clearly longer one way lies along its principal
    axes (a T, a hammer, a shoe: their smallest rectangle can sit askew).  A square or a
    circle has no principal axis: there the rectangle of least area over all headings is
    taken, which finds the sides of a square.
    """

    cells = _cells(xy)
    trim = [FOOTPRINT_TRIM, 100.0 - FOOTPRINT_TRIM]

    def extents(deg: float) -> tuple[float, float, float, float, float, np.ndarray, np.ndarray]:
        a = math.radians(deg)
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-u[1], u[0]])
        (ul, uh), (vl, vh) = np.percentile(cells @ u, trim), np.percentile(cells @ v, trim)
        return float((uh - ul) * (vh - vl)), ul, uh, vl, vh, u, v

    spread, axes = np.linalg.eigh(np.cov((cells - cells.mean(axis=0)).T))
    if spread[1] >= LONG_FOOTPRINT * max(float(spread[0]), 1e-12):
        heading = math.degrees(math.atan2(axes[1, 1], axes[0, 1]))
    else:
        coarse = min(np.arange(0.0, 90.0, 2.0), key=lambda d: extents(d)[0])
        heading = min(np.arange(coarse - 2.0, coarse + 2.01, 0.25), key=lambda d: extents(d)[0])
    _, ul, uh, vl, vh, u, v = extents(heading)
    centre = u * (ul + uh) / 2 + v * (vl + vh) / 2
    length, width = uh - ul, vh - vl
    if width > length:
        length, width, heading = width, length, heading + 90.0
    return (heading + 90.0) % 180.0 - 90.0, float(length), float(width), centre

def _far_side(pts: np.ndarray, support_z: float) -> np.ndarray:
    """Footprint points (N x 2) of what the camera cannot see of a round object.

    A camera sees the near half of an upright bottle, cup or doll, so its visible points end
    at the middle and their footprint sits towards the camera: against the scenes' true poses
    the centre of an upright bottle was 6 to 14 mm off and its far edge up to 2 cm short.
    Each horizontal slice whose visible points lie on a circular arc is completed to the full
    circle, provided the circles of the object share one upright axis.  Flat-sided objects are
    left alone: their slices are not arcs, and their tops, which the camera does see, cover
    them.  So is a rounded body that is not round about an upright axis.
    """

    circles = []
    for low in np.arange(support_z + 0.004, float(pts[:, 2].max()), SLICE_M):
        xy = pts[(pts[:, 2] >= low) & (pts[:, 2] < low + SLICE_M), :2]
        if len(xy) < 15:
            continue
        # algebraic circle fit: |p|^2 = 2 c.p + (r^2 - |c|^2)
        sol, *_ = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], (xy**2).sum(axis=1), rcond=None)
        centre = sol[:2]
        radius = math.sqrt(max(float(sol[2] + centre @ centre), 0.0))
        if not ROUND_MIN_RADIUS_M <= radius <= ROUND_MAX_RADIUS_M:
            continue
        rms = float(np.sqrt(((np.linalg.norm(xy - centre, axis=1) - radius) ** 2).mean()))
        angles = np.sort(np.arctan2(xy[:, 1] - centre[1], xy[:, 0] - centre[0]))
        gaps = np.diff(np.r_[angles, angles[0] + 2 * math.pi])
        arc = 360.0 - math.degrees(float(gaps.max()))  # what the points cover of the circle
        if rms <= ROUND_FIT * radius and arc >= ROUND_MIN_ARC_DEG:
            circles.append((centre, radius))
    if len(circles) >= 3:
        # The slices of a round object share an axis: a circle off it is a misfit.  And when no
        # more than half of them share one, the object is not round about an upright axis: the
        # body of a piggy bank lying on its feet gave four circles, two of them alike, and the
        # two put 2 cm on its width.
        axis = np.median(np.array([c for c, _ in circles]), axis=0)
        alike = [(c, r) for c, r in circles if np.linalg.norm(c - axis) <= ROUND_AXIS_M]
        circles = alike if 2 * len(alike) > len(circles) else []
    turn = np.linspace(0.0, 2 * math.pi, 90, endpoint=False)
    ring = np.c_[np.cos(turn), np.sin(turn)]
    return np.vstack([c + r * ring for c, r in circles]) if circles else np.zeros((0, 2))

def object_geometry(points: np.ndarray, *, support_z: float) -> dict[str, Any] | None:
    """Extent, heading and heights of an object from its visible surface points (N x 3)."""

    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all()or not np.isfinite(support_z):
        raise ValueError('Expected finite object points and explicit support height')
    pts = points[points[:, 2] > support_z + 0.004]  # the table seen through gaps in the mask
    if len(pts) < 12:
        return None
    med = np.median(pts[:, :2], axis=0)
    spread = np.median(np.linalg.norm(pts[:, :2] - med, axis=1))
    keep = np.linalg.norm(pts[:, :2] - med, axis=1) <= max(4.0 * spread, 0.03)
    pts = pts[keep]  # pixels of other things at the mask's edge
    if len(_cells(pts[:,:2]))<3:return None
    top = float(np.percentile(pts[:, 2], 97))
    low = float(pts[:, 2].min())
    standing = pts[pts[:, 2] > low + FOOT_M] if top - low > FOOT_MIN_HEIGHT_M else pts
    heading, length, width, mid = _footprint(np.vstack([standing[:, :2], _far_side(pts,support_z)]))
    across_heading = (heading + 180.0) % 180.0 - 90.0
    return {
        "center_xyz": [
            round(float(mid[0]), 4),
            round(float(mid[1]), 4),
            round((top + support_z) / 2, 4),
        ],
        "top_z": round(top, 4),
        "height_m": round(top - support_z, 4),
        "length_m": round(length, 4),
        "width_m": round(width, 4),
        "long_axis_deg": round(heading, 1),
        # pointing straight down, this yaw closes the fingers across the narrow side
        "narrow_axis_deg": round(across_heading, 1),
        "points": int(len(pts)),
    }
