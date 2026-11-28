"""Explicit metric tolerance for discretized 3-D observed surfaces only."""
import math


def surface_tolerance(value):
    if isinstance(value, bool):
        raise ValueError('World surface tolerance must be a number in [0, 0.005] metres')
    result = float(value)
    if not math.isfinite(result) or not 0. <= result <= .005:
        raise ValueError('World surface tolerance must be finite and in [0, 0.005] metres')
    return result


def apply_surface_tolerance(features, tolerance, physical_z_start):
    """Offset the physical ESDF, leaving the reserved chassis plane bitwise intact.

    Positive ESDF means free space. Increasing it by a small metric tolerance
    erodes only the observed 3-D surface. Occupancy keys, self geometry, bounds,
    floor/support constraints and the separate negative-Z disk stay unchanged.
    """
    tolerance = surface_tolerance(tolerance)
    if features.ndim != 3 or not 0 <= physical_z_start <= features.shape[-1]:
        raise ValueError('Expected a 3-D ESDF and a valid physical Z boundary')
    if tolerance:
        features[..., physical_z_start:].add_(tolerance)
