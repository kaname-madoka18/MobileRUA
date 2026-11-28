"""Allocate native cubic time resolution for measured motion near a hard stop."""
import numpy as np


def moving_start_grid(position, velocity, position_limits, acceleration_limits,
                      *, duration_seconds=6.8, jerk_limits=None):
    """Keep a short braking interval without shortening the full trajectory.

    For outgoing speed v, clearance c, zero initial acceleration, and constant
    cubic jerk j, stopping before the bound requires j >= 8*v**3/(9*c**2).
    The first knot must also satisfy j*knot_dt <= the native acceleration limit.
    These calculations select discretization only; the native optimizer still
    decides feasibility from the unchanged measured state and all native limits.
    """
    q = np.asarray(position, float).reshape(-1)
    v = np.asarray(velocity, float).reshape(-1)
    bounds = np.asarray(position_limits, float)
    acceleration = np.asarray(acceleration_limits, float).reshape(-1)
    clearance = np.where(v > 0., bounds[1] - q, q - bounds[0])
    moving = (np.abs(v) > 1e-6) & (clearance > 0.)
    if not moving.any():
        return None
    required_jerk = 8 * np.abs(v[moving]) ** 3 / (9 * clearance[moving] ** 2)
    if jerk_limits is not None and np.any(required_jerk > np.asarray(jerk_limits, float).reshape(-1)[moving]):
        # More knots cannot repair an infeasible boundary state. Keep the
        # normal native validation rather than allocate an unbounded grid.
        return None
    knot_bound = float(np.min(.8 * acceleration[moving] / required_jerk))
    if knot_bound >= .2:
        return None
    sample_dt = .025
    while 4 * sample_dt > knot_bound and sample_dt > .002:
        sample_dt = max(.002, sample_dt / 2)
    knots = 64
    while (knots + 4) * 4 * sample_dt < duration_seconds:
        knots *= 2
    return dict(num_knots=knots, sample_dt=sample_dt,
                initial_knot_bound_seconds=knot_bound,
                duration_seconds=(knots + 4) * 4 * sample_dt)
