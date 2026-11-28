"""Native base-command ramps and their exact braking cost at 20 Hz."""
import numpy as np

SLEW = np.array([.006, .015])


def ramp(current, desired, steps):
    current = np.asarray(current, float).copy()
    desired = np.asarray(desired, float).copy()
    if ((abs(current[0]) > 1e-8 and abs(desired[1]) > 1e-8) or
            (abs(current[1]) > 1e-8 and abs(desired[0]) > 1e-8)):
        desired[:] = 0
    rows = []
    for _ in range(steps):
        current += np.clip(desired-current, -SLEW, SLEW)
        current[np.abs(current) < 1e-10] = 0
        rows.append(current.copy())
    return rows


def braking_steps(current):
    return int(np.ceil(np.max(np.abs(current)/SLEW)-1e-9).clip(0))


def affordable_steps(current, desired, remaining, chunk=5):
    """Leave enough native steps to brake the resulting command to zero."""
    for count in range(min(chunk, remaining), 0, -1):
        if count + braking_steps(ramp(current, desired, count)[-1]) <= remaining:
            return count
    return 0
