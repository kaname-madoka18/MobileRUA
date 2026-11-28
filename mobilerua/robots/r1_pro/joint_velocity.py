"""Select public joint-velocity observations, retaining their provenance."""
import numpy as np


VELOCITY_SLICES = dict(left=slice(11,19), right=slice(38,46),
                       torso=slice(61,65), left_fingers=slice(28,30),
                       right_fingers=slice(55,57))
POSITION_SLICES = dict(left=slice(3,11), right=slice(30,38),
                       torso=slice(57,61), left_fingers=slice(26,28),
                       right_fingers=slice(53,55))


class ControlIntervalJointVelocity:
    """Measure displacement over the actual public 30 Hz control interval.

    A last-physics-substep derivative can alias contact oscillations. This
    estimate uses two observed positions and their elapsed control steps;
    it does not threshold, clip, or alter any physical state. Repeated reads
    retain the same interval. Before any interval exists, the native SDK
    estimate is retained and explicitly marked as an initial fallback.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = self.velocity = self.evidence = None

    def observe(self, proprio, step, native_estimates):
        raw = np.asarray(proprio)
        if raw.shape != (65,) or not np.isfinite(raw).all():
            raise ValueError('Expected finite standard proprio[65]')
        if int(step) != step:
            raise ValueError('Expected an integer native control step')
        step = int(step)
        positions = {name: raw[sl].astype(float).copy() for name, sl in POSITION_SLICES.items()}
        old = self.previous
        if old is not None and step < old['step']:
            raise ValueError('Joint observation clock moved backwards')
        if old is not None and step == old['step']:
            if any(not np.array_equal(positions[n], old['positions'][n]) for n in positions):
                raise ValueError('Joint positions changed without an executed control step')
            return {n: v.copy() for n, v in self.velocity.items()}, dict(
                self.evidence, repeated_observation=True)
        duration = None if old is None else (step - old['step']) / 30.
        velocity = ({n: np.asarray(native_estimates[n], float).copy() for n in positions}
                    if old is None else
                    {n: (q - old['positions'][n]) / duration for n, q in positions.items()})
        for name, value in velocity.items():
            if value.shape != positions[name].shape or not np.isfinite(value).all():
                raise ValueError('Invalid initial native joint estimate: ' + name)
        evidence = dict(duration_seconds=duration, start_step=None if old is None else old['step'],
                        end_step=step, initial_no_interval=old is None,
                        initial_fallback='native_position_difference' if old is None else None,
                        previous_positions=None if old is None else
                            {n: q.tolist() for n, q in old['positions'].items()},
                        current_positions={n: q.tolist() for n, q in positions.items()},
                        repeated_observation=False, physical_steps_added=0)
        self.previous = dict(step=step, positions=positions)
        self.velocity, self.evidence = velocity, evidence
        return {n: v.copy() for n, v in velocity.items()}, dict(evidence)


def native_position_velocities(robot):
    """Read the same position-difference velocity API used by OG controllers.

    This is an observation query, with no robot state or controller writes.
    The native API uses its previous physics-step position and physics dt.
    """
    from omnigibson.utils.usd_utils import ControllableObjectViewAPI
    from omnigibson.utils.backend_utils import _compute_backend as backend
    velocity = backend.to_torch(ControllableObjectViewAPI.get_joint_velocities(
        robot.prim_path, estimate=True)).detach().cpu().numpy()
    indices = dict(left=robot.arm_control_idx['left'], right=robot.arm_control_idx['right'],
                   torso=robot.trunk_control_idx,
                   left_fingers=robot.gripper_control_idx['left'],
                   right_fingers=robot.gripper_control_idx['right'])
    return {name: velocity[index.detach().cpu().numpy() if hasattr(index, 'detach')
                           else np.asarray(index, int)].copy()
            for name, index in indices.items()}


def select_joint_velocities(proprio, estimates, source, *, control_estimates=None):
    """Select a declared observation source; never snap or clip its values."""
    raw = np.asarray(proprio)
    if raw.shape != (65,) or not np.isfinite(raw).all():
        raise ValueError('Expected finite standard proprio[65]')
    if source not in ('reported_proprio', 'native_position_difference', 'control_interval_position_difference'):
        raise ValueError('Unsupported joint velocity source: ' + str(source))
    if source == 'control_interval_position_difference' and control_estimates is None:
        raise ValueError('Control-interval joint estimates are required')
    out = raw.copy()
    original, observed, control = {}, {}, {}
    for name, sl in VELOCITY_SLICES.items():
        value = np.asarray(estimates[name], dtype=raw.dtype)
        if value.shape != (sl.stop - sl.start,) or not np.isfinite(value).all():
            raise ValueError('Invalid native joint-velocity estimate: ' + name)
        original[name], observed[name] = raw[sl].tolist(), value.tolist()
        if source == 'native_position_difference':
            out[sl] = value
        if control_estimates is not None:
            interval_value = np.asarray(control_estimates[name], dtype=raw.dtype)
            if interval_value.shape != value.shape or not np.isfinite(interval_value).all():
                raise ValueError('Invalid control-interval joint estimate: ' + name)
            control[name] = interval_value.tolist()
            if source == 'control_interval_position_difference':
                out[sl] = interval_value
    return out, dict(source=source, reported=original, native_position_difference=observed,
                     control_interval_position_difference=control or None,
                     positions_unchanged=True, values_clipped=False)
