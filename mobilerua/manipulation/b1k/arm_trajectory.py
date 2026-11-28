"""B1K 30 Hz defaults for benchmark-neutral trajectory sampling."""
from mobilerua.manipulation.b1k.common.arm_trajectory import position_settling_at_rate, trajectory_target_at_rate
from mobilerua.envs.b1k.profile import CONTROL_HZ, CONTROL_INTERVAL_STEPS

def position_settling(command, positions, good, step, **options):
    options.setdefault("simulation_hz", CONTROL_HZ)
    return position_settling_at_rate(command, positions, good, step, **options)

def trajectory_target(command, measured, step, **options):
    options.setdefault("simulation_hz", CONTROL_HZ)
    options.setdefault("default_trajectory_dt", CONTROL_INTERVAL_STEPS / CONTROL_HZ)
    options.setdefault("pause_on_tracking_lag", False)
    return trajectory_target_at_rate(command, measured, step, **options)
