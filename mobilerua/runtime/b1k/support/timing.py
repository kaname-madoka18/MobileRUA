"""Simulation-time sampling independent of the normal-rate recording clock."""
import math



def sampling_period_steps(hz, control_hz):
    if isinstance(hz, bool) or not math.isfinite(hz) or hz <= 0 or hz > control_hz:
        raise ValueError('Model frequency must be finite, positive and at most control Hz')
    steps = control_hz / hz
    if not math.isclose(steps, round(steps), abs_tol=1e-9):
        raise ValueError('Model frequency must divide the control frequency exactly')
    return int(round(steps))

"""Compatibility exports; implementation belongs to its benchmark package."""
_COMPAT_EXPORTS = {'CONTROL_HZ': 'mobilerua.runtime.b1k.timing', 'validate_clocks': 'mobilerua.runtime.b1k.timing', 'period_steps': 'mobilerua.runtime.b1k.timing'}
def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)
