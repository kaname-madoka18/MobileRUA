"""Benchmark-independent finite vector and planar direction validation."""
import math

def vector(value, count=3):
    result = [float(x) for x in value]
    if len(result) != count or not all(math.isfinite(x) for x in result):
        raise ValueError(f'Expected {count} finite numbers')
    return result


def recovery_direction(value):
    """Normalize a planar direction independently of the requested distance."""
    result=vector(value,2)
    scale=max(abs(x) for x in result)
    if scale==0:raise ValueError('retreat direction must be nonzero')
    scaled=[x/scale for x in result]
    length=math.hypot(*scaled)
    return [x/length for x in scaled]

"""Compatibility exports; implementation belongs to its benchmark package."""
_COMPAT_EXPORTS = {'ArmState': 'mobilerua.commands.b1k.robot', 'State': 'mobilerua.commands.b1k.robot', 'BehaviorRobot': 'mobilerua.commands.b1k.robot'}
def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)
