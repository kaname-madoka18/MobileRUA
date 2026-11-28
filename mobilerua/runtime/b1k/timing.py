"""B1K clocks and aligned capture defaults."""
from mobilerua.runtime.b1k.support.timing import sampling_period_steps as _period_steps
from mobilerua.envs.b1k.profile import CONTROL_HZ

def period_steps(hz, control_hz=CONTROL_HZ):
    return _period_steps(hz, control_hz)

def render_period_steps(config):
    """Keep every controller and ORB capture on a freshly rendered frame."""
    period=period_steps(config.get('render_hz',CONTROL_HZ))
    captures=[config.get('controller_update_hz',CONTROL_HZ)]
    if config.get('localization_backend')=='orbslam3_rgbd' and config.get('controller_async',False):
        captures.append(config.get('orbslam3_tracking_hz',10.))
    if any(period_steps(hz)%period for hz in captures):
        raise ValueError('Rendering must align with controller and ORB capture clocks')
    return period

def validate_clocks(config):
    if config.get('video_fps', CONTROL_HZ) != CONTROL_HZ:
        raise ValueError('Normal-rate B1K recording requires 30 FPS')
    periods = {kind: period_steps(config.get(kind + '_update_hz', 2.0))
               for kind in ('vggt', 'grounding', 'semantic')}
    if len(set(periods.values())) != 1:
        raise ValueError('This capture pipeline requires aligned model and semantic periods')
    return periods
