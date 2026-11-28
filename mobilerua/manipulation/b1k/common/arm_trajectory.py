"""Follow a native timed trajectory without stopping at Cartesian samples."""
import numpy as np


def terminal_motion_samples(position, velocity, acceleration):
    """Drop exact duplicate terminal holds without retiming any motion.

    Native interpolation can pad a solved curve with its final position.
    Keep the first terminal sample with zero velocity and acceleration;
    measured arrival and settling remain the controller's responsibility.
    """
    q,v,a=map(lambda x:np.asarray(x,float),(position,velocity,acceleration))
    if q.ndim!=2 or not len(q) or not q.shape[1] or v.shape!=q.shape or a.shape!=q.shape:
        raise ValueError('Expected equally shaped native trajectory derivatives')
    if not all(np.isfinite(x).all() for x in (q,v,a)):
        raise ValueError('Nonfinite native trajectory')
    stop=len(q)
    if np.any(v[-1]) or np.any(a[-1]):return stop
    while stop>1:
        i=stop-2
        if not np.array_equal(q[i],q[-1]) or np.any(v[i]) or np.any(a[i]):break
        stop-=1
    return stop


def settled_native_steps(command, good, step, *, maximum_gap_steps, key):
    """Count native time covered by consecutive stable feedback observations.

    A repeated observation cannot age the confirmation; an unobserved gap
    breaks it. The first stable sample starts the interval rather than
    retroactively crediting the preceding movement.
    """
    step=int(step);gap_limit=int(maximum_gap_steps)
    if gap_limit<1:raise ValueError('Stable feedback requires a positive sample cadence')
    previous=command.get('_native_settling')
    if previous is not None and step<previous['step']:
        raise ValueError('Stable feedback clock moved backwards')
    covered=0
    if previous is not None and previous['key']==key and good and previous['good']:
        gap=step-previous['step']
        if gap<=gap_limit:covered=previous['steps']+gap
    command['_native_settling']=dict(key=key,step=step,good=bool(good),steps=covered)
    return covered


def position_settling_at_rate(command, positions, good, step, *, maximum_gap_steps, key,
                      simulation_hz, window_steps=15, range_rad=.002, drift_rad_s=.005):
    """Confirm a stationary measured arm despite contact-impulse velocity noise.

    This is terminal position feedback only. Native planning and collision
    checks keep the original measured joint velocities and derivative limits.
    """
    step=int(step);gap_limit=int(maximum_gap_steps)
    q=np.asarray(positions,float)
    if q.ndim!=1 or not q.size or not np.isfinite(q).all() or gap_limit<1:
        raise ValueError('Position settling requires a finite joint vector and a positive cadence')
    previous=command.get('_position_settling')
    if previous is not None and step<previous['step']:
        raise ValueError('Position settling clock moved backwards')
    samples=[]
    if (good and previous is not None and previous['good'] and previous['key']==key
            and step-previous['step']<=gap_limit):
        samples=list(previous['samples'])
    if good and (not samples or samples[-1][0]!=step):samples.append((step,q.tolist()))
    while len(samples)>1 and samples[1][0]<=step-window_steps:samples.pop(0)
    covered=step-samples[0][0] if samples else 0
    span=np.ptp(np.array([s[1] for s in samples]),axis=0) if samples else np.zeros_like(q)
    drift=(np.abs(q-np.asarray(samples[0][1]))*simulation_hz/covered if covered else np.zeros_like(q))
    stable=bool(good and covered>=window_steps and len(samples)>=3
                and np.max(span)<=range_rad and np.max(drift)<=drift_rad_s)
    command['_position_settling']=dict(key=key,step=step,good=bool(good),samples=samples)
    return dict(stable=stable,native_window_steps=covered,samples=len(samples),
        maximum_position_range_rad=float(np.max(span)),maximum_net_speed_rad_s=float(np.max(drift)),
        criterion='public_arm_position_window_v1')


def trajectory_target_at_rate(command, measured, step, *, simulation_hz, default_trajectory_dt,
                              maximum_gap_steps=None, pause_on_tracking_lag=True):
    path=np.asarray(command['curobo_trajectory'],float)
    dt=float(command.get('curobo_trajectory_dt',default_trajectory_dt))
    measured=np.asarray(measured,float)
    if (path.ndim!=2 or not len(path) or not path.shape[1] or measured.shape!=(path.shape[1],)
            or not np.isfinite(path).all() or not np.isfinite(measured).all() or dt<=0):
        raise ValueError('Invalid native timed arm trajectory')
    gap=dt if maximum_gap_steps is None else float(maximum_gap_steps)/simulation_hz
    if not np.isfinite(gap) or gap<=0:raise ValueError('Invalid native trajectory control period')
    old=float(command.get('curobo_cursor',0.))
    elapsed=(gap if 'curobo_clock_step' not in command else
        max(0.,(step-command['curobo_clock_step'])/simulation_hz))
    command['curobo_clock_step']=step
    lo=int(old);hi=min(lo+1,len(path)-1)
    previous=path[lo]+(path[hi]-path[lo])*(old-lo)
    # A benchmark may retain the legacy lag pause. Finite-impedance position
    # drives can have a steady intermediate error: waiting for that target to
    # settle can deadlock an otherwise executable timed curve. B1K records lag
    # without pausing; terminal measured arrival remains a separate condition.
    # Never accumulate missing observation time and jump ahead on the next tick.
    indices=command.get('curobo_tracking_indices',list(range(path.shape[1])))
    lag=float(np.max(abs(measured[indices]-previous[indices])))
    advance=0. if pause_on_tracking_lag and lag>.15 else min(elapsed,gap)/dt
    cursor=min(float(len(path)-1),old+advance)
    lo=int(cursor);hi=min(lo+1,len(path)-1)
    command.update(curobo_cursor=cursor,curobo_index=lo,
        curobo_interval_start=old,curobo_interval_advance=advance,
        curobo_trajectory_done=cursor>=len(path)-1,curobo_tracking_lag=lag,
        curobo_tracking_pause_enabled=bool(pause_on_tracking_lag),
        curobo_clock_rate=(cursor-old)/max(elapsed/dt,1e-12))
    return path[lo]+(path[hi]-path[lo])*(cursor-lo)


def trajectory_interval(command, steps):
    """Export the native samples inside this control interval, in time order.

    The controller still advances once per interval. The executor must consume
    its interior samples, rather than jumping to and holding the final sample.
    Terminal padding holds the endpoint without stretching the remaining curve.
    """
    if isinstance(steps,bool) or int(steps)!=steps or steps<1:
        raise ValueError('Invalid native trajectory interval length')
    path=np.asarray(command['curobo_trajectory'],float)
    start=float(command['curobo_interval_start'])
    advance=float(command['curobo_interval_advance'])
    cursors=np.minimum(len(path)-1,start+advance*np.arange(1,steps+1)/steps)
    lower=cursors.astype(int);upper=np.minimum(lower+1,len(path)-1)
    return path[lower]+(path[upper]-path[lower])*(cursors-lower)[:,None]


def trajectory_velocity(command):
    """Native velocity at the same cursor as the published position sample."""
    positions=np.asarray(command['curobo_trajectory'],float)
    velocities=np.asarray(command.get('curobo_velocity'),float)
    if velocities.shape!=positions.shape or not np.isfinite(velocities).all():
        raise ValueError('Native trajectory is missing its named velocity samples')
    cursor=float(command['curobo_cursor']);lo=int(cursor);hi=min(lo+1,len(positions)-1)
    value=velocities[lo]+(velocities[hi]-velocities[lo])*(cursor-lo)
    # Pausing the feedback clock must also pause the base feed-forward.
    return value*float(command.get('curobo_clock_rate',1.))

"""Compatibility exports; implementation belongs to its benchmark package."""
_COMPAT_EXPORTS = {'position_settling': 'mobilerua.manipulation.b1k.arm_trajectory', 'trajectory_target': 'mobilerua.manipulation.b1k.arm_trajectory'}
def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)
