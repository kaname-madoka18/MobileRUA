"""Simulation-time MPC cadence, independent of feedback and collision checks."""
from __future__ import annotations

import math

import numpy as np
from mobilerua.robots.r1_pro.base_limits import BASE_LINEAR_SPEED, BASE_YAW_RATE


def local_mpc_goal(pose, target, *, linear_speed, angular_speed=BASE_YAW_RATE, lookahead_seconds=1.5):
    """Guide the finite-horizon optimizer without replacing the user's goal.

    A distant position or a 180-degree heading is reached over successive
    MPC solves. Asking a short horizon to reach it in one solve encourages
    native derivative-limit violations rather than a useful feasible prefix.
    """
    pose,target=np.asarray(pose,float),np.asarray(target,float)
    if (pose.shape!=(3,) or target.shape!=(3,) or not np.isfinite(pose).all()
            or not np.isfinite(target).all() or not all(math.isfinite(v) and v>0
                for v in (linear_speed,angular_speed,lookahead_seconds))):
        raise ValueError('Local MPC goal requires finite poses and positive speed/horizon')
    result=target.copy();delta=target[:2]-pose[:2];distance=np.linalg.norm(delta)
    limit=linear_speed*lookahead_seconds
    if distance>limit:result[:2]=pose[:2]+delta*(limit/distance)
    yaw=math.atan2(math.sin(target[2]-pose[2]),math.cos(target[2]-pose[2]))
    result[2]=pose[2]+np.clip(yaw,-angular_speed*lookahead_seconds,angular_speed*lookahead_seconds)
    return result


def local_mpc_route(pose, route, *, linear_speed, angular_speed, lookahead_seconds,
                    num_control_points, sample_dt=None):
    """Resample a native SE(2) curve into an advisory MPC control-point seed.

    Project in XY, using heading to resolve stationary turning stages.
    The prefix is bounded by travel along the curve, rather than the chord to
    a distant waypoint. These are initial B-spline control points, not an
    executable trajectory: cuRobo still optimizes from measured q/qdot and
    checks the complete resulting horizon with its original constraints.
    """
    pose,route=np.asarray(pose,float),np.array(route,dtype=float,copy=True)
    if (pose.shape!=(3,) or route.ndim!=2 or route.shape[1]!=3 or not len(route)
            or not np.isfinite(pose).all() or not np.isfinite(route).all()
            or not all(math.isfinite(v) and v>0 for v in
                (linear_speed,angular_speed,lookahead_seconds))
            or num_control_points<2):
        raise ValueError('MPC route requires finite SE(2) poses and positive sampling parameters')
    native_times=None if sample_dt is None else np.arange(len(route))*float(sample_dt)
    route[:,2]=np.unwrap(route[:,2])
    route[:,2]+=pose[2]+math.atan2(math.sin(route[0,2]-pose[2]),
        math.cos(route[0,2]-pose[2]))-route[0,2]
    if len(route)>1:
        delta=np.diff(route,axis=0)
        length2=np.sum(delta[:,:2]**2,axis=1)
        fraction=np.clip(np.sum((pose[:2]-route[:-1,:2])*delta[:,:2],axis=1)/
            np.maximum(length2,1e-12),0.,1.)
        stationary=length2<1e-12
        fraction[stationary]=np.clip((pose[2]-route[:-1,2][stationary])/
            np.where(abs(delta[stationary,2])>1e-12,delta[stationary,2],1.),0.,1.)
        projected=route[:-1]+fraction[:,None]*delta
        distance=np.linalg.norm(projected[:,:2]-pose[:2],axis=1)
        nearest=np.flatnonzero(distance<=distance.min()+1e-8)
        first=int(nearest[np.argmin(abs(projected[nearest,2]-pose[2]))])
        projected=route[first]+fraction[first]*(route[first+1]-route[first])
        if native_times is not None:
            at=native_times[first]+fraction[first]*(native_times[first+1]-native_times[first])
            native_times=np.r_[0.,native_times[first+1:]-at]
        route=np.vstack((projected,route[first+1:]))
    route=np.vstack((pose,route))
    if native_times is not None:
        # At the geometric endpoint there is no remaining source time, but
        # measured tracking error can still require translation/rotation.
        # Give the measured-to-curve connection its own travel time instead
        # of dropping the endpoint as a duplicate timestamp of the live pose.
        connection=max(float(np.linalg.norm(route[1,:2]-pose[:2]))/linear_speed,
            abs(float(route[1,2]-pose[2]))/angular_speed)
        native_times=np.r_[0.,native_times+connection]
    delta=np.diff(route,axis=0)
    travel=np.maximum(np.linalg.norm(delta[:,:2],axis=1)/linear_speed,
        abs(delta[:,2])/angular_speed)
    times=np.r_[0.,np.cumsum(travel)]
    keep=np.r_[True,travel>1e-10] if native_times is None else np.r_[True,np.diff(native_times)>1e-10]
    route=route[keep]
    times=times[keep]
    end=min(float(times[-1]),lookahead_seconds)
    if native_times is None:
        samples=np.linspace(0.,end,num_control_points)
    else:
        # Global interpolation samples are NOT free MPC control points at
        # maximum cruise speed. Preserve their native timing when selecting
        # the prefix; spatial re-timing otherwise asks a moving start to
        # brake/turn too hard even though the original curve was feasible.
        native_times=native_times[keep]
        stop=min((num_control_points-1)*sample_dt,
            float(np.interp(end,times,native_times)))
        samples=np.linspace(0.,stop,num_control_points)
        times=native_times
    seed=np.column_stack([np.interp(samples,times,route[:,i]) for i in range(3)])
    seed[0]=pose
    return seed


def optimize_mpc_sequence(mpc, current, *, feasibility_retry=False):
    """Give the existing single native retry more work without cache leakage."""
    cfg=mpc.config
    cold,warm=cfg.cold_start_optimization_num_iters,cfg.warm_start_optimization_num_iters
    if feasibility_retry:
        cfg.cold_start_optimization_num_iters=max(160,cold)
        cfg.warm_start_optimization_num_iters=max(160,warm)
    budgets=dict(cold=cfg.cold_start_optimization_num_iters,
        warm=cfg.warm_start_optimization_num_iters)
    try:
        return mpc.optimize_action_sequence(current),budgets
    finally:
        cfg.cold_start_optimization_num_iters=cold
        cfg.warm_start_optimization_num_iters=warm


def refresh_reason(execution, age, target, *, control_dt, max_reuse_seconds=.5,
                   body_target=None):
    """Do not play a short, stale local solution through its braking tail.

    The nominal solve cadence remains a fallback. Moving lookahead targets
    and the useful lifetime of a solution can require an earlier solve.
    This requests optimization only; it never substitutes a motion command.
    """
    if execution is None:return 'no_solution'
    if not math.isfinite(max_reuse_seconds) or max_reuse_seconds<control_dt-1e-9:
        raise ValueError('MPC reuse window must cover at least one feedback period')
    target=np.asarray(target,float)
    delta=target-np.asarray(execution['target'],float)
    yaw=math.atan2(math.sin(delta[2]),math.cos(delta[2]))
    if np.linalg.norm(delta[:2])>.05 or abs(yaw)>.12:return 'local_target_moved'
    if body_target is not None:
        previous=execution.get('body_goal')
        if previous is None or np.max(abs(np.asarray(body_target)-previous))>.04:
            return 'body_target_moved'
    if age>=max_reuse_seconds-1e-9:return 'reuse_window'
    # Account for the command preview and the next feedback period. Clamping
    # to the last trajectory sample silently reuses its zero terminal speed.
    preview=execution.get('preview_index',12)*execution['dt']
    duration=(len(execution['position'])-1)*execution['dt']
    if age+preview+control_dt>=duration-1e-9:return 'trajectory_end'
    return None


def bounded_velocity(desired, measured, dt, *, linear_acceleration=.35,
                     angular_acceleration=.8, maximum_linear_speed=BASE_LINEAR_SPEED,
                     maximum_yaw_rate=BASE_YAW_RATE):
    """Bound switching transients before checking the exact resulting sweep.

    Both twists use the current body frame. A safety rejection must still
    stop immediately rather than smoothing an invalid command through contact.
    """
    desired=np.asarray(desired,float);measured=np.asarray(measured,float)
    if (desired.shape!=(3,) or measured.shape!=(3,) or not np.isfinite(desired).all()
            or not np.isfinite(measured).all()
            or not all(math.isfinite(v) and v>0 for v in
                (dt,linear_acceleration,angular_acceleration,maximum_linear_speed,maximum_yaw_rate))):
        raise ValueError('Velocity transition requires finite twists and positive limits')
    change=desired[:2]-measured[:2];magnitude=np.linalg.norm(change)
    if magnitude>linear_acceleration*dt:change*=linear_acceleration*dt/magnitude
    xy=measured[:2]+change
    speed=np.linalg.norm(xy)
    if speed>maximum_linear_speed:xy*=maximum_linear_speed/speed
    yaw=measured[2]+np.clip(desired[2]-measured[2],-angular_acceleration*dt,angular_acceleration*dt)
    return np.r_[xy,np.clip(yaw,-maximum_yaw_rate,maximum_yaw_rate)]


class MPCSchedule:
    def __init__(self, update_hz=1.):
        self.update_hz=float(update_hz)
        if not math.isfinite(self.update_hz) or self.update_hz<=0:
            raise ValueError('MPC update frequency must be finite and positive')
        self.period=1./self.update_hz
        self.reset()

    def reset(self):
        self.last_time=None
        self.command=None

    def age(self, simulation_time):
        if simulation_time is not None and not math.isfinite(simulation_time):
            raise ValueError('Invalid MPC simulation clock')
        if simulation_time is None or self.last_time is None:return 0.
        return max(0.,simulation_time-self.last_time)

    def due(self, simulation_time, command):
        # Older clients without a simulation clock retain synchronous solves.
        if simulation_time is None or self.last_time is None:return True
        if not math.isfinite(simulation_time):raise ValueError('Invalid MPC simulation clock')
        return (command!=self.command or simulation_time<self.last_time-1e-9
            or simulation_time-self.last_time>=self.period-1e-9)

    def solved(self, simulation_time, command):
        self.last_time=simulation_time
        self.command=command
