"""Measured recovery for explicitly requested, legal named-joint targets."""
import numpy as np

from mobilerua.robots.agibot_g1.model import COMMANDS, G1Model
from mobilerua.runtime.rab.tracking import GRIPPERS, TrackingDeviation, joint_tolerance


def recover_and_follow(session, plan, max_steps):
    from mobilerua.manipulation.rab.trajectory import measured_hold, follow
    from mobilerua.planning.rab.joints import joint_plan

    names=plan['joint_names'];start=plan['trajectory'][0]
    limits=session.state['contract']['joint_limits']
    for name,command in zip(names,start):
        measured=plan['recovery']['measured_start'][name]
        if (abs(session.observation['joints'][name]-measured)>1e-8 or
                abs(command-float(np.clip(measured,*limits[name])))>1e-8):
            raise ValueError('Recovery must start from current measured joints and their legal boundaries')
    held=measured_hold(session);held.update(zip(names,start))
    row=G1Model.row(held);began=session.observation['step'];samples=[]

    def errors():
        return {n:abs(session.observation['joints'][n]-held[n])/joint_tolerance(n)
                for n in COMMANDS if n not in GRIPPERS}

    previous=errors();unchanged=0;status='recovery_interval'
    # Same settling allowance as ordinary motion. This is a finite physical
    # primitive, not an episode timeout or a change to the native simulator.
    while session.observation['step']-began<min(30,max_steps) and not session.state['finished']:
        count=min(10,30-(session.observation['step']-began),max_steps-(session.observation['step']-began))
        try:
            session.execute([row for _ in range(count)])
        except TrackingDeviation:
            # Recovery may still exceed the original tracking threshold while
            # converging. Keep the real fault and accept only measured progress.
            pass
        current=errors()
        samples.append(dict(step=session.observation['step'],normalized_errors=current))
        if (not session.state.get('joint_tracking') and
                all(abs(session.observation['joints'][n]-q)<=plan['joint_tolerances'][n]
                    for n,q in zip(names,start))):
            status='recovered';break
        if any(value>8 and value>previous[n]+1 for n,value in current.items()):
            status='recovery_diverged';break
        unchanged=unchanged+count if max(current.values())>max(previous.values())-.25 else 0
        if unchanged>=20:
            status='recovery_stalled';break
        previous=current
    used=session.observation['step']-began
    recovery=dict(status=status,actual_steps=used,samples=samples,
        commanded_boundary=dict(zip(names,start)),requested_targets=dict(zip(names,plan['trajectory'][-1])))
    if status=='recovered' and used<max_steps and not session.state['finished']:
        replanned=joint_plan(session.observation,recovery['requested_targets'],limits,
            plan['speed_scale'],session.model.calibration.get('joint_velocity_limits',{}))
        result=follow(session,replanned,max_steps-used)
        result.update(actual_steps=used+result['actual_steps'],recovery=recovery)
        return result
    return dict(ok=False,reached=False,status=status,actual_steps=used,recovery=recovery,
        reason='Inspect current feedback before choosing the next recovery movement.',
        joint_tracking=session.state.get('joint_tracking'),collision_checking=False,reobserve_required=True)
