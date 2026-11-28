"""Play bounded 20 Hz joint samples and validate measured arrival."""
import numpy as np
from mobilerua.robots.agibot_g1.model import G1Model, COMMANDS

GRIPPERS = ('idx41_gripper_l_outer_joint1', 'idx81_gripper_r_outer_joint1')


def measured_hold(session):
    """Anchor uninvolved joints to the planning frame; retain explicit grip intent."""
    if session.state.get('joint_tracking'):
        # Preserve acknowledged intent during a fault. Passive torso/arm drift
        # must not silently become the next action's requested posture.
        return dict(session.state['held'])
    from mobilerua.runtime.rab.tracking import joint_tolerance
    limits = session.state['contract']['joint_limits']
    held = {}
    for name in COMMANDS:
        actual = session.observation['joints'][name]
        low, high = limits[name]
        tolerance = joint_tolerance(name)
        # A grossly invalid measured angle must not become a new +/-pi drive
        # target when the policy only requested movement of another joint.
        # Keep the last acknowledged intent; current feedback stays unchanged.
        invalid = actual < low-tolerance or actual > high+tolerance
        held[name] = (session.state['held'][name] if name in GRIPPERS or invalid
                      else float(np.clip(actual, low, high)))
    return held


def follow(session,plan,max_steps=600):
    if type(max_steps)is not int or not 1<=max_steps<=600:raise ValueError('Expected 1..600 control steps')
    tap=plan.get('execution_mode','standard')=='tap'
    if plan['status']!='planned':
        return dict(ok=False,reached=False,status=plan['status'],reason=plan['reason'],actual_steps=0,
            **{k:plan[k]for k in ('failure_stage','failure_diagnostics','solver_diagnostics',
                'position_error_m','orientation_error_rad')if k in plan},
            collision_checking=plan.get('collision_checking',False),
            reobserve_required=True)
    names=plan['joint_names'];positions=np.asarray(plan['trajectory'],float)
    if positions.ndim!=2 or positions.shape[1]!=len(names)or abs(plan['dt']-.05)>1e-9:
        raise ValueError('Expected G1 native trajectory at 20 Hz')
    if not len(positions)or len(set(names))!=len(names)or not np.isfinite(positions).all():
        raise ValueError('Invalid native trajectory or joint names')
    if not set(names)<=set(session.state['held']):raise ValueError('Unknown native trajectory joint')
    for i,n in enumerate(names):
        low,high=session.state['contract']['joint_limits'][n]
        if np.any(positions[:,i]<low)or np.any(positions[:,i]>high):
            raise ValueError('Native trajectory exceeds executable bounds: '+n)
    if plan.get('recovery'):
        if tap:
            return dict(ok=False,reached=False,status='recovery_required',actual_steps=0,
                reason='Recover the measured joint posture before a short tap',reobserve_required=True)
        from mobilerua.manipulation.rab.recovery import recover_and_follow
        return recover_and_follow(session,plan,max_steps)
    if max(abs(session.observation['joints'][n]-positions[0,i])for i,n in enumerate(names))>.10:
        raise ValueError('Native trajectory starts away from current measured joints')
    rows=[];held=measured_hold(session)
    from mobilerua.planning.rab.self_collision import check_plan
    checked=check_plan(session.model,dict(session.observation['joints'],**held),plan)
    if checked['status']!='planned':return follow(session,checked,max_steps)
    for position in positions[:max_steps]:
        targets=dict(held);targets.update(dict(zip(names,position)))
        rows.append(G1Model.row(targets))
    began=session.observation['step']
    tolerances=np.array([plan.get('joint_tolerances',{}).get(n,.04) for n in names])
    stalled=False
    contact_feedback_required=False
    tracking=[]
    def error_to(target):
        return float(np.max(np.abs([session.observation['joints'][n]-target[i]
                                   for i,n in enumerate(names)])/tolerances))
    def settle(target, row, sample_index, allowance=30):
        # Hold this sampled target while lag converges, without advancing the path.
        previous=error_to(target);unchanged=0;used=0
        while previous>1 and not session.state['finished']:
            count=min(10,allowance-used,max_steps-(session.observation['step']-began))
            if count<=0:return False
            session.execute([row for _ in range(count)]);used+=count
            current=error_to(target)
            tracking.append(dict(step=session.observation['step'],normalized_error=current,
                                 commanded_sample_index=sample_index))
            if current<=1:return False
            unchanged=unchanged+count if current>previous-.25 else 0
            if unchanged>=20:return True
            previous=current
        return False
    offset=0
    while offset<len(rows) and not session.state['finished']:
        count=min(1 if tap else 10,len(rows)-offset,max_steps-(session.observation['step']-began))
        if count<=0:break
        session.execute(rows[offset:offset+count]);offset+=count
        if session.state['finished']:break
        if error_to(positions[offset-1])>4:
            if tap:
                contact_feedback_required=True
                break
            stalled=settle(positions[offset-1],rows[offset-1],offset-1)
            if stalled:break
    if not tap and not stalled and offset==len(positions) and not session.state['finished']:
        count=min(10,max_steps-(session.observation['step']-began))
        if count:session.execute([rows[-1] for _ in range(count)])
        stalled=settle(positions[-1],rows[-1],len(positions)-1)
    units={n:plan.get('joint_units',{}).get(n,'rad')for n in names}
    errors={n:float(session.observation['joints'][n]-positions[-1,i])for i,n in enumerate(names)}
    reached=offset==len(positions) and all(
        abs(errors[n])<plan.get('joint_tolerances',{}).get(n,.04)for n in names)
    feedback={n:{'target_'+units[n]:float(positions[-1,i]),
        'actual_'+units[n]:float(session.observation['joints'][n]),
        'error_'+units[n]:errors[n]}for i,n in enumerate(names)}
    commanded={n:{'target_'+units[n]:float(positions[offset-1,i]),
        'actual_'+units[n]:float(session.observation['joints'][n]),
        'error_'+units[n]:float(session.observation['joints'][n]-positions[offset-1,i])}
        for i,n in enumerate(names)} if offset else {}
    maxima={'maximum_joint_error_'+unit:max(abs(errors[n])for n in names if units[n]==unit)
            for unit in set(units.values())}
    return dict(ok=reached,reached=reached,status='reached'if reached else'stalled'if stalled else'interval',
                reason='Measured joints stopped converging; choose another posture or approach'if stalled else None,
                tracking_stalled=stalled,tracking_settles=tracking,
                **(dict(execution_mode='tap',contact_feedback_required=contact_feedback_required,
                    endpoint_hold_steps=0,
                    guidance='Inspect the current RGB/device state and explicitly retreat before another press. Tracking lag is not proof of contact.') if tap else {}),
                **maxima,actual_steps=session.observation['step']-began,
                joint_feedback=feedback,commanded_joint_feedback=commanded,
                trajectory_progress=dict(samples_sent=offset,total_samples=len(positions),
                    commanded_sample_index=offset-1 if offset else None),
                planner_status=plan['status'],planner_backend=plan['planner_backend'],
                collision_checking=True,collision_scope='public_g1_arm_pair_primitives',reobserve_required=not reached)
