"""Play native joint samples locally between unchanged controller requests."""
import numpy as np

from mobilerua.manipulation.b1k.common.arm_trajectory import trajectory_interval

JOINT_ACTION_INDICES=np.r_[3:15,17:25]


def joint_observation(obs, step):
    """Small public 30Hz feedback record; no RGB-D or simulator truth."""
    result=dict(step=int(step),proprio=np.asarray(obs['proprio'],float).tolist())
    base=obs.get('base_virtual_joint_positions')
    if base is not None:result['base_virtual_joint_positions']=np.asarray(base,float).tolist()
    return result


def joint_observation_history(values, step, period):
    """Validate the public-only feedback side channel before policy consumption."""
    if not isinstance(values,list) or len(values)>period+1:
        raise ValueError('Invalid native joint observation history')
    previous=-1
    for row in values:
        if not isinstance(row,dict) or set(row)-{'step','proprio','base_virtual_joint_positions'}:
            raise ValueError('Unexpected native joint observation fields')
        if (not {'step','proprio'}<=set(row) or isinstance(row['step'],bool)
                or int(row['step'])!=row['step'] or not previous<row['step']<=step):
            raise ValueError('Native joint observation steps must be ordered and current')
        q=np.asarray(row['proprio'],float)
        base=np.asarray(row.get('base_virtual_joint_positions',np.zeros(6)),float)
        if q.shape!=(65,) or base.shape!=(6,) or not np.isfinite(q).all() or not np.isfinite(base).all():
            raise ValueError('Invalid public native joint observation vectors')
        previous=row['step']
    return values


def policy_joint_samples(policy, action):
    """Pack this interval's exact native curve in simulator joint order."""
    action=np.asarray(action,np.float32)
    steps=policy.decision_period_steps
    command=policy.current
    curve=trajectory_interval(command,steps)
    samples=np.tile(action[JOINT_ACTION_INDICES],(steps,1))
    names=list(command['curobo_joint_names'])
    from mobilerua.planning.b1k.curobo_robot import BODY_JOINTS, MANIPULATION_JOINTS
    if len(names)==23 and set(names)==set(MANIPULATION_JOINTS):
        samples[:]=curve[:,[names.index(name) for name in BODY_JOINTS]]
    else:
        arm=command['arm']
        if arm not in ('left','right') or curve.shape[1]!=8:
            raise ValueError('Invalid native single-arm interval')
        indices=slice(4,12) if arm=='left' else slice(12,20)
        samples[:,indices]=curve
    return validate_joint_samples(samples,action,steps)


def validate_joint_samples(samples, action, period_steps):
    samples=np.asarray(samples,np.float32)
    if samples.shape!=(period_steps,20) or not np.isfinite(samples).all():
        raise ValueError('Invalid native joint samples for the control interval')
    if not np.allclose(samples[-1],np.asarray(action)[JOINT_ACTION_INDICES],rtol=0.,atol=1e-6):
        raise ValueError('Native joint samples do not end at the controller target')
    return samples.copy()


def apply_joint_sample(action, samples, age_steps):
    if age_steps<0:
        raise ValueError('Native joint samples precede their observation')
    result=np.asarray(action,np.float32).copy()
    result[JOINT_ACTION_INDICES]=samples[min(age_steps,len(samples)-1)]
    return result
