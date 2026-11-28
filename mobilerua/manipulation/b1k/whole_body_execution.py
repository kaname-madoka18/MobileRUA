"""Execute native body trajectories while preserving their named joint locks."""
import numpy as np

from mobilerua.manipulation.b1k.arm_trajectory import trajectory_target
from mobilerua.manipulation.b1k.common.arm_trajectory import trajectory_velocity
from mobilerua.planning.b1k.curobo_robot import MANIPULATION_JOINTS, MANIPULATION_LOCKED_JOINTS, BODY_JOINTS, ARM_JOINTS, joint_vector
from mobilerua.planning.navigation.common.heading_control import wrap_angle


def whole_body_sample(command, proprio, pose, step, *, maximum_gap_steps=None):
    names=list(command['curobo_joint_names'])
    if set(names)!=set(MANIPULATION_JOINTS) or len(names)!=21:
        raise ValueError('Expected all 21 named manipulation DOFs')
    measured=joint_vector(names,proprio,pose).astype(float)
    path=np.asarray(command['curobo_trajectory'],float)
    locked=command.get('curobo_locked_joint_names',MANIPULATION_LOCKED_JOINTS)
    if not {'navigation_x','navigation_y','navigation_yaw'}<=set(locked):
        raise ValueError('Native body trajectories must lock the chassis')
    locked_indices=[names.index(n) for n in locked]
    if (path.ndim!=2 or not len(path) or path.shape[1]!=21 or
            not np.isfinite(path).all() or np.max(abs(path[:,locked_indices]-path[0,locked_indices]))>1e-6):
        raise ValueError('Native body trajectory moves a locked joint')
    velocities=np.asarray(command.get('curobo_velocity'),float)
    if velocities.shape!=path.shape or np.max(abs(velocities[:,locked_indices]))>1e-6:
        raise ValueError('Native manipulation trajectory has velocity on a locked joint')
    yaw_index=names.index('navigation_yaw')
    reference=path[min(int(command.get('curobo_cursor',0.)),len(path)-1),yaw_index]
    measured[yaw_index]=reference+wrap_angle(measured[yaw_index]-reference)
    # Passive chassis drift is measured, but cannot demand forbidden base motion
    # or stop the arm trajectory clock. Actual TCP arrival is still checked.
    command['curobo_tracking_indices']=[names.index(n) for n in BODY_JOINTS]
    target=trajectory_target(command,measured,step,maximum_gap_steps=maximum_gap_steps)
    velocity=trajectory_velocity(command)
    values=dict(zip(names,target))
    indices=command['curobo_tracking_indices']
    return dict(targets=values,base_velocity=np.zeros(3),measured=measured,
        target=target,joint_error=float(np.max(abs(target[indices]-measured[indices]))))


def apply_whole_body_sample(policy, command, action):
    sample=command['curobo_body_sample'];targets=sample['targets']
    policy.trunk_target=np.array([targets[f'torso_joint{i}'] for i in (1,2,3,4)])
    policy.arm_targets={a:np.array([targets[n] for n in ARM_JOINTS[a]]) for a in ('left','right')}
    action[:3]=np.r_[sample['base_velocity'][:2]/.75,sample['base_velocity'][2]]
    action[3:7]=policy.trunk_target
    action[7:15]=policy.arm_targets['left'];action[17:25]=policy.arm_targets['right']
    return action
