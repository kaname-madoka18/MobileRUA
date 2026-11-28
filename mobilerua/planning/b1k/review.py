"""Paused review plans and exact-candidate execution over the native player."""
import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

from mobilerua.robots.r1_pro.base_frame import map_from_base, observed_base_attitude
from mobilerua.robots.r1_pro.cartesian_waypoints import measured_waypoint, densify_cartesian
from mobilerua.planning.b1k.curobo_robot import MANIPULATION_JOINTS, joint_vector
from mobilerua.manipulation.b1k.common.planning_failure import NativePlanningFailure


def poses_from_curve(policy, obs, candidate, arm, fingertip=False):
    """FK of the unchanged native joint samples, including rejected values."""
    q=np.asarray(obs['proprio'],float)
    tf=map_from_base(policy.nav,obs)
    names=candidate['joint_names'];poses=[]
    for row in candidate['trajectory']:
        sample=q.copy();values=dict(zip(names,row))
        for joints,indices in ((policy.kin.TRUNK_JOINTS,range(57,61)),
                (policy.kin.ARM_JOINTS['left'],range(3,11)),
                (policy.kin.ARM_JOINTS['right'],range(30,38))):
            for name,index in zip(joints,indices):
                if name in values:sample[index]=values[name]
        poses.append(measured_waypoint(policy.kin,sample,tf,arm,fingertip))
    return np.asarray(poses)


def requested_poses(policy,obs,job):
    if job['name']=='move_waypoints':return np.asarray(job['waypoints_map'])
    command=policy.current;arm=job['args']['arm'];pad=bool(job['args'].get('fingertip'))
    q=np.asarray(obs['proprio']);tf=map_from_base(policy.nav,obs)
    start=measured_waypoint(policy.kin,q,tf,arm,pad)
    z=tf[:3,:3]@np.asarray(command['direction'])
    x=tf[:3,:3]@np.asarray(command['long_axis'])
    rotation=np.column_stack((x,np.cross(z,x),z))
    if pad:
        sl=slice(3,11)if arm=='left'else slice(30,38)
        fs=slice(26,28)if arm=='left'else slice(53,55)
        eef=policy.kin.eef_fk(arm,q[57:61],q[sl])
        finger=policy.kin.fingertip_fk(arm,q[57:61],q[sl],q[fs])
        rotation=rotation@(eef[:3,:3].T@finger[:3,:3]).T
    goal=np.r_[job['target_xyz'],Rotation.from_matrix(rotation).as_quat(scalar_first=True)]
    return densify_cartesian(start,[goal])


def ensure_plan(runtime,obs,job):
    """Plan once per proposal; rejected candidates never enter the player."""
    if '_review_plan' in job:return job['_review_plan']
    p=runtime.policy
    if job['name']=='move_waypoints':
        client=p.nav.curobo_client;client.sync(p.nav)
        result=client.call('arm_waypoint_plan',arm=job['args']['arm'],
            proprio=np.asarray(obs['proprio']).tolist(),pose=np.asarray(p.nav.pose).tolist(),
            base_attitude=observed_base_attitude(obs).tolist(),
            locked_proprio=job['locked_proprio'],waypoints_map=job['waypoints_map'],waypoint_index=0,
            whole_body=bool(job['args'].get('whole_body',False)),
            fingertip=bool(job['args'].get('fingertip',False)),
            ignore_collisions=bool(job['args'].get('ignore_collisions',False)),
            orientation_free=bool(p.current.get('orientation_free',False)),include_review_candidate=True)
    else:
        command=p.current;command['review_proposal']=True
        try:p.curobo_arm_target(obs,command,np.asarray(job['target_xyz']))
        except NativePlanningFailure as error:result=error.result
        else:
            result=command.get('review_plan_result')
            if result is None:
                # Existing in-process adapters may expose a successful native
                # curve directly instead of retaining the RPC envelope.
                result=dict(status='planned',trajectory=command['curobo_trajectory'],
                    joint_names=command['curobo_joint_names'],velocity=command.get('curobo_velocity'),
                    dt=command.get('curobo_trajectory_dt',1/30.))
    job['_review_plan']=result
    candidate=result.get('review_candidate')
    if result['status']=='planned'and candidate is not None and not candidate['native_success']:
        candidate=None
    if candidate is None and result['status']=='planned' and result.get('trajectory'):
        names=result['joint_names'];path=np.asarray(result['trajectory'])
        velocity=result.get('velocity')
        candidate=dict(source='successful_native_plan',joint_names=names,
            active_joint_names=result.get('active_joint_names',names),trajectory=path.tolist(),
            velocity=velocity,
            dt=result.get('dt',1/30.),execution_eligible=velocity is not None,native_success=True,
            native_validation=dict(path_valid=True,collision_valid=True,limits_and_dynamics_valid=True))
    job['_review_candidate']=candidate
    if candidate is not None:
        payload=dict(candidate=candidate,request_id=job['request_id'],step=p.t,
            map_epoch=int(p.nav.map_epoch),args=job['args'])
        job['_review_candidate_id']=hashlib.sha256(json.dumps(payload,sort_keys=True,
            separators=(',',':'),allow_nan=False).encode()).hexdigest()
    return result


def planning_summary(job):
    plan=job['_review_plan'];candidate=job.get('_review_candidate')
    summary=dict(status=plan['status'],reason=plan.get('reason'),failure_stage=plan.get('failure_stage'),
        candidate_available=candidate is not None,accept_available=bool(candidate and candidate['execution_eligible']),
        acceptance_override='pose_and_path_only',candidate_id=job.get('_review_candidate_id'))
    if candidate is not None:
        summary.update(native_validation=candidate.get('native_validation'),
            native_success=bool(candidate['native_success']),constraint_peaks=candidate.get('constraint_peaks',{}))
    diagnostics=plan.get('solver_diagnostics',{})
    summary['path_error_max']={k:float(np.max(v))for k,v in diagnostics.items()
        if k.startswith('path_')and np.asarray(v).size and np.isfinite(np.asarray(v,float)).all()}
    if candidate is not None and candidate.get('error_max'):
        summary['path_error_max']={k:v for k,v in candidate['error_max'].items()if k.startswith('path_')}
    if job.get('review_notice'):summary['notice']=job['review_notice']
    return summary


def activate_candidate(runtime,obs,job,preview=None,*,pose_override=False):
    """Reuse the reviewed joint curve with the existing native posture player."""
    candidate=job.get('_review_candidate')
    if candidate is None or not candidate['execution_eligible']:
        return False
    if preview is not None and preview.get('planning',{}).get('candidate_id')!=job.get('_review_candidate_id'):
        raise ValueError('Reviewed candidate no longer matches its proposal')
    p=runtime.policy;q=np.asarray(obs['proprio']);names=list(MANIPULATION_JOINTS)
    measured=joint_vector(names,q,p.nav.pose,observed_base_attitude(obs))
    raw_names=candidate['joint_names'];raw=np.asarray(candidate['trajectory'],float)
    path=np.tile(measured.astype(float),(len(raw),1));velocity=np.zeros_like(path)
    raw_velocity=np.asarray(candidate['velocity'],float)
    for i,name in enumerate(raw_names):
        if name in names:
            column=names.index(name);path[:,column]=raw[:,i];velocity[:,column]=raw_velocity[:,i]
    active=[n for n in candidate['active_joint_names']if n in names and not n.startswith('navigation_')]
    requested=requested_poses(p,obs,job)[-1].tolist()
    command=dict(action='posture',primitive_name=job['name'],native_pose={},
        curobo_trajectory=path.tolist(),curobo_velocity=velocity.tolist(),
        curobo_joint_names=names,curobo_trajectory_dt=candidate['dt'],
        curobo_locked_joint_names=[n for n in names if n not in active],
        joint_goal_positions={n:float(path[-1,names.index(n)])for n in active},
        joint_goal_tolerance=.03,joint_goal_settle_steps=5,
        planned_duration_seconds=(len(path)-1)*candidate['dt'])
    p.set_command(obs,command)
    job.update(accepted_trajectory=dict(candidate_id=job['_review_candidate_id'],
        review_id=None if preview is None else preview['review_id'],
        planning_status=job['_review_plan']['status'],pose_and_path_override=bool(pose_override),
        requested_goal_map=requested),accepted_trajectory_command=command,
        review_requested=False)
    return True


def accept_navigation(runtime,obs,job,preview):
    """Accept the displayed route as strict waypoints; retain native MPC limits."""
    if not preview.get('planning',{}).get('accept_available',True):return False
    if preview.get('planning',{}).get('candidate_id')!=job.get('_review_nav_candidate_id'):
        raise ValueError('Reviewed navigation candidate no longer matches its proposal')
    from mobilerua.envs.b1k.primitives.backend import begin
    poses=job.get('_review_nav_waypoints',preview['waypoints_map'])
    original_start=job.get('start_step',runtime.policy.t)
    original_maximum=job.get('maximum',job['args'].get('max_steps',600))
    job.update(name='navigate_waypoints',args=dict(waypoints=poses,max_steps=original_maximum),
        review_requested=False)
    begin(runtime.policy,obs,job,runtime)
    job['start_step']=original_start
    job['maximum']=original_maximum
    job['accepted_navigation_candidate']=dict(review_id=preview['review_id'],
        route_sha256=hashlib.sha256(np.asarray(poses,float).tobytes()).hexdigest())
    return True


def accepted_outcome(policy,obs,job,result):
    """Report candidate execution separately from reaching the requested goal."""
    accepted=job['accepted_trajectory']
    if policy.primitive_event_serial<=job['serial']:
        if result['steps_used']<job['maximum']:return None
        return dict(result,status='interval',reason='Primitive execution interval exhausted',
            accepted_trajectory=accepted)
    from mobilerua.envs.b1k.primitives.backend import terminal_event
    event,details=terminal_event(policy,job,'arrived')
    if event!='arrived':return dict(result,status=event,reason=str(details),accepted_trajectory=accepted)
    arm=job['args']['arm'];pad=bool(job['args'].get('fingertip',False))
    actual=measured_waypoint(policy.kin,obs['proprio'],map_from_base(policy.nav,obs),arm,pad)
    requested=np.asarray(accepted['requested_goal_map'])
    position_error=float(np.linalg.norm(actual[:3]-requested[:3]))
    rotation_error=float((Rotation.from_quat(requested[3:],scalar_first=True).inv()
        *Rotation.from_quat(actual[3:],scalar_first=True)).magnitude())
    from mobilerua.envs.b1k.profile import WAYPOINT_POSITION_TOLERANCE_M, WAYPOINT_ORIENTATION_TOLERANCE_RAD
    reached=position_error<WAYPOINT_POSITION_TOLERANCE_M and rotation_error<WAYPOINT_ORIENTATION_TOLERANCE_RAD
    return dict(result,ok=True,reached=reached,status='completed'if reached else'completed_approximate',
        reason=None if reached else'Accepted native candidate completed; original requested goal remains outside tolerance',
        position_error_m=position_error,orientation_error_rad=rotation_error,
        accepted_trajectory=accepted,candidate_completed=True,
        original_path_acceptance_waived=accepted['pose_and_path_override'])
