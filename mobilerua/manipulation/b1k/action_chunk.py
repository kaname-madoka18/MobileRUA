"""Public waypoint action-chunk lifecycle; all motion comes from cuRobo."""
import numpy as np
from scipy.spatial.transform import Rotation

from mobilerua.robots.r1_pro.base_frame import map_from_base, observed_base_attitude, pose_matrix
from mobilerua.envs.b1k.profile import WAYPOINT_POSITION_TOLERANCE_M, WAYPOINT_ORIENTATION_TOLERANCE_RAD
from mobilerua.robots.r1_pro.cartesian_waypoints import control_frame, transform_waypoints, measured_waypoint, densify_cartesian
from mobilerua.robots.r1_pro.orientation import forehand_target


def begin_chunk(policy, obs, job):
    from mobilerua.robots.r1_pro.reach_constraints import reach_target_constraints, require_reach_target
    args=job['args'];q=np.asarray(obs['proprio'],float)
    arm=args['arm'];pad=args.get('fingertip',False)
    tf=map_from_base(policy.nav,obs)
    frame=control_frame(policy.kin,q,tf,arm,pad,args.get('frame','map'))
    points=transform_waypoints(args['waypoints'],frame)
    start=measured_waypoint(policy.kin,q,tf,arm,pad)
    folds=[]
    retained_free=False
    for index,point in enumerate(points):
        # As for move_to, target-side/direction and forehand folding apply
        # to the requested endpoint, never to native intermediate poses.
        if index!=len(points)-1:continue
        # An unchanged measured start is not a new explicit target pose.
        same_rotation=(Rotation.from_quat(point[3:],scalar_first=True).inv()
            *Rotation.from_quat(start[3:],scalar_first=True)).magnitude()<.08
        if index==0 and np.linalg.norm(point[:3]-start[:3])<.025 and same_rotation:continue
        rotation=Rotation.from_quat(point[3:],scalar_first=True).as_matrix()
        intent=job.get('review_pose_intent',{})
        previous=intent.get('terminal_wxyz')
        retained_native=bool(intent.get('arm',arm)==arm and previous is not None and
            (Rotation.from_quat(previous,scalar_first=True).inv()
                *Rotation.from_matrix(rotation)).magnitude()<1e-5)
        retained_free=retained_native and bool(intent.get('orientation_free'))
        if not retained_native:
            relative=args.get('frame','map')=='base'
            rotation,before,after=forehand_target(frame[:3,:3].T@rotation if relative else rotation,arm)
            if relative:rotation=frame[:3,:3]@rotation
            points[index,3:]=Rotation.from_matrix(rotation).as_quat(scalar_first=True)
            folds.append(dict(waypoint_index=index,target_roll_before_degrees=before,target_roll_degrees=after))
        # A retained native quaternion approximates an already-validated
        # goal. Do not reject its tiny IK residual at a direction boundary;
        # edited orientations still receive the original explicit check.
        require_reach_target(reach_target_constraints(arm,point[:3],tf,None if retained_native else rotation[:,2]))
    points=densify_cartesian(start,points)
    job.update(waypoints_map=points.tolist(),waypoint_index=0,chunk_status='running',
        roll_normalization=folds,locked_proprio=q.tolist())
    policy.trunk_target=q[57:61].copy()
    policy.arm_targets={'left':q[3:11].copy(),'right':q[30:38].copy()}
    policy.current=dict(action='action_chunk',primitive_name='move_waypoints',arm=arm,
        orientation_free=retained_free,ignore_collisions=bool(args.get('ignore_collisions',False)),
        fingertip=pad,whole_body=bool(args.get('whole_body',True)),command_id=job['request_id'])
    policy.phase='action_chunk';policy.phase_t=0


def _chunk_measurements(policy, obs, job):
    """Anchor same-frame public virtual joints to the current map estimate."""
    tf=map_from_base(policy.nav,obs);current=obs.get('base_virtual_joint_positions')
    samples=[];start=job.get('last_waypoint_measurement_step',job.get('start_step',-1))
    if current is not None:
        current=np.asarray(current,float)
        map_root=tf@np.linalg.inv(pose_matrix(current[[0,1,5]],current[[2,3,4]]))
        for row in obs.get('native_joint_observations',[]):
            if not start<row['step']<=policy.t or 'base_virtual_joint_positions' not in row:continue
            base=np.asarray(row['base_virtual_joint_positions'],float)
            transform=map_root@pose_matrix(base[[0,1,5]],base[[2,3,4]])
            samples.append((row['step'],row['proprio'],transform))
    samples.append((policy.t,obs['proprio'],tf))
    return sorted({step:(step,q,frame) for step,q,frame in samples}.values(),key=lambda row:row[0])


def chunk_action(policy, obs, action, job):
    args=job['args'];arm=args['arm']
    points=np.asarray(job['waypoints_map']);index=job['waypoint_index']
    if index==len(points):
        job['chunk_status']='arrived'
        policy.current.pop('curobo_trajectory',None)
        return policy.hold(obs)
    free=bool(policy.current.get('orientation_free',False))
    for step,q,tf in _chunk_measurements(policy,obs,job):
        measured=measured_waypoint(policy.kin,q,tf,arm,args.get('fingertip',False))
        while index<len(points):
            error=float(np.linalg.norm(points[index,:3]-measured[:3]))
            angle=(Rotation.from_quat(points[index,3:],scalar_first=True).inv()
                *Rotation.from_quat(measured[3:],scalar_first=True)).magnitude()
            if error>=WAYPOINT_POSITION_TOLERANCE_M or (not free and angle>=WAYPOINT_ORIENTATION_TOLERANCE_RAD):break
            if getattr(policy.nav,'record_step_logs',False):
                from mobilerua.runtime.b1k.support.common import append
                append(policy.directory/'action_chunk_waypoint_events.jsonl',dict(step=step,
                    waypoint_index=index,target=points[index].tolist(),measured=measured.tolist(),event='visited'))
            index+=1
        job['last_waypoint_measurement_step']=step
        if index==len(points):break
    job.update(waypoint_index=index,position_error_m=error,orientation_error_rad=float(angle))
    if index==len(points):
        job['chunk_status']='arrived'
        policy.current.pop('curobo_trajectory',None)
        return policy.hold(obs)
    client=policy.nav.curobo_client
    try:
        client.sync(policy.nav)
        result=client.call('arm_chunk_step',arm=arm,proprio=np.asarray(obs['proprio']).tolist(),
            pose=np.asarray(policy.nav.pose).tolist(),base_attitude=observed_base_attitude(obs).tolist(),
            locked_proprio=job['locked_proprio'],waypoints_map=job['waypoints_map'],waypoint_index=index,
            whole_body=bool(args.get('whole_body',True)),fingertip=bool(args.get('fingertip',False)),
            orientation_free=free,ignore_collisions=bool(args.get('ignore_collisions',False)),
            command_id=job['request_id'],step=policy.t,interval_steps=policy.decision_period_steps)
        job['chunk_feedback']={key:value for key,value in result.items() if key not in ('trajectory','velocity')}
        if getattr(policy.nav,'record_step_logs',False):
            from mobilerua.runtime.b1k.support.common import append
            append(policy.directory/'action_chunk_control.jsonl',dict(step=policy.t,waypoint_index=index,
                measured=measured.tolist(),feedback=job['chunk_feedback']))
        if result['status']!='planned':
            job.update(chunk_status=result['status'],chunk_reason=result.get('reason'))
            policy.current.pop('curobo_trajectory',None)
            return policy.hold(obs)
        command=policy.current
        command.update(curobo_trajectory=result['trajectory'],curobo_velocity=result['velocity'],
            curobo_joint_names=result['joint_names'],curobo_trajectory_dt=result['dt'],
            curobo_whole_body=bool(args.get('whole_body',True)))
        for key in ('curobo_cursor','curobo_clock_step','curobo_trajectory_done'):command.pop(key,None)
        if command['curobo_whole_body']:
            from mobilerua.manipulation.b1k.whole_body_execution import whole_body_sample, apply_whole_body_sample
            command['curobo_body_sample']=whole_body_sample(command,obs['proprio'],policy.nav.pose,policy.t,
                maximum_gap_steps=policy.decision_period_steps)
            return policy.bounded_action(obs,apply_whole_body_sample(policy,command,action))
        from mobilerua.manipulation.b1k.arm_trajectory import trajectory_target
        sl=slice(3,11) if arm=='left' else slice(30,38)
        action[slice(7,15) if arm=='left' else slice(17,25)]=trajectory_target(
            command,np.asarray(obs['proprio'])[sl],policy.t,maximum_gap_steps=policy.decision_period_steps)
        return policy.bounded_action(obs,action)
    except Exception as error:
        job.update(chunk_status='curobo_unavailable',chunk_reason=str(error))
        policy.current.pop('curobo_trajectory',None)
        return policy.hold(obs)
