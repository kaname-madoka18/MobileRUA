"""Primitive backend over the observation/action control loop."""
from mobilerua.envs.b1k.profile import CONTROL_HZ, TCP_OFFSET_EEF_M
from mobilerua.robots.r1_pro.base_frame import map_from_base, observed_base_attitude
import io
import math
import threading
from dataclasses import asdict
from types import SimpleNamespace
import numpy as np
from PIL import Image
from mobilerua.commands.b1k.cell_runtime.backend import EpisodeFinished
from mobilerua.planning.navigation.common.navigation_reference import navigation_pose
from mobilerua.robots.r1_pro.base_limits import RETREAT_MAX_DISTANCE
from mobilerua.commands.b1k.vectors import vector, recovery_direction
from mobilerua.robots.r1_pro.rest_posture import at_rest_posture
from mobilerua.robots.r1_pro.orientation import forehand_roll, forehand_target, FOREHAND_ROLL_DEGREES
from mobilerua.robots.r1_pro.reach_constraints import reach_target_constraints, require_reach_target

NAVIGATION_NO_PROGRESS_SECONDS = 2.0


class BehaviorBackend:
    def __init__(self, runtime):
        self.runtime = runtime

    def execute_tool(self, name, input_dict):
        r = self.runtime
        if name == 'view_env_state':return r.envelope({})
        if name == 'back_project':return r.back_project(**input_dict)
        from mobilerua.commands.b1k.r1_pro_tools import TOOL_NAMES, NAVIGATION_NAMES
        if name not in (*TOOL_NAMES, *NAVIGATION_NAMES):
            raise ValueError('Unregistered primitive: '+name)
        job = dict(name=name, args=dict(input_dict), event=threading.Event(), result=None,
            request_id=r.cell,review_requested=bool(getattr(r,'cell_review_requested',False)))
        with r.cv:
            if r.closed or r.cancelled.is_set():raise EpisodeFinished('cancelled')
            if r.pending is not None or r.active is not None:
                raise RuntimeError('A primitive is already queued or active')
            r.begin_primitive_wait()
            r.pending = job;r.cv.notify_all()
        try:
            while not job['event'].wait(.1):
                if r.cancelled.is_set() or r.closed:raise EpisodeFinished('cancelled')
            if r.cancelled.is_set() or r.closed:raise EpisodeFinished('cancelled')
            return r.envelope(job['result'])
        finally:r.end_primitive_wait()

    def solved(self):return False  # Native evaluator alone supplies the verdict.
    def env_steps(self):return self.runtime.policy.t
    def cancel(self):self.runtime.cancelled.set()

    def artifact(self, name, step=-1):
        if step not in (-1,self.runtime.policy.t):raise IndexError('Expired observation; history images are not stored')
        image = self.runtime.images[name.removesuffix('.png')]
        out=io.BytesIO();Image.fromarray(image).save(out,format='PNG');return out.getvalue()


def visible_tool_result(value):
    """Keep numeric/text feedback public; images already arrive in the decision mosaic."""
    if isinstance(value,dict):
        return {key:visible_tool_result(item) for key,item in value.items()
            if not (isinstance(item,str) and item.startswith('data:'))}
    if isinstance(value,(list,tuple)):
        return [visible_tool_result(item) for item in value]
    return value


def public_state(policy, obs):
    q=np.asarray(obs['proprio']);tf=map_from_base(policy.nav,obs)
    from mobilerua.robots.r1_pro.sensors import contact_flags
    estimator=getattr(policy,'primitive_contact_estimator',None)
    holding=obs.get('gripper_holding')
    frozen=getattr(policy,'primitive_frozen_grippers',{})
    if holding is None:
        holding=contact_flags(q,[policy.grips['left'],policy.grips['right']],
            previous=getattr(policy,'primitive_holding_flags',None),
            stable_window=None if estimator is None else estimator.stable_windows)
        for index,arm in enumerate(('left','right')):
            if arm in frozen:holding[index]=False
    contact_stability=obs.get('gripper_contact_stability',
        (None, None) if estimator is None else estimator.evidence)
    state=dict(step=policy.t,task=policy.config.get('task_descriptions',{}).get(policy.task,policy.task),
        base_pose=navigation_pose(policy.nav).tolist(),base_pose_reference='footprint_center',
        base_link_pose=np.asarray(policy.nav.pose,float).tolist(),
        map_from_base=tf.tolist(),base_attitude=observed_base_attitude(obs).tolist(),
        primitive_base_frame_reference='base_link',trunk=q[57:61].tolist(),
        tracking_status=policy.nav.tracking_status,map_epoch=int(getattr(policy.nav,'map_epoch',0)),
        torso_status={k:getattr(policy.torso_gate,k,None) for k in ('state','mode','failure')},payload_status={})
    from mobilerua.manipulation.b1k.torso_control import measured_pitch
    from mobilerua.manipulation.b1k.torso_lut import torso_chest_height_local_m
    state.update(torso_height_m=torso_chest_height_local_m(q[57:61]),
                 torso_pitch_degrees=measured_pitch(q))
    startup=getattr(policy,'startup_home',None)
    if startup is not None:state['startup_home']=startup.report()
    localization=getattr(policy.nav,'localization',{})
    for key in ('coordinate_frame','coordinate_frame_reset','local_frame_valid','cross_map_registered'):
        if key in localization:state[key]=localization[key]
    mapping_gate=getattr(policy.nav,'torso_slam_gate',None)
    state['torso_slam_gate']=None if mapping_gate is None else dict(mapping_gate.report)
    if 'navigation_contact' in obs:
        state['navigation_contact']={key:bool(obs['navigation_contact'].get(key,False))
            for key in ('available','collision')}
    for index,(arm,sl,fs) in enumerate([('left',slice(3,11),slice(26,28)),('right',slice(30,38),slice(53,55))]):
        eef=tf@policy.kin.eef_fk(arm,q[57:61],q[sl])
        tcp=eef[:3,3]+eef[:3,2]*TCP_OFFSET_EEF_M
        joints={**dict(zip((f'torso_joint{i}' for i in range(1,5)),q[57:61])),
            **dict(zip((f'{arm}_arm_joint{i}' for i in range(1,9)),q[sl]))}
        shoulder=(tf@policy.kin.fk(arm+'_arm_link1',joints))[:3,3]
        pads=np.array([(tf@policy.kin.fingertip_fk(arm,q[57:61],q[sl],q[fs],finger=finger))[:3,3]
            for finger in (1,2)])
        width=float(np.abs(q[fs]).sum());opening=float(np.clip(width/.1,0,1))
        state[arm]=dict(joints=q[sl].tolist(),eef_pos=eef[:3,3].tolist(),tcp_pos=tcp.tolist(),
            shoulder_pos=shoulder.tolist(),finger_pad_pos=pads[0].tolist(),
            grasp_center_pos=pads.mean(axis=0).tolist(),
            approach=eef[:3,2].tolist(),opening=opening,width_m=width,
            holding=bool(holding[index]))
        envelopes_enabled=getattr(policy.nav,'held_envelopes_enabled',True)
        shapes=([v for v in getattr(policy.nav,'held_objects',[]) if v.get('arm')==arm]
            if envelopes_enabled else [])
        observed=bool(shapes) and all(v.get('observed_surface_only') for v in shapes)
        state['payload_status'][arm]=dict(contact_estimated=bool(holding[index]),
            geometry=('disabled' if not envelopes_enabled else
                'observed' if observed else 'unknown_conservative' if holding[index] else 'none'),
            collision_envelopes_enabled=envelopes_enabled,
            spheres=len(shapes),sources=sorted({v.get('source','unspecified') for v in shapes}),
            grasp_verified=False,gripper_command_frozen=arm in frozen,
            contact_stability=contact_stability[index])
    control=getattr(policy,'roboharness',None)
    if control is not None:
        state['roboharness']=dict(profile='r1pro_8dof_hf250',
            head_image_id=control.image_id,last_tool_result=visible_tool_result(control.last_result),
            initialization=control.initializer.status(),
            tracked_points=control._official_tracked_object_distances.memory_fields(),
            gripper_effort_n={arm:control.hold_action()[sl].tolist()
                for arm,sl in (('left',slice(15,17)),('right',slice(25,27)))})
    return state


def freeze_grippers(policy, obs, arms=('left','right')):
    """Hold measured apertures; retain explicit intent separately from actuation."""
    if getattr(policy,'roboharness',None) is not None:
        # Upstream cancellation keeps its explicit force intent, including a grasp.
        policy.roboharness.adopt_targets()
        return
    q=np.asarray(obs['proprio'])
    frozen=getattr(policy,'primitive_frozen_grippers',{})
    estimator=getattr(policy,'primitive_contact_estimator',None)
    flags=getattr(policy,'primitive_holding_flags',None)
    for index,(arm,positions) in enumerate((('left',slice(26,28)),('right',slice(53,55)))):
        if arm not in arms:continue
        # Official smooth POSITION maps [-1,1] to per-finger [0,.05m].
        value=float(np.clip(np.mean(q[positions])/.025-1.,-1.,1.))
        policy.grips[arm]=value;policy.grip_widths.pop(arm,None);frozen[arm]=value
        if flags is not None:flags[index]=False
        if estimator is not None:
            estimator.flags[index]=False;estimator.stable_windows[index]=False
            estimator.history[index].clear()
            estimator.evidence[index]=dict(estimator.evidence[index],stable=False,
                native_window_steps=0,samples=0,command_frozen=True)
    policy.primitive_frozen_grippers=frozen


def stop_motion(policy, obs):
    q=np.asarray(obs['proprio']);policy.current=None;policy.queue=[];policy.nav.command=None
    policy.primitive_contact_retreat=False
    policy.nav.primitive_target_exclusion=None
    planner=getattr(policy.nav,'curobo_navigation',None)
    if planner is not None:planner.cancel()
    policy.phase='primitive_idle';policy.trunk_target=q[57:61].copy()
    policy.arm_targets={'left':q[3:11].copy(),'right':q[30:38].copy()}
    policy.position_command=np.r_[q[57:61],q[3:11],q[30:38]].copy()


def begin(policy, obs, job, runtime):
    """Translate one typed primitive, never a grasp/place macro, into Task Code."""
    name,args=job['name'],job['args'];q=np.asarray(obs['proprio'])
    stop_motion(policy,obs)
    if name=='retreat':
        planner=getattr(policy.nav,'curobo_navigation',None)
        if planner is not None:planner.lock_torso(q)
    job.update(start_step=policy.t,map_epoch=getattr(policy.nav,'map_epoch',0),last_progress_step=policy.t,
        last_tcp=np.array(runtime.state.get(args.get('arm','right'),{}).get('tcp_pos',[0,0,0])),
        last_pose=navigation_pose(policy.nav).copy(),serial=policy.primitive_event_serial)
    if policy.config.get('primitive_replay_navigation'):
        from mobilerua.envs.b1k.primitives.recorded_navigation import begin as begin_recorded_navigation
        if begin_recorded_navigation(policy, job):return
    from mobilerua.commands.b1k.r1_pro_tools import TOOL_NAMES
    if name in TOOL_NAMES:
        from mobilerua.envs.b1k.primitives.recorded_deadline import for_job
        clock = for_job(policy, job)
        job['roboharness']=(policy.roboharness.start(name,args,deadline_clock=clock)
            if clock is not None else policy.roboharness.start(name,args))
        return
    maximum=args.get('max_steps',600)
    if isinstance(maximum,bool) or not 1<=int(maximum)<=3600:raise ValueError('max_steps must be 1..3600')
    job['maximum']=int(maximum)
    if name=='wait':return
    if name=='move_waypoints':
        from mobilerua.manipulation.b1k.action_chunk import begin_chunk
        begin_chunk(policy,obs,job)
        return
    if name=='set_joint_state':
        from mobilerua.robots.r1_pro.joint_state import positions_request, settle_count
        positions=positions_request(args['positions'],joints=policy.kin.joints)
        settle=settle_count(args.get('settle_steps',5))
        job.update(requested_joint_positions=positions,settle_steps=settle)
        native_pose=dict(joint_targets=positions,joint_state=True)
        policy.set_command(obs,dict(action='posture',primitive_name=name,
            native_pose=native_pose,
            joint_goal_positions=positions,joint_goal_tolerance=.03,
            joint_goal_settle_steps=settle))
        job['joint_goal_command']=policy.current
        return
    if name=='retreat':
        distance=float(args['distance'])
        if not math.isfinite(distance) or not 0<distance<=RETREAT_MAX_DISTANCE:raise ValueError('retreat distance must be >0 and <=1m')
        direction=np.array(recovery_direction(args.get('direction',(-1.,0.))))
        frame=args.get('frame','base')
        if frame not in ('base','map'):raise ValueError('retreat frame must be base or map')
        pose=navigation_pose(policy.nav)
        if frame=='base':
            c,s=math.cos(pose[2]),math.sin(pose[2])
            direction=np.array([[c,-s],[s,c]])@direction
        target=pose.copy();target[:2]+=distance*direction
        job['recovery_goal']=target.tolist()
        job['recovery_direction_map']=direction.tolist()
        policy.nav.command=dict(target=target[:2].tolist(),goal_yaw=float(target[2]),reason='bounded visual recovery')
        return
    if name=='set_gripper':
        arm=args['arm'];g=args['gripper']
        opening=args.get('opening')
        if opening is not None:
            if g!=-1 or float(opening) not in (0.,1.):
                raise ValueError('Native gripper is binary; use OPEN/CLOSE rather than a partial opening')
            g=1 if float(opening)==0. else -1
        gate=policy.torso_gate
        if (g>0 and runtime.state[arm]['tcp_pos'][2]<=.30 and gate.enabled and not gate.at_minimum(q)
                and not policy.config.get('curobo_trust_native',False)):
            raise ValueError("Floor grasp requires an explicit height adjustment and a new observation")
        if g:
            policy.grips[arm]=-float(g)
            getattr(policy,'primitive_frozen_grippers',{}).pop(arm,None)
        commands=getattr(policy.nav,'primitive_gripper_commands',dict(policy.grips))
        # KEEP retains the last explicit OPEN/CLOSE intent. A collision stop
        # may replace grips with a positive intermediate position command;
        # copying that command would falsely release the held collision model.
        if g:commands[arm]=-float(g)
        policy.nav.primitive_gripper_commands=commands
        policy.grip_widths.pop(arm,None)
        fingers=slice(26,28) if arm=='left' else slice(53,55)
        job.update(gripper_direction=g,gripper_previous_positions=q[fingers].copy(),
            gripper_previous_step=policy.t,gripper_stable_steps=0)
        return
    if name in ('adjust_height','adjust_pitch'):
        from mobilerua.manipulation.b1k.torso_control import prepare
        command=prepare(policy.kin,q,policy.nav.pose,name,args,policy.t)
        command['torso_control']['feedback_period_steps']=getattr(policy,'decision_period_steps',1)
        job['torso_command']=command
        gate=policy.torso_gate;gate.state='torso_motion';gate.mode=name
        gate.failure=None;gate.floor_intent=False
        policy.set_command(obs,command)
        return
    if name=='home':
        from mobilerua.robots.r1_pro.rest_posture import begin_home
        job['home_progress']=begin_home(policy,obs,args['arm']);return
    if name in ('navigate_to','navigate_arrow','navigate_waypoints'):
        if name=='navigate_arrow':
            from mobilerua.perception.mapping.common.bev_viewport import arrow_goal
            goal=arrow_goal(runtime.viewport,args['tail'],args['head'])
            xy=np.asarray([goal['x'],goal['y']],float);yaw=goal['yaw']
        elif name=='navigate_waypoints':
            from mobilerua.planning.navigation.review_waypoints import densify_waypoints
            poses=densify_waypoints(navigation_pose(policy.nav),args['waypoints'])
            job['waypoints_map']=poses.tolist()
            xy=poses[-1,:2];yaw=float(poses[-1,2])
        else:xy=np.asarray(vector(args['xy'],2));yaw=args.get('yaw')
        if yaw is not None and not math.isfinite(float(yaw)):raise ValueError('Yaw must be finite')
        job.update(goal_yaw=yaw,requested_xy=xy.tolist())
        start_navigation(policy,obs,job)
        return
    arm=args.get('arm','right');frame=args.get('frame','map')
    if arm not in ('left','right') or frame not in ('map','base','eef'):raise ValueError('Invalid arm/frame')
    tf=map_from_base(policy.nav,obs);sl=slice(3,11) if arm=='left' else slice(30,38)
    eef=tf@policy.kin.eef_fk(arm,q[57:61],q[sl]);start=eef[:3,3]+eef[:3,2]*TCP_OFFSET_EEF_M
    if args.get('fingertip'):
        start=(tf@np.r_[policy.kin.fingertip_fk(arm,q[57:61],q[sl],q[26:28] if arm=='left' else q[53:55])[:3,3],1.])[:3]
    rotate=np.eye(3) if frame=='map' else tf[:3,:3] if frame=='base' else eef[:3,:3]
    if name=='move_delta':target=start+rotate@np.array(vector(args['dxyz']))
    elif name=='move_to':
        xyz=np.array(vector(args['xyz']))
        target=xyz if frame=='map' else (tf@np.r_[xyz,1.])[:3] if frame=='base' else start+rotate@xyz
    else:raise ValueError('Unsupported primitive '+name)
    pitch,yaw=args.get('pitch'),args.get('yaw')
    roll=args.get('roll') if frame=='eef' else forehand_roll(args.get('roll'),arm)
    if roll is not None and frame!='eef':
        job['roll_normalization']=dict(input_degrees=float(args['roll']),
            resolved_degrees=roll,range_degrees=list(FOREHAND_ROLL_DEGREES[arm]),
            frame=frame,source='primitive_input_half_turn_fold')
    direction=eef[:3,2].copy();axis=eef[:3,0].copy()
    # Absolute RPY and omitted angle components belong to the declared
    # control frame, just like position. EEF relative rotations below are
    # already composed in map; base RPY is resolved locally, then mapped.
    if frame=='base':
        direction=tf[:3,:3].T@direction;axis=tf[:3,:3].T@axis
    if frame=='eef' and any(args.get(k) is not None for k in ('pitch','yaw','roll')):
        # Tool-relative forward=+z, left=+y, up=-x. Positive yaw turns
        # forward toward left; positive pitch tips forward toward down.
        from mobilerua.robots.r1_pro.common.kinematics import _rpy
        rotation=eef[:3,:3]@_rpy([math.radians(-float(yaw or 0.)),0.,0.])
        rotation=rotation@_rpy([0.,math.radians(float(pitch or 0.)),0.])
        rotation=rotation@_rpy([0.,0.,math.radians(roll or 0.)])
        rotation,before,after=forehand_target(rotation,arm)
        job['roll_normalization']=dict(input_degrees=roll,
            resolved_degrees=math.remainder(float(roll or 0.)+after-before,360.),
            target_roll_before_degrees=before,target_roll_degrees=after,
            range_degrees=list(FOREHAND_ROLL_DEGREES[arm]),frame=frame,
            source='resolved_map_target_half_turn_fold')
        direction,axis=rotation[:,2],rotation[:,0]
    elif pitch is not None or yaw is not None:
        p=math.radians(float(pitch)) if pitch is not None else math.asin(float(np.clip(-direction[2],-1,1)))
        y=math.radians(float(yaw)) if yaw is not None else math.atan2(direction[1],direction[0])
        direction=np.array([math.cos(p)*math.cos(y),math.cos(p)*math.sin(y),-math.sin(p)])
        # Zero roll must use the forehand frame Rz(yaw) Ry(pitch + pi/2).
        # EEF +x is the side opposite the wrist camera: for a horizontal
        # approach it faces down. The old positive vector faced up and
        # silently turned every pitch/yaw command into a backhand approach.
        axis=-np.array([math.sin(p)*math.cos(y),math.sin(p)*math.sin(y),math.cos(p)])
    angle=0. if frame=='eef' else math.radians(roll or 0.)
    axis=axis*math.cos(angle)+np.cross(direction,axis)*math.sin(angle)
    if frame=='base':
        direction=tf[:3,:3]@direction;axis=tf[:3,:3]@axis
    # Check the public EEF approach before the finger-pad frame reverses +Z.
    explicit_orientation=any(args.get(k) is not None for k in ('pitch','yaw','roll'))
    job['target_xyz']=target.tolist()
    job['target_constraints']=reach_target_constraints(arm,target,tf,
        direction if explicit_orientation else None)
    require_reach_target(job['target_constraints'])
    if args.get('fingertip') and getattr(policy.nav,'motion_backend','legacy')=='curobo':
        # The public approach axis is EEF +z (toward the surface), whereas
        # the native finger-pad tool has +z pointing back toward the wrist.
        # Transform the entire frame, including its roll, not just the point.
        pad=tf@policy.kin.fingertip_fk(arm,q[57:61],q[sl],q[26:28] if arm=='left' else q[53:55])
        relative=eef[:3,:3].T@pad[:3,:3]
        desired=np.column_stack((axis,np.cross(direction,axis),direction))@relative
        direction,axis=desired[:,2],desired[:,0]
    c=dict(action='reach',primitive_name=name,arm=arm,point_map=target.tolist(),
        direction=(tf[:3,:3].T@direction).tolist(),long_axis=(tf[:3,:3].T@axis).tolist(),
        grasp_center=not bool(args.get('fingertip')),fingertip=bool(args.get('fingertip')),
        whole_body=False,ignore_collisions=bool(args.get('ignore_collisions',False)),
        primitive_deadline_step=job['start_step']+job['maximum'])
    native=policy.config.get('curobo_trust_native',False)
    # Omitted RPY now retains the measured EEF orientation. Implicit retention
    # does not add the explicit inward-direction input gate to a Home posture.
    c['orientation_free']=False
    c['orientation_policy']='explicit' if explicit_orientation else 'retain_measured'
    policy.set_command(obs,c)
    job['target_xyz']=target.tolist()


def start_navigation(policy, obs, job):
    """Start base navigation with the currently measured torso and arms locked."""
    q=np.asarray(obs['proprio'])
    planner=getattr(policy.nav,'curobo_navigation',None)
    if planner is not None:planner.lock_torso(q)
    xy=np.asarray(job['requested_xy']);yaw=job.get('goal_yaw')
    job.update(serial=policy.primitive_event_serial,navigation_stage='translate',
        last_progress_step=policy.t,last_pose=navigation_pose(policy.nav).copy())
    policy.nav.last_command=-1e10
    if job['name']!='navigate_waypoints' and yaw is not None and np.linalg.norm(xy-navigation_pose(policy.nav)[:2])<.05:
        job.update(navigation_stage='turn',resolved_xy=xy.tolist())
        policy.set_command(obs,dict(action='turn',target_yaw=float(yaw),target_xy=xy.tolist()))
    else:
        policy.set_command(obs,dict(action='navigate',point_map=[*xy,0.],standoff=0.,
            goal_yaw=yaw,tolerance=.05,label='agent_pixel_target',
            keep_heading=bool(job['args'].get('keep_heading',False))))
        job['navigation_command']=policy.nav.command
        if job['name']=='navigate_waypoints':
            policy.nav.command.update(strict_waypoints_map=job['waypoints_map'],strict_waypoint_index=0)
            policy.current['strict_waypoints_map']=job['waypoints_map']


def terminal_event(policy, job, expected):
    events=[(e,d) for serial,e,d in getattr(policy,'primitive_events',()) if serial>job['serial']]
    if events:
        from mobilerua.envs.b1k.control.policy import failed_event
        failures=[item for item in events if failed_event(item[0])]
        successes=[item for item in events if item[0]==expected]
        return (failures or successes or events)[0]
    return policy.primitive_event


def outcome(policy, obs, job, runtime):
    if 'roboharness' in job:
        return job['roboharness'].advance()
    elapsed=policy.t-job['start_step'];name=job['name'];args=job['args']
    result=dict(ok=False,reached=False,status='running',reason=None,steps_used=elapsed)
    if job.get('accepted_trajectory') is not None:
        from mobilerua.planning.b1k.review import accepted_outcome
        return accepted_outcome(policy,obs,job,result)
    if name in ('home','navigate_to','navigate_arrow','navigate_waypoints') and job.get('map_epoch',getattr(policy.nav,'map_epoch',0))!=getattr(policy.nav,'map_epoch',0):
        return dict(result,status='localization_unavailable',reason='coordinate_frame_reset; obtain a fresh observation')
    if name.startswith('navigate'):
        if policy.config.get('navigation_physical_contact_stop',False):
            contact=obs.get('navigation_contact') or {}
            if not contact.get('available'):
                return dict(result,status='contact_feedback_unavailable',
                    reason='Physical navigation contact feedback is unavailable')
            if contact.get('collision'):
                return dict(result,status='blocked',reason='Actual physical navigation contact',
                    collision_authority='physical_contact',physical_contact=True)
        result['navigation_stage']=job.get('navigation_stage')
        command=job.get('navigation_command') or {}
        if name=='navigate_waypoints':
            result.update(waypoints_map=job['waypoints_map'],
                visited_waypoints=int(command.get('strict_waypoint_index',0)),strict_waypoints=True)
        if command.get('resolved_target') is not None:
            job['resolved_xy']=list(command['resolved_target'])
            job['goal_adjustment']=command.get('goal_adjustment')
    if name=='wait' and elapsed>=job['maximum']:result.update(ok=True,reached=True,status='completed')
    elif name=='move_waypoints':
        status=job.get('chunk_status','running')
        result.update(status=status,ok=status=='arrived',reached=status=='arrived',
            reason=job.get('chunk_reason'),waypoints_map=job['waypoints_map'],
            visited_waypoints=job['waypoint_index'],strict_waypoints=True,
            position_error_m=job.get('position_error_m'),orientation_error_rad=job.get('orientation_error_rad'),
            chunk_feedback=job.get('chunk_feedback'))
    elif name=='set_joint_state':
        from mobilerua.robots.r1_pro.joint_state import named_positions
        positions=job['requested_joint_positions'];command=job['joint_goal_command']
        actual=named_positions(obs['proprio'],positions)
        error=max(abs(actual[n]-v) for n,v in positions.items())
        result.update(execution_mode='joint_trajectory',requested_joint_positions=positions,
            actual_joint_positions=actual,max_joint_error_rad=error,
            planned_duration_seconds=command.get('planned_duration_seconds'),
            settle_steps=command.get('_native_settling',{}).get('steps',0))
        if policy.primitive_event_serial>job['serial']:
            event,details=terminal_event(policy,job,'arrived')
            reached=event=='arrived' and error<=.03 and result['settle_steps']>=job['settle_steps']
            result.update(ok=reached,reached=reached,status='completed' if reached else
                event if event!='arrived' else 'tracking_error',
                reason=None if reached else str(details) if event!='arrived' else
                'Measured joint goal or stable feedback interval was not reached')
            if reached and any(n.startswith('torso_joint') for n in positions):
                gate=policy.torso_gate
                gate.state='ready';gate.mode='joint_goal';gate.failure=None;gate.floor_intent=False
                gate.plan=None
    elif name=='set_gripper':
        check=getattr(policy,'last_curobo_check',{})
        payload=(runtime.state.get('payload_status',{}).get(args['arm']) or {})
        if (not policy.config.get('curobo_trust_native',False)
                and getattr(policy,'last_curobo_check_step',-1)>=job['start_step']
                and check.get('status') not in (None,'clear')):
            # Contact may become observable between mapping captures. Keep
            # the guard's measured position hold while awaiting a real shape;
            # never execute the rejected command or remove the unknown load.
            if (job['gripper_direction']>0 and payload.get('geometry')=='unknown_conservative'
                    and elapsed<job['maximum']):
                job['awaiting_payload_geometry']=True
                return None
            return dict(result,status='blocked',reason='Native gripper sweep rejected',
                collision_check=check)
        if job.get('awaiting_payload_geometry'):
            if elapsed>=job['maximum']:
                return dict(result,status='blocked',reason='Payload geometry wait exhausted the gripper budget')
            if payload.get('geometry')!='observed':
                return None
            # A clear hold is not yet a validated CLOSE. Resume that explicit
            # request and require another contact confirmation interval.
            policy.grips[args['arm']]=-1.
            job['gripper_resume_step']=policy.t
            job['awaiting_payload_geometry']=False
            return None
        measured=runtime.state[args['arm']]
        width=measured['width_m'];direction=job['gripper_direction']
        q=np.asarray(obs['proprio'])
        fingers=slice(26,28) if args['arm']=='left' else slice(53,55)
        velocities=slice(28,30) if args['arm']=='left' else slice(55,57)
        previous_step=job['gripper_previous_step']
        delta_steps=max(0,policy.t-previous_step)
        speed=float(np.abs(q[velocities]).sum())
        if delta_steps:
            stable=(np.max(np.abs(q[fingers]-job['gripper_previous_positions']))<.0001
                and speed<.02 and delta_steps<=getattr(policy,'decision_period_steps',1))
            job['gripper_stable_steps']=(job['gripper_stable_steps']+delta_steps if stable else 0)
            job['gripper_previous_positions']=q[fingers].copy()
            job['gripper_previous_step']=policy.t
        settled=job['gripper_stable_steps']
        estimator=getattr(policy,'primitive_contact_estimator',None)
        evidence=obs.get('gripper_contact_stability',
            (None, None) if estimator is None else estimator.evidence)
        contact_stability=evidence[0 if args['arm']=='left' else 1]
        if direction>0 and .003<width<.098 and contact_stability is not None:
            settled=contact_stability['native_window_steps'] if contact_stability['stable'] else 0
            if 'gripper_resume_step' in job:
                settled=min(settled,policy.t-job['gripper_resume_step'])
        result.update(**measured,requested_opening=None if direction==0 else float(direction<0),
            actual_opening=measured['opening'],grasp_verified=False,
            settled_steps=settled,finger_speed_m_s=speed,contact_stability=contact_stability)
        # Endpoints require a stable measured interval; intermediate closing
        # contact keeps the longer 0.5s confirmation. No fixed 1s dwell after
        # an already settled endpoint, and repeated checks cannot age feedback.
        confirmation=('keep' if direction==0 else
            'open_limit' if direction<0 and width>=.097 and settled>=5 else
            'closed_limit' if direction>0 and width<=.003 and settled>=5 else
            'settled_contact' if direction>0 and .003<width<.098 and settled>=15 else None)
        if elapsed>0 and confirmation is not None:
            result.update(ok=True,reached=True,status='completed',
                confirmation=confirmation,
                reason='contact or closed limit; verify a lift visually' if direction>0 else None)
        elif elapsed>=job['maximum']:
            result.update(status='blocked',reason='Measured gripper aperture did not reach the requested binary state')
    elif name in ('adjust_height','adjust_pitch'):
        if policy.primitive_event_serial>job['serial']:
            event,details=terminal_event(policy,job,'arrived')
            report=details if isinstance(details,dict) else {}
            success=event=='arrived' and report.get('reached') is True
            result.update(report)
            result.update(ok=success,reached=success,status='completed' if success else 'blocked',
                reason=None if success else report.get('reason',str(details)))
            gate=policy.torso_gate;gate.state='ready' if success else 'failed'
            gate.mode=name;gate.failure=result['reason'];gate.floor_intent=False;gate.plan=None
    elif name=='retreat':
        pose=navigation_pose(policy.nav);goal=np.array(job['recovery_goal'])
        result.update(target_pose=goal.tolist(),direction_map=job['recovery_direction_map'])
        if job.get('recovery_error'):
            result.update(status='blocked',reason=job['recovery_error'])
        elif np.linalg.norm(pose[:2]-goal[:2])<.03:
            result.update(ok=True,reached=True,status='completed')
        elif np.linalg.norm(pose[:2]-job['last_pose'][:2])>RETREAT_MAX_DISTANCE:
            result.update(status='blocked',reason='Bounded recovery exceeded 1m displacement; obtain a new observation')
        else:
            report=policy.nav.curobo_navigation.last_result or {}
            if report.get('status') not in (None,'moving','clear'):
                result.update(status='blocked',reason=str(report.get('reason',report)))
    elif name not in ('wait','set_gripper','retreat') and policy.primitive_event_serial>job['serial']:
        expected='manipulation_completed' if name in ('move_to','move_delta') else 'arrived'
        # Idle events must not overwrite the current request's terminal event.
        event,details=terminal_event(policy,job,expected)
        if name.startswith('navigate') and event=='arrived' and job.get('goal_yaw') is not None:
            yaw=float(job['goal_yaw']);pose=navigation_pose(policy.nav)
            error=math.atan2(math.sin(yaw-pose[2]),math.cos(yaw-pose[2]))
            if abs(error)>=.04:
                if elapsed>=job['maximum']:
                    return dict(result,status='interval',reason='primitive simulation-step limit before final heading',
                        final_pose=pose.tolist())
                policy.set_command(obs,dict(action='turn',target_yaw=yaw,target_xy=pose[:2].tolist()))
                job.update(serial=policy.primitive_event_serial,navigation_stage='turn')
                return None
        expected='manipulation_completed' if name in ('move_to','move_delta') else 'arrived'
        success=event==expected
        result.update(ok=success,reached=success,status=event,reason=None if success else str(details))
        if event=='arrived' and name in ('move_to','move_delta'):
            result.update(status='precondition_changed',reason='Controller completed a prerequisite instead of the requested motion; reobserve and resubmit')
    if name=='home' and result['reached'] and not at_rest_posture(obs['proprio'],args['arm']):
        result.update(ok=False,reached=False,status='tracking_error',reason='Measured home posture misses the native rest target')
    if name=='home' and result['status']=='running' and job['home_progress'].update(obs['proprio'],policy.t):
        result.update(status='home_stalled',reason='Home target joints changed less than 0.005 rad over 50 simulation steps',
            home_progress=job['home_progress'].report)
    if result['status']=='running' and elapsed>=job['maximum']:
        result.update(status='interval',reason='primitive simulation-step limit; agent may reobserve and retry')
    if name.startswith('navigate') and result['status']=='running':
        pose=navigation_pose(policy.nav)
        if np.linalg.norm(pose[:2]-job['last_pose'][:2])>.025 or abs(pose[2]-job['last_pose'][2])>.06:
            job['last_pose']=pose.copy();job['last_progress_step']=policy.t
        if policy.t-job['last_progress_step']>=round(CONTROL_HZ*NAVIGATION_NO_PROGRESS_SECONDS):
            result.update(status='blocked',reason=
                f'No measured navigation progress for {NAVIGATION_NO_PROGRESS_SECONDS:g} simulation seconds')
    arm=args.get('arm','right')
    if arm in runtime.state:result['final_xyz']=runtime.state[arm]['tcp_pos']
    if args.get('fingertip'):
        q=np.asarray(obs['proprio']);sl=slice(3,11) if arm=='left' else slice(30,38)
        fs=slice(26,28) if arm=='left' else slice(53,55)
        tip=policy.kin.fingertip_fk(arm,q[57:61],q[sl],q[fs])
        result['final_xyz']=(map_from_base(policy.nav,obs)@np.r_[tip[:3,3],1.])[:3].tolist()
    if 'target_xyz' in job:
        result.update(target_xyz=job['target_xyz'],dist_to_target_m=float(np.linalg.norm(
            np.array(result['final_xyz'])-job['target_xyz'])))
        if result['reached'] and result['dist_to_target_m']>.025:
            result.update(ok=False,reached=False,status='tracking_error',reason='Measured TCP remains more than 2.5cm from target')
    if name.startswith('navigate'):
        pose=navigation_pose(policy.nav);resolved=job.get('resolved_xy')
        result.update(requested_xy=job['requested_xy'],resolved_xy=resolved,
            goal_adjustment=job.get('goal_adjustment'),final_pose=pose.tolist(),
            distance_to_requested_m=float(np.linalg.norm(pose[:2]-job['requested_xy'])))
        if resolved is not None:
            result['distance_to_resolved_m']=float(np.linalg.norm(pose[:2]-resolved))
            if result['reached'] and result['distance_to_resolved_m']>=.05:
                result.update(ok=False,reached=False,status='tracking_error',reason='Measured chassis remains at least 5cm from resolved goal')
    return None if result['status']=='running' else result
