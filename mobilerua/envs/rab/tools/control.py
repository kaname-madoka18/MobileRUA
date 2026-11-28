"""Public robot controls and CPU-only motion previews for the active controller."""
from copy import deepcopy
import inspect
import numpy as np
from scipy.spatial.transform import Rotation
from mobilerua.robots.agibot_g1.model import COMMANDS, CONTRACT, ARMS, TCP
from mobilerua.planning.rab.joints import BODY_JOINTS, joint_plan, hand_motion_preview
from mobilerua.planning.rab.body import LIFT_JOINT
from mobilerua.planning.rab.self_collision import check_plan,SCOPE


class ControlTools:
    def __init__(self, executor):
        self.executor = executor
        self.session = executor.session

    def control_spec(self):
        from mobilerua.envs.rab.executor import Executor, MOTIONS
        limits = self.session.state['contract']['joint_limits']
        joints = self.session.observation['joints']
        fixed_base=getattr(self.session,'fixed_base',False)
        signatures={}
        for name in MOTIONS:
            signature=inspect.signature(getattr(Executor,name))
            signatures[name]=str(signature.replace(parameters=[p for n,p in signature.parameters.items() if n!='self']))
        return dict(observation_id=self.session.state['observation_id'], actual_steps=0, control_hz=20,
            command_joints={n:dict(unit='m' if n==LIFT_JOINT else 'rad', limits=list(limits[n]),
                measured=joints[n], held=self.session.state['held'][n]) for n in COMMANDS},
            groups=dict(left_arm=list(ARMS['left']), right_arm=list(ARMS['right']),
                body=list(BODY_JOINTS), head=['idx11_head_joint1','idx12_head_joint2'],
                grippers=['idx41_gripper_l_outer_joint1','idx81_gripper_r_outer_joint1']),
            measured_only_joints=[j['name'] for j in CONTRACT['state_joints'] if j['name'] not in COMMANDS],
            base=dict(fixed=fixed_base,forward_m_s=[0.,0.] if fixed_base else [-.18,.18],
                yaw_rate_rad_s=[0.,0.] if fixed_base else [-.25,.25],
                acceleration_m_s2=.12,angular_acceleration_rad_s2=.30,
                simultaneous_translation_rotation=False,velocity_segment_seconds=[.05,20.]),
            trajectory=dict(speed_scale=[0.,1.],lower_bound_exclusive=True,
                nominal_angular_velocity_rad_s=.8,nominal_lift_velocity_m_s=.06,
                native_velocity_limits=self.session.model.calibration.get('joint_velocity_limits',{}),
                nominal_angular_acceleration_rad_s2=2.,nominal_lift_acceleration_m_s2=.12),
            primitives=signatures,
            gripper_encoding='native outer-joint radians; 0 closed, pi/4 open; aperture is nonlinear',
            manipulation_collision_checking=True,collision_scope=SCOPE,
            collision_note='Sampled public arm-to-arm primitives only; torso/head/hand/scene contact remains physical.')

    def summary(self, plan, diagnose_body=False):
        from mobilerua.manipulation.rab.trajectory import measured_hold
        reference=dict(self.session.observation['joints'],**measured_hold(self.session))
        plan=check_plan(self.session.model,reference,plan)
        result={k:v for k,v in plan.items() if k!='trajectory'}
        result.update(observation_id=self.session.state['observation_id'],actual_steps=0,
                      collision_checking=True,collision_scope=SCOPE,physical_contact_verified=False)
        if diagnose_body and plan.get('trajectory'):
            conflict=self.session.model.body_collision_diagnostic.path(reference,plan['joint_names'],plan['trajectory'])
            result['body_clearance_diagnostic']=dict(conflict=conflict,advisory_only=True,
                scene_geometry_checked=False,plan_admission_changed=False,
                guidance='Choose a preview without new torso/head overlap. Compare explicit orientation=free, allow_body=True or another approach; a body adjustment moves BOTH hands.')
        if plan['status']=='planned':
            synthetic=deepcopy(self.session.observation)
            held=None
            if self.session.state.get('joint_tracking'):
                from mobilerua.manipulation.rab.trajectory import measured_hold
                held=measured_hold(self.session)
                synthetic['joints'].update(held)
                result['unrequested_joint_reference']='last acknowledged targets during tracking recovery'
            targets=dict(zip(plan['joint_names'],plan['trajectory'][-1]))
            synthetic['joints'].update(targets)
            result.update(joint_targets=targets,trajectory_steps=len(plan['trajectory']),
                trajectory_seconds=max(0,len(plan['trajectory'])-1)*plan['dt'],endpoint_tcp={})
            result['hand_motion_preview']=hand_motion_preview(self.session.model,self.session.observation,plan,held)
            if getattr(self.session,'fixed_base',False):
                q=np.asarray(plan['trajectory'])
                limits=self.session.state['contract']['joint_limits']
                result['joint_excursions']={n:dict(
                    unit='m' if n==LIFT_JOINT else 'rad',
                    signed_change=float(q[-1,i]-self.session.observation['joints'][n]),
                    total_travel=float(np.abs(np.diff(q[:,i])).sum()),
                    minimum_limit_margin=float(min(q[:,i].min()-limits[n][0],limits[n][1]-q[:,i].max())))
                    for i,n in enumerate(plan['joint_names'])}
                result['posture_guidance']=('Compare wrist/arm travel with the current RGB before executing. '
                    'Preserving current orientation or previewing orientation=free can reduce rotation. '
                    'Choose the approach explicitly; a feasible endpoint does not establish physical clearance.')
            for side in ARMS:
                pose=self.session.model.fk(synthetic,TCP[side])
                result['endpoint_tcp'][side]=dict(xyz=pose[:3,3].tolist(),
                    quaternion_xyzw=Rotation.from_matrix(pose[:3,:3]).as_quat().tolist(),frame='map')
        return result

    def preview_joints(self, targets, speed_scale=1., diagnose_body=False):
        return self.summary(joint_plan(self.session.observation,targets,
            self.session.state['contract']['joint_limits'],speed_scale,
            self.session.model.calibration.get('joint_velocity_limits',{})),diagnose_body)

    def preview_motion(self, xyz, arm='right', frame='map', quaternion=None, path='auto',
                       orientation='current', allow_body=False, seed=None, speed_scale=1., diagnose_body=False,
                       show_hand=False,execution_mode='standard'):
        if execution_mode not in ('standard','tap'):raise ValueError('Expected standard/tap execution mode')
        goal=self.executor.goal(xyz,arm,frame,quaternion,path,False,orientation,allow_body,seed,speed_scale)
        plan=self.executor.plan(goal)
        result=self.summary(plan,diagnose_body)
        if result.get('body_clearance_diagnostic',{}).get('conflict'):
            from mobilerua.planning.rab.clearance import joint_alternatives
            result['body_clearance_diagnostic']['joint_space_alternatives']=joint_alternatives(self.session,goal,plan)
        result['orientation_constrained']=orientation!='free'
        if execution_mode=='tap':
            result['execution_mode']=dict(name='tap',feedback_interval_steps=1,endpoint_hold_steps=0,
                requires_contact_true=True,trajectory_unchanged=True)
        if show_hand and result['status']=='planned':
            from mobilerua.planning.rab.hand_preview import hand_preview
            result['hand_footprint']=hand_preview(self.session,arm,result['endpoint_tcp'][arm])
        return result

    def preview_navigation(self,xy,yaw=None):
        if getattr(self.session,'fixed_base',False):
            return dict(status='fixed_base',motion_executed=False,actual_steps=0,
                observation_id=self.session.state['observation_id'],
                reason='Native owner fixes the base; use arm, torso, head and gripper controls')
        from mobilerua.planning.navigation.rab.controller import route
        from mobilerua.perception.mapping.rab.explored_floor import navigation_packet
        from mobilerua.manipulation.rab.interaction import travel_estimate
        base=self.session.observation['base_state']
        start=np.asarray(base['position_world_m'][:2],float)
        goal=np.asarray(xy,float)
        if goal.shape!=(2,)or not np.isfinite(goal).all():raise ValueError('Expected map XY metres')
        if yaw is not None and not np.isfinite(yaw):raise ValueError('Expected finite final yaw radians')
        packet=navigation_packet(self.session)
        if packet is None:raise ValueError('No public map in this owner')
        waypoints=route(packet,start,goal)
        position=travel_estimate(start.copy(),base['yaw_world_unwrapped_rad'],waypoints,None)
        requested=travel_estimate(start.copy(),base['yaw_world_unwrapped_rad'],waypoints,yaw)
        return dict(observation_id=self.session.state['observation_id'],actual_steps=0,
            waypoints=[p.tolist() for p in waypoints],position_only=position,requested=requested,
            final_heading_extra_seconds=requested['optimistic_sim_seconds']-position['optimistic_sim_seconds'],
            estimate_basis='public map and robot pose, native speed limits; excludes tracking stalls',
            motion_executed=False)
