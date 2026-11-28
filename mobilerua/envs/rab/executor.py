"""Task-independent RAB primitives with acknowledged physical execution and feedback."""
import ast
import json
import math
from uuid import uuid4
import numpy as np
from scipy.spatial.transform import Rotation
from mobilerua.commands.rab.protocol import validate_motion
from mobilerua.transport.rab.files import write_json
from mobilerua.robots.agibot_g1.model import ARMS,COMMANDS,TCP,CONTRACT,G1Model,array
from mobilerua.perception.rab.geometry import Geometry
from mobilerua.transport.rab.transport import write_new
from mobilerua.planning.rab.kinematic import KinematicPlanner

MOTIONS=('move_to','move_delta','set_gripper','set_head','set_body_height','home','navigate_to',
          'navigate_arrow','retreat','wait','set_body_pose','set_body_pitch',
          'set_joint_positions','set_gripper_position','drive_base')


class Executor:
    OPEN,CLOSE,KEEP=-1,1,0

    def __init__(self,session,sam_endpoint=None):
        self.session=session
        self.geometry=Geometry(session,sam_endpoint)

    def velocity(self,forward,yaw_rate,steps=5):
        if not(np.isfinite([forward,yaw_rate]).all()and abs(forward)<=.18 and abs(yaw_rate)<=.25):
            raise ValueError('Invalid G1 base speed')
        if abs(forward)>1e-8 and abs(yaw_rate)>1e-8:raise ValueError('G1 cannot translate and turn together')
        old=self.session.state['previous_base']
        current=np.asarray([old['base_forward_m_s'],old['base_yaw_rate_rad_s']])
        from mobilerua.planning.navigation.rab.budget import ramp
        rows=[G1Model.row(self.session.state['held'],*v)
              for v in ramp(current,[forward,yaw_rate],steps)]
        return self.session.execute(rows)

    def stop(self,max_steps=40):
        began=self.session.observation['step']
        while self.session.observation['step']-began < max_steps:
            v=self.session.state['previous_base']
            if max(abs(x)for x in v.values())<1e-9:break
            if self.session.state['finished']:break
            self.velocity(0.,0.,steps=min(5,max_steps-(self.session.observation['step']-began)))
        return dict(ok=True,reached=all(abs(x)<1e-9 for x in self.session.state['previous_base'].values()),
                    status='stopped',actual_steps=self.session.observation['step']-began)

    def wait(self,seconds=1.):
        seconds=float(seconds)
        if not np.isfinite(seconds)or not 0<seconds<=30:raise ValueError('wait requires 0 < seconds <= 30')
        self.stop()
        rows=[G1Model.row(self.session.state['held'])for _ in range(max(1,int(round(seconds*20))))]
        reply=self.session.execute(rows)
        return dict(ok=True,reached=True,status='waited',actual_steps=reply['actions_executed'])

    def set_gripper(self,arm,gripper,max_steps=40,grasp_id=None):
        if arm not in ARMS or gripper not in(self.OPEN,self.CLOSE,self.KEEP):
            raise ValueError('Expected arm=left/right and OPEN/CLOSE/KEEP')
        self.stop()
        if type(max_steps)is not int or not 1<=max_steps<=40:raise ValueError('Expected 1..40 gripper steps')
        from mobilerua.manipulation.rab.grasp import GraspTools
        grasps=GraspTools(self)
        if grasp_id is not None and grasps.candidate(grasp_id)['arm']!=arm:
            raise ValueError('Grasp candidate arm mismatch')
        if grasp_id is not None and gripper==self.CLOSE:grasps.before_close(grasp_id,arm)
        opening=grasps.before_open(arm) if gripper==self.OPEN else []
        name='idx41_gripper_l_outer_joint1'if arm=='left'else'idx81_gripper_r_outer_joint1'
        target=self.session.state['held'][name]if gripper==self.KEEP else float(
            CONTRACT['gripper_one_native_rad']if gripper==self.OPEN else CONTRACT['gripper_zero_native_rad'])
        held=dict(self.session.state['held']);held[name]=target
        began=self.session.observation['step'];start=float(self.session.observation['joints'][name])
        history=[];stable=False
        while self.session.observation['step']-began<max_steps and not self.session.state['finished']:
            count=min(3,max_steps-(self.session.observation['step']-began))
            self.session.execute([G1Model.row(held)for _ in range(count)])
            actual=float(self.session.observation['joints'][name]);history.append(actual)
            stable=bool(len(history)>=4 and np.ptp(history[-4:])<.001)
            if stable and(abs(actual-target)<.04 or abs(actual-start)>.005):break
        actual=float(self.session.observation['joints'][name])
        reached=abs(actual-target)<.04
        contact_candidate=stable and abs(actual-start)>.005 and not reached
        result=dict(ok=reached or contact_candidate,reached=reached,
            status='reached'if reached else'closure_stable'if contact_candidate else'interval',
            target_rad=target,actual_rad=actual,actual_steps=self.session.observation['step']-began,
            stable=stable,contact_verified=None,grasp_verified=None,grasp_id=grasp_id)
        if grasp_id is not None:
            c=grasps.candidate(grasp_id)
            if gripper==self.CLOSE:c.update(closure=result,stage='closed_unverified')
            elif gripper==self.OPEN:
                c.update(opening=result,stage='opened_unverified',grasp_verified=None,
                    released=None,release_evidence=None)
                c['release']=dict(opened=reached,observation_id=self.session.state['observation_id'])
                c.pop('release_probe',None)
            self.session.record()
        grasps.after_open(opening,result)
        return result

    def set_head(self,yaw,pitch,max_steps=40):
        if type(max_steps)is not int or max_steps<1:raise ValueError('Expected positive head steps')
        self.stop()
        held=dict(self.session.state['held'])
        targets={'idx11_head_joint1':float(yaw),'idx12_head_joint2':float(pitch)}
        began=self.session.observation['step']
        sent=0
        while sent<max_steps and not self.session.state['finished']:
            count=min(30 if sent==0 else 5,max_steps-sent)
            rows=[]
            for i in range(sent+1,sent+count+1):
                q=dict(held)
                for name,value in targets.items():q[name]=held[name]+(value-held[name])*min(1.,i/30.)
                rows.append(G1Model.row(q))
            self.session.execute(rows)
            sent=self.session.observation['step']-began
            error=max(abs(self.session.observation['joints'][n]-v)for n,v in targets.items())
            if error<.04:break
        error=max(abs(self.session.observation['joints'][n]-v)for n,v in targets.items())
        return dict(ok=error<.04,reached=error<.04,status='reached'if error<.04 else'interval',
                    maximum_error_rad=error,actual_steps=sent)

    def set_body_height(self,height,max_steps=240):
        """Move only the native lift coordinate; refresh geometry afterwards."""
        from mobilerua.planning.rab.body import lift_plan, LIFT_JOINT
        if type(max_steps)is not int or not 1<=max_steps<=600:
            raise ValueError('Expected 1..600 control steps')
        plan=lift_plan(self.session.observation,height,self.session.state['contract']['joint_limits'])
        began=self.session.observation['step']
        self.stop(max_steps=min(40,max_steps))
        remaining=max_steps-(self.session.observation['step']-began)
        if remaining<=0 or self.session.state['finished']:
            return dict(ok=False,reached=False,status='interval',reason='Body motion budget ended during braking',
                        actual_steps=self.session.observation['step']-began,reobserve_required=True)
        # Braking may update measured joints; plan from that actual lift position.
        plan=lift_plan(self.session.observation,height,self.session.state['contract']['joint_limits'])
        result=self.follow(plan,remaining)
        result.update(target_height_m=float(height),
                      actual_height_m=float(self.session.observation['joints'][LIFT_JOINT]),
                      actual_steps=self.session.observation['step']-began,
                      phase='body_height',reobserve_required=True)
        return result

    def plan(self,goal,**extra):
        folder=self.session.run/'planning'
        folder.mkdir(parents=True,exist_ok=True)
        ident=uuid4().hex
        observation={k:v for k,v in self.session.observation.items()if k in('joints','base_state','step')}
        request=dict(request_id=ident,observation_id=self.session.state['observation_id'],
                     observation=observation,goal=goal,**extra)
        write_new(folder/(ident+'.request.json'),request)
        initial=self.session.run/'initial_targets.json'
        home=json.loads(initial.read_text())if initial.exists()else{}
        planner=KinematicPlanner(self.session.model,self.session.state['contract']['joint_limits'],home)
        result=(planner.preview(observation,extra['preview_goals'])if 'preview_goals'in extra
                else planner.plan(observation,goal))
        write_new(folder/(ident+'.response.json'),dict(request_id=ident,result=result))
        return result

    def set_joint_positions(self,targets,max_steps=600,speed_scale=1.):
        """Explicit partial or coordinated targets for the 20 native command joints."""
        from mobilerua.planning.rab.joints import joint_plan, targets_in_bounds, timing
        if type(max_steps)is not int or not 1<=max_steps<=600:raise ValueError('Expected 1..600 control steps')
        limits=self.session.state['contract']['joint_limits']
        targets=targets_in_bounds(targets,limits)
        timing(speed_scale)
        began=self.session.observation['step']
        self.stop(max_steps=min(40,max_steps))
        remaining=max_steps-(self.session.observation['step']-began)
        if remaining<=0 or self.session.state['finished']:
            return dict(ok=False,reached=False,status='interval',reason='Joint motion budget ended during braking',
                        actual_steps=self.session.observation['step']-began,reobserve_required=True)
        from mobilerua.manipulation.rab.grasp import GraspTools
        grasps=GraspTools(self);opening=[]
        for side,name in (('left','idx41_gripper_l_outer_joint1'),('right','idx81_gripper_r_outer_joint1')):
            if name in targets and targets[name]>min(self.session.state['held'][name],self.session.observation['joints'][name])+1e-5:
                opening.extend(grasps.before_open(side))
        result=self.follow(joint_plan(self.session.observation,targets,limits,speed_scale,
            self.session.model.calibration.get('joint_velocity_limits',{})),remaining)
        result.update(actual_steps=self.session.observation['step']-began,reobserve_required=True)
        grasps.after_open(opening,result)
        return result

    def set_body_pose(self,height=None,pitch=None,max_steps=600,speed_scale=1.):
        from mobilerua.planning.rab.joints import BODY_JOINTS
        targets={n:v for n,v in zip(BODY_JOINTS,(height,pitch)) if v is not None}
        result=self.set_joint_positions(targets,max_steps,speed_scale)
        result.update(phase='body_pose',body_pose={n:self.session.observation['joints'][n]for n in BODY_JOINTS})
        return result

    def set_body_pitch(self,pitch,max_steps=240,speed_scale=1.):
        return self.set_body_pose(pitch=pitch,max_steps=max_steps,speed_scale=speed_scale)

    def set_gripper_position(self,arm,position_rad,max_steps=40,speed_scale=1.):
        if arm not in ARMS:raise ValueError('Expected left/right arm')
        name='idx41_gripper_l_outer_joint1'if arm=='left'else'idx81_gripper_r_outer_joint1'
        result=self.set_joint_positions({name:position_rad},max_steps,speed_scale)
        result.update(target_rad=float(position_rad),actual_rad=self.session.observation['joints'][name],
                      grasp_verified=None,phase='gripper_position')
        return result

    def drive_base(self,forward=0.,yaw_rate=0.,seconds=1.):
        """Finite native velocity segment, including acceleration and final braking."""
        forward,yaw_rate,seconds=map(float,(forward,yaw_rate,seconds))
        if not np.isfinite([forward,yaw_rate,seconds]).all()or not .05<=seconds<=20:
            raise ValueError('Expected finite base command with .05..20 seconds')
        if abs(forward)>.18 or abs(yaw_rate)>.25 or (forward!=0. and yaw_rate!=0.):
            raise ValueError('Native base supports forward +/-0.18 OR yaw rate +/-0.25')
        began=self.session.observation['step']
        start=dict(self.session.observation['base_state'])
        start['position_world_m']=list(start['position_world_m'])
        self.stop()
        if not self.session.state['finished']:
            self.velocity(forward,yaw_rate,steps=max(1,int(round(seconds*20))))
        self.stop()
        actual=self.session.observation['base_state']
        stopped=all(abs(v)<1e-9 for v in self.session.state['previous_base'].values())
        return dict(ok=stopped,reached=stopped,status='executed'if stopped else'interval',
            actual_steps=self.session.observation['step']-began,goal_pose_verified=False,
            displacement_m=(np.asarray(actual['position_world_m'])-start['position_world_m']).tolist(),
            yaw_change_rad=actual['yaw_world_unwrapped_rad']-start['yaw_world_unwrapped_rad'],
            base_state=actual,reobserve_required=True)

    def follow(self,plan,max_steps=600):
        from mobilerua.manipulation.rab.trajectory import follow
        return follow(self.session,plan,max_steps)

    def goal(self,xyz,arm='right',frame='map',quaternion=None,path='auto',contact=False,
             orientation='current',allow_body=False,seed=None,speed_scale=1.):
        if arm not in ARMS or frame not in('map','base')or path not in('auto','line','joint'):
            raise ValueError('Unsupported G1 arm/frame/path')
        if type(contact)is not bool:raise ValueError('contact must be a boolean')
        if orientation not in ('current','free')or (orientation=='free'and quaternion is not None):
            raise ValueError('Use orientation=current with optional quaternion, or free without quaternion')
        point=array(xyz,3,'target XYZ metres')
        obs=self.session.observation
        if frame=='map':
            from mobilerua.perception.localization.rab.public_pose import map_from_base
            b=obs['base_state'];t=map_from_base(b['position_world_m'],b['orientation_world_xyzw'])
            point=(np.linalg.inv(t)@np.r_[point,1.])[:3]
        goal=dict(arm=arm,target=point.tolist(),path=path,contact=contact,
                  orientation=orientation,allow_body=allow_body,seed=seed,speed_scale=speed_scale)
        rotation=self.session.model.fk(obs,TCP[arm],frame='base')[:3,:3]
        if quaternion is not None:
            q=array(quaternion,4,'quaternion XYZW')
            rotation=Rotation.from_quat(q).as_matrix()
            if frame=='map':rotation=t[:3,:3].T@rotation
        goal['quaternion']=Rotation.from_matrix(rotation).as_quat(scalar_first=True).tolist()
        return goal

    def move_to(self,xyz,arm='right',frame='map',quaternion=None,path='auto',max_steps=600,contact=False,
                orientation='current',allow_body=False,seed=None,speed_scale=1.,execution_mode='standard'):
        if execution_mode not in ('standard','tap') or (execution_mode=='tap' and contact is not True):
            raise ValueError('Use execution_mode=standard, or tap with contact=True')
        self.stop()
        goal=self.goal(xyz,arm,frame,quaternion,path,contact,orientation,allow_body,seed,speed_scale)
        point=np.asarray(goal['target'])
        plan=self.plan(goal)
        if execution_mode=='tap':plan=dict(plan,execution_mode='tap')
        from mobilerua.perception.localization.rab.public_pose import map_from_base
        b=self.session.observation['base_state']
        transform=map_from_base(b['position_world_m'],b['orientation_world_xyzw'])
        target_map=(transform@np.r_[point,1.])[:3].tolist()
        start_xy=list(b['position_world_m'][:2])
        result=self.follow(plan,max_steps)
        actual=self.session.model.fk(self.session.observation,TCP[arm],frame='base')[:3,3]
        error=float(np.linalg.norm(actual-point));result['tcp_error_m']=error
        result['reached']=bool(result['reached']and error<.025);result['ok']=result['reached']
        observed=self.session.model.fk(self.session.observation,TCP[arm],frame='base')[:3,:3]
        target=Rotation.from_quat(goal['quaternion'],scalar_first=True).as_matrix()
        angle=float(Rotation.from_matrix(target.T@observed).magnitude())
        result['tcp_orientation_error_rad']=angle
        result['reached']=bool(result['reached']and (orientation=='free'or angle<.10));result['ok']=result['reached']
        result['orientation_constrained']=orientation!='free'
        if not result['reached']and result['status']=='reached':result['status']='interval'
        result['phase']='contact'if contact else'move'
        if result.get('tracking_stalled') and not result['reached'] and plan['status']=='planned':
            failures=self.session.state.setdefault('failed_motion_poses',[])
            failures.append(dict(arm=arm,tcp_xyz=target_map,base_xy=start_xy,
                phase=result['phase'],
                joint_targets=dict(zip(plan['joint_names'],plan['trajectory'][-1])),
                body_pose={n:self.session.observation['joints'][n] for n in ('idx01_body_joint1','idx02_body_joint2')},
                tcp_error_m=error,step=self.session.observation['step']))
            self.session.state['failed_motion_poses']=failures[-12:]
        return result

    def move_delta(self,dxyz,arm='right',frame='base',quaternion=None,path='auto',max_steps=600,contact=False,
                   orientation='current',allow_body=False,seed=None,speed_scale=1.,execution_mode='standard'):
        if frame not in('map','base','eef'):raise ValueError('Invalid delta frame')
        delta=array(dxyz,3,'delta metres')
        pose=self.session.model.fk(self.session.observation,TCP[arm],frame='base'if frame!='map'else'map')
        target=pose[:3,3]+(pose[:3,:3]@delta if frame=='eef'else delta)
        return self.move_to(target,arm=arm,frame='map'if frame=='map'else'base',
                            quaternion=quaternion,path=path,max_steps=max_steps,contact=contact,
                            orientation=orientation,allow_body=allow_body,seed=seed,speed_scale=speed_scale,
                            execution_mode=execution_mode)

    def home(self,arm='both',max_steps=600):
        if arm not in('left','right','both'):raise ValueError('Expected left/right/both')
        initial=json.loads((self.session.run/'initial_targets.json').read_text())
        self.stop();began=self.session.observation['step'];results=[]
        for side in(('left','right')if arm=='both'else(arm,)):
            plan=self.plan(dict(arm=side,path='joint',joint_targets={n:initial[n]for n in ARMS[side]}))
            result=self.follow(plan,max(1,max_steps-(self.session.observation['step']-began)))
            results.append(result)
            if not result['ok']or self.session.state['finished']:break
        return dict(ok=all(x['ok']for x in results),reached=all(x['reached']for x in results),
                    status='reached'if all(x['reached']for x in results)else'blocked',arms=results)

    def navigate_to(self,xy,yaw=None,max_steps=600):
        from mobilerua.planning.navigation.rab.controller import Navigator
        return Navigator(self).navigate(xy,yaw,max_steps)

    def navigate_arrow(self,start,end,max_steps=600):
        from mobilerua.perception.mapping.rab.public_map import PublicMapCoordinates
        packet=self.session.observation['navigation']
        model=PublicMapCoordinates(tuple(packet['origin_m']),packet['resolution_m'],tuple(packet['shape']))
        return self.navigate_to(model.pixel_to_map(*end),yaw=model.arrow_yaw(start,end),max_steps=max_steps)

    def retreat(self,distance=.1,max_steps=200):
        if not np.isfinite(distance)or not 0<distance<=1:raise ValueError('retreat requires 0 < metres <= 1')
        if type(max_steps)is not int or max_steps<1:raise ValueError('max_steps must be a positive integer')
        from mobilerua.planning.navigation.rab.budget import affordable_steps
        began=self.session.observation['step']
        self.stop(max_steps=max_steps)
        start=np.asarray(self.session.observation['base_state']['position_world_m'][:2])
        from mobilerua.planning.navigation.rab.controller import confirmed_segment
        yaw=self.session.observation['base_state']['yaw_world_unwrapped_rad']
        goal=start-distance*np.array([math.cos(yaw),math.sin(yaw)])
        from mobilerua.perception.mapping.rab.explored_floor import navigation_packet
        confirmed_segment(navigation_packet(self.session),start,goal)
        while not self.session.state['finished']and self.session.observation['step']-began<max_steps:
            pos=np.asarray(self.session.observation['base_state']['position_world_m'][:2])
            remaining=distance-float(np.linalg.norm(pos-start))
            if remaining<.025:break
            speed=-min(.12,math.sqrt(2*.12*max(0,remaining-.015)))
            previous=self.session.state['previous_base']
            current=[previous['base_forward_m_s'],previous['base_yaw_rate_rad_s']]
            count=affordable_steps(current,[speed,0.],max_steps-(self.session.observation['step']-began))
            if not count:break
            self.velocity(speed,0.,steps=count)
        self.stop(max_steps=max(0,max_steps-(self.session.observation['step']-began)))
        actual=float(np.linalg.norm(np.asarray(self.session.observation['base_state']['position_world_m'][:2])-start))
        return dict(ok=abs(actual-distance)<.05,reached=abs(actual-distance)<.05,
                    status='reached'if abs(actual-distance)<.05 else'interval',distance_m=actual)

    def submit(self,code,observation_id):
        if observation_id!=self.session.state['observation_id']:raise ValueError('stale_observation')
        validate_motion(code,robot_type=type(self),motions=MOTIONS)
        call=ast.parse(code).body[0].value
        def literal(node):
            if isinstance(node,ast.Attribute):return getattr(self,node.attr)
            return ast.literal_eval(node)
        args=[literal(n)for n in call.args]
        kwargs={k.arg:literal(k.value)for k in call.keywords}
        number=self.session.state['primitive_count']+1
        folder=self.session.run/'primitives'/f'{number:04d}'
        folder.mkdir(parents=True,exist_ok=False)
        began=self.session.observation['step']
        write_json(folder/'request.json',dict(code=code,observation_id=observation_id,step=began))
        try:
            from mobilerua.manipulation.rab.trajectory import measured_hold
            self.session.state['held']=measured_hold(self.session)
            result=getattr(self,call.func.attr)(*args,**kwargs)
        except (ValueError,RuntimeError)as error:
            result=dict(ok=False,reached=False,status='blocked',reason=str(error))
        result.update(step_before=began,step_after=self.session.observation['step'],
                      observation_id=self.session.state['observation_id'])
        result.setdefault('actual_steps',self.session.observation['step']-began)
        result.setdefault('phase',call.func.attr)
        result.setdefault('reobserve_required',not result.get('ok',False))
        write_json(folder/'result.json',result)
        self.session.state.update(primitive_count=number,previous_primitive=dict(code=code,result=result))
        self.session.record()
        return result
