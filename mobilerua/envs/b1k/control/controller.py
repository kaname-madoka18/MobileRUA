"""Sensor-only modular Task Code for the remaining official tasks.

The conversation agent supplies grounded semantic commands at stopped events.
All physical execution is deterministic code over public observations.
"""
from mobilerua.envs.b1k.profile import TCP_OFFSET_EEF_M
from mobilerua.robots.r1_pro.base_frame import map_from_base, observed_base_attitude
import math
import time
from pathlib import Path
import cv2
import numpy as np
from mobilerua.runtime.b1k.support.common import save, append
from mobilerua.robots.r1_pro.kinematics import URDFKinematics
from mobilerua.planning.navigation.navigation import Navigator, matrix
from mobilerua.planning.navigation.common.navigation_reference import navigation_pose, base_velocity, reference_velocity

class Policy:
    def __init__(self,directory,task,**kwargs):
        self.directory=Path(directory);self.task=task
        from mobilerua.robots.r1_pro.paths import robot_urdf
        self.kin=URDFKinematics(robot_urdf())
        self.reset()

    def reset(self):
        self.nav=Navigator(self.kin,self.directory)
        self.t=0;self.command_index=0;self.current=None;self.queue=[];self.phase='initial_observation'
        self.arm_targets={};self.trunk_target=None;self.grips={'left':1.,'right':1.}
        self.grip_widths={};self.width_commands={'left':1.,'right':1.}
        self.phase_t=0;self.stable=0;self.last_error=None
        self.last_event_details=None
        self.position_command=None
        self.hold_initialized=False
        self.auto=None
        self._simulation_context=None
        self.elapsed_steps=1
        self.decision_period_steps=1
        self._motion_map_epoch=getattr(self.nav,'map_epoch',0)

    def set_simulation_context(self,step,motion_samples,decision_period_steps=1):
        if isinstance(step,bool) or int(step)!=step or step<self.t:
            raise ValueError('Invalid authoritative simulation step')
        if int(decision_period_steps)!=decision_period_steps or decision_period_steps<1:
            raise ValueError('Invalid controller period')
        self._simulation_context=(int(step),motion_samples)
        self.decision_period_steps=int(decision_period_steps)

    def advance_clock(self,obs,force=False,mapping=True):
        context=getattr(self,'_simulation_context',None)
        step,samples=(self.t+1,None) if context is None else context
        elapsed=step-self.t
        if mapping:
            if context is None:
                if force:self.nav.update(obs,step,force=True)
                else:self.nav.update(obs,step)
            else:self.nav.update(obs,step,force=force,motion_samples=samples)
        elif hasattr(self.nav,'advance_motion'):
            self.nav.advance_motion(obs,step,motion_samples=samples)
        else:
            if self.nav.current_step:self.nav.integrate(obs,elapsed)
            self.nav.current_step=step
        self.t=step;self.elapsed_steps=elapsed;self._simulation_context=None
        return elapsed

    def auto_command(self,obs,event,details=None):
        if self.auto is None:
            raise RuntimeError('No automatic task planner is configured; submit commands through the public controller')
        return self.auto.next(obs,event,details)

    def native_timed_execution(self):
        """Preserve native target samples without changing controller cadence."""
        command=getattr(self,'current',None)
        return bool(getattr(self.nav,'motion_backend',None)=='curobo'
            and getattr(self,'config',{}).get('primitive_agent',False)
            and self.config.get('curobo_trust_native',False)
            and self.phase in ('posture','manipulation','action_chunk')
            and command is not None and command.get('curobo_trajectory'))

    def hold(self,obs):
        q=np.asarray(obs['proprio']);a=np.zeros(27,np.float32)
        a[3:7]=self.trunk_target if self.trunk_target is not None else q[57:61]
        a[7:15]=self.arm_targets.get('left',q[3:11]);a[17:25]=self.arm_targets.get('right',q[30:38])
        control=getattr(self,'roboharness',None)
        if control is not None and control._official_adapter.current.sequence:
            native=control.hold_action()
            a[15:17]=native[15:17];a[25:27]=native[25:27]
        else:
            # The submitted profile uses independent effort control in newtons.
            a[15:17]=3. if self.grips['left']>0 else -20.
            a[25:27]=3. if self.grips['right']>0 else -20.
        a[6]=0.
        from mobilerua.robots.r1_pro.control.model import clip_position_targets
        return clip_position_targets(a)

    def joint_position_limits(self):
        cached=getattr(self,'_position_limits',None)
        if cached is None:
            joints=getattr(getattr(self,'kin',None),'joints',{})
            names=(*URDFKinematics.TRUNK_JOINTS,*URDFKinematics.ARM_JOINTS['left'],
                   *URDFKinematics.ARM_JOINTS['right'])
            cached=(np.array([joints[n].lower if n in joints else -np.inf for n in names]),
                    np.array([joints[n].upper if n in joints else np.inf for n in names]))
            self._position_limits=cached
        return cached

    def safe_hold_positions(self,obs):
        q=np.asarray(obs['proprio'])
        actual=np.r_[q[57:61],q[3:11],q[30:38]]
        lower,upper=self.joint_position_limits()
        previous=getattr(self,'position_command',None)
        fallback=np.clip(np.nan_to_num(actual,nan=0.,posinf=0.,neginf=0.)
                         if previous is None else previous,lower,upper)
        valid=np.isfinite(actual)&(actual>=lower-.05)&(actual<=upper+.05)
        return np.clip(np.where(valid,actual,fallback),lower,upper)

    def bounded_action(self,obs,action,*,direct_position=False,collision_cost_only=False):
        if direct_position or (getattr(self.nav,'motion_backend','legacy')=='curobo'
                and getattr(self,'config',{}).get('curobo_trust_native',False)):
            action=np.asarray(action).copy()
            if action.shape!=(27,) or not np.isfinite(action).all():
                raise ValueError('Expected a finite native action[27]')
            # Native planning owns feasibility and derivative limits. Do not
            # bend its joint path with an extra margin/rate limiter or run a
            # second collision veto before the native physical controllers.
            from mobilerua.robots.r1_pro.control.model import clip_position_targets
            action=clip_position_targets(action);action[6]=0.
            self.position_command=np.r_[action[3:7],action[7:15],action[17:25]].copy()
            return action
        actual=self.safe_hold_positions(obs)
        lower,upper=self.joint_position_limits()
        target=np.r_[action[3:7],action[7:15],action[17:25]]
        if not np.isfinite(target).all():raise ValueError('Nonfinite joint position target')
        target=np.clip(target,lower,upper)
        if getattr(self.nav,'motion_backend','legacy')=='curobo':
            # Leave a small target margin so the physical servo does not sit
            # on a hard stop. Measured-state safety checks remain unchanged.
            margin=np.r_[np.zeros(4),np.full(16,.005)]
            target=np.clip(target,lower+margin,upper-margin)
        if self.position_command is None:self.position_command=actual.copy()
        self.position_command=np.clip(self.position_command,lower,upper)
        rate=np.r_[np.full(4,.025),np.full(16,.04)]*getattr(self,'elapsed_steps',1)
        command=self.position_command+np.clip(target-self.position_command,-rate,rate)
        command=np.clip(command,actual-.35,actual+.35)
        command=np.clip(command,lower,upper)
        self.position_command=command.copy()
        action[3:7]=command[:4];action[7:15]=command[4:12];action[17:25]=command[12:]
        if getattr(self.nav,'motion_backend','legacy')=='curobo':
            fields={'collision_cost_only':True} if collision_cost_only else {}
            action=self.curobo_guard_action(obs,action,**fields)
        return action

    def curobo_guard_action(self,obs,action,*,collision_cost_only=False):
        """Validate the bounded command actually sent to the native executor."""
        from mobilerua.planning.navigation.common.heading_control import rollout_twist
        client=self.nav.curobo_client
        q=np.asarray(obs['proprio'],float)
        try:
            client.sync(self.nav)
            target=q.copy();target[57:61]=action[3:7]
            target[3:11]=action[7:15];target[30:38]=action[17:25]
            dt=max(getattr(self,'decision_period_steps',1)/30.,1/30.)
            holding=np.asarray(obs.get('gripper_holding',[False,False]),bool)
            for arm_index,(sl,efforts) in enumerate(((slice(26,28),slice(15,17)),(slice(53,55),slice(25,27)))):
                # A public holding estimate does not override an OPEN action.
                # Only the separate, explicitly enabled GT adapter owns and
                # overrides gripper commands; primitive rollouts disable it.
                override=(holding[arm_index] and getattr(self,'config',{}).get('gt_grasp_enabled',False))
                effort=np.asarray(action[efforts])
                desired=0. if override else np.where(effort>0.,.05,np.where(effort<0.,0.,q[sl]))
                target[sl]=q[sl]+np.clip(desired-q[sl],-.25*dt,.25*dt)
            cfg=getattr(self,'config',{})
            duration=(max(dt,cfg.get('controller_max_action_age_steps',30)/30.)
                if cfg.get('controller_async') and not cfg.get('pause_while_waiting_controller') else dt)
            twist=np.r_[action[:2]*.75,action[2]]
            body=rollout_twist(self.nav.pose,twist,duration,translation_step=.01,angular_step=.02)
            joint_count=max(2,1+int(math.ceil(np.max(abs(target-q))/.01)))
            times=np.unique(np.r_[np.linspace(0,duration,len(body)),np.linspace(0,dt,joint_count)])
            poses=np.asarray([self.nav.pose if t==0. else rollout_twist(self.nav.pose,twist,t)[-1] for t in times])
            postures=q[None]+np.minimum(times/dt,1.)[:,None]*(target-q)[None]
            planner=getattr(self.nav,'curobo_navigation',None)
            retreat=(((getattr(planner,'last_result',None) or {}).get('mode')=='contact_retreat'
                and bool(getattr(planner,'_contact_retreat_active',False)))
                or bool(getattr(self,'primitive_contact_retreat',False)))
            fields={'allow_start_contact':True} if retreat else {}
            if collision_cost_only:
                fields={'collision_cost_only':True}
            elif cfg.get('navigation_physical_contact_stop',False) and self.phase in ('navigation','turn'):
                fields['scene_collision_cost_only']=True
            checked=client.call('check',proprio=postures.tolist(),poses=poses.tolist(),**fields)
            self.last_curobo_check=checked
            self.last_curobo_check_step=getattr(self,'t',0)
            if checked['status']=='clear':return action
        except Exception as error:
            self.last_curobo_check=dict(status='unsupported',backend='curobo_v2',reason=str(error))
            self.last_curobo_check_step=getattr(self,'t',0)
        # No legacy controller fallback on a failed native collision check.
        stopped=action.copy();stopped[:3]=0.
        actual=self.safe_hold_positions(obs)
        stopped[3:7]=actual[:4];stopped[7:15]=actual[4:12];stopped[17:25]=actual[12:]
        # Preserve source carrying intent without converting aperture into an
        # effort command. A controller without a latched intent sends no force.
        source=getattr(self,'roboharness',None)
        hold=None if source is None else source.hold_action()
        for efforts in (slice(15,17),slice(25,27)):
            stopped[efforts]=0. if hold is None else hold[efforts]
        self.position_command=actual.copy()
        self.last_error=self.last_curobo_check
        self.nav.last_check=self.last_curobo_check
        if self.current is not None and self.phase in ('navigation','turn','posture','manipulation'):
            if self.phase in ('navigation','turn'):
                self.queue=[];self.nav.command=None
                self.finish('blocked',self.last_curobo_check)
            else:
                self.queue=[];self.nav.command=None
                self.finish('manipulation_blocked',self.last_curobo_check)
        return stopped

    def adopt_navigation_body(self,obs,*,hold=False):
        from mobilerua.planning.b1k.curobo_robot import body_vector
        planner=getattr(self.nav,'curobo_navigation',None)
        target=getattr(planner,'body_target',None)
        torso=getattr(planner,'torso_target',None)
        if torso is not None:self.trunk_target=np.asarray(torso,float).copy()
        if hold:target=body_vector(obs['proprio'])
        if target is None:return
        target=np.asarray(target,float)
        if target.shape!=(20,) or not np.isfinite(target).all():raise ValueError('Invalid native body command')
        # The navigation-start hold survives body plans and collision recovery.
        if torso is None:self.trunk_target=target[:4].copy()
        self.arm_targets={'left':target[4:12].copy(),'right':target[12:].copy()}

    def apply_navigation_body(self,obs,action):
        planner=getattr(self.nav,'curobo_navigation',None)
        self.adopt_navigation_body(obs,hold=getattr(planner,'recovery',None) is not None)
        if self.trunk_target is not None:action[3:7]=self.trunk_target
        for arm,sl in (('left',slice(7,15)),('right',slice(17,25))):
            if arm in self.arm_targets:action[sl]=self.arm_targets[arm]
        return action

    def curobo_arm_target(self,obs,c,target):
        q=np.asarray(obs['proprio'],float);arm=c['arm']
        sl=slice(3,11) if arm=='left' else slice(30,38)
        if c.get('curobo_subphase')!=c['subphase']:
            client=self.nav.curobo_client;client.sync(self.nav)
            point=np.asarray(target,float).copy()
            r=map_from_base(self.nav,obs)[:3,:3]
            direction=c.get('direction')
            grasp=c['action'] in ('pick','place') or c.get('grasp_center',False)
            native=bool(getattr(self,'config',{}).get('curobo_trust_native',False))
            whole=native and bool(c.get('whole_body',True))
            if grasp and direction is None and not c.get('orientation_free'):direction=[0.,0.,-1.]
            direction=None if direction is None else r@np.asarray(direction,float)
            if grasp and not native:point-=direction/max(np.linalg.norm(direction),1e-12)*TCP_OFFSET_EEF_M
            fields=dict(arm=arm,target=point.tolist(),pose=self.nav.pose.tolist(),proprio=q.tolist(),
                base_attitude=observed_base_attitude(obs).tolist(),primitive_name=c.get('primitive_name'),
                fingertip=bool(c.get('fingertip',False)),
                ignore_collisions=bool(c.get('ignore_collisions',False)),
                direction=None if direction is None else direction.tolist())
            if native:fields.update(native_accept=True,whole_body=whole,orientation_free=bool(c.get('orientation_free',False)))
            if c.get('review_proposal'):
                fields.update(review_proposal=True,include_review_candidate=True)
            if whole and obs.get('head_intrinsic') is not None and obs.get('head_rgb') is not None:
                fields.update(view_intrinsic=np.asarray(obs['head_intrinsic']).tolist(),
                    view_image_size=list(np.asarray(obs['head_rgb']).shape[:2]))
            if c.get('long_axis') is not None:fields['long_axis']=(r@np.asarray(c['long_axis'],float)).tolist()
            # Keep the original map goal/orientation when only the observed
            # base transform changed; never rotate an explicit goal twice.
            from copy import deepcopy
            goal_keys=('target','direction','long_axis','orientation_free','fingertip')
            if c.get('curobo_goal_subphase')==c['subphase']:
                for key in goal_keys:
                    if key in c['curobo_goal_fields']:fields[key]=deepcopy(c['curobo_goal_fields'][key])
                    else:fields.pop(key,None)
            else:
                c['curobo_goal_subphase']=c['subphase']
                c['curobo_goal_fields']={key:deepcopy(fields[key]) for key in goal_keys if key in fields}
            result=client.call('arm_plan',**fields)
            if c.get('review_proposal'):
                c['review_plan_result']=result
            if result['status']!='planned':
                from mobilerua.manipulation.b1k.common.planning_failure import NativePlanningFailure
                raise NativePlanningFailure(result)
            c['curobo_trajectory']=result['trajectory'];c['curobo_index']=0;c['curobo_subphase']=c['subphase']
            c['curobo_trajectory_dt']=result.get('dt',1/6.)
            c['curobo_joint_names']=result.get('joint_names',list(self.kin.ARM_JOINTS[arm]))
            c['curobo_velocity']=result.get('velocity')
            c['curobo_whole_body']=whole
            c['curobo_planning_scope']=result.get('planning_scope')
            c['curobo_reference_pose']=self.nav.pose.tolist()
            c['curobo_plan_started_step']=self.t
            for key in ('curobo_cursor','curobo_clock_step','curobo_trajectory_done'):c.pop(key,None)
            append(self.directory/'arm_trajectories.jsonl',dict(step=self.t,arm=arm,subphase=c['subphase'],
                path='auto',samples=len(result['trajectory']),dt=c['curobo_trajectory_dt'],
                native_trajectory_samples=result.get('native_trajectory_samples'),
                terminal_hold_samples_removed=result.get('terminal_hold_samples_removed'),
                compute_seconds=result.get('compute_seconds'),
                planning_timing=result.get('planning_timing'),
                joint_names=c['curobo_joint_names'],planning_scope=result.get('planning_scope'),
                acceptance_authority=result.get('acceptance_authority'),camera_view=result.get('camera_view'),
                endpoint_replans=c.get('curobo_endpoint_replans',0),reference_pose=c['curobo_reference_pose']))
        from mobilerua.manipulation.b1k.arm_trajectory import trajectory_target
        if c.get('curobo_whole_body'):
            from mobilerua.manipulation.b1k.whole_body_execution import whole_body_sample
            c['curobo_body_sample']=whole_body_sample(c,q,self.nav.pose,self.t,
                maximum_gap_steps=self.decision_period_steps)
            commanded=np.array([c['curobo_body_sample']['targets'][n] for n in self.kin.ARM_JOINTS[arm]])
        else:commanded=trajectory_target(c,q[sl],self.t,
            maximum_gap_steps=self.decision_period_steps)
        tf=self.kin.eef_fk(arm,q[57:61],q[sl])
        if c['action'] in ('pick','place') or c.get('grasp_center',False):point=tf[:3,3]+tf[:3,2]*TCP_OFFSET_EEF_M
        elif c.get('fingertip',False):point=self.kin.fingertip_fk(arm,q[57:61],q[sl],q[26:28] if arm=='left' else q[53:55])[:3,3]
        else:point=tf[:3,3]
        measured=(map_from_base(self.nav,obs)@np.r_[point,1.])[:3]
        error=float(np.linalg.norm(measured-target))
        return commanded,error

    def curobo_posture_target(self,obs,command):
        """Execute one native body trajectory using the planner's named locks."""
        if 'curobo_trajectory' not in command:
            client=self.nav.curobo_client;client.sync(self.nav)
            goal=command.get('native_pose') or dict(joint_targets=command['native_joint_targets'])
            if command.get('native_named_joints'):
                goal=dict(goal,named_joint_goal=True)
            result=client.call('arm_plan',arm='left',native_accept=True,whole_body=True,
                proprio=np.asarray(obs['proprio']).tolist(),pose=self.nav.pose.tolist(),**goal)
            if result['status']!='planned':raise RuntimeError('cuRobo posture planning failed: '+str(result))
            command.update(curobo_trajectory=result['trajectory'],curobo_velocity=result['velocity'],
                curobo_joint_names=result['joint_names'],curobo_trajectory_dt=result['dt'],
                collision_policy=result.get('collision_policy'),
                start_self_collision_recovery=result.get('start_self_collision_recovery'))
            if 'locked_joint_positions' in result:
                command['curobo_locked_joint_names']=list(result['locked_joint_positions'])
            command['planned_duration_seconds']=result.get('execution_duration_seconds',
                max(0,len(result['trajectory'])-1)*result['dt'])
            append(self.directory/'arm_trajectories.jsonl',dict(step=self.t,primitive=command.get('primitive_name','home'),
                compute_seconds=result.get('compute_seconds'),planning_timing=result.get('planning_timing'),
                planning_scope=result.get('planning_scope'),joint_names=result['joint_names'],
                acceptance_authority=result.get('acceptance_authority'),samples=len(result['trajectory']),dt=result['dt'],
                native_trajectory_samples=result.get('native_trajectory_samples'),
                terminal_hold_samples_removed=result.get('terminal_hold_samples_removed'),
                start_self_collision_recovery=result.get('start_self_collision_recovery')))
        from mobilerua.manipulation.b1k.whole_body_execution import whole_body_sample
        command['curobo_body_sample']=whole_body_sample(command,obs['proprio'],self.nav.pose,self.t,
            maximum_gap_steps=self.decision_period_steps)
        return command['curobo_body_sample']['joint_error']

    def request(self,obs,event,details=None):
        self.nav.persist()
        for role in ('head','left_wrist','right_wrist'):
            cv2.imwrite(str(self.directory/f'decision_{role}.jpg'),cv2.cvtColor(obs[role+'_rgb'],cv2.COLOR_RGB2BGR))
        snapshot=self.directory/'decision_rgbd.pending.npz'
        np.savez_compressed(snapshot,**obs)
        snapshot.replace(self.directory/'decision_rgbd.npz')
        request={'task':self.task,'event':event,'details':details,'step':self.t,
            'command_index':self.command_index,'pose':navigation_pose(self.nav).tolist(),
            'base_link_pose':self.nav.pose.tolist(),
            'scene_graph':self.nav.scene.json(),'proprio':obs['proprio'].tolist(),
            'camera_pixels':'head 720x720, wrist 480x480; absolute pixel coordinates',
            'supported_actions':['observe','feedback','navigate','turn','posture','reach','pick','place','gripper','wait','sequence'],
            'nav_frontiers':self.nav.grid.frontiers(navigation_pose(self.nav),[])}
        save(self.directory/'decision_request.json',request)
        append(self.directory/'events.jsonl',request)
        waiting=time.monotonic()
        while True:
            path=self.directory/f'command_{self.command_index:03d}.json'
            if path.exists():
                command=__import__('json').loads(path.read_text())
                if command.get('based_on_step',self.t)!=self.t:
                    delta=self.t-int(command.get('based_on_step',self.t))
                    q=np.asarray(obs['proprio'])
                    stationary=np.max(abs(q[:3]))<.01 and np.max(abs(q[61:65]))<.01
                    map_goal=command.get('action')=='navigate' and 'point_map' in command
                    if not (map_goal or (delta==1 and stationary)):
                        append(self.directory/'events.jsonl',{'step':self.t,'event':'stale_command_rejected','command':command})
                        self.command_index+=1
                        return {'action':'wait','steps':1,'reason':'request fresh observation after stale command'}
                    command['timestamp_note']='same map frame / one stationary idle step; current depth re-evaluated'
                self.command_index+=1
                return self.auto_command(obs,event,details) if command.get('action')=='auto' else command
            manual=any((parent/'manual_control').exists() for parent in (self.directory,self.directory.parent,self.directory.parent.parent))
            if not manual and time.monotonic()-waiting>.25:
                return self.auto_command(obs,event,details)
            if time.monotonic()-waiting>75:
                return {'action':'wait','steps':1,'reason':'awaiting conversation decision'}
            time.sleep(.25)

    def target_point(self,obs,command):
        if 'tool_offset' in command:
            q=np.asarray(obs['proprio']);arm=command.get('arm','right')
            aq=q[3:11] if arm=='left' else q[30:38]
            tf=self.kin.eef_fk(arm,q[57:61],aq)
            point=tf[:3,3].copy()
            if command.get('grasp_center'):point+=tf[:3,2]*TCP_OFFSET_EEF_M
            point=(map_from_base(self.nav,obs)@np.r_[point+np.asarray(command['tool_offset'],float),1.])[:3]
        elif 'pixel' in command:
            point=self.nav.point(obs,command['pixel'],command.get('camera','head'))
            if point is None:raise ValueError('target pixel lacks valid depth')
            if command.get('label'):self.nav.scene.observe(command['label'],point,self.t,
                detector='conversation RGB visual grounding',pixel=command['pixel'],camera=command.get('camera','head'))
        elif 'point_base' in command:
            point=(map_from_base(self.nav,obs)@np.r_[command['point_base'],1.])[:3]
        elif 'point_map' in command:point=np.asarray(command['point_map'],float)
        else:
            node=self.nav.scene.query(command['label'])
            if node is None:raise ValueError('object unavailable in current graph: '+command['label'])
            point=np.asarray(node['point'],float)
        return point+np.asarray(command.get('offset',[0.,0.,0.]))

    def set_command(self,obs,c):
        action=c['action']
        if action in ('navigate','turn') and getattr(self.nav,'tracking_status',None)!='ok':
            raise ValueError('Navigation localization unavailable: '+str(getattr(self.nav,'tracking_status',None)))
        self.current=c;self.phase_t=0;self.stable=0
        if action in ('navigate','turn','posture','reach','pick','place'):
            self.current['localization_map_epoch']=getattr(self.nav,'map_epoch',0)
        self.last_error=None
        self.macro_started=time.monotonic();self.macro_start_pose=navigation_pose(self.nav)
        if self._record_command(c):append(self.directory/'task_commands.jsonl',{'step':self.t,**c})
        if action=='sequence':
            self.queue=list(c['commands'])+self.queue;self.current=None;return
        if action=='observe':
            self.target_point(obs,c)
            self.current={'action':'wait','steps':1,'reason':'observation graph updated'}
            self.phase='wait';return
        if action=='feedback':
            if self.auto is None:
                raise RuntimeError('No automatic task planner is configured')
            self.auto.feedback(obs,c)
            self.current={'action':'wait','steps':1,'reason':'semantic feedback applied'}
            self.phase='wait';return
        if action in ('navigate','pick','place','reach'):
            target=self.target_point(obs,c);self.current['target_map']=target.tolist()
        if action=='navigate':
            self.current['translation_control_steps']=0
            delta=target[:2]-navigation_pose(self.nav)[:2];d=np.linalg.norm(delta)
            self.current['progress_threshold_m']=min(.03,.20*float(d))
            stand=target[:2]-delta/max(d,1e-6)*float(c.get('standoff',.8))
            ok=self.nav.issue(stand,c.get('label','pixel_target'),c.get('reason','visual target'),
                exception=self.nav.event if self.nav.event in ('arrived','blocked','unreachable','initial_observation','navigation_observation_required') else None,
                keep_heading=bool(c.get('keep_heading',False)),allow_unknown_exploration=bool(c.get('allow_unknown_exploration',False)),
                resample_exploration=bool(c.get('resample_exploration',False)),
                heading_mode=c.get('heading_mode'),goal_yaw=c.get('goal_yaw'))
            if not ok:raise ValueError('navigation command received before 30-second interval')
            self.phase='navigation'
        elif action=='turn':
            self.current['target_yaw']=(float(c['target_yaw']) if 'target_yaw' in c
                else self.nav.pose[2]+math.radians(float(c['degrees'])))
            if not math.isfinite(self.current['target_yaw']):raise ValueError('Turn yaw must be finite')
            if getattr(self.nav,'motion_backend','legacy')=='curobo':
                anchor=np.asarray(c.get('target_xy',navigation_pose(self.nav)[:2]),float)
                if anchor.shape!=(2,) or not np.isfinite(anchor).all():raise ValueError('Turn XY must be finite')
                self.current['turn_anchor']=anchor.tolist()
                self.nav._turn_anchor_xy=anchor.copy()
            self.phase='turn'
        elif action=='posture':
            if 'trunk' in c:self.trunk_target=np.asarray(c['trunk'],float)
            for arm in ('left','right'):
                if arm in c:self.arm_targets[arm]=np.asarray(c[arm],float)
            self.phase='posture'
        elif action in ('pick','place','reach'):
            arm=c.get('arm','right');self.current['arm']=arm
            if action=='pick':
                self.grips[arm]=1.
                self.grip_widths.pop(arm,None)
                heights=[.12,.09,.06,.03,0.,0.,.03,.06,.09,.12,.18,.25]
                self.current['subtargets']=[(target+np.array([0,0,h])).tolist() for h in heights]
                self.current['grip_subphase']=5
                self.current['subphase']=0
            elif action=='place':
                heights=[.16,.12,.08,.04,0.,0.,.04,.08,.12,.20]
                self.current['subtargets']=[(target+np.array([0,0,h])).tolist() for h in heights]
                self.current['grip_subphase']=5
                self.current['subphase']=0
            else:self.current['subtargets']=[target.tolist()];self.current['subphase']=0
            self.phase='manipulation';self.current['target_q']=None
        elif action=='gripper':
            arm=c.get('arm','right')
            if 'width' in c:self.grip_widths[arm]=float(np.clip(c['width'],0.,.05))
            else:
                self.grip_widths.pop(arm,None)
                self.grips[arm]=float(c['value'])
            self.phase='wait'
        elif action=='wait':self.phase='wait'
        else:raise ValueError('unknown Task Code action: '+action)

    def finish(self,event='arrived',details=None):
        if self._record_command(self.current):
            append(self.directory/'events.jsonl',{'step':self.t,'event':event,'details':details,'command':self.current})
        self.last_event_details=details
        if event in ('manipulation_blocked','blocked','unreachable','command_rejected'):self.last_error=details
        if self.phase in ('navigation','turn'):
            self.nav.event=event
            if event!='arrived':
                self.nav.command=None
                planner=getattr(self.nav,'curobo_navigation',None)
                if planner is not None:planner.cancel()
        self.current=None;self.phase=event

    def _record_command(self,command):
        if getattr(self,'config',{}).get('record_step_logs',True):return True
        return not (command and command.get('action')=='wait' and not command.get('human_command_id'))

    def invalidate_map_motion(self,obs):
        """A new local origin invalidates every trajectory in the old frame."""
        command=self.current
        epoch=getattr(self.nav,'map_epoch',0)
        last_epoch=getattr(self,'_motion_map_epoch',epoch)
        self._motion_map_epoch=epoch
        if command is not None and command.get('torso_control'):
            # These absolute joint commands have no map-frame goal. A SLAM
            # origin update must not cancel an independent body adjustment.
            command['localization_map_epoch']=epoch
            return False
        if last_epoch!=epoch:self.queue=[]
        if command is None:
            if last_epoch==epoch:return False
            previous=last_epoch
        else:
            if self.phase not in ('navigation','turn','posture','manipulation'):return False
            previous=command.get('localization_map_epoch',epoch)
            if previous==epoch:return False
        self.queue=[];self.nav.command=None
        self.nav.primitive_target_exclusion=None
        planner=getattr(self.nav,'curobo_navigation',None)
        if planner is not None:planner.cancel()
        q=np.asarray(obs['proprio'])
        self.trunk_target=q[57:61].copy()
        self.arm_targets={'left':q[3:11].copy(),'right':q[30:38].copy()}
        self.position_command=np.r_[q[57:61],q[3:11],q[30:38]].copy()
        self.finish('localization_unavailable',dict(reason='coordinate_frame_reset',
            command_map_epoch=previous,map_epoch=epoch,fresh_observation_required=True))
        return True


    def act(self,obs):
        if not self.hold_initialized:
            q=np.asarray(obs['proprio'])
            self.trunk_target=q[57:61].copy()
            self.arm_targets={'left':q[3:11].copy(),'right':q[30:38].copy()}
            self.hold_initialized=True
        elapsed=self.advance_clock(obs)
        if self.invalidate_map_motion(obs):
            return self.bounded_action(obs,self.hold(obs))
        if self.current is None:
            while self.current is None:
                c=self.queue.pop(0) if self.queue else self.request(obs,self.phase,{'last_error':self.last_error,'event_details':self.last_event_details})
                try:self.set_command(obs,c)
                except Exception as error:
                    self.last_error=str(error);self.queue=[];self.finish('command_rejected',str(error))
                    # Return control before another human wait; otherwise
                    # two legal 75-second waits can exceed Bridge's timeout.
                    return self.bounded_action(obs,self.hold(obs))
        self.phase_t+=elapsed;c=self.current;a=self.hold(obs);q=np.asarray(obs['proprio'])
        if (getattr(self.nav,'localization_backend','vggt')=='orbslam3_rgbd'
                and self.phase in ('navigation','turn')
                and (self.nav.tracking_status!='ok' or c.get('localization_map_epoch',0)!=self.nav.map_epoch)):
            a[:3]=0.;self.queue=[];self.nav.command=None
            self.finish('localization_unavailable',{'tracking_status':self.nav.tracking_status,
                'map_epoch':self.nav.map_epoch,'command_map_epoch':c.get('localization_map_epoch',0)})
            return self.bounded_action(obs,a)
        if self.phase=='navigation':
            vel=self.nav.velocity(float(c.get('tolerance',.05)))
            a[:3]=np.r_[vel[:2]/.75,vel[2]]
            native=getattr(self.nav,'motion_backend','legacy')=='curobo'
            if native:a=self.apply_navigation_body(obs,a)
            reference=reference_velocity(vel,getattr(self.nav,'reference_offset_xy',np.zeros(2)))
            if np.linalg.norm(reference[:2])>.005:c['translation_control_steps']=c.get('translation_control_steps',0)+elapsed
            if self.nav.command is None:self.finish(self.nav.event)
            elif native:
                # Primitive requests have their own measured progress and step
                # budgets. Older callers must also return a failed request,
                # rather than retain its goal until the episode ends.
                primitive=getattr(self,'primitive_runtime',None) is not None
                report=self.nav.curobo_navigation.last_result or {}
                if not primitive and report.get('status') in ('blocked','unreachable','planning_failed','unsupported','recovering'):
                    a[:3]=0.;self.finish('blocked',report)
                elif not primitive and self.phase_t>=int(c.get('max_steps',900)):
                    a[:3]=0.;self.finish('navigation_interval','navigation request simulation-step limit')
                elif c.get('translation_control_steps',0)>=90:
                    moved=np.linalg.norm(navigation_pose(self.nav)[:2]-self.macro_start_pose[:2])
                    from mobilerua.planning.b1k.curobo_robot import body_vector
                    body=body_vector(q);previous=np.asarray(c.get('_progress_body',body))
                    if moved<c.get('progress_threshold_m',.03) and np.max(abs(body-previous))<.02:
                        a[:3]=0.
                        if primitive:
                            self.nav.curobo_navigation.recover(self.nav,'No measured navigation progress')
                            a=self.apply_navigation_body(obs,a)
                        else:self.finish('blocked','No measured navigation progress')
                    c['translation_control_steps']=0;self.macro_start_pose=navigation_pose(self.nav).copy()
                    c['_progress_body']=body.tolist()
            elif self.phase_t>=900:
                a[:3]=0.;self.nav.command=None;self.finish('navigation_interval','900 control steps / 30 simulated seconds elapsed; update high-level target')
            elif c.get('translation_control_steps',0)>=90 and np.linalg.norm(navigation_pose(self.nav)[:2]-self.macro_start_pose[:2])<c.get('progress_threshold_m',.03):
                a[:3]=0.;self.nav.command=None;self.finish('blocked','no meaningful estimated translation')
            elif self.phase_t>int(c.get('max_steps',900)):self.nav.command=None;self.finish('blocked','macro budget')
        elif self.phase=='turn':
            error=math.atan2(math.sin(c['target_yaw']-self.nav.pose[2]),math.cos(c['target_yaw']-self.nav.pose[2]))
            native=getattr(self.nav,'motion_backend','legacy')=='curobo'
            anchor=np.asarray(c.get('turn_anchor',navigation_pose(self.nav)[:2]))
            arrived=abs(error)<.04 and (not native or np.linalg.norm(navigation_pose(self.nav)[:2]-anchor)<.05)
            if arrived or (self.phase_t>int(c.get('max_steps',600))
                    and (not native or getattr(self,'primitive_runtime',None) is None)):
                a[:3]=0.
                self.finish('arrived' if arrived else 'blocked')
            else:
                if getattr(self.nav,'motion_backend','legacy')=='curobo':
                    try:
                        twist=self.nav.curobo_navigation.turn(self.nav,c['target_yaw'])
                        a[:3]=np.r_[twist[:2]/.75,twist[2]]
                        a=self.apply_navigation_body(obs,a)
                    except Exception as error:
                        a[:3]=0.;self.finish('blocked',str(error))
                    return self.bounded_action(obs,a)
                omega=float(np.clip(error*.8,-.28,.28))
                offset=getattr(self.nav,'reference_offset_xy',np.zeros(2))
                twist=base_velocity([0.,0.,omega],offset)
                clearance_enabled=getattr(self.nav,'clearance_enabled',True)
                if not clearance_enabled:
                    checked={'status':'disabled','physically_verified':False,
                        'reason':'three_dimensional_clearance_enabled=false; no 3D turn sweep executed'}
                else:
                    try:
                        if np.any(offset):
                            checked=self.nav.checker.check_motion(self.nav.voxels,q,start_pose=self.nav.pose,
                                velocity=twist,duration=getattr(self,'decision_period_steps',1)/30.,held_objects=self.nav.held_objects)
                        else:
                            checked=self.nav.checker.check_rotation(self.nav.voxels,q,
                                start_pose=self.nav.pose,delta_yaw=omega*getattr(self,'decision_period_steps',1)/30.,held_objects=self.nav.held_objects)
                    except Exception as exc:
                        checked={'status':'unsupported','reason':str(exc),'physically_verified':False}
                record={'step':self.t,'map_version':getattr(self.nav,'map_version',None),
                    'pose':self.nav.pose.tolist(),'delta_yaw':omega*getattr(self,'decision_period_steps',1)/30.,'report':checked}
                if getattr(self,'config',{}).get('record_step_logs',True):
                    append(self.directory/'turn_clearance.jsonl',record)
                self.nav.last_check=checked
                if not clearance_enabled or checked['status']=='clear':
                    a[:3]=np.r_[twist[:2]/.75,twist[2]]
                else:
                    a[:3]=0.;self.queue=[]
                    self.finish('blocked',{'turn_clearance':record})
        elif self.phase=='posture':
            native_posture=c.get('native_joint_targets') is not None or c.get('native_pose') is not None or 'torso_control' in c
            if native_posture:
                try:self.curobo_posture_target(obs,c)
                except Exception as error:
                    self.queue=[];self.finish('manipulation_blocked',str(error))
                    return self.bounded_action(obs,a)
                from mobilerua.manipulation.b1k.whole_body_execution import apply_whole_body_sample
                a=apply_whole_body_sample(self,c,a)
            if 'torso_control' in c:
                from mobilerua.manipulation.b1k.torso_control import feedback
                report=feedback(c,obs,self.t)
                if report is not None:
                    self.finish('arrived' if report['ok'] else 'manipulation_blocked',report)
                return self.bounded_action(obs,a,direct_position=True)
            errors=[]
            if self.trunk_target is not None:errors.append(np.max(abs(q[57:61]-self.trunk_target)))
            for arm,sl in (('left',slice(3,11)),('right',slice(30,38))):
                if arm in self.arm_targets:errors.append(np.max(abs(q[sl]-self.arm_targets[arm])))
            error=c['curobo_body_sample']['joint_error'] if native_posture else max(errors,default=0.)
            terminal=not native_posture or c.get('curobo_trajectory_done',False)
            cautious=bool(c.get('cautious_unknown_step'))
            named_goal=c.get('joint_goal_positions')
            tolerance=float(c.get('joint_goal_tolerance',.003 if cautious else .045))
            needed=int(c.get('joint_goal_settle_steps',3 if cautious else 8));limit=30 if cautious else 240
            if named_goal:
                from mobilerua.robots.r1_pro.joint_state import named_positions
                actual=named_positions(q,named_goal)
                error=max(error,max(abs(actual[n]-v) for n,v in named_goal.items()))
            self.stable=self.stable+1 if terminal and error<tolerance else 0
            confirmed=self.stable>=needed
            position_stability=None
            if (not cautious and getattr(self.nav,'motion_backend','legacy')=='curobo'
                    and getattr(self,'config',{}).get('primitive_agent',False)):
                from mobilerua.manipulation.b1k.common.arm_trajectory import settled_native_steps
                from mobilerua.manipulation.b1k.arm_trajectory import position_settling
                speed=float(np.max(np.abs(q[np.r_[11:19,38:46,61:65]])))
                stable_steps=settled_native_steps(c,terminal and error<tolerance and speed<.03,self.t,
                    maximum_gap_steps=getattr(self,'decision_period_steps',1),key='posture')
                positions=c['curobo_body_sample']['measured'] if native_posture else q[np.r_[57:61,3:11,30:38]]
                position_stability=position_settling(c,positions,terminal and error<tolerance,self.t,
                    maximum_gap_steps=getattr(self,'decision_period_steps',1),key='posture')
                confirmed=stable_steps>=needed or (not named_goal and position_stability['stable'])
            if native_posture:
                limit=max(limit,int(2*len(c['curobo_trajectory'])*c['curobo_trajectory_dt']*30)+40)
            if confirmed or self.phase_t>=limit:
                details={'joint_error':float(error)}
                if position_stability is not None:details['position_stability']=position_stability
                self.finish('arrived' if confirmed else 'manipulation_blocked',details)
        elif self.phase=='manipulation':
            arm=c['arm'];sl=slice(3,11) if arm=='left' else slice(30,38)
            sub=c['subphase'];target=np.asarray(c['subtargets'][sub])
            try:tq,err=self.curobo_arm_target(obs,c,target)
            except Exception as error:
                self.queue=[];self.finish('manipulation_blocked',str(error))
                return self.bounded_action(obs,a)
            c['target_q']=tq.tolist();c['ik_error']=err
            tq=np.asarray(c['target_q']);self.arm_targets[arm]=tq
            a[7:15] = tq if arm=='left' else a[7:15]
            a[17:25] = tq if arm=='right' else a[17:25]
            joint_error=float(np.max(abs(q[sl]-tq)))
            if c.get('curobo_whole_body'):
                from mobilerua.manipulation.b1k.whole_body_execution import apply_whole_body_sample
                a=apply_whole_body_sample(self,c,a)
                joint_error=c['curobo_body_sample']['joint_error']
            at_terminal=(getattr(self.nav,'motion_backend','legacy')!='curobo'
                or c.get('curobo_trajectory_done',False))
            self.stable=self.stable+1 if at_terminal and joint_error<.04 and c['ik_error']<.025 else 0
            stable_steps=None;speed=None;position_stability=None
            if (getattr(self.nav,'motion_backend','legacy')=='curobo'
                    and getattr(self,'config',{}).get('primitive_agent',False) and c['action']=='reach'):
                from mobilerua.manipulation.b1k.common.arm_trajectory import settled_native_steps
                from mobilerua.manipulation.b1k.arm_trajectory import position_settling
                speed=float(np.max(np.abs(q[np.r_[0:3,11:19,38:46,61:65]] if c.get('curobo_whole_body')
                    else q[11:19] if arm=='left' else q[38:46])))
                stable_steps=settled_native_steps(c,at_terminal and joint_error<.04
                    and c['ik_error']<.025 and speed<.03,self.t,
                    maximum_gap_steps=getattr(self,'decision_period_steps',1),key=('arm',sub))
                positions=c['curobo_body_sample']['measured'] if c.get('curobo_whole_body') else q[sl]
                position_stability=position_settling(c,positions,at_terminal and joint_error<.04
                    and c['ik_error']<.025,self.t,
                    maximum_gap_steps=getattr(self,'decision_period_steps',1),key=('arm',sub))
                if position_stability['stable']:
                    stable_steps=max(stable_steps,position_stability['native_window_steps'])
            if getattr(self.nav,'motion_backend','legacy')=='curobo' and getattr(self.nav,'record_step_logs',False):
                append(self.directory/'arm_execution.jsonl',dict(step=self.t,arm=arm,subphase=sub,
                    cursor=c.get('curobo_cursor'),tracking_lag_rad=c.get('curobo_tracking_lag'),
                    terminal=at_terminal,stable_samples=self.stable,stable_native_steps=stable_steps,
                    max_joint_speed_rad_s=speed,position_stability=position_stability,
                    tcp_error_m=c['ik_error'],joint_error_rad=joint_error))
            action=c['action']
            if action in ('pick','place') and sub==c['grip_subphase']:
                self.grip_widths.pop(arm,None)
                self.grips[arm]=-1. if action=='pick' else 1.
                self.stable=8 if self.phase_t>=45 else 0
            if (stable_steps>=8 if stable_steps is not None else self.stable>=8):
                append(self.directory/'manipulation_segments.jsonl',{'step':self.t,'arm':arm,'subphase':sub,
                    'target_map':target.tolist(),'ik_error':c['ik_error'],'joint_error':joint_error})
                if sub+1==len(c['subtargets']):self.finish('manipulation_completed',{'visual_verification_required':True})
                else:c['subphase']+=1;c['target_q']=None;self.phase_t=0;self.stable=0
            elif self.t-c.get('curobo_plan_started_step',self.t-self.phase_t)>max(240,int(2*len(c.get('curobo_trajectory',[]))*c.get('curobo_trajectory_dt',0.)*30)
                    +8*getattr(self,'decision_period_steps',1)):
                self.last_error={'ik_error':c['ik_error'],'joint_error':joint_error,'target_map':target.tolist()}
                self.queue=[];self.finish('manipulation_blocked',self.last_error)
        elif self.phase=='wait':
            if self.phase_t>=int(c.get('steps',45)):self.finish('arrived')
        return self.bounded_action(obs,a)
