"""Hook the separate primitive package into the existing perception/controller."""
from mobilerua.envs.b1k.control.policy import Policy as HarnessPolicy
from mobilerua.runtime.b1k.support.common import append


class Policy(HarnessPolicy):
    def reset(self):
        self.config.setdefault('curobo_trust_native',self.config.get('motion_backend')=='curobo')
        self.config.setdefault('held_envelopes_enabled',False)
        self.config.setdefault('head_affordance_enabled',True)
        self.config.setdefault('head_affordance_asset','mobilerua/robots/r1_pro/assets/affordance/r1pro_8dof_v2.npz')
        runtime=getattr(self,'primitive_runtime',None)
        if runtime is not None:runtime.close()
        super().reset()
        self.startup_home=None
        self.torso_gate.enabled=False
        self.torso_gate.state='ready'
        from mobilerua.manipulation.b1k.r1_pro_control import RoboHarnessControl
        self.roboharness=RoboHarnessControl(self)
        if self.config.get('gt_grasp_enabled'):raise ValueError('Primitive agent forbids all GT operations')
        if self.human is not None:self.human.close()
        self.human=None;self.rollout_control=None;self.primitive_runtime=None
        from collections import deque
        self.primitive_event_serial=0;self.primitive_event=None;self.primitive_events=deque(maxlen=64)
        self.primitive_holding_flags=(False,False)
        self.primitive_frozen_grippers={}
        from mobilerua.robots.r1_pro.sensors import FingerContactEstimator
        self.primitive_contact_estimator=FingerContactEstimator()
        self.nav.primitive_target_exclusion=None
        self.nav.held_envelopes_enabled=bool(self.config['held_envelopes_enabled'])
        from mobilerua.perception.b1k.payload import ContactEnvelopeEstimator, ContactWorldFilter
        self.nav.held_envelope_estimator=(ContactEnvelopeEstimator(self.nav)
            if self.nav.held_envelopes_enabled else None)
        self.nav.collision_snapshot_filter=(ContactWorldFilter()
            if self.nav.held_envelopes_enabled else None)
        if self.config.get('motion_backend')=='curobo':
            from mobilerua.planning.b1k.height import NativeHeightPlanner
            self.torso_gate.planner=NativeHeightPlanner(self.kin,self.nav)
            self.torso_gate.checker=self.nav.checker

    def request(self,obs,event,details=None):
        return dict(action='wait',steps=1,reason='primitive agent owns decisions')

    def curobo_arm_target(self,obs,command,target):
        if getattr(self,'config',{}).get('curobo_trust_native',False):
            return super().curobo_arm_target(obs,command,target)
        self.primitive_contact_retreat=(command.get('primitive_contact_retreat_subphase')==command['subphase'])
        try:return super().curobo_arm_target(obs,command,target)
        except RuntimeError as original:
            client=self.nav.curobo_client;client.sync(self.nav)
            initial=client.call('check',proprio=obs['proprio'].tolist(),poses=[self.nav.pose.tolist()])
            from mobilerua.manipulation.b1k.recovery import contact_escape
            recovered,reason=contact_escape(self,obs,command,target,initial)
            if recovered is None:
                raise RuntimeError(str(original)+'; initial_native_check='+str(initial)
                    +'; arm_escape='+reason) from original
            command.update(curobo_trajectory=recovered['trajectory'],curobo_index=0,
                curobo_subphase=command['subphase'],primitive_contact_retreat_subphase=command['subphase'])
            # This is a replacement trajectory, not a continuation of the
            # previous segment's clock/cursor.
            for key in ('curobo_cursor','curobo_clock_step','curobo_trajectory_done'):
                command.pop(key,None)
            self.primitive_contact_retreat=True
            append(self.directory/'events.jsonl',dict(step=self.t,event='native_arm_contact_retreat',
                arm=command['arm'],report=recovered))
            return super().curobo_arm_target(obs,command,target)

    def _height_command_gate(self,obs,command):
        # A cell must receive an explicit prerequisite failure rather than
        # silently replacing its reach with a torso preparation and idle wait.
        gate=getattr(self,'torso_gate',None)
        if gate is None or not gate.enabled:return False
        if command.get('action')=='reach' and not self.config.get('curobo_trust_native',False):
            point=self.target_point(obs,command)
            if float(point[2])<=.30 and not gate.at_minimum(obs['proprio']):
                raise ValueError("Floor motion requires an explicit height adjustment after navigation, then a new observation")
        gate.floor_intent=False
        return False

    def finish(self,event='arrived',details=None):
        # A local failure ends this primitive, never the episode or decision access.
        self.primitive_event_serial=getattr(self,'primitive_event_serial',0)+1
        self.primitive_event=(event,details)
        if hasattr(self,'primitive_events'):
            self.primitive_events.append((self.primitive_event_serial,event,details))
        from mobilerua.envs.b1k.control.policy import failed_event
        if failed_event(event):self.last_error=details
        if getattr(self,'phase',None) in ('navigation','turn'):
            self.nav.command=None;self.nav.event=event
        self.current=None;self.phase=event;self.last_event_details=details
        append(self.directory/'events.jsonl',dict(step=self.t,event=event,details=details,source='primitive'))

    def retreat_action(self,obs,action,job):
        import numpy as np
        try:
            planner=self.nav.curobo_navigation
            velocity=planner._execute(self.nav,np.asarray(job['recovery_goal']),collision_cost_only=True)
            action[:3]=np.r_[velocity[:2]/.75,velocity[2]]
            action=self.apply_navigation_body(obs,action)
            return self.bounded_action(obs,action,collision_cost_only=True)
        except Exception as error:
            job['recovery_error']=str(error)
            action=self.hold(obs);action[:3]=0.
            return action

    def act(self,obs):
        context=getattr(self,'_simulation_context',None)
        step=context[0] if context is not None else getattr(self,'t',0)+1
        self.roboharness.update(obs,step)
        if 'gripper_holding' not in obs:
            # Standalone policy probes have no simulator bridge.
            from mobilerua.robots.r1_pro.sensors import FingerContactEstimator, binary_contact_intents
            estimator=getattr(self,'primitive_contact_estimator',None)
            if estimator is None:self.primitive_contact_estimator=estimator=FingerContactEstimator()
            commands=binary_contact_intents([self.grips['left'],self.grips['right']])
            for index,arm in enumerate(('left','right')):
                if arm in getattr(self,'primitive_frozen_grippers',{}):commands[index]=1.
            holding=estimator.update(obs['proprio'],commands,step,
                maximum_gap_steps=getattr(self,'decision_period_steps',1))
            self.primitive_holding_flags=holding.copy()
            obs=dict(obs,gripper_holding=holding)
        action=super().act(obs)
        if not self.roboharness.initializer.ready():
            action=self.roboharness.initializer.step(self.roboharness)
            self.roboharness.adopt_targets()
            if self.primitive_runtime is None:
                from mobilerua.runtime.b1k.primitives import AgentRuntime
                self.primitive_runtime=AgentRuntime(self)
            self.primitive_runtime.update(obs)
            self.primitive_runtime.publish('initializing_home')
            return action
        self.roboharness.set_episode_initialized(True)
        runtime=self.primitive_runtime
        if runtime is not None and runtime.active:
            previous_epoch=runtime.active.get('map_epoch',getattr(self.nav,'map_epoch',0))
            coordinate_motion=(runtime.active['name'] in ('move_to','move_delta','move_waypoints','home','set_joint_state',
                'navigate_to','navigate_arrow','navigate_waypoints','retreat') or runtime.active['args'].get('contact') is not None)
            if coordinate_motion and not runtime.active.get('replay_navigation') and previous_epoch!=getattr(self.nav,'map_epoch',0):
                runtime.finish_active(obs,dict(ok=False,reached=False,status='localization_unavailable',
                    reason='coordinate_frame_reset; obtain a fresh observation',
                    command_map_epoch=previous_epoch,map_epoch=self.nav.map_epoch,
                    steps_used=self.t-runtime.active['start_step']))
                action=self.hold(obs);action[:3]=0.
        if (runtime is not None and runtime.active and runtime.active['name']=='retreat'
                and not runtime.active.get('replay_navigation')):
            action=self.retreat_action(obs,action,runtime.active)
        if (runtime is not None and runtime.active and runtime.active['name']=='move_waypoints'
                and not runtime.active.get('accepted_trajectory')
                and self.phase=='action_chunk' and self.current is not None):
            from mobilerua.manipulation.b1k.action_chunk import chunk_action
            action=chunk_action(self,obs,action,runtime.active)
        if self.primitive_runtime is None:
            from mobilerua.runtime.b1k.primitives import AgentRuntime
            self.primitive_runtime=AgentRuntime(self)
        return self.primitive_runtime.tick(obs,action)

    def finalize(self,obs):
        if self.primitive_runtime is not None:self.primitive_runtime.close()
        self.finalizing=True
