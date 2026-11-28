"""Run the public Home operation once per scene, with measured finite feedback."""
import numpy as np

from mobilerua.transport.b1k.files import write_json
from mobilerua.robots.r1_pro.rest_posture import at_rest_posture, begin_home


class StartupHome:
    MAX_STEPS = 600

    def __init__(self):
        self.state='pending';self.result=None;self.command=None
        self.progress=None;self.start_step=None

    @property
    def active(self):
        return self.state in ('pending','running')

    def report(self):
        return dict(state=self.state,primitive='home',args=dict(arm='both',max_steps=self.MAX_STEPS),
            start_step=self.start_step,result=self.result)

    @staticmethod
    def hold_measured(policy, obs):
        q=np.asarray(obs['proprio'],float)
        policy.queue=[];policy.current=None;policy.nav.command=None
        policy.trunk_target=q[57:61].copy()
        policy.arm_targets={'left':q[3:11].copy(),'right':q[30:38].copy()}
        policy.position_command=np.r_[q[57:61],q[3:11],q[30:38]].copy()
        policy.hold_initialized=True

    def start(self, policy, obs):
        self.hold_measured(policy,obs)
        self.state='running';self.start_step=policy.t
        gate=policy.torso_gate
        gate.state='initializing_home';gate.mode='half';gate.failure=None
        try:
            self.progress=begin_home(policy,obs)
            self.command=policy.current
        except (RuntimeError,ValueError,TimeoutError,OSError) as error:
            self.finish(policy,obs,False,'rejected',str(error))

    def observe(self, policy, obs):
        if self.state!='running':return
        if policy.current is not self.command:
            ok=policy.phase=='arrived' and at_rest_posture(obs['proprio'])
            self.finish(policy,obs,ok,'completed' if ok else policy.phase,
                None if ok else str(getattr(policy,'last_event_details',None)))
        elif self.progress.update(obs['proprio'],policy.t):
            self.finish(policy,obs,False,'home_stalled',
                'Home target joints changed less than 0.005 rad over 50 simulation steps')
        elif policy.t-self.start_step>=self.MAX_STEPS:
            self.finish(policy,obs,False,'interval','Home initialization simulation-step limit')

    def finish(self, policy, obs, ok, status, reason):
        self.result=dict(ok=ok,reached=ok,status=status,reason=reason,
            steps_used=policy.t-self.start_step)
        self.state='completed' if ok else 'failed'
        self.hold_measured(policy,obs)
        policy.phase='startup_home_completed' if ok else 'startup_home_failed'
        # A failed Home is recorded, while the agent retains recovery access.
        policy.torso_gate.state='ready' if ok else 'home_failed'
        policy.torso_gate.failure=reason
        write_json(policy.directory/'startup_home.json',self.report())
