"""Public R1Pro half-height Home goals and measured Home progress.

Goals are executed by native planning, never by assigning simulator state.
The user-approved inward Home records its measured clearance without a fixed
30 cm comfort radius. Native self-collision pairs remain unchanged.
"""
from collections import deque
import numpy as np

from mobilerua.robots.r1_pro.kinematics import URDFKinematics

HOME_ARMS = {
    # Offline native cuRobo IK selected this joint pose with the former distal
    # TCP another 10 cm inward. A new default TCP only changes its reported
    # coordinates, not these previously accepted Home joint goals.
    'left': (1.2508535385131836, 0.08042991906404495, -0.26143088936805725, -1.707337737083435, -0.724998950958252, -0.7474698424339294, 1.445469856262207, 0.),
    'right': (1.2508535385131836, -0.08042991906404495, 0.26143088936805725, -1.707337737083435, 0.724998950958252, -0.7474698424339294, -1.445469856262207, 0.),
}
# Upright public-URDF family [s,-2s,-s,yaw]. This s reaches the exact midpoint
# between torso_link4 heights at s=0 and s=1.3 (0.8858945900186057 m).
# The offline geometry check recomputes that midpoint from the checked-in URDF.
TRAVEL_TRUNK = (.8844055875160683, -1.7688111750321367, -.8844055875160683, 0.)
# The user approved another 10 cm inward travel and its measured clearance.
# This is audit metadata, never a native collision override.
HOME_CLEARANCE_M = None
POSTURE_ID = 'public_r1pro_half_height_coronal_inward_home_v4'
# Match the existing native posture completion tolerance; no new rejection gate.
POSTURE_TOLERANCE = .045


def home_arm_targets(arm='both'):
    if arm not in ('left','right','both'):raise ValueError('Invalid home arm')
    selected=('left','right') if arm=='both' else (arm,)
    return {a:list(HOME_ARMS[a]) for a in selected}


def rest_posture_command(arm='both', *, native=True, torso_yaw=0.):
    """Home reaches half height with symmetric coronal TCPs and rearward elbows.

    Fingers are deliberately absent. The controller retains their current
    measured hold or explicit OPEN/CLOSE command through the native trajectory.
    """
    arms=home_arm_targets(arm)
    if not np.isfinite(torso_yaw):raise ValueError('Expected finite torso yaw')
    trunk=[*TRAVEL_TRUNK[:3],float(torso_yaw)]
    command=dict(action='posture',primitive_name='home',rest_posture_id=POSTURE_ID,**arms)
    if arm=='both':command['trunk']=trunk
    if native:
        targets={n:v for a,values in arms.items() for n,v in zip(URDFKinematics.ARM_JOINTS[a],values)}
        # Torso yaw is a native locked joint. Do not send an old observation's
        # yaw as a joint goal: planning starts several simulation ticks later.
        if arm=='both':targets.update(zip(URDFKinematics.TRUNK_JOINTS[:3],trunk[:3]))
        command['native_joint_targets']=targets
        if arm!='both':command['native_named_joints']=True
    return command


def at_rest_posture(proprio, arm='both'):
    targets=home_arm_targets(arm)
    q=np.asarray(proprio,float)
    if q.shape!=(65,) or not np.isfinite(q).all():raise ValueError('Expected finite proprio[65]')
    errors=[np.max(abs((q[3:11] if a=='left' else q[30:38])-targets[a])) for a in targets]
    if arm=='both':errors.append(np.max(abs(q[57:60]-TRAVEL_TRUNK[:3])))
    return bool(max(errors)<POSTURE_TOLERANCE)


def at_travel_posture(proprio):
    return at_rest_posture(proprio,'both')


def begin_home(policy, obs, arm='both'):
    """One Home implementation shared by scene initialization and robo.home()."""
    q=np.asarray(obs['proprio'],float)
    progress=HomeProgress(q,policy.t,arm,
        sample_gap=getattr(policy,'decision_period_steps',5))
    native=(policy.config.get('curobo_trust_native',False)
        or getattr(policy.nav,'motion_backend',None)=='curobo')
    policy.set_command(obs,rest_posture_command(arm,native=native,torso_yaw=float(q[60])))
    return progress


class HomeProgress:
    """Detect <5 mrad joint range over 50 actual simulation steps.

    Only joints targeted by Home count. Chassis drift, locked waist yaw,
    fingers, repeated polls and time spent waiting for a model cannot reset or
    advance this window. A gap in public samples starts a new window.
    """
    WINDOW_STEPS = 50
    CHANGE_RAD = .005

    def __init__(self, proprio, step, arm='both', *, sample_gap=5):
        if arm not in ('left', 'right', 'both'):raise ValueError('Invalid home arm')
        indices=[]
        if arm=='both':indices.extend(range(57,60))
        if arm in ('left','both'):indices.extend(range(3,11))
        if arm in ('right','both'):indices.extend(range(30,38))
        self.indices=np.asarray(indices,int)
        self.sample_gap=max(1,int(sample_gap))
        self.samples=deque([(int(step),self._read(proprio))])
        self.report=None

    def _read(self, proprio):
        q=np.asarray(proprio,float)
        if q.shape!=(65,) or not np.isfinite(q).all():raise ValueError('Expected finite proprio[65]')
        return q[self.indices].copy()

    def update(self, proprio, step):
        step=int(step);q=self._read(proprio);last=self.samples[-1][0]
        if step==last:return False
        if step<last or step-last>self.sample_gap:
            self.samples.clear();self.samples.append((step,q));self.report=None
            return False
        self.samples.append((step,q))
        while len(self.samples)>1 and self.samples[1][0]<=step-self.WINDOW_STEPS:
            self.samples.popleft()
        span=step-self.samples[0][0]
        change=float(np.ptp(np.stack([v for _,v in self.samples]),axis=0).max())
        stalled=span>=self.WINDOW_STEPS and change<self.CHANGE_RAD
        self.report=dict(window_steps=self.WINDOW_STEPS,observed_steps=span,
            threshold_rad=self.CHANGE_RAD,max_joint_range_rad=change,
            target_joint_indices=self.indices.tolist(),stalled=stalled)
        return stalled
