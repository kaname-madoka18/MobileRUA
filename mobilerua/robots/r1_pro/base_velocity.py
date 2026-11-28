"""Explicit, archived choice of permitted base yaw-rate observation; no poses."""
import numpy as np


def select_base_yaw_rate(proprio, angular_velocity, source):
    raw=np.asarray(proprio)
    angular=np.asarray(angular_velocity,float)
    if raw.shape!=(65,) or not np.isfinite(raw).all():
        raise ValueError('Expected finite standard proprio[65]')
    if angular.shape!=(3,) or not np.isfinite(angular).all():
        raise ValueError('Expected finite public rigid-body angular velocity[3]')
    if source not in ('base_qvel','body_angular_velocity','physics_interval_angular_velocity'):
        raise ValueError('Unsupported base yaw-rate source')
    corrected=raw.copy()
    if source!='base_qvel':corrected[2]=angular[2]
    evidence=dict(source=source,raw_proprio=raw.tolist(),body_angular_velocity=angular.tolist(),
        raw_base_qvel=raw[:3].tolist(),effective_base_velocity=corrected[:3].tolist(),
        yaw_rate_disagreement_rad_s=float(raw[2]-angular[2]),
        physical_state_advanced=False,world_pose_read=False,
        planar_assumption='SE2 upright base; rigid-body vertical angular velocity is yaw rate',
        translation_source='standard body-frame base_qvel[:2]')
    return corrected,evidence


class PhysicsAngularInterval:
    """Read-only angular samples for exactly one existing native action interval."""
    def __init__(self,expected_dt):
        if not np.isfinite(expected_dt) or abs(expected_dt-1/30)>1e-8:
            raise ValueError('Navigation integration requires the actual 1/30 control period')
        self.expected_dt=float(expected_dt);self.reset()

    def reset(self):self.active=False;self.samples=[];self.last=None

    def begin(self):
        if self.active:raise ValueError('Nested physical velocity interval')
        self.samples=[];self.active=True

    def sample(self,angular,dt):
        if not self.active:return
        angular=np.asarray(angular,float)
        if angular.shape!=(3,) or not np.isfinite(angular).all() or not np.isfinite(dt) or dt<=0:
            raise ValueError('Invalid physical velocity sample')
        self.samples.append(dict(angular_velocity=angular.tolist(),dt_seconds=float(dt)))

    def end(self):
        self.active=False;duration=sum(x['dt_seconds'] for x in self.samples)
        self.last=dict(samples=list(self.samples),duration_seconds=duration,
            expected_control_seconds=self.expected_dt,physical_steps_added=0,
            source='public rigid-body angular velocity at every native post-physics substep')
        return self.last

    def measurement(self):
        if self.last is None:raise ValueError('No physical action velocity interval available')
        if not self.last['samples'] or abs(self.last['duration_seconds']-self.expected_dt)>1e-7:
            raise ValueError('Incomplete physical velocity interval; no endpoint fallback')
        average=sum(np.array(s['angular_velocity'])*s['dt_seconds'] for s in self.last['samples'])/self.expected_dt
        return average,dict(self.last,average_angular_velocity=average.tolist(),
            endpoint_angular_velocity=self.last['samples'][-1]['angular_velocity'])


def native_base_joint_state(robot):
    """Read public virtual-base joints and the SDK position-difference estimate."""
    from omnigibson.utils.usd_utils import ControllableObjectViewAPI
    from omnigibson.utils.backend_utils import _compute_backend as backend
    indices=robot.base_idx
    if hasattr(indices,'detach'):indices=indices.detach().cpu().numpy()
    indices=np.asarray(indices,int)
    positions=robot.get_joint_positions()
    if hasattr(positions,'detach'):positions=positions.detach().cpu().numpy()
    estimates=backend.to_torch(ControllableObjectViewAPI.get_joint_velocities(
        robot.prim_path,estimate=True)).detach().cpu().numpy()
    return np.asarray(positions)[indices].copy(),estimates[indices].copy()


class ControlIntervalBaseVelocity:
    """Body SE(2) velocity from measured displacement and actual elapsed steps.

    Virtual-base XYZ and intrinsic XYZ angles are public joint observations.
    Their planar x/y/rz displacement is expressed in the starting body frame.
    No world pose, state write, speed clipping, or zero-velocity assumption is
    involved. The first sample retains the SDK's last-substep difference;
    subsequent samples use exactly the observed 30 Hz control interval.
    """
    def __init__(self):self.reset()

    def reset(self):self.previous=self.velocity=self.evidence=None

    def observe(self,positions,step,native_estimates):
        q=np.asarray(positions,float);native=np.asarray(native_estimates,float)
        if q.shape!=(6,) or native.shape!=(6,) or not np.isfinite(q).all() or not np.isfinite(native).all():
            raise ValueError('Expected six finite public base joint positions and native estimates')
        if int(step)!=step:raise ValueError('Expected an integer executed control step')
        step=int(step);old=self.previous
        clock_reset=old is not None and step<old['step']
        if clock_reset:self.reset();old=None
        if old is not None and step==old['step']:
            return self.velocity.copy(),dict(self.evidence,repeated_observation=True)
        if old is None:
            c,s=np.cos(q[5]),np.sin(q[5])
            velocity=np.array([c*native[0]+s*native[1],-s*native[0]+c*native[1],native[5]])
            duration=None
        else:
            duration=(step-old['step'])/30.
            delta=q[:2]-old['positions'][:2]
            yaw=old['positions'][5];c,s=np.cos(yaw),np.sin(yaw)
            body_delta=np.array([c*delta[0]+s*delta[1],-s*delta[0]+c*delta[1]])
            angle=np.arctan2(np.sin(q[5]-yaw),np.cos(q[5]-yaw))
            # Stable SE(2) logarithm, including small angles and yaw wrapping.
            a=np.sinc(angle/np.pi);b=.5*angle*np.sinc(angle/(2*np.pi))**2
            linear=np.array([[a,b],[-b,a]])@body_delta/(a*a+b*b)/duration
            velocity=np.r_[linear,angle/duration]
        evidence=dict(source='control_interval_position_difference',
            duration_seconds=duration,start_step=None if old is None else old['step'],end_step=step,
            previous_positions=None if old is None else old['positions'].tolist(),
            current_positions=q.tolist(),native_position_difference=native.tolist(),
            initial_no_interval=old is None,
            initial_fallback='native_position_difference' if old is None else None,
            repeated_observation=False,clock_reset=clock_reset,physical_steps_added=0,
            world_pose_read=False,values_clipped=False)
        self.previous=dict(step=step,positions=q.copy());self.velocity=velocity;self.evidence=evidence
        return velocity.copy(),dict(evidence)


def select_base_interval_velocity(proprio,velocity,interval):
    """Supply the same measured base velocity to localization and planning."""
    raw=np.asarray(proprio);velocity=np.asarray(velocity,float)
    if raw.shape!=(65,) or not np.isfinite(raw).all():raise ValueError('Expected finite standard proprio[65]')
    if velocity.shape!=(3,) or not np.isfinite(velocity).all():raise ValueError('Expected finite body velocity[3]')
    out=raw.copy();out[:3]=velocity
    return out,dict(source='control_interval_position_difference',
        raw_base_qvel=raw[:3].tolist(),effective_base_velocity=out[:3].tolist(),
        control_interval=interval,physical_state_advanced=False,world_pose_read=False,
        positions_unchanged=True,values_clipped=False)
