"""Public-FK upright permission for visual SLAM and persistent map updates."""
import numpy as np


class TorsoSLAMGate:
    """Height, waist yaw and individual joint angles do not define upright.

    The upper torso's local +Z must be within 25 degrees of public base +Z.
    Both controller and independent tracking evaluate their own captured joints.
    """
    def __init__(self, kinematics, *, maximum_tilt_degrees=25.):
        self.kinematics = kinematics
        self.maximum_tilt_degrees = float(maximum_tilt_degrees)
        self.last_step = None
        self.report = dict(allowed=False, reason='torso_observation_unavailable')

    def sample(self, joints, velocities, step):
        joints = np.asarray(joints, float)
        step = int(step)
        if self.last_step is not None and step < self.last_step:
            raise ValueError('Torso samples must be chronological')
        valid = joints.shape == (4,) and np.isfinite(joints).all()
        tilt = None
        if valid:
            torso = self.kinematics.fk('torso_link4',
                dict(zip(self.kinematics.TRUNK_JOINTS,joints)))
            up = np.asarray(torso,float)[:3,2]
            if np.isfinite(up).all() and np.linalg.norm(up)>0:
                tilt = float(np.degrees(np.arccos(np.clip(up[2]/np.linalg.norm(up),-1.,1.))))
        allowed = tilt is not None and tilt <= self.maximum_tilt_degrees+1e-9
        self.last_step = step
        self.report = dict(allowed=bool(allowed), reason=('torso_upright' if allowed else
            'torso_tilt_exceeds_limit' if tilt is not None else 'invalid_torso_observation'),
            tilt_degrees=tilt,maximum_tilt_degrees=self.maximum_tilt_degrees,
            source='public_URDF_FK_torso_link4_up_axis')
        return self.report

    def update(self, proprio, step):
        q = np.asarray(proprio)
        return self.sample(q[57:61], q[61:65], step)
