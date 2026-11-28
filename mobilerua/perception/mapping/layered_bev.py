"""B1K public65 joint binding for shared height-circle geometry."""
import numpy as np
from mobilerua.perception.mapping.common.layered_bev import GeometryHeightCircles

class BodyHeightCircles(GeometryHeightCircles):
    def update(self, proprio):
        q = np.asarray(proprio, float)
        if q.shape != (65,) or not np.isfinite(q).all():
            raise ValueError('Body profile requires finite public65 proprioception')
        key = q[np.r_[3:11, 26:28, 30:38, 53:55, 57:61]].tobytes()
        qm = self.kin._qmap(q[57:61], q[3:11], 'left')
        qm.update(self.kin._qmap(q[57:61], q[30:38], 'right'))
        for arm, sl in [('left', slice(26,28)), ('right', slice(53,55))]:
            qm.update(zip([arm+'_gripper_finger_joint1', arm+'_gripper_finger_joint2'], q[sl]))
        return GeometryHeightCircles.update(self, qm, posture_key=key)
