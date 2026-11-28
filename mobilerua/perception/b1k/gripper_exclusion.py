"""R1Pro gripper geometry and captured state binding."""
import numpy as np
_EEF_OFFSET = np.array([0., 0., -.06])

def centers_from_gripper_transforms(transforms):
    """Match URDFKinematics.eef_fk's public generated end-link offset."""
    return np.asarray([t[:3, 3] + t[:3, :3] @ _EEF_OFFSET
                       for t in transforms], dtype=float)


def gripper_centers_base(kin, proprio):
    q = np.asarray(proprio, float)
    qm = kin._qmap(q[57:61], q[3:11], 'left')
    qm.update(kin._qmap(q[57:61], q[30:38], 'right'))
    links = ['left_gripper_link', 'right_gripper_link']
    transforms = (kin.fk_many(links, qm) if hasattr(kin, 'fk_many')
                  else [kin.fk(link, qm) for link in links])
    return centers_from_gripper_transforms(transforms)
