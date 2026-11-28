"""Public-URDF single-arm FK in the mount frame before joint 1 rotates."""
import numpy as np
from scipy.spatial.transform import Rotation

from mobilerua.envs.b1k.profile import TCP_OFFSET_EEF_M


def mount_transform(kin, arm, trunk):
    joint = kin.joints[kin.ARM_JOINTS[arm][0]]
    return kin.fk(joint.parent, dict(zip(kin.TRUNK_JOINTS, trunk))) @ joint.origin


def chain_and_tool(kin, arm):
    first = kin.joints[kin.ARM_JOINTS[arm][0]]
    chain = []
    link = kin.GRIPPER_LINK[arm]
    while link != first.parent:
        joint = kin.parent_joint[link]
        chain.append(joint)
        link = joint.parent
    chain.reverse()
    gripper = kin.fk(kin.GRIPPER_LINK[arm], {})
    eef = kin.eef_fk(arm, np.zeros(4), np.zeros(8))
    tcp = eef[:3, 3] + eef[:3, 2] * TCP_OFFSET_EEF_M
    tool = gripper[:3, :3].T @ (tcp - gripper[:3, 3])
    return chain, tool


def tcp_samples(kin, arm, configurations):
    """Return exact FK samples; other arm/base/torso never enter the samples."""
    q = np.asarray(configurations, float)
    if q.ndim != 2 or q.shape[1] != 7 or not np.isfinite(q).all():
        raise ValueError('Expected finite single-arm configurations [N,7]')
    names = kin.ARM_JOINTS[arm]
    chain, tool = chain_and_tool(kin, arm)
    position = np.zeros((len(q), 3))
    rotation = np.broadcast_to(np.eye(3), (len(q), 3, 3)).copy()
    for index, joint in enumerate(chain):
        if index:
            position += np.einsum('nij,j->ni', rotation, joint.origin[:3, 3])
            rotation = rotation @ joint.origin[:3, :3]
        if joint.kind in ('revolute', 'continuous'):
            angle = q[:, names.index(joint.name)] if names.index(joint.name)<7 else np.zeros(len(q))
            axis = joint.axis / np.linalg.norm(joint.axis)
            rotation = rotation @ Rotation.from_rotvec(angle[:, None] * axis).as_matrix()
        elif joint.kind != 'fixed':
            raise ValueError('Unsupported R1Pro arm joint: ' + joint.name)
    return position + np.einsum('nij,j->ni', rotation, tool)


def length_bound(kin, arm):
    chain, tool = chain_and_tool(kin, arm)
    return sum(float(np.linalg.norm(j.origin[:3, 3])) for j in chain[1:]) + float(np.linalg.norm(tool))
