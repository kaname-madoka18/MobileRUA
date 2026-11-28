"""Robot-neutral helpers with lazy compatibility exports for benchmark bindings."""
import numpy as np
import xml.etree.ElementTree as ET

def add_fixed(root, name, parent, xyz, rpy):
    ET.SubElement(root, 'link', name=name)
    j = ET.SubElement(root, 'joint', name=name+'_joint', type='fixed')
    ET.SubElement(j, 'parent', link=parent)
    ET.SubElement(j, 'child', link=name)
    ET.SubElement(j, 'origin', xyz=xyz, rpy=rpy)


def active_trajectory(positions,joint_names,active_names,success,*,locked_values=None):
    """Select one successful seed and named DOFs from a V2 full-DOF plan."""
    p=np.asarray(positions)
    successes=np.asarray(success,bool).reshape(1,-1)
    valid=np.flatnonzero(successes[0])
    if not len(valid):raise ValueError('cuRobo returned no successful trajectory seed')
    seed=int(valid[0])
    if p.ndim==4:
        if p.shape[0]!=1:raise ValueError('Expected one planning problem')
        p=p[0,seed]
    elif p.ndim==3:p=p[0]
    elif p.ndim!=2:raise ValueError('Unexpected cuRobo trajectory shape: '+str(p.shape))
    if len(joint_names)!=p.shape[-1] or len(set(joint_names))!=len(joint_names):
        raise ValueError('cuRobo trajectory joint names do not match its DOFs')
    locked_values={} if locked_values is None else locked_values
    columns=[]
    for name in active_names:
        if name in joint_names:columns.append(p[:,joint_names.index(name)])
        elif name in locked_values:columns.append(np.full(len(p),locked_values[name],dtype=p.dtype))
        else:raise ValueError('Missing native trajectory joint: '+name)
    p=np.column_stack(columns)
    if not len(p) or not np.isfinite(p).all():raise ValueError('Nonfinite or empty cuRobo trajectory')
    return p,seed


_COMPAT_EXPORTS = {'BASE_JOINTS': 'mobilerua.planning.b1k.curobo_robot', 'ARM_JOINTS': 'mobilerua.planning.b1k.curobo_robot', 'TRUNK_JOINTS': 'mobilerua.planning.b1k.curobo_robot', 'FINGER_JOINTS': 'mobilerua.planning.b1k.curobo_robot', 'ALL_JOINTS': 'mobilerua.planning.b1k.curobo_robot', 'BODY_JOINTS': 'mobilerua.planning.b1k.curobo_robot', 'MANIPULATION_JOINTS': 'mobilerua.planning.b1k.curobo_robot', 'MANIPULATION_ACTIVE_JOINTS': 'mobilerua.planning.b1k.curobo_robot', 'MANIPULATION_LOCKED_JOINTS': 'mobilerua.planning.b1k.curobo_robot', 'body_vector': 'mobilerua.planning.b1k.curobo_robot', 'with_body': 'mobilerua.planning.b1k.curobo_robot', 'navigation_posture': 'mobilerua.planning.b1k.curobo_robot', 'joint_values': 'mobilerua.planning.b1k.curobo_robot', 'joint_vector': 'mobilerua.planning.b1k.curobo_robot', 'joint_velocity_vector': 'mobilerua.planning.b1k.curobo_robot', 'prepare_robot': 'mobilerua.planning.b1k.curobo_robot', 'robot_config': 'mobilerua.planning.b1k.curobo_robot', 'arm_action_targets': 'mobilerua.planning.b1k.curobo_robot', 'annotations': 'mobilerua.planning.b1k.curobo_robot', 'copy': 'mobilerua.planning.b1k.curobo_robot', 'hashlib': 'mobilerua.planning.b1k.curobo_robot', 'json': 'mobilerua.planning.b1k.curobo_robot', 'Path': 'mobilerua.planning.b1k.curobo_robot', 'BASE_LINEAR_SPEED': 'mobilerua.planning.b1k.curobo_robot', 'BASE_YAW_RATE': 'mobilerua.planning.b1k.curobo_robot', 'yaml': 'mobilerua.planning.b1k.curobo_robot', 'URDFKinematics': 'mobilerua.planning.b1k.curobo_robot', 'PROTECTION_LINK': 'mobilerua.planning.b1k.curobo_robot', 'PROTECTION_PLANE_Z': 'mobilerua.planning.b1k.curobo_robot', 'chassis_center': 'mobilerua.planning.b1k.curobo_robot', 'protection_radius': 'mobilerua.planning.b1k.curobo_robot'}

def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)
