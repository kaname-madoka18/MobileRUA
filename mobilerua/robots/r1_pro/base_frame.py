"""Map/base transforms from planar localization and public passive base joints.

The public virtual chain rotates X, then Y, then Z (intrinsic XYZ).
Navigation still estimates x/y/yaw; z/roll/pitch are same-frame joint readings.
"""
import numpy as np


def observed_base_attitude(obs):
    value=(obs or {}).get('base_virtual_joint_positions')
    if value is None:return np.zeros(3)
    value=np.asarray(value,float)
    if value.shape!=(6,) or not np.isfinite(value).all():
        raise ValueError('Expected finite public virtual base joints [x,y,z,rx,ry,rz]')
    return value[[2,3,4]].copy()


def pose_matrix(pose, attitude=(0.,0.,0.)):
    pose=np.asarray(pose,float);attitude=np.asarray(attitude,float)
    if pose.shape!=(3,) or attitude.shape!=(3,) or not np.isfinite(np.r_[pose,attitude]).all():
        raise ValueError('Expected finite planar pose and base [z,roll,pitch]')
    z,roll,pitch=attitude;yaw=pose[2]
    cr,sr=np.cos(roll),np.sin(roll);cp,sp=np.cos(pitch),np.sin(pitch);cy,sy=np.cos(yaw),np.sin(yaw)
    rx=np.array([[1.,0.,0.],[0.,cr,-sr],[0.,sr,cr]])
    ry=np.array([[cp,0.,sp],[0.,1.,0.],[-sp,0.,cp]])
    rz=np.array([[cy,-sy,0.],[sy,cy,0.],[0.,0.,1.]])
    result=np.eye(4);result[:3,:3]=rx@ry@rz;result[:3,3]=[pose[0],pose[1],z]
    return result


def map_from_base(nav, obs=None, *, pose=None):
    if obs is None:obs=getattr(nav,'last_obs',None)
    return pose_matrix(nav.pose if pose is None else pose,observed_base_attitude(obs))


def planar_pose(transform, obs=None):
    """Extract navigation yaw without folding observed roll/pitch into it."""
    transform=np.asarray(transform,float)
    attitude=observed_base_attitude(obs)
    rotation=pose_matrix([0.,0.,0.],attitude)[:3,:3].T@transform[:3,:3]
    return np.array([transform[0,3],transform[1,3],np.arctan2(rotation[1,0],rotation[0,0])])


def locked_navigation_matrix(start, target, attitude=(0.,0.,0.)):
    """A planar heading goal with the native model's passive root held fixed."""
    current=pose_matrix(start,attitude)
    turn=pose_matrix([0.,0.,float(target[2])-float(start[2])])
    current[:3,:3]=turn[:3,:3]@current[:3,:3]
    current[:2,3]=np.asarray(target,float)[:2]
    return current
