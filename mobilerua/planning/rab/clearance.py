"""Read-only alternative joint poses from public geometry, never an implicit motion."""
import numpy as np
from scipy.spatial.transform import Rotation
from mobilerua.manipulation.rab.kinematic_trajectory import solve
from mobilerua.robots.agibot_g1.model import TCP
from mobilerua.planning.rab.joints import sample_joints
from mobilerua.manipulation.rab.trajectory import measured_hold


def joint_alternatives(session,goal,plan):
    model=session.model;names=plan['joint_names'];arm=goal['arm']
    measured=dict(session.observation['joints'],**measured_hold(session))
    current=np.array([measured[n] for n in names])
    bounds=np.array([session.state['contract']['joint_limits'][n] for n in names])
    fixed=model.tree.fk(TCP[arm],measured)[:3,:3]
    free=goal.get('orientation')=='free'
    def fk(q):
        pose=model.tree.fk(TCP[arm],dict(measured,**dict(zip(names,q))))
        if free:pose[:3,:3]=fixed
        return pose
    def jac(q):
        value=model.tree.jacobian(TCP[arm],dict(measured,**dict(zip(names,q))),names)
        if free:value[3:]=0.
        return value
    target=fk(current).copy();target[:3,3]=goal['target']
    if not free and goal.get('quaternion') is not None:
        target[:3,:3]=Rotation.from_quat(goal['quaternion'],scalar_first=True).as_matrix()
    rng=np.random.default_rng(0)
    seeds=[np.asarray(plan['trajectory'][-1]),current,
           *[current+rng.normal(0.,.6,len(current)) for _ in range(6)]]
    result=[]
    for seed in seeds:
        solution=solve(fk,jac,bounds,target,seed)
        if not solution.reached:continue
        if any(np.allclose(solution.q,list(row['joint_targets'].values()),atol=1e-5) for row in result):continue
        positions=sample_joints([current,solution.q],names,goal.get('speed_scale',1.),
            model.calibration.get('joint_velocity_limits',{})).tolist()
        if model.self_collision.path(measured,names,positions) is not None:continue
        if model.body_collision_diagnostic.path(measured,names,positions) is not None:continue
        result.append(dict(joint_targets=dict(zip(names,solution.q.tolist())),
            estimated_sim_seconds=(len(positions)-1)*.05,actual_steps=0,
            requires_explicit_joint_motion=True,
            guidance='Preview these targets with preview_joints(diagnose_body=True); if current RGB shows clearance, explicitly choose set_joint_positions. This is a joint path, not a replacement for a requested Cartesian line.'))
        if len(result)==2:break
    return result
