"""G1 IK with public robot self-intersection filtering and unchanged clear paths."""
from copy import deepcopy
import time
import numpy as np
from scipy.spatial.transform import Rotation
from mobilerua.manipulation.rab.kinematic_trajectory import best_solution,line_path,solve
from mobilerua.planning.rab.self_collision import check_plan,SCOPE
from mobilerua.robots.agibot_g1.model import ARMS,TCP
from mobilerua.planning.rab.joints import BODY_JOINTS, targets_in_bounds, sample_joints, timing
from mobilerua.planning.rab.body import LIFT_JOINT, LIFT_TOLERANCE


class KinematicPlanner:
    def __init__(self,model,joint_limits,home=None):
        self.model=model;self.limits=joint_limits;self.home=home or {}

    def plan(self,observation,goal):
        began=time.monotonic();arm=goal.get('arm')
        if arm not in ARMS:raise ValueError('Expected G1 left/right arm')
        allow_body=goal.get('allow_body',False)
        if type(allow_body)is not bool:raise ValueError('allow_body must be a boolean')
        orientation=goal.get('orientation','current')
        if orientation not in ('current','free'):raise ValueError('Expected orientation=current/free')
        speed=timing(goal.get('speed_scale',1.))
        names=ARMS[arm]+(BODY_JOINTS if allow_body else ());measured=observation['joints']
        current=np.array([measured[n]for n in names],float)
        bounds=np.array([self.limits[n]for n in names],float)
        metadata=dict(planner_backend='g1_damped_least_squares',collision_checking=True,
            collision_scope=SCOPE,joint_names=list(names),dt=.05)
        if allow_body:
            metadata.update(joint_units={n:'m'if n==LIFT_JOINT else'rad'for n in names},
                joint_tolerances={n:LIFT_TOLERANCE if n==LIFT_JOINT else .04 for n in names})
            for i,n in enumerate(names):
                if n in BODY_JOINTS:
                    low,high=bounds[i];tolerance=metadata['joint_tolerances'][n]
                    if low-tolerance<=current[i]<=high+tolerance:
                        current[i]=np.clip(current[i],low,high)
        if not np.isfinite(current).all()or np.any(current<bounds[:,0])or np.any(current>bounds[:,1]):
            return dict(metadata,status='unreachable',reason='Measured planning joints outside executable bounds',
                failure_stage='input',compute_seconds=time.monotonic()-began)
        def qmap(q):return dict(measured,**dict(zip(names,q)))
        fixed_rotation=self.model.tree.fk(TCP[arm],measured)[:3,:3]
        def fk(q):
            pose=self.model.tree.fk(TCP[arm],qmap(q))
            if orientation=='free':pose[:3,:3]=fixed_rotation
            return pose
        def jac(q):
            value=self.model.tree.jacobian(TCP[arm],qmap(q),names)
            if orientation=='free':value[3:]=0.
            return value
        path=goal.get('path','auto')
        if path not in ('auto','line','joint'):raise ValueError('Expected auto/line/joint path')
        if 'joint_targets'in goal:
            targets=goal['joint_targets']
            if set(targets)!=set(names):raise ValueError('Joint goal must cover only the selected arm')
            target_q=np.array([targets[n]for n in names],float)
            if not np.isfinite(target_q).all()or np.any(target_q<bounds[:,0])or np.any(target_q>bounds[:,1]):
                raise ValueError('Joint goal outside executable bounds')
            waypoints=[current,target_q];taken='joint'
        else:
            target=fk(current).copy();xyz=np.asarray(goal['target'],float)
            if xyz.shape!=(3,)or not np.isfinite(xyz).all():raise ValueError('Expected finite target XYZ')
            target[:3,3]=xyz
            if orientation!='free'and goal.get('quaternion')is not None:
                target[:3,:3]=Rotation.from_quat(goal['quaternion'],scalar_first=True).as_matrix()
            extra=[[self.home[n]for n in names]]if all(n in self.home for n in names)else[]
            if goal.get('seed')is not None:
                seed=targets_in_bounds(goal['seed'],self.limits,names)
                extra.insert(0,[seed.get(n,measured[n])for n in names])
            result=best_solution(fk,jac,bounds,target,current,extra)
            if not result.reached:
                return dict(metadata,status='unreachable',reason='No bounded IK solution for requested pose',
                    failure_stage='inverse_kinematics',closest_joint_positions=result.q.tolist(),
                    position_error_m=result.position_error_m,orientation_error_rad=result.orientation_error_rad,
                    compute_seconds=time.monotonic()-began)
            waypoints=[];why=None
            if path in ('auto','line'):waypoints,why=line_path(fk,jac,bounds,target,current)
            if not waypoints:
                if path=='line':return dict(metadata,status='unreachable',reason=why,failure_stage='cartesian_path',
                    compute_seconds=time.monotonic()-began)
                waypoints=[current,result.q];taken='joint'
            else:taken='line'
        primary=dict(metadata,status='planned',path=taken,
            trajectory=sample_joints(waypoints,names,speed,
                self.model.calibration.get('joint_velocity_limits',{})).tolist(),compute_seconds=time.monotonic()-began)
        checked=check_plan(self.model,measured,primary)
        if checked['status']=='planned':return checked
        # Keep the exact original samples when clear. Retry only a colliding
        # endpoint plan, preserving explicit orientation and line constraints.
        if path!='line' and 'joint_targets'not in goal:
            rng=np.random.default_rng(0)
            seeds=[current,*extra,*[current+rng.normal(0.,.6,len(current))for _ in range(6)]]
            candidates=[solve(fk,jac,bounds,target,seed)for seed in seeds]
            for candidate in sorted((r for r in candidates if r.reached),key=lambda r:np.linalg.norm(r.q-current)):
                if taken=='joint' and np.allclose(candidate.q,waypoints[-1],atol=1e-10,rtol=0):continue
                alternate=dict(primary,path='joint',trajectory=sample_joints([current,candidate.q],names,speed,
                    self.model.calibration.get('joint_velocity_limits',{})).tolist())
                alternate=check_plan(self.model,measured,alternate)
                if alternate['status']=='planned':
                    alternate.update(self_collision_alternative=True,compute_seconds=time.monotonic()-began)
                    return alternate
        checked['compute_seconds']=time.monotonic()-began
        return checked

    def preview(self,observation,goals):
        if not goals:raise ValueError('Expected explicit preview goals')
        synthetic=deepcopy(observation);stages=[]
        for goal in goals:
            result=self.plan(synthetic,goal);stages.append(result)
            if result['status']!='planned':break
            synthetic['joints'].update(dict(zip(result['joint_names'],result['trajectory'][-1])))
        return dict(status='feasible'if len(stages)==len(goals)and all(x['status']=='planned'for x in stages)
            else'rejected',stages=stages,collision_checking=True,collision_scope=SCOPE,actual_steps=0)
