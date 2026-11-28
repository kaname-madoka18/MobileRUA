"""Robot-neutral DLS IK and waypoint playback, following PyRUA-Lean's approach.

Adapted from PyRUA-Lean fdf6e87, robodojo_kinematics.py (Apache-2.0).
Robot FK/Jacobian/bounds are injected. No collision or environment model exists here.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class IKResult:
    q: np.ndarray
    position_error_m: float
    orientation_error_rad: float
    reached: bool


def solve(fk,jacobian,bounds,target,seed,*,iterations=150,position_tolerance=.002,
          orientation_tolerance=math.radians(1.),rotation_weight=.2):
    bounds=np.asarray(bounds,float);target=np.asarray(target,float);q=np.asarray(seed,float).copy()
    if bounds.shape!=(len(q),2)or target.shape!=(4,4)or not all(
            np.isfinite(v).all()for v in (bounds,target,q))or np.any(bounds[:,0]>=bounds[:,1]):
        raise ValueError('Invalid IK bounds, seed or target')
    q=np.clip(q,bounds[:,0],bounds[:,1])  # bounded numerical seed, not measured feedback
    for _ in range(iterations):
        pose=fk(q);dp=target[:3,3]-pose[:3,3]
        dr=Rotation.from_matrix(target[:3,:3]@pose[:3,:3].T).as_rotvec()
        if np.linalg.norm(dp)<position_tolerance*.25 and np.linalg.norm(dr)<orientation_tolerance*.25:break
        jac=np.asarray(jacobian(q),float).copy();jac[3:]*=rotation_weight
        error=np.r_[dp,rotation_weight*dr]
        step=jac.T@np.linalg.solve(jac@jac.T+.02**2*np.eye(6),error)
        length=np.linalg.norm(step)
        if length>.25:step*=.25/length
        q=np.clip(q+step,bounds[:,0],bounds[:,1])
    pose=fk(q);position=float(np.linalg.norm(target[:3,3]-pose[:3,3]))
    angle=float(Rotation.from_matrix(target[:3,:3]@pose[:3,:3].T).magnitude())
    return IKResult(q,position,angle,position<=position_tolerance and angle<=orientation_tolerance)


def best_solution(fk,jacobian,bounds,target,current,extra_seeds=()):
    current=np.asarray(current,float)
    seeds=[current,*[np.asarray(s,float)for s in extra_seeds]]
    rng=np.random.default_rng(0)
    seeds.extend(current+rng.normal(0.,.6,len(current))for _ in range(6))
    results=[solve(fk,jacobian,bounds,target,seed)for seed in seeds]
    good=[r for r in results if r.reached]
    if good:return min(good,key=lambda r:float(np.linalg.norm(r.q-current)))
    return min(results,key=lambda r:r.position_error_m+.2*r.orientation_error_rad)


def line_path(fk,jacobian,bounds,target,current,*,step_m=.02,step_rad=math.radians(8.)):
    current=np.asarray(current,float);start=fk(current)
    delta=Rotation.from_matrix(start[:3,:3].T@target[:3,:3]).as_rotvec()
    count=max(1,math.ceil(np.linalg.norm(target[:3,3]-start[:3,3])/step_m),
              math.ceil(np.linalg.norm(delta)/step_rad))
    waypoints=[current.copy()]
    for i in range(1,count+1):
        fraction=i/count;way=np.eye(4)
        way[:3,3]=start[:3,3]+fraction*(target[:3,3]-start[:3,3])
        way[:3,:3]=start[:3,:3]@Rotation.from_rotvec(fraction*delta).as_matrix()
        result=solve(fk,jacobian,bounds,way,waypoints[-1])
        if not result.reached:return [],'Cartesian line leaves the reachable workspace'
        if np.max(np.abs(result.q-waypoints[-1]))>.6:return [],'Cartesian line crosses an IK branch discontinuity'
        waypoints.append(result.q)
    return waypoints,None


def sample_waypoints(waypoints,*,dt=.05,velocity=.8,acceleration=2.):
    """Rest-to-rest quintic segments at the explicitly supplied control frequency."""
    waypoints=np.asarray(waypoints,float)
    if waypoints.ndim!=2 or not len(waypoints)or not np.isfinite(waypoints).all():
        raise ValueError('Expected finite joint waypoints')
    if not np.isfinite([dt,velocity,acceleration]).all()or min(dt,velocity,acceleration)<=0:
        raise ValueError('Invalid trajectory timing')
    samples=[waypoints[0].copy()]
    for a,b in zip(waypoints,waypoints[1:]):
        distance=float(np.max(np.abs(b-a)))
        duration=max(dt,1.875*distance/velocity,math.sqrt(5.774*distance/acceleration))
        count=max(1,math.ceil(duration/dt))
        for i in range(1,count+1):
            t=i/count;s=t**3*(10+t*(-15+6*t))
            samples.append(b.copy()if i==count else a+(b-a)*s)
    return np.asarray(samples)
