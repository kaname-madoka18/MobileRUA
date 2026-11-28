"""Short arm escapes checked by native cuRobo, including the colliding start.

The ordinary planner requires a clear start. A nearby public-FK candidate is
useful only when its full path passes cuRobo's existing contact-retreat rule:
no new/deeper world contact, strict joint/self/floor/support constraints, and
less contact at the end. This never permits advancing into a grasp target.
"""
from mobilerua.envs.b1k.profile import TCP_OFFSET_EEF_M
from mobilerua.robots.r1_pro.base_frame import map_from_base, observed_base_attitude
import math
import numpy as np
from scipy.optimize import least_squares


def world_contact_only(check):
    d=check.get('diagnostics') or {}
    return (check.get('status')=='blocked'
        and d.get('world_collision_cost_max',0.)>0.
        and d.get('joint_bound_cost_max',math.inf)==0.
        and d.get('self_collision_cost_max',math.inf)==0.
        and d.get('support_margin_min_m',-math.inf)>=0.
        and bool(d.get('local_bounds_valid')) and all(d['local_bounds_valid'])
        and bool(d.get('upper_body_floor_clear')) and all(d['upper_body_floor_clear']))


def contact_escape(policy,obs,command,target,initial):
    """Return a small validated joint path, or a reason without issuing motion."""
    if not world_contact_only(initial):return None,'start is not exclusively in world contact'
    q=np.asarray(obs['proprio'],float);arm=command['arm']
    sl=slice(3,11) if arm=='left' else slice(30,38)
    fingers=q[26:28] if arm=='left' else q[53:55]
    def tool(aq):
        if command.get('fingertip'):return policy.kin.fingertip_fk(arm,q[57:61],aq,fingers)
        tf=policy.kin.eef_fk(arm,q[57:61],aq).copy()
        if command.get('grasp_center'):tf[:3,3]+=tf[:3,2]*TCP_OFFSET_EEF_M
        return tf
    before=tool(q[sl]);base=map_from_base(policy.nav,obs)
    local=(np.linalg.inv(base)@np.r_[np.asarray(target,float),1.])[:3]
    distance=float(np.linalg.norm(local-before[:3,3]))
    if not .0001<distance<=.10:return None,'contact escape is limited to 10cm'
    desired=before[:3,:3].copy()
    if command.get('direction') is not None:
        z=np.asarray(command['direction'],float).copy();z/=np.linalg.norm(z)
        x=np.asarray(command.get('long_axis',desired[:,0]),float).copy();x-=z*(x@z)
        if np.linalg.norm(x)<1e-8:return None,'invalid contact-escape orientation'
        x/=np.linalg.norm(x);desired=np.column_stack((x,np.cross(z,x),z))
    angle=float(np.arccos(np.clip((np.trace(before[:3,:3].T@desired)-1.)/2.,-1.,1.)))
    if angle>.12:return None,'contact escape cannot perform a large orientation change'
    joints=[policy.kin.joints[n] for n in policy.kin.ARM_JOINTS[arm]]
    low=np.array([j.lower for j in joints])+1e-6;high=np.array([j.upper for j in joints])-1e-6
    def residual(aq):
        tf=tool(aq)
        return np.r_[tf[:3,3]-local,.08*(tf[:3,:3]-desired).reshape(-1),.002*(aq-q[sl])]
    solved=least_squares(residual,np.clip(q[sl],low,high),bounds=(low,high),max_nfev=80)
    end=tool(solved.x);error=float(np.linalg.norm(end[:3,3]-local))
    angle=float(np.arccos(np.clip((np.trace(end[:3,:3].T@desired)-1.)/2.,-1.,1.)))
    if error>.006 or angle>.06:return None,'public FK could not generate a nearby escape candidate'
    delta=float(np.max(abs(solved.x-q[sl])))
    if delta>.30:return None,'contact escape is limited to 0.30rad per arm joint'
    path=np.linspace(q[sl],solved.x,max(2,int(math.ceil(delta/.01))+1))
    states=np.repeat(q[None],len(path),axis=0);states[:,sl]=path
    checked=policy.nav.curobo_client.call('check',proprio=states.tolist(),
        poses=[policy.nav.pose.tolist()]*len(path),allow_start_contact=True)
    recovery=checked.get('contact_recovery') or {}
    if checked.get('status')!='clear' or not recovery.get('accepted'):
        return None,'native contact-retreat check rejected the arm escape: '+str(checked)
    return dict(trajectory=path.tolist(),check=checked,distance_m=distance,
        candidate_source='public FK; collision authority native cuRobo',
        maximum_joint_change_rad=delta),None
