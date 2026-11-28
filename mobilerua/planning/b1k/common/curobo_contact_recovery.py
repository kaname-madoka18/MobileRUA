"""Bounded escape from existing world contact using the active checker's costs."""
import math
import numpy as np


def native_position_bounds_valid(position, limits, *, tolerance=0.):
    """Compare measured values without clipping; callers own explicit tolerance."""
    import torch
    return (torch.isfinite(position)&(position>=limits[0]-tolerance)&(position<=limits[1]+tolerance)).all(-1)


def world_contact_only(check):
    d=check.get('diagnostics') or {}
    # The native position cost can contain regularization/roundoff even for
    # positions inside its unchanged limits. Prefer the direct native-limit
    # comparison when supplied; legacy checks still require exactly zero cost.
    bounds_clear=d.get('joint_bounds_valid',d.get('joint_bound_cost_max',math.inf)==0.)
    if not (check.get('status')=='blocked'
            and d.get('world_collision_cost_max',0.)>0.
            and bounds_clear is True
            and d.get('self_collision_cost_max',math.inf)==0.):
        return False
    if (check.get('collision_authority')=='native_constraints'
            and check.get('extra_harness_constraints') is False):
        return True
    return (bool(d.get('local_bounds_valid')) and all(d['local_bounds_valid'])
        and d.get('support_margin_min_m',-math.inf)>=0.
        and bool(d.get('upper_body_floor_clear')) and all(d['upper_body_floor_clear']))


def reducing_world_contact(poses,world_cost,hard_clear):
    """No new/deeper contact at any sample; strict improvement over <=8.1cm.

    Costs retain their native per-sphere columns. A reduction in total cost
    cannot hide deeper penetration of another sphere. The caller supplies
    the hard constraints for its declared native or diagnostic mode.
    """
    poses=np.asarray(poses,float)
    costs=np.asarray(world_cost,float).reshape(len(poses),-1).clip(0.)
    finite=bool(np.isfinite(poses).all() and np.isfinite(costs).all())
    baseline=costs[0]
    nonincreasing=finite and bool((costs<=baseline[None]+1e-6).all())
    improvement=float((baseline-costs[-1]).sum())
    yaw=np.arctan2(np.sin(poses[:,2]-poses[0,2]),np.cos(poses[:,2]-poses[0,2]))
    short=bool(len(poses)>1 and np.max(np.linalg.norm(poses[:,:2]-poses[0,:2],axis=1))<=.081
        and np.max(abs(yaw))<=.03)
    return dict(accepted=bool(short and hard_clear and nonincreasing and improvement>1e-6),
        initial_world_cost=float(baseline.sum()),final_world_cost=float(costs[-1].sum()),
        no_sphere_penetration_increase=nonincreasing,new_contacts_forbidden=True)
