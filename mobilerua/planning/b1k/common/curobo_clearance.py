"""Proactive native self-clearance in optimizer rollouts only."""
import copy



def configure_native_clearance(planner, *, links, margin_m, weight_scale):
    """Avoid spline grazing without modifying geometry or native acceptance.

    Each native cost receives a private padding tensor. Metrics, convergence,
    graph feasibility, the public checker, and the source robot retain their
    original tensors. Rigid chassis/wheel spheres receive no soft padding.
    """
    modified=set();roles=[]
    for stage,solver in (('ik',planner.ik_solver),('trajopt',planner.trajopt_solver)):
        for rollout in solver.core.optimizer_rollouts:
            for cost in rollout.get_cost_component_by_name('self_collision'):
                if id(cost) in modified:continue
                modified.add(id(cost))
                cfg=copy.copy(cost.config)
                cfg.self_collision_kin_config=copy.copy(cfg.self_collision_kin_config)
                cfg.self_collision_kin_config.sphere_padding=cfg.self_collision_kin_config.sphere_padding.clone()
                params=rollout.transition_model.robot_model.config.kinematics_config
                for link in links:
                    indices=params.get_sphere_index_from_link_name(link)
                    cfg.self_collision_kin_config.sphere_padding[indices]+=margin_m
                # The native 1e4 penalty can accept several mm of overlap
                # during optimization, only to fail its unchanged metrics.
                # Use private tensors for the optimizer's stronger penalty.
                cost._weight=cost._weight.clone()*weight_scale
                cfg.weight=cost._weight.clone()
                cost.config=cfg
                roles.append(dict(stage=stage,rollout=rollout.rollout_instance_name))
    return dict(margin_m=margin_m,weight_scale=weight_scale,links=list(links),optimizer_components=roles,
        acceptance_constraint=False)

"""Compatibility exports; implementation belongs to its benchmark package."""
_COMPAT_EXPORTS = {'configure_optimizer_clearance': 'mobilerua.planning.b1k.curobo_clearance', 'LINKS': 'mobilerua.planning.b1k.curobo_clearance', 'MARGIN_M': 'mobilerua.planning.b1k.curobo_clearance', 'WEIGHT_SCALE': 'mobilerua.planning.b1k.curobo_clearance'}
def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)
