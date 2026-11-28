"""Native feasibility profiles independent of collision avoidance objectives."""
from copy import deepcopy
import hashlib
from pathlib import Path


def collision_cost_only_metrics(metrics, *, scene_only=False):
    """Keep native state/goal checks; collisions remain optimizer objectives.

    The input and optimizer configurations are untouched. A separate solver
    instance must consume this metrics profile, including interpolated metrics.
    """
    result = deepcopy(metrics)
    constraints = result['rollout']['constraint_cfg']
    constraints.pop('scene_collision_cfg', None)
    if not scene_only:
        constraints.pop('self_collision_cfg', None)
    return result


def without_collisions(config):
    """Remove only collision objectives/checks, retaining native state limits."""
    result = deepcopy(config)
    for section in ('cost_cfg', 'constraint_cfg'):
        terms = result.get('rollout', {}).get(section, {})
        terms.pop('scene_collision_cfg', None)
        terms.pop('self_collision_cfg', None)
    return result


def metrics_profile(collision_cost_only=False, *, directory, ignore_collisions=False,
                    scene_collision_cost_only=False):
    if not collision_cost_only and not ignore_collisions and not scene_collision_cost_only:
        return 'metrics_base.yml'
    import yaml
    from curobo.content import get_task_configs_path
    metrics = yaml.safe_load((get_task_configs_path() / 'metrics_base.yml').read_text())
    # MotionPlannerCfg passes this profile to IK and trajopt, whose loaders
    # mutate input dictionaries. A path makes each stage load its own copy.
    mode = 'ignored' if ignore_collisions else 'cost_only' if collision_cost_only else 'scene_cost_only'
    transform = (without_collisions if ignore_collisions else collision_cost_only_metrics
                 if collision_cost_only else lambda value: collision_cost_only_metrics(value,scene_only=True))
    data = yaml.safe_dump(transform(metrics), sort_keys=True)
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ('metrics_collision_' + mode + '_' + hashlib.sha256(data.encode()).hexdigest()[:16] + '.yml')
    if not path.exists():
        path.write_text(data)
    return str(path.resolve())


def collision_policy(cost_only=False, *, ignore_collisions=False, scene_cost_only=False):
    return dict(mode='ignored' if ignore_collisions else 'cost_only' if cost_only else
        'scene_cost_only' if scene_cost_only else 'constraints',
        world_collision_cost_enabled=not ignore_collisions, self_collision_cost_enabled=not ignore_collisions,
        world_collision_rejection=not (cost_only or ignore_collisions or scene_cost_only),
        self_collision_rejection=not (cost_only or ignore_collisions),
        joint_and_derivative_constraints_enabled=True)
