"""Native regression catalogue and conservative, subsystem-specific inputs.

Prompting, model transport, skills, evaluation orchestration and simulator
stepping have their own tests; changing them does not change a CUDA test's
numerical inputs. Unknown diagnostic drivers retain the legacy broad scope.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ValidationCase:
    field: str
    name: str
    tool: str
    seconds: int


CASES = (
    ValidationCase('roboharness_validation', 'roboharness', 'validate_r1_pro_gpu.py', 300),
    ValidationCase('mapper_validation', 'mapper', 'validate_curobo_mapper.py', 77),
    ValidationCase('navigation_protection_validation', 'protection', 'validate_curobo_protection.py', 155),
    ValidationCase('body_validation', 'body', 'validate_curobo_body.py', 185),
)
BY_FIELD = {case.field: case for case in CASES}
BY_TOOL = {case.tool: case for case in CASES}
BY_NAME = {case.name: case for case in CASES}

COMMON = ('mobilerua/config/b1k/paths.py', 'mobilerua/transport/b1k/file_io.py')
ROBOT = ('mobilerua/robots/r1_pro/common', 'mobilerua/robots/r1_pro', 'mobilerua/envs/b1k/profile.py',
    'mobilerua/robots/r1_pro/assets/profile/assets/models/r1pro/urdf/r1pro_8dof_hf250.urdf',
    'mobilerua/robots/r1_pro/assets/r1pro/r1pro.yaml',
    'mobilerua/robots/r1_pro/assets/r1pro/curobo/r1pro_description_curobo_default.yaml',
    'mobilerua/robots/r1_pro/assets/r1pro/curobo/conservative_sphere_cover.json')
PLANNING = ('mobilerua/planning/b1k/common', 'mobilerua/planning/b1k',
    'configs/b1k/planner')
MAPPING = ('mobilerua/perception/mapping/common', 'mobilerua/perception/mapping')
PERCEPTION = ('mobilerua/perception/b1k/common', 'mobilerua/perception/b1k')
NAVIGATION = ('mobilerua/planning/navigation/common', 'mobilerua/planning/navigation')
MANIPULATION = ('mobilerua/manipulation/b1k/common', 'mobilerua/manipulation/b1k')
PRIMITIVES = ('mobilerua/commands/b1k', 'mobilerua/envs/b1k/primitives')
MOTION = COMMON + ROBOT + PLANNING
SCOPES = {
    'roboharness': COMMON + ROBOT + PLANNING + NAVIGATION + MANIPULATION + PRIMITIVES + ('mobilerua/robots/r1_pro',),
    'mapper': COMMON + MAPPING + PERCEPTION + ROBOT + (
        'mobilerua/planning/navigation/common/navigation_reference.py', 'mobilerua/planning/navigation/common/path_tracking.py',
        'mobilerua/planning/navigation/common/navigation_async.py', 'mobilerua/planning/navigation/common/cuda_grid_planner.py',
        'mobilerua/perception/localization/b1k/gt_depth.py'),
    'protection': MOTION + MAPPING + NAVIGATION,
    'body': MOTION + MAPPING + NAVIGATION + MANIPULATION + PERCEPTION,
}


def required_cases(manifest):
    if manifest.get('robot_profile') != 'r1pro_8dof_hf250':
        raise ValueError('Unsupported robot_profile; expected r1pro_8dof_hf250')
    return CASES


def partition_cases(cases, workers):
    """Longest-first bins reduce the tail without putting two workers on a GPU."""
    groups = [[] for _ in range(min(workers, len(cases)))]
    loads = [0] * len(groups)
    for case in sorted(cases, key=lambda item: -item.seconds):
        index = min(range(len(groups)), key=lambda i: loads[i])
        groups[index].append(case)
        loads[index] += case.seconds
    return groups
