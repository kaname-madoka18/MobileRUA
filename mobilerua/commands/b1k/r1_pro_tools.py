"""Public tool schemas and signatures from the pinned RoboHarness implementation."""
import ast
import importlib
import inspect
from functools import lru_cache
from pathlib import Path

import jsonschema

from mobilerua.config.b1k.paths import ROOT

TOOLS_ROOT = ROOT / 'mobilerua/robots/r1_pro/tools'
TOOL_NAMES = (
    'adjust_height', 'adjust_pitch',
    'adjust_left_eef_pose_in_head_frame', 'adjust_right_eef_pose_in_head_frame',
    'adjust_left_eef_pose_in_wrist_frame', 'adjust_right_eef_pose_in_wrist_frame',
    'open_gripper', 'close_gripper', 'plan_grasp_point_filter_rgbd_lite',
    'plan_press_point', 'exec_plan_pose', 'set_arm_to_grasp_position',
    'reset_body', 'robot_step', 'read_proprioception',
    'measure_shoulder_distance', 'track_object_distance', 'move_tracked_point',
    'capture_head_camera', 'capture_left_wrist_camera', 'capture_right_wrist_camera',
)
NAVIGATION_NAMES = ('navigate_to', 'navigate_arrow', 'navigate_waypoints', 'retreat', 'wait')


@lru_cache(maxsize=None)
def tool_spec(name):
    """Read schemas without importing CUDA, renderers or numerical workers."""
    if name not in TOOL_NAMES:
        raise ValueError('Unknown RoboHarness primitive: ' + name)
    tree = ast.parse((TOOLS_ROOT / (name + '.py')).read_text())
    schema = next(ast.literal_eval(node.value) for node in tree.body
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == 'SCHEMA' for target in node.targets))
    if name in ('plan_grasp_point_filter_rgbd_lite','plan_press_point'):
        # Upstream actions use _relative_uv_to_pixel (0..1000), but these
        # two literal schemas still describe and cap a 720-pixel image.
        for key,axis in (('u','horizontal'),('v','vertical')):
            schema['properties'][key].update(minimum=0,maximum=1000,
                description=f'Head-image {axis} coordinate normalized to 0..1000; '
                    'convert original pixels using 1000 * pixel / (image_size - 1).')
    return schema, ast.get_docstring(tree) or name


def tool_module(name):
    tool_spec(name)
    return importlib.import_module('mobilerua.robots.r1_pro.tools.' + name)


def public_signature(name):
    schema, _ = tool_spec(name)
    required = schema.get('required', [])
    parameters = [inspect.Parameter('self', inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    for key in required:
        parameters.append(inspect.Parameter(key, inspect.Parameter.POSITIONAL_OR_KEYWORD))
    for key, spec in schema.get('properties', {}).items():
        if key not in required:
            parameters.append(inspect.Parameter(key, inspect.Parameter.KEYWORD_ONLY,
                default=spec.get('default', None)))
    return inspect.Signature(parameters)


def install_methods(robot_type):
    for name in TOOL_NAMES:
        schema, doc = tool_spec(name)
        signature = public_signature(name)
        def call(self, *args, _name=name, _schema=schema, _signature=signature, **kwargs):
            bound = _signature.bind(self, *args, **kwargs)
            values = {key: value for key, value in bound.arguments.items() if key != 'self'}
            jsonschema.validate(values, _schema)
            return self._motion(_name, **values)
        call.__name__ = name
        call.__qualname__ = robot_type.__name__ + '.' + name
        call.__doc__ = doc
        call.__signature__ = signature
        setattr(robot_type, name, call)
