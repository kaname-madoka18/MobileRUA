"""One public motion per decision, with observation-only input preparation."""
import ast
import inspect
import json
import math

import numpy as np


MOTIONS = ('move_to', 'move_delta', 'set_gripper', 'set_torso', 'home',
           'navigate_to', 'navigate_arrow', 'retreat', 'wait')


def validate_motion(code, *, robot_type, motions=MOTIONS):
    """Reject executable expressions inside arguments, batches and task macros."""
    if len(code.strip().splitlines()) != 1:
        raise ValueError('Return one line containing one robo motion call')
    tree = ast.parse(code)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr):
        raise ValueError('Return one robo motion call without assignment')
    call = tree.body[0].value
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name) and call.func.value.id == 'robo'
            and call.func.attr in motions):
        raise ValueError('Only public robo motion primitives are allowed')

    def literal(node):
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id == 'robo' and node.attr in ('OPEN', 'CLOSE', 'KEEP')):
            return getattr(robot_type, node.attr)
        try:
            value = ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError) as error:
            raise ValueError('Primitive arguments must be literals or robo.OPEN/CLOSE/KEEP') from error
        def finite(item):
            if isinstance(item, float) and not math.isfinite(item):
                raise ValueError('Primitive arguments must be finite')
            if isinstance(item, (tuple, list, set)):
                for part in item: finite(part)
            elif isinstance(item, dict):
                for key, part in item.items(): finite(key); finite(part)
        finite(value)
        return value

    args = [literal(node) for node in call.args]
    kwargs = {}
    for keyword in call.keywords:
        if keyword.arg is None:
            raise ValueError('Keyword expansion is not allowed')
        if keyword.arg in kwargs:
            raise ValueError('Duplicate primitive keyword: ' + keyword.arg)
        kwargs[keyword.arg] = literal(keyword.value)
    try:
        inspect.signature(getattr(robot_type, call.func.attr)).bind(None, *args, **kwargs)
    except TypeError as error:
        raise ValueError('Invalid primitive arguments: ' + str(error)) from error
    return call.func.attr




def project_observed(depth, intrinsic, transform, row, col, *, frame, step):
    depth = np.asarray(depth).squeeze()
    if not (0 <= row < depth.shape[0] and 0 <= col < depth.shape[1]):
        raise ValueError('Pixel outside image')
    sample = depth[max(0, row-1):row+2, max(0, col-1):col+2]
    valid = sample[np.isfinite(sample) & (sample > .02) & (sample < 15.)]
    if not len(valid):
        raise ValueError('No valid observed depth at pixel')
    z = float(np.median(valid))
    point = np.linalg.solve(intrinsic, np.array([col, row, 1.])) * z
    xyz = (transform @ np.r_[point, 1.])[:3].tolist()
    return dict(xyz=xyz, depth_m=z, frame=frame, pixel=[row, col], step=int(step))

"""Compatibility exports; implementation belongs to its benchmark package."""
_COMPAT_EXPORTS = {'validate_action': 'mobilerua.commands.b1k.protocol', 'rollout_prompt': 'mobilerua.commands.b1k.protocol'}
def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)
