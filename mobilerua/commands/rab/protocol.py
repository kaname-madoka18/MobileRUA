"""One public motion per decision, with observation-only input preparation."""
import ast
import inspect
import math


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
