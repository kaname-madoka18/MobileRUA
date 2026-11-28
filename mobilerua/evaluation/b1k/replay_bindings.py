"""Recorded primitive intent with explicit, auditable session/frame bindings.

Only opaque image/plan handles and SE(2) coordinates change. Pixels, body
commands, grasp parameters and limits retain their recorded values. Navigation
frames are related through public, policy-owned wheel odometry, not scene or
simulator object state.
"""
import ast
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from mobilerua.transport.b1k.file_io import read_text


class ReplayDivergence(ValueError):
    """A required reference input/result cannot be bound to this rollout."""


def read(path):
    return json.loads(read_text(path, refresh_parent=True))


def matrix(pose):
    pose = np.asarray(pose, float)
    if pose.shape != (3,) or not np.isfinite(pose).all():
        raise ReplayDivergence('A finite public planar pose is required')
    x, y, a = pose
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, x], [s, c, y], [0., 0., 1.]])


def public_context(observation, episode):
    state = observation['state']
    head = state['roboharness']['head_image_id']
    session = observation['session_id']
    path = Path(episode) / 'roboharness/recordings' / session / 'images' / (head + '.meta.json')
    raw = read_text(path, refresh_parent=True).encode()
    metadata = json.loads(raw)
    if metadata['image_id'] != head or metadata['session_id'] != session:
        raise ReplayDivergence('Head metadata belongs to another observation')
    pose = metadata['robot']['base_pose']
    odometry = [*pose['pos'][:2], math.radians(pose['yaw_deg'])]
    matrix(odometry)
    return dict(session_id=session, head_image_id=head, step=observation['step'],
        base_link_pose=state['base_link_pose'], command_odometry=odometry,
        map_epoch=state.get('map_epoch'), tracking_status=state.get('tracking_status'),
        coordinate_frame=state.get('coordinate_frame'),
        head_metadata_sha256=hashlib.sha256(raw).hexdigest())


def tool_result(receipt):
    state = (receipt.get('result') or {}).get('state') or {}
    result = (state.get('roboharness') or {}).get('last_tool_result') or {}
    return {key: result.get(key) for key in ('tool', 'ok', 'plan_id', 'image_id', 'error')}


def translate(command, current, plans):
    """Rebase only declared handles and map navigation arguments."""
    code = command['code']
    lines = code.strip().splitlines()
    tree = ast.parse(lines[0])
    call = tree.body[0].value
    source = command['context']
    bound = copy.deepcopy(current)
    used = {}
    for node in ast.walk(call):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            continue
        value = node.value
        if value.startswith('img_'):
            if value != source['head_image_id']:
                raise ReplayDivergence('Historical image has no paired replay capture: ' + value)
            node.value = current['head_image_id']
            used[value] = node.value
        elif value.startswith('plan_'):
            if value not in plans:
                raise ReplayDivergence('Reference plan was not produced in this rollout: ' + value)
            node.value = plans[value]
            used[value] = node.value
    transform = np.eye(3)
    if command.get('navigation_fixture'):
        pass  # Its saved native action slice supplies navigation; numeric goals stay literal.
    elif call.func.attr in ('navigate_to', 'navigate_waypoints'):
        transform = (matrix(current['base_link_pose']) @ np.linalg.inv(matrix(current['command_odometry']))
            @ matrix(source['command_odometry']) @ np.linalg.inv(matrix(source['base_link_pose'])))
        def position(node, with_yaw=False):
            value = list(ast.literal_eval(node))
            xy = transform @ [*value[:2], 1.]
            value[:2] = xy[:2].tolist()
            if with_yaw:
                value[2] = math.atan2(math.sin(value[2] + math.atan2(transform[1, 0], transform[0, 0])),
                    math.cos(value[2] + math.atan2(transform[1, 0], transform[0, 0])))
            return ast.parse(repr(value), mode='eval').body
        if call.func.attr == 'navigate_to':
            if call.args:
                call.args[0] = position(call.args[0])
            else:
                target = next(k for k in call.keywords if k.arg == 'xy')
                target.value = position(target.value)
            yaw = call.args[1] if len(call.args) > 1 else next(
                (k.value for k in call.keywords if k.arg == 'yaw'), None)
            if yaw is not None and ast.literal_eval(yaw) is not None:
                a = float(ast.literal_eval(yaw)) + math.atan2(transform[1, 0], transform[0, 0])
                resolved = ast.Constant(math.atan2(math.sin(a), math.cos(a)))
                if len(call.args) > 1:
                    call.args[1] = resolved
                else:
                    next(k for k in call.keywords if k.arg == 'yaw').value = resolved
        else:
            node = call.args[0] if call.args else next(k.value for k in call.keywords if k.arg == 'waypoints')
            values = ast.literal_eval(node)
            replacement = ast.List(elts=[position(ast.parse(repr(p), mode='eval').body, True) for p in values], ctx=ast.Load())
            if call.args:
                call.args[0] = replacement
            else:
                next(k for k in call.keywords if k.arg == 'waypoints').value = replacement
    elif call.func.attr == 'navigate_arrow':
        raise ReplayDivergence('BEV pixel replay requires a separately bound viewport')
    ast.fix_missing_locations(tree)
    translated = ast.unparse(tree) + ('\nreview' if len(lines) == 2 else '')
    return translated, dict(context=bound, handles=used, plan_bindings=dict(plans),
        map_from_reference_map=transform.tolist())


def bind_plan(command, receipt, plans):
    expected = command.get('tool_result') or {}
    name = ast.parse(command['code'].splitlines()[0]).body[0].value.func.attr
    if not (expected.get('ok') and expected.get('plan_id') and
            name == expected.get('tool') and
            name in ('plan_grasp_point_filter_rgbd_lite', 'plan_press_point')):
        return
    actual = tool_result(receipt)
    if not (actual.get('ok') and actual.get('plan_id') and actual.get('tool') == expected['tool']):
        raise ReplayDivergence('Successful reference planning diverged: ' + str(actual))
    plans[expected['plan_id']] = actual['plan_id']


def audited_codes(job, reference, submissions):
    """Recompute every translation; a journal cannot authorize arbitrary edits."""
    job = Path(job)
    path = job / 'replay_bindings.jsonl'
    if not path.exists():
        return [r['code'] for r in submissions], []
    entries = [json.loads(line) for line in read_text(path).splitlines()]
    plans, codes, errors = {}, [], []
    episode = Path(read(job / 'state.json')['episode'])
    for i, row in enumerate(submissions):
        try:
            if i and i <= len(reference['primitives']):
                prior = read(episode / 'primitives/results' / (submissions[i-1]['request_id'] + '.json'))
                bind_plan(reference['primitives'][i-1], prior, plans)
            entry = entries[i]
            command = reference['primitives'][i]
            snapshot = job / 'replay_boundaries' / (row['observation_id'] + '.json')
            raw = read_text(snapshot).encode()
            boundary = json.loads(raw)
            if (hashlib.sha256(raw).hexdigest() != entry['boundary_sha256'] or
                boundary['observation_id'] != row['observation_id'] or
                entry['reference_sha256'] != command['sha256'] or entry['index'] != i):
                raise ReplayDivergence('Replay binding identity/hash mismatch')
            translated, binding = translate(command, boundary['context'], plans)
            if translated != row['code'] or entry['binding'] != binding or entry['code'] != translated:
                raise ReplayDivergence('Submitted command differs from its allowed binding')
            codes.append(command['code'])
        except (ValueError, KeyError, IndexError, OSError) as error:
            errors.append(dict(index=i, error=str(error)))
            codes.append(row['code'])
    if len(entries) != len(submissions):
        errors.append(dict(error='Replay binding/submission counts differ'))
    return codes, errors


class BoundPrimitiveReplay:
    """Single producer: synchronize, bind, journal, then submit exactly once."""

    def __init__(self, run, reference):
        self.run, self.reference = Path(run), reference
        if not all('context' in command for command in reference['primitives']):
            raise ReplayDivergence('Bound replay requires archived public inputs and head metadata')
        self.plans = {}
        self.bound_through = -1

    def step(self, cursor):
        from mobilerua.transport.b1k.files import write_json
        from mobilerua.policies.b1k.external import submit_external
        job = self.run/'jobs/job_0000'
        try:
            pending = read(job/'agent/pending.json')
        except FileNotFoundError:
            return cursor
        identifier = pending.get('observation_id')
        if not identifier or cursor >= len(self.reference['primitives']):
            return cursor
        if (job/'agent/responses'/(identifier+'.json')).is_file():
            return cursor
        episode = Path(read(job/'state.json')['episode'])
        if cursor and self.bound_through < cursor-1:
            accepted = [json.loads(line) for line in read_text(job/'submission_attempts.jsonl').splitlines()
                if json.loads(line).get('accepted')]
            if len(accepted) != cursor:
                raise ReplayDivergence('Accepted primitive cursor differs from the replay journal')
            receipt = read(episode/'primitives/results'/(accepted[-1]['request_id']+'.json'))
            bind_plan(self.reference['primitives'][cursor-1], receipt, self.plans)
            self.bound_through = cursor-1
        if self.reference.get('navigation_replay',{}).get('mode') == 'recorded_navigation_live_manipulation':
            observation = read(job/'inputs'/identifier/'input.json')
            boundary = dict(observation_id=identifier, context=public_context(observation, episode),
                quiescent=None, physical_pause=True, physics_steps_added=0,
                synchronization='frozen_rgbd_observation')
            return self.submit(job, pending, cursor, boundary)
        request = episode/'primitives/replay_boundary_request.json'
        try:
            prior = read(request)
        except FileNotFoundError:
            prior = {}
        if prior.get('observation_id') != identifier:
            command = self.reference['primitives'][cursor]
            name = ast.parse(command['code'].splitlines()[0]).body[0].value.func.attr
            write_json(request, dict(observation_id=identifier, session_id=pending['session_id'],
                require_localization=not command.get('navigation_fixture') and
                    name.startswith('navigate') and command['context']['tracking_status']=='ok'))
            return cursor
        try:
            boundary = read(episode/'primitives/replay_boundary_response.json')
        except FileNotFoundError:
            return cursor
        if boundary.get('observation_id') != identifier:
            return cursor
        if not boundary.get('quiescent'):
            raise ReplayDivergence('Public localization did not settle at the paused replay boundary')
        if boundary.get('physics_steps_added') != 0:
            raise ReplayDivergence('Boundary synchronization advanced physics')
        return self.submit(job, pending, cursor, boundary)

    def submit(self, job, pending, cursor, boundary):
        from mobilerua.transport.b1k.files import write_json
        from mobilerua.policies.b1k.external import submit_external
        identifier = pending['observation_id']
        command = self.reference['primitives'][cursor]
        if hashlib.sha256(command['code'].encode()).hexdigest() != command['sha256']:
            raise ReplayDivergence('Frozen reference primitive changed')
        code, binding = translate(command, boundary['context'], self.plans)
        snapshot = job/'replay_boundaries'/(identifier+'.json')
        write_json(snapshot, boundary)
        entry = dict(index=cursor, observation_id=identifier, reference_sha256=command['sha256'],
            code=code, binding=binding, boundary_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
        with (job/'replay_bindings.jsonl').open('a') as stream:
            stream.write(json.dumps(entry, ensure_ascii=False)+'\n')
        submit_external(self.run, 'job_0000', identifier, code)
        return cursor + 1
