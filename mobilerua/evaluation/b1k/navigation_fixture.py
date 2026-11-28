"""Frozen native navigation actions isolate end-effector primitive regression.

This is an execution probe, not an online navigation evaluation. Recorded
navigation failures with no physical action remain zero-step fixtures; their
historical status is never reported as a freshly verified navigation outcome.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from mobilerua.commands.b1k.protocol import action_arguments


NAMES = frozenset(('navigate_to', 'navigate_arrow', 'navigate_waypoints', 'retreat', 'wait'))


def prepare(output, reference):
    episode = Path(json.loads((Path(reference['source_job'])/'state.json').read_text())['episode'])
    source = episode/'actions.npy'
    raw = source.read_bytes()
    actions = np.load(source, allow_pickle=False)
    if actions.dtype != np.float32 or actions.ndim != 2 or actions.shape[1] != 27 or not np.isfinite(actions).all():
        raise ValueError('A complete finite float32[N,27] reference is required')
    directory = Path(output)/'recorded-navigation'
    directory.mkdir()
    (directory/'actions.npy').write_bytes(raw)
    commands = []
    for index, command in enumerate(reference['primitives']):
        # The code remains the authority, including zero-step/error records.
        import ast
        name = ast.parse(command['code'].splitlines()[0]).body[0].value.func.attr
        entry = dict(index=index, code=command['code'], reference_request_id=command['reference_request_id'])
        if name in NAMES:
            first = command['context']['step']-1
            last = (reference['primitives'][index+1]['context']['step']-1
                if index+1 < len(reference['primitives']) else len(actions))
            if not 0 <= first <= last <= len(actions):
                raise ValueError('Reference physical action boundaries are invalid')
            command['navigation_fixture'] = True
            command['navigation_action_range'] = [first, last]
            entry.update(name=name, args=action_arguments(command['code'])['args'],
                first=first, last=last, sha256=hashlib.sha256(actions[first:last].tobytes()).hexdigest(),
                reference_status=(command['primitive_calls'][0].get('status') if command['primitive_calls'] else command['receipt_status']))
        elif name == 'reset_body':
            receipt_path = episode/'primitives/results'/(command['reference_request_id']+'.json')
            receipt_raw = receipt_path.read_bytes()
            receipt = json.loads(receipt_raw)
            result = (((receipt.get('result') or {}).get('state') or {}).get('roboharness') or {}).get('last_tool_result') or {}
            if result.get('timed_out') is True:
                first = command['context']['step']-1
                last = (reference['primitives'][index+1]['context']['step']-1
                    if index+1 < len(reference['primitives']) else len(actions))
                steps = result['action_steps']
                if type(steps) is not int or steps <= 0 or last-first != steps+1:
                    raise ValueError('Reset timeout must include live actions plus one final hold')
                event = dict(action_steps=steps, timeout_s=result['timeout_s'],
                    source_receipt_sha256=hashlib.sha256(receipt_raw).hexdigest())
                command['deadline_fixture'] = dict(event, action_range=[first,last])
                entry.update(name=name,args=action_arguments(command['code'])['args'],wall_deadline=event)
        commands.append(entry)
    manifest = dict(schema_version=1, mode='recorded_navigation_live_manipulation',
        actions='actions.npy', actions_sha256=hashlib.sha256(raw).hexdigest(), commands=commands)
    path = directory/'reference.json'
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    reference['navigation_replay'] = dict(mode=manifest['mode'], manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return path

