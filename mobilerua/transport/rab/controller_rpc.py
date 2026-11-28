"""Primitive RPC: native feedback stays on simulation host; Codex stays on its client."""
from copy import deepcopy
import time

from mobilerua.transport.rab.files import write_json
from mobilerua.envs.rab.tools.public_geometry import dispatch


class Controller:
    def __init__(self, session, executor):
        self.session, self.executor = session, executor

    def ready(self):
        return dict(op='ready', contract=self.session.state['contract'],
                    observation=self.session.observation,
                    controller_protocol='mobilerua.rab.primitive.v1')

    def snapshot(self, result=None, *, images=True, actions_executed=0):
        state = {k: v for k, v in self.session.state.items()
                 if k not in ('images', 'observation_directory')}
        reply = dict(op='result', result=result, controller_state=deepcopy(state),
                     actions_executed=actions_executed,
                     episode_finished=self.session.state['finished'])
        if images:
            reply['observation'] = self.session.observation
        return reply

    def exchange(self, envelope):
        began=time.monotonic()
        request = envelope['request']
        operation = request.get('op')
        before = self.session.observation['step']
        try:
            if operation == 'close':
                reply = self.session.exchange(dict(op='close'))
            elif operation == 'observe':
                self.session.observe()
                reply = self.snapshot()
            elif operation in ('primitive', 'public_tool'):
                if request['observation_id'] != self.session.state['observation_id']:
                    raise ValueError('stale_observation')
                if operation == 'primitive':
                    if request['expected_step'] != before:
                        raise ValueError('stale_step')
                    if getattr(self.session, 'fixed_base', False):
                        from mobilerua.envs.rab.executor import MOTIONS, validate_motion
                        motion = validate_motion(request['code'], robot_type=type(self.executor), motions=MOTIONS)
                        if motion in ('navigate_to', 'navigate_arrow', 'retreat'):
                            raise ValueError('Native fixed-base owner does not support base navigation; use upper-body controls')
                    result = self.executor.submit(request['code'], request['observation_id'])
                    tracking = self.session.state.get('joint_tracking')
                    if tracking and tracking['step'] == self.session.observation['step']:
                        result['joint_tracking'] = deepcopy(tracking)
                else:
                    result = dispatch(self.executor, request['name'], request['arguments'])
                reply = self.snapshot(result, images=operation == 'primitive',
                                      actions_executed=self.session.observation['step'] - before)
            else:
                raise ValueError('Use primitive, public_tool, observe or close')
        except Exception as error:
            # Read-only tool failures return to the same model session. An
            # uncertain physical transport failure still terminates this owner.
            if operation != 'public_tool' and not isinstance(error, (ValueError, SyntaxError)):
                raise
            reply = self.snapshot(images=operation == 'primitive',
                                  actions_executed=self.session.observation['step'] - before)
            reply['controller_error'] = dict(type=type(error).__name__, message=str(error))
        return dict(sha256=envelope['sha256'], response=reply,
                    telemetry=dict(controller_processing_s=time.monotonic()-began))


class RemoteExecutor:
    """Client-side interface; one network exchange per complete primitive."""
    def __init__(self, session):
        self.session = session

    def request(self, request):
        reply = self.session.transport.exchange(request)
        self.session.state.update(reply['controller_state'])
        if 'observation' in reply:
            self.session.observation = self.session.validate_obs(reply['observation'])
            self.session.record()
        else:
            write_json(self.session.path, self.session.state)
        if 'controller_error' in reply:
            error = reply['controller_error']
            kind = {'SyntaxError': SyntaxError, 'ValueError': ValueError}.get(error['type'], RuntimeError)
            raise kind(error['message'])
        return reply['result']

    def submit(self, code, observation_id):
        from mobilerua.envs.rab.executor import Executor, MOTIONS, validate_motion
        if observation_id != self.session.state['observation_id']:
            raise ValueError('stale_observation')
        validate_motion(code, robot_type=Executor, motions=MOTIONS)
        number = self.session.state['primitive_count'] + 1
        folder = self.session.run / 'primitives' / f'{number:04d}'
        write_json(folder / 'request.json', dict(code=code, observation_id=observation_id,
                   step=self.session.observation['step']))
        result = self.request(dict(op='primitive', code=code, observation_id=observation_id,
                                   expected_step=self.session.observation['step']))
        write_json(folder / 'result.json', result)
        return result

    def public_tool(self, name, arguments, observation_id):
        return self.request(dict(op='public_tool', name=name, arguments=arguments,
                                 observation_id=observation_id))


def executor_for(session, sam_endpoint=None):
    if session.cfg.get('remote_controller'):
        return RemoteExecutor(session)
    from mobilerua.envs.rab.executor import Executor
    return Executor(session, sam_endpoint)
