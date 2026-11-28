"""Paused public observations controlled by the current operator session."""
from pathlib import Path
import threading
import time

from mobilerua.transport.b1k.files import write_json
from mobilerua.runtime.b1k.support.evaluation_clock import DEFAULT_QUERY_LIMIT_SECONDS
from mobilerua.transport.b1k.events import assert_current, read
from mobilerua.policies.b1k.prompts import prompt_version, read_episode_context, render_prompt


class ExternalAgent:
    def __init__(self, folder, options, *, stop=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.stop = stop or threading.Event()
        self.thread_id = None
        self.context_sent=None
        self.metadata = dict(backend='external', state='waiting_observation', pid=None,
            created_at=time.time(), model=None, usage_available=False)
        write_json(self.folder / 'agent.json', self.metadata)

    def decide(self, observation, *, timeout=DEFAULT_QUERY_LIMIT_SECONDS, feedback=None):
        identifier = observation['observation_id']
        pending=dict(observation_id=identifier,
            session_id=observation['session_id'], step=observation['step'], feedback=feedback,
            observation_path=str(self.folder.parent / 'inputs' / identifier / 'input.json'))
        prompts=observation.get('prompt_templates')
        if prompts is not None and prompt_version(prompts)==2:
            pending.update(prompt=observation['prompt'],images=observation['images'])
            if feedback:
                pending.update(prompt=render_prompt('feedback',prompts=prompts,kind='decision',
                    identifier=identifier,error=feedback),images={})
            context=read_episode_context(observation)
            if context is not None and self.context_sent!=context['sha256']:
                path=self.folder/'episode_context.md'
                path.write_text(render_prompt('policy',prompts=prompts)+'\n\n'+context['prompt'])
                pending['context_path']=str(path)
                # External operators load these skills themselves; paths stay
                # in transport metadata instead of the initial prompt text.
                pending['rua_skills']=context.get('rua_skills',[])
                self.context_sent=context['sha256']
        write_json(self.folder / 'pending.json',pending)
        deadline = time.monotonic() + timeout
        self.metadata.update(state='waiting_external_action', observation_id=identifier)
        write_json(self.folder / 'agent.json', self.metadata)
        while not self.stop.is_set():
            response = read(self.folder / 'responses' / (identifier + '.json'))
            if response:
                if (response.get('observation_id') != identifier
                        or response.get('session_id') != observation['session_id']):
                    raise ValueError('External action belongs to another observation/session')
                return response['code']
            if time.monotonic() >= deadline:
                raise TimeoutError('External action deadline exceeded')
            self.stop.wait(.1)
        raise InterruptedError('Evaluation stopped')

    def close(self):
        self.metadata.update(state='released', finished_at=time.time())
        write_json(self.folder / 'agent.json', self.metadata)
        (self.folder / 'pending.json').unlink(missing_ok=True)
        (self.folder / 'pending_review.json').unlink(missing_ok=True)

    def review(self, observation, preview, *, timeout=DEFAULT_QUERY_LIMIT_SECONDS):
        from mobilerua.policies.b1k.review import review_observation, parse_review
        payload=review_observation(observation,preview)
        write_json(self.folder/'pending_review.json',payload)
        deadline=time.monotonic()+timeout
        self.metadata.update(state='waiting_external_review',review_id=preview['review_id'])
        write_json(self.folder/'agent.json',self.metadata)
        while not self.stop.is_set():
            response=read(self.folder/'review_responses'/(preview['review_id']+'.json'))
            if response:
                if response.get('review_id')!=preview['review_id']:
                    raise ValueError('External fine-tuning response has another review_id')
                verdict=parse_review('reject' if response.get('reject') is True else response.get('code'),preview)
                (self.folder/'pending_review.json').unlink(missing_ok=True)
                return verdict
            if time.monotonic()>=deadline:raise TimeoutError('External visual review deadline exceeded')
            self.stop.wait(.1)
        raise InterruptedError('Evaluation stopped')


def submit_external(run, job_id, observation_id, code):
    from mobilerua.runtime.b1k.runner import episode_path
    from mobilerua.commands.b1k.protocol import validate_action
    run = Path(run).resolve(strict=True)
    manifest = read(run / 'manifest.json')
    config = read(run / 'config.json')
    if config['agent']['backend'] != 'external' or manifest.get('state') != 'running':
        raise ValueError('A running external-control evaluation is required')
    job = next((job for job in manifest['jobs'] if job['job_id'] == job_id), None)
    if job is None:
        raise ValueError('Unknown evaluation job')
    folder = run / 'jobs' / job_id
    pending = read(folder / 'agent/pending.json')
    if pending.get('observation_id') != observation_id:
        raise ValueError('Expired external observation')
    observation = read(folder / 'inputs' / observation_id / 'input.json')
    assert_current(episode_path(run, job), observation)
    validate_action(code)
    response = dict(observation_id=observation_id, session_id=observation['session_id'],
        code=code, submitted_at=time.time())
    destination = folder / 'agent/responses' / (observation_id + '.json')
    previous = read(destination)
    if previous:
        if previous['code'] != code:
            raise ValueError('This observation already has a different action')
        return previous
    write_json(destination, response)
    return response
