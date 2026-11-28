"""Durable, replayable boundaries and immutable public observation inputs."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from mobilerua.transport.b1k.files import write_json
from mobilerua.transport.b1k.file_io import read_text
from mobilerua.config.b1k.paths import local_path

TERMINAL = {'completed', 'error', 'cancelled'}


def read(path):
    try:
        return json.loads(read_text(path, refresh_parent=True))
    except FileNotFoundError:
        return {}


class EventLog:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / 'events.jsonl'

    @contextmanager
    def lock(self):
        with (self.root / '.events.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def replay(self, after=0):
        if not self.path.exists():
            return []
        rows = []
        for line in self.path.read_bytes().splitlines(keepends=True):
            if not line.endswith(b'\n'):
                break  # A crash may leave one incomplete append; publish repairs it.
            row = json.loads(line)
            if row['sequence'] > after:
                rows.append(row)
        return rows

    def publish(self, key, kind, **payload):
        identifier = hashlib.sha256(key.encode()).hexdigest()
        with self.lock():
            rows = self.replay()
            for row in rows:
                if row['event_id'] == identifier:
                    return row
            row = dict(event_id=identifier, sequence=len(rows) + 1, type=kind, at=time.time(), **payload)
            with self.path.open('a+b') as stream:
                stream.seek(0)
                data = stream.read()
                if data and not data.endswith(b'\n'):
                    stream.truncate(data.rfind(b'\n') + 1)
                stream.seek(0, os.SEEK_END)
                stream.write((json.dumps(row, ensure_ascii=False) + '\n').encode())
                stream.flush()
                os.fsync(stream.fileno())
            return row

    def acknowledge(self, consumer, event):
        if not consumer.replace('_', '').replace('-', '').isalnum():
            raise ValueError('Invalid event consumer')
        with self.lock():
            target = self.root / 'cursors' / (consumer + '.json')
            prior = read(target)
            if prior.get('sequence', 0) < event['sequence']:
                write_json(target, {key: event[key] for key in ('sequence', 'event_id')})


def ready_boundary(episode):
    """Only publish after physical pause AND cell acknowledgement, including zero-step rejection."""
    episode = Path(episode)
    if read(episode / 'result.json').get('status') not in ('initializing', 'running'):
        return None
    folder = episode / 'primitives'
    observation = read(folder / 'observation.json')
    waiting = read(folder / 'control_wait.json')
    if not observation.get('ready') or not waiting.get('waiting_agent'):
        return None
    request = read(folder / 'request.json')
    previous = None
    if request:
        previous = read(folder / 'results' / (request['request_id'] + '.json'))
        if previous.get('status') not in TERMINAL:
            return None
        if request.get('session_id') != observation['session_id']:
            raise ValueError('A stale session request is present')
        if (observation.get('previous_action_and_result') or {}).get('request_id') != request['request_id']:
            return None
    token = hashlib.sha256(json.dumps([observation['session_id'], observation['step'],
        request.get('request_id')], separators=(',', ':')).encode()).hexdigest()
    return dict(token=token, observation=observation, previous=previous)


def execution_boundary(episode, request_id, session_id):
    """A queued request or another session's stale marker cannot reset context."""
    marker=read(Path(episode)/'primitives/execution.json')
    if (marker.get('status')=='started' and marker.get('request_id')==request_id
            and marker.get('session_id')==session_id):
        return marker
    return None


def snapshot_boundary(episode, destination, boundary):
    """Caller owns the only action writer; pause stays in force until submission."""
    destination = Path(destination) / boundary['token']
    if (destination / 'input.json').is_file():
        return read(destination / 'input.json')
    destination.mkdir(parents=True, exist_ok=True)
    observation = dict(boundary['observation'])
    if observation.get('episode_context'):
        from mobilerua.policies.b1k.prompts import read_episode_context
        context = read_episode_context(observation)
        target = destination.parent / 'episode_context.json'
        if target.exists():
            if read(target) != context:
                raise ValueError('Episode context changed within one rollout')
        else:
            write_json(target, context)
        observation['episode_context'] = dict(observation['episode_context'], path=str(target))
    images = {}
    hashes = {}
    prompt = observation['prompt']
    if observation.get('public_state_file'):
        from mobilerua.policies.b1k.state_file import read_state_file
        document = read_state_file(dict(observation, observation_id=boundary['token']))
        if document['state'] != observation['state']:
            raise ValueError('Public state JSON differs from the current public observation')
        reference = observation['public_state_file']
        target = destination / 'public_state.json'
        shutil.copyfile(Path(local_path(reference['path'])), target)
        observation['public_state_file'] = dict(reference, path=str(target))
        read_state_file(dict(observation, observation_id=boundary['token']))
        prompt = prompt.replace(json.dumps(reference['path'],ensure_ascii=False),
            json.dumps(str(target),ensure_ascii=False))
    for role, value in observation['images'].items():
        source = Path(local_path(value))
        target = destination / (role + source.suffix)
        shutil.copyfile(source, target)
        hashes[role] = hashlib.sha256(target.read_bytes()).hexdigest()
        images[role] = str(target)
        prompt = prompt.replace(value, str(target))
    depth = Path(episode) / 'primitives/observed_head.npz'
    if observation.get('component_images'):
        components=destination/'components';components.mkdir(exist_ok=True)
        observation['component_images']={}
        observation['component_image_sha256']={}
        for role,value in boundary['observation']['component_images'].items():
            source=Path(local_path(value));target=components/(role+source.suffix)
            shutil.copyfile(source,target)
            observation['component_images'][role]=str(target)
            observation['component_image_sha256'][role]=hashlib.sha256(target.read_bytes()).hexdigest()
    if depth.is_file():
        shutil.copyfile(depth, destination / 'observed_head.npz')
    current = ready_boundary(episode)
    if current is None or current['token'] != boundary['token'] or current['observation'] != boundary['observation']:
        raise RuntimeError('Observation changed while freezing policy input')
    observation.update(images=images, prompt=prompt, observation_id=boundary['token'],
        input_sha256=hashlib.sha256(prompt.encode()).hexdigest(), image_sha256=hashes,
        paired_depth_path=str(destination / 'observed_head.npz'), previous_cell_result=boundary['previous'])
    write_json(destination / 'input.json', observation)
    return observation


def assert_current(episode, observation):
    current = ready_boundary(episode)
    if current is None or current['token'] != observation['observation_id']:
        raise ValueError('Expired observation/session; action must not be executed')
