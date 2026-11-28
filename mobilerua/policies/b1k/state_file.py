"""Public JSON state snapshots bound to one decision or visual review."""
import hashlib
import json
from pathlib import Path

from mobilerua.transport.b1k.files import write_json
from mobilerua.config.b1k.paths import local_path


def write_state_file(path, state, *, session_id, observation_id, review_id=None):
    document = dict(schema_version=1, session_id=session_id, observation_id=observation_id,
        step=state['step'], review_id=review_id, state=state)
    path = Path(path)
    write_json(path, document)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        **{key: document[key] for key in ('session_id', 'observation_id', 'step', 'review_id')})


def read_state_file(observation):
    reference = observation['public_state_file']
    raw = Path(local_path(reference['path'])).read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference['sha256']:
        raise ValueError('Public state JSON differs from its frozen hash')
    document = json.loads(raw)
    for key in ('session_id', 'observation_id', 'step', 'review_id'):
        if document[key] != reference[key]:
            raise ValueError('Public state JSON differs from its frozen identity')
    if (document['schema_version'] != 1 or document['state']['step'] != document['step']
            or document['observation_id'] != observation.get('observation_id', reference['observation_id'])
            or document['session_id'] != observation['session_id']
            or document['step'] != observation.get('review_observed_step', observation['step'])
            or document['review_id'] != observation.get('review_id')):
        raise ValueError('Public state JSON belongs to another observation or review')
    return document
