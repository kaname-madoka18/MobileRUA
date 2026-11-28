"""Editable B1K request templates, frozen once for each episode."""
import hashlib
import json
from pathlib import Path
from string import Template

import yaml

from mobilerua.config.b1k.paths import ROOT, local_path


DEFAULT_PROMPTS = ROOT / 'configs/b1k/prompts/primitive_requests.yaml'
LEGACY_FIELDS = {
    'policy': set(),
    'decision': {'task', 'task_instructions', 'session', 'step', 'images', 'state', 'previous', 'affordance', 'motions'},
    'task_instructions': {'source', 'sha256', 'text'},
    'affordance': {'status'},
    'review': {'observation_prompt', 'details', 'review_id'},
    'request': {'observation_prompt', 'observation_id', 'validation_feedback'},
    'validation_feedback': {'feedback'},
    'image_caption': {'role'},
    'review_retry': {'observation_prompt', 'error'},
}
FIELDS = {
    'policy': {'context_policy'},
    # primitive_manual is accepted only to replay historical v2 snapshots.
    'episode': {'task', 'session', 'task_instructions', 'primitive_manual', 'rua_skills'},
    'decision': {'observation_id', 'step', 'state', 'state_file', 'state_sha256', 'previous', 'viewport'},
    'review': {'observation_id', 'review_id', 'details', 'state_file', 'state_sha256'},
    'feedback': {'kind', 'error', 'identifier'},
}


def prompt_version(prompts):
    # Earlier frozen observations did not record the format version separately.
    return prompts.get('version', 2 if 'episode' in prompts['templates'] else 1)


def load_prompts(path=None, *, freeze_to=None):
    path = DEFAULT_PROMPTS if path is None else Path(path)
    if not path.is_absolute():
        path = ROOT / path
    raw = path.read_bytes()
    config = yaml.safe_load(raw)
    if not isinstance(config, dict) or config.get('version') not in (1, 2):
        raise ValueError(f'{path}: expected prompt format version 1 or 2')
    fields = FIELDS if config['version'] == 2 else LEGACY_FIELDS
    templates = config.get('templates')
    if not isinstance(templates, dict) or set(templates) != set(fields):
        raise ValueError(f'{path}: templates must contain {", ".join(fields)}')
    for name, value in templates.items():
        if not isinstance(value, str) or not Template(value).is_valid():
            raise ValueError(f'{path}: {name} must be text with valid ${{variables}}')
        unknown = set(Template(value).get_identifiers()) - fields[name]
        if unknown:
            raise ValueError(f'{path}: unknown variables in {name}: {sorted(unknown)}')
    if freeze_to is not None:
        Path(freeze_to).write_bytes(raw)
    source = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    context_policies=config.get('context_policies',{})
    if ('context_policy' in Template(templates['policy']).get_identifiers()
            and (not isinstance(context_policies,dict) or set(context_policies)!={'episode','decision'}
                or any(not isinstance(value,str) or not value.strip() for value in context_policies.values()))):
        raise ValueError(f'{path}: context_policies must define episode and decision text')
    return dict(version=config['version'], source=source, sha256=hashlib.sha256(raw).hexdigest(),
        templates=templates,context_policies=context_policies)


def render_prompt(name, *, prompts=None, **values):
    snapshot = load_prompts() if prompts is None else prompts
    if name=='policy':
        mode=values.pop('context_mode','episode')
        if 'context_policy' in Template(snapshot['templates'][name]).get_identifiers():
            values['context_policy']=snapshot['context_policies'][mode]
    return Template(snapshot['templates'][name]).substitute(values)


def read_episode_context(observation):
    reference = observation.get('episode_context')
    if not reference:
        return None
    context = json.loads(Path(local_path(reference['path'])).read_text())
    if (context['session_id'] != reference['session_id']
            or context['session_id'] != observation.get('session_id',context['session_id'])
            or context['sha256'] != reference['sha256']
            or hashlib.sha256(context['prompt'].encode()).hexdigest() != reference['sha256']):
        raise ValueError('Episode context differs from its frozen reference')
    return context
