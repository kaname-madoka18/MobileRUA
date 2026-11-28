"""Copy only current public inputs into the disposable agent filesystem."""
import hashlib
import json
from pathlib import Path
import shutil

from mobilerua.config.b1k.paths import local_path


def publish_observation(sandbox, observation, images):
    folder = sandbox.workspace / 'input'
    sandbox.clear_inputs()
    folder.mkdir()
    mapped = {}
    tools = dict(observation)

    def copy(source, name, expected=None):
        target = folder / name
        shutil.copyfile(local_path(source), target)
        if expected and hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise ValueError('Public input changed while entering agent sandbox: ' + name)
        mapped[str(source)] = sandbox.model_path(target)
        return str(target)

    reference = observation.get('public_state_file')
    if reference:
        target = copy(reference['path'], 'public_state.json', reference['sha256'])
        tools['public_state_file'] = dict(reference, path=target)
    for role, path in images.items():
        copy(path, role + Path(path).suffix, observation.get('image_sha256', {}).get(role))
    if observation.get('input_kind') != 'review' and observation.get('paired_depth_path'):
        tools['paired_depth_path'] = copy(observation['paired_depth_path'], 'observed_head.npz')
    model_state = None if not reference else dict(reference, path=mapped[reference['path']])
    return dict(paths=mapped, tool_observation=tools,
        model_images={role: mapped[str(path)] for role, path in images.items()},
        model_public_state_file=model_state)


def remap_prompt(text, paths):
    for source, target in paths.items():
        text = text.replace(json.dumps(source, ensure_ascii=False), json.dumps(target, ensure_ascii=False))
        text = text.replace(source, target)
    return text
