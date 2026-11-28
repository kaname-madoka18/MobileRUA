"""Versioned evaluation selections and host-local paths; no simulator imports."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

import yaml

from mobilerua.config.b1k.paths import ROOT, repo_path
from mobilerua.runtime.b1k.support.evaluation_clock import DEFAULT_QUERY_LIMIT_SECONDS

SIMULATOR_REVISION = '26f2c7ef7b9cf96bd0414f81e1e751e493762779'
SIMULATOR_URL = 'https://github.com/StanfordVL/BEHAVIOR-1K.git'


def merge(base, updates):
    result = copy.deepcopy(base)
    for key, value in updates.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result


def load(path, *, _seen=()):
    path = repo_path(path).resolve(strict=True)
    if path in _seen:
        raise ValueError('Configuration inheritance cycle')
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError('An evaluation mapping is required')
    parent = config.pop('extends', None)
    if parent:
        config = merge(load(path.parent / parent, _seen=(*_seen, path)), config)
    config['config_path'] = str(path)
    if config.get('schema_version') != 1:
        raise ValueError('Unsupported evaluation schema')
    deployment = config['deployment']
    if not deployment.get('remote_workspace'):
        workspace = configured_path(deployment['workspace']).resolve()
        local_mount = deployment.get('local_mount') or os.environ.get('MOBILERUA_LOCAL_MOUNT')
        if local_mount and deployment.get('remote_mount'):
            try:
                deployment['remote_workspace'] = str(Path(deployment['remote_mount']) / workspace.relative_to(Path(local_mount).resolve()))
            except ValueError:
                raise ValueError('Configure deployment.remote_workspace for this mount layout') from None
        else:
            deployment['remote_workspace'] = str(workspace)
    if config.get('simulator', {}).get('revision') != SIMULATOR_REVISION:
        raise ValueError('An explicitly validated simulator revision is required')
    for field in ('workers', 'startup_timeout_seconds', 'feedback_timeout_seconds'):
        value = config.get(field)
        if type(value) is not int or value <= 0:
            raise ValueError('Positive integer required: ' + field)
    if config['workers'] > 2 or config['feedback_timeout_seconds'] > DEFAULT_QUERY_LIMIT_SECONDS:
        raise ValueError(f'At most two workers and {DEFAULT_QUERY_LIMIT_SECONDS:g} seconds per feedback wait are supported')
    validation_workers = config.get('validation', {}).get('workers', 3)
    if type(validation_workers) is not int or validation_workers < 1:
        raise ValueError('validation.workers must be a positive integer')
    backend = config.get('agent', {}).get('backend')
    if backend not in ('codex_app_server', 'external'):
        raise ValueError('A codex_app_server or external agent backend is required')
    if config['agent'].get('context_mode','episode') not in ('episode','decision'):
        raise ValueError('agent.context_mode must be episode or decision')
    if type(config['agent'].get('filesystem_sandbox',False)) is not bool:
        raise ValueError('agent.filesystem_sandbox must be boolean')
    if type(config['agent'].get('subtask_context',False)) is not bool:
        raise ValueError('agent.subtask_context must be boolean')
    from mobilerua.runtime.b1k.command_failures import DEFAULT_COMMAND_FAILURE_LIMIT
    failure_limit = config['agent'].setdefault('max_consecutive_command_failures', DEFAULT_COMMAND_FAILURE_LIMIT)
    if type(failure_limit) is not int or failure_limit < 1:
        raise ValueError('agent.max_consecutive_command_failures must be a positive integer')
    if config['agent'].get('subtask_context') and (backend!='codex_app_server'
            or config['agent'].get('context_mode','episode')!='episode'
            or not config['agent'].get('filesystem_sandbox')):
        raise ValueError('Subtask rollback requires Codex episode context in a private filesystem sandbox')
    if backend == 'external' and config.get('purpose') != 'infrastructure_probe':
        raise ValueError('External control is restricted to debugging infrastructure probes')
    if config.get('purpose') not in ('main_evaluation', 'infrastructure_probe'):
        raise ValueError('An explicit evaluation/probe purpose is required')
    if config['purpose'] == 'main_evaluation' and config.get('probe_max_steps') is not None:
        raise ValueError('Shortened horizons are restricted to infrastructure probes')
    selections(config)
    return config


def configured_path(value, *, root=ROOT):
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    if '$' in expanded:
        raise ValueError('Unresolved environment variable in path: ' + expanded)
    path = Path(expanded)
    return path if path.is_absolute() else Path(root) / path


def remote_path(value, config):
    path = Path(os.path.abspath(configured_path(value)))
    source = configured_path(config['deployment']['workspace']).resolve()
    remote = Path(config['deployment']['remote_workspace'])
    try:
        return str(remote / path.relative_to(source))
    except ValueError:
        raise ValueError('Deployment path is outside the configured NAS workspace: ' + str(path)) from None


def selections(config):
    from mobilerua.envs.b1k.tasks.task_catalog import task_catalog
    catalog = task_catalog()
    by_name = {task['name']: task for task in catalog}
    by_id = {task['official_id']: task for task in catalog}
    budgets = {row['task_name']: int(row['official_max_steps']) for row in csv.DictReader(
        (ROOT / 'mobilerua/envs/b1k/tasks/descriptions/official_step_budgets.csv').open())}
    selected = config['selection']
    tasks = catalog if selected['tasks'] == 'all' else [
        (by_id[value] if type(value) is int else by_name[value]) for value in selected['tasks']]
    if not tasks or len({task['name'] for task in tasks}) != len(tasks):
        raise ValueError('Task selection is empty or contains duplicates')
    instances = selected['instances']
    if not instances or len(set(instances)) != len(instances) or any(type(x) is not int or x < 0 for x in instances):
        raise ValueError('Unique nonnegative instance indices are required')
    rollouts = selected['rollouts']
    if type(rollouts) is not int or rollouts < 1:
        raise ValueError('A positive rollout count is required')
    rows = []
    for task in tasks:
        for instance in instances:
            for rollout in range(rollouts):
                rows.append(dict(job_id=f'job_{len(rows):04d}', task=task, instance_index=instance,
                    rollout_index=rollout, seed=int(selected['seed_base']) + task['official_id'] * 10000 + instance * 100 + rollout,
                    official_max_steps=budgets[task['name']]))
    return rows


def git(directory, *arguments):
    return subprocess.check_output(['git', '-C', str(directory), *arguments], text=True).strip()


def simulator_manifest(root=ROOT, *, expected=SIMULATOR_REVISION, source=None):
    root = Path(root).resolve()
    source = configured_path(source or os.environ.get('B1K_SIMULATOR_ROOT', 'simulator/b1k'), root=root).resolve()
    if not (source / 'OmniGibson/omnigibson').is_dir() or not (source / 'bddl3/bddl').is_dir():
        raise FileNotFoundError('Initialize simulator/b1k with git submodule update --init --recursive')
    revision = git(source, 'rev-parse', 'HEAD')
    if revision != expected or git(source, 'status', '--porcelain', '--untracked-files=normal'):
        raise ValueError('simulator/b1k must be clean at ' + expected)
    origin = git(source, 'remote', 'get-url', 'origin')
    if origin != SIMULATOR_URL:
        raise ValueError('Unexpected simulator origin: ' + origin)
    return dict(path=str(source), revision=revision, origin=origin,
        module_roots=dict(omnigibson=str(source / 'OmniGibson'), bddl=str(source / 'bddl3')))


def assets(config, *, create=False, root=ROOT):
    root = Path(root).resolve()
    link = root / 'data/datasets'
    target = configured_path(config['assets']['source'], root=root).resolve(strict=True)
    if link.is_symlink():
        if Path(os.readlink(link)).is_absolute():
            raise ValueError('data/datasets must use a relative symlink target')
        if link.resolve(strict=True) != target:
            raise ValueError('Existing data/datasets link points to another asset root')
    elif link.exists():
        raise ValueError('data/datasets exists as a real directory; refusing to replace it')
    elif create:
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=True)
    else:
        raise FileNotFoundError('Run assets link or prepare to create data/datasets')
    for name in ('behavior-1k-assets', 'omnigibson-robot-assets', '2026-challenge-task-instances'):
        if not (target / name).is_dir():
            raise FileNotFoundError('Missing asset directory: ' + name)
    if not (target / 'omnigibson.key').is_file() or not os.access(target / 'omnigibson.key', os.R_OK):
        raise FileNotFoundError('The external omnigibson.key must be readable')
    # Only small public metadata is hashed; never key contents or the full dataset.
    versions = {}
    for folder in ('behavior-1k-assets', 'omnigibson-robot-assets', '2026-challenge-task-instances'):
        for name in ('VERSION', 'version.txt', 'metadata.json'):
            path = target / folder / name
            if path.is_file() and path.stat().st_size < 1024 * 1024:
                versions[f'{folder}/{name}'] = hashlib.sha256(path.read_bytes()).hexdigest()
    from mobilerua.robots.r1_pro.asset_cache import bind, configured_cache
    robot = bind(configured_cache(config, checkout=root), checkout=root, create=create)
    return dict(link=str(link), relative_target=os.readlink(link), resolved=str(target),
        version_metadata_sha256=versions, key_readable=True, robot=robot)


def verify_task_definitions(manifest):
    from mobilerua.envs.b1k.tasks.task_catalog import task_catalog
    source = Path(manifest['path']) / 'bddl3/bddl/activity_definitions'
    for task in task_catalog():
        local = ROOT / 'mobilerua/envs/b1k/assets/tasks/activity_definitions' / task['name'] / 'problem0.bddl'
        upstream = source / task['name'] / 'problem0.bddl'
        if local.read_bytes() != upstream.read_bytes():
            raise ValueError('Bundled task definition differs from the pinned official version: ' + task['name'])


def configure_simulator(root, expected, output=None):
    """Install only this checkout's source paths before importing OmniGibson."""
    import importlib.machinery
    import sys
    manifest = simulator_manifest(root, expected=expected)
    for module, directory in manifest['module_roots'].items():
        if module in sys.modules and not Path(sys.modules[module].__file__).resolve().is_relative_to(directory):
            raise RuntimeError('A different simulator was imported before source binding: ' + module)
        sys.path.insert(0, directory)
        spec = importlib.machinery.PathFinder.find_spec(module, [directory])
        if spec is None or not Path(spec.origin).resolve().is_relative_to(directory):
            raise RuntimeError('Cannot bind pinned module: ' + module)
        manifest.setdefault('module_origins', {})[module] = spec.origin
    if output:
        from mobilerua.transport.b1k.files import write_json
        write_json(output, manifest)
    return manifest
