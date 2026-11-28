"""Native dedicated Recovery bindings; task sources and scoring stay upstream."""
import json
from pathlib import Path


def prepare(cfg, run, manifest):
    from robotagentbench.installation import configure
    from robotagentbench.simulation.dedicated_delivery import specialized
    assets = Path(cfg['environment_root'])/'sim/Assets-0.1.7'
    family=cfg['family']
    runtimes={family:Path(cfg['runtime'])}
    other='atomic_coffee' if family=='failure_recovery' else 'failure_recovery'
    runtimes[other]=run/('Runtime-'+other)
    configure(manifest, assets, runtimes[other], other)
    out = run/'Dedicated'
    original_environment=Path(cfg['environment_root'])/'sim/FullEval-cpu-20261029-v1/native-environment.json'
    environment=json.loads(original_environment.read_text())
    environment['dependencies']['roots']['sdk']=cfg['sdk_site']
    native_environment=run/'native-environment.json'
    native_environment.write_text(json.dumps(environment,indent=2)+'\n')
    specialized(assets=assets, manifest=Path(cfg['simulator_source'])/'resources/assets-0.1.7.json',
        runtimes=runtimes,
        bank=Path(cfg['release']), output=out,
        native_config=native_environment,
        family=family, gpu=cfg['gpu_index'], lock_root=Path(cfg['lock_root']),
        episode=cfg['saved_episode'])
    cfg.update(owner_plan=str(out/'namespace-plan.json'), owner_config=str(out/'operator.json'),
               restored=str(out/'Restored'),
               allow_shared_gpu=bool(cfg.get('recovery_shared_gpu' if family=='failure_recovery'
                                            else 'atomic_shared_gpu', False)))


def backing_path(cfg, logical):
    path = Path(logical)
    plan = json.loads(Path(cfg['owner_plan']).read_text())
    matches = [m for m in plan['mounts'] if path.is_relative_to(m['target'])]
    mount = max(matches, key=lambda m: len(Path(m['target']).parts))
    return str(Path(mount['source'])/path.relative_to(mount['target']))


def execute(cfg, selection):
    from robotagentbench.simulation.specialized import config, operator
    path = Path(selection['owner_config'])
    value = config.read_operator(path)
    family=cfg['family']
    verified = config.verify(value, family, cfg['task'], mounted=True)
    launch, output = Path(selection['launch']), Path(selection['native_output'])
    if verified['launch_path'] != launch:
        raise ValueError('Recovery saved launch changed')
    descriptor = verified['workspace'].input(Path(selection['dispatch']))
    if config.read(descriptor) != operator.dispatch_value(value, path, family, cfg['task'], verified):
        raise ValueError('Recovery dispatch identity changed')
    from robotagentbench.simulation.original_backend import run_original_worker
    from robotagentbench.simulation.source_tree import NativeSourceTree
    from robotagentbench.simulation.worker import NativeRunOptions
    from .recovery_platform import callback
    sources = NativeSourceTree(verified['root'],
        {p.lstrip('/'): sha for p, sha in verified['profile']['pins'].items()})
    return run_original_worker(launch, output, options=NativeRunOptions(gpu=value['gpu'],
        allow_shared_gpu=cfg['allow_shared_gpu']),
        sources=sources, workspace=verified['workspace'],
        specialized_owner=callback(cfg, value, path, cfg['task']))
