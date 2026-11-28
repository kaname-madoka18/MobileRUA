"""Shared-NAS, UUID-bound simulation allocation and identity-checked cleanup."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from mobilerua.runtime.b1k.simulation.ssh_transport import SSH
from mobilerua.transport.b1k.files import write_json
from mobilerua.config.b1k.paths import ROOT
from mobilerua.config.b1k import configured_path, remote_path


def ssh_for(host, config):
    ssh = SSH('root@' + host)
    if config['deployment'].get('ssh_identity'):
        ssh.environment['SIM_SSH_IDENTITY'] = str(configured_path(config['deployment']['ssh_identity']))
    return ssh


def remote_python(host, program, config, *, timeout=120):
    ssh = ssh_for(host, config)
    try:
        return subprocess.run(ssh.command(ssh.host, shlex.join(['python3', '-c', program])),
            env=ssh.environment, capture_output=True, text=True, timeout=timeout)
    finally:
        ssh.close()


def inspect_hosts(config, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    adapter = remote_path(config['runtime']['adapter_root'], config)
    workspace = config['deployment']['remote_workspace']
    def inspect(host):
        output = folder / (host + '.json')
        program = ('import pathlib,subprocess,os; p=pathlib.Path(' + repr(workspace) + ').resolve(strict=True); '
            "assert subprocess.check_output(['findmnt','-n','-o','FSTYPE','-T',str(p)],text=True).strip() in ('nfs','nfs4'); "
            "os.execv('/usr/bin/python3',['/usr/bin/python3'," + repr(adapter + '/inspect_gpu.py') +
            ",'--output'," + repr(remote_path(output, config)) + '])')
        try:
            result = remote_python(host, program, config)
            (folder / (host + '.log')).write_text(result.stdout + result.stderr)
            if result.returncode:
                return dict(host=host, error=result.stderr[-2000:])
            return dict(host=host, **json.loads(output.read_text()))
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            return dict(host=host, error=str(error))
    with ThreadPoolExecutor(max_workers=len(config['deployment']['hosts'])) as pool:
        return list(pool.map(inspect, config['deployment']['hosts']))


def choose_gpu(reports, budget, *, host=None, gpu=None):
    candidates = []
    for report in reports:
        if host and report['host'] != host:
            continue
        for card in report.get('stable_candidates', []):
            if gpu and card['uuid'] != gpu:
                continue
            if card['minimum_free_memory_mib'] >= budget + 5120:
                candidates.append(dict(host=report['host'], **card))
    if not candidates:
        raise RuntimeError('No healthy GPU meets this task budget plus 5120 MiB reserve; see three-host preflight')
    return max(candidates, key=lambda row: row['minimum_free_memory_mib'])


def spec_for(config, run, jobs):
    runtime = config['runtime']
    remote_root = remote_path(ROOT, config)
    prefix = remote_path(runtime['prefix'], config)
    simulator = remote_path(configured_path(config['simulator']['path']), config)
    environment = dict(CUDA_DEVICE_ORDER='PCI_BUS_ID', SIM_PYTHON=prefix + '/bin/python',
        PYTHONPATH=':'.join([simulator + '/OmniGibson', simulator + '/bddl3', remote_root, remote_root + '/deployment']),
        CUROBO_PYTHON=remote_path(runtime['curobo_python'], config), CUDA_HOME=runtime['cuda_home'],
        OMNIGIBSON_DATA_PATH=remote_root + '/data/datasets',
        HARNESS_REMOTE_ROOT=remote_root, B1K_SIMULATOR_ROOT=simulator,
        B1K_DEPENDENCY_SOURCES=json.dumps({key:remote_path(value,config)
            for key,value in runtime.get('dependency_sources',{}).items()}),
        HARNESS_PATH_MAP=json.dumps([[str(configured_path(config['deployment']['workspace']).resolve()),
            config['deployment']['remote_workspace']]]))
    if runtime.get('ik_python'):
        environment['MOBILERUA_IK_PYTHON']=remote_path(runtime['ik_python'],config)
    if runtime.get('isaac_texture_seed'):
        environment['SIM_ISAAC_TEXTURE_SEED'] = remote_path(runtime['isaac_texture_seed'], config)
    # Worker-specific caches are installed by the runtime adapter, not shared here.
    spec = dict(prefix=prefix, image=remote_path(runtime['image'], config) if runtime.get('image') else None,
        adapter_root=remote_path(runtime['adapter_root'], config), cwd=remote_root,
        remote_workspace=config['deployment']['remote_workspace'],
        environment=environment,
        memory_budget_mib=config['deployment']['base_memory_budget_mib'] +
            len(jobs) * config['deployment']['worker_memory_budget_mib'],
        cpu_quota=config['deployment']['cpu_quota'], memory_max=config['deployment']['memory_max'],
        runtime_seconds=max(job['resource_seconds'] for job in jobs) + 120,
        requires_vulkan_mapping=True, max_simultaneous_environments=len(jobs),
        controller_identity=('current_operator_session' if config['agent']['backend'] == 'external'
            else 'codex_app_server_per_rollout'), purpose=config['purpose'],
        commands=[['bash', remote_root + '/scripts/evaluation/b1k/run_worker.sh', '--run',
            remote_path(Path(run) / job['evaluation_path'], config), '--task-id', str(job['task']['id'])] for job in jobs])
    for key in ('unit_prefix', 'manifest_env_key', 'run_id_env_key'):
        if config['deployment'].get(key):
            spec[key] = config['deployment'][key]
    return spec


def adapter_manifest(config):
    directory = configured_path(config['runtime']['adapter_root']).resolve(strict=True)
    names = ('inspect_gpu.py', 'gpu_task_entry.py', 'with_nas_env.sh')
    return dict(path=str(directory), sha256={name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in names})


def start(config, run, jobs, allocation, *, host=None, gpu=None):
    run = Path(run)
    specification = spec_for(config, run, jobs)
    reports = inspect_hosts(config, run / 'preflight' / allocation)
    write_json(run / 'preflight' / allocation / 'reports.json', reports)
    selected = choose_gpu(reports, specification['memory_budget_mib'], host=host, gpu=gpu)
    if (run/'STOP').exists():
        raise InterruptedError('Evaluation stopped during resource preflight')
    folder = run / 'simulation' / allocation
    folder.parent.mkdir(exist_ok=True)
    specification['remote_run'] = remote_path(folder, config)
    spec_path = run / 'simulation' / (allocation + '.spec.json')
    write_json(spec_path, specification)
    command = [sys.executable, '-m', 'mobilerua.runtime.b1k.simulation.run_simulation_task',
        '--host', selected['host'], '--gpu', selected['uuid'], '--owner', config['deployment']['owner'],
        '--workspace', str(configured_path(config['deployment']['workspace']).resolve()),
        '--spec', str(spec_path), '--run', str(folder)]
    log = (run / 'simulation' / (allocation + '.launcher.log')).open('w')
    environment = os.environ.copy()
    if config['deployment'].get('ssh_identity'):
        environment['SIM_SSH_IDENTITY'] = str(configured_path(config['deployment']['ssh_identity']))
    process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
        stdout=log, stderr=subprocess.STDOUT)
    write_json(run / 'simulation' / (allocation + '.allocation.json'), dict(
        selected=selected, command=command, jobs=[job['job_id'] for job in jobs],
        task_manifest=str(folder / 'task.json'), started_at=time.time(), launcher_pid=process.pid))
    return process, log, folder


def cleanup(folder, config):
    from mobilerua.runtime.b1k.simulation.cleanup import cleanup_script
    manifest = Path(folder) / 'task.json'
    if not manifest.exists():
        return dict(status='not_started')
    record = json.loads(manifest.read_text())
    result = remote_python(record['host'], cleanup_script(remote_path(manifest, config)), config, timeout=150)
    (Path(folder) / 'logs/explicit_cleanup.log').write_text(result.stdout + result.stderr)
    if result.returncode:
        record.update(status='cleanup_pending', cleanup_error=result.stderr[-2000:])
        write_json(manifest, record)
    return json.loads(manifest.read_text())


def validate_runtime(config, run, base_manifest=None, *, host=None, gpu=None, workers=None, force=False):
    """Dependency-aware evidence reuse and parallel owned GPU validation."""
    from mobilerua.evaluation.b1k.runtime_validation import validate_runtime as validate
    return validate(config, run, base_manifest, host=host, gpu=gpu, workers=workers, force=force)
