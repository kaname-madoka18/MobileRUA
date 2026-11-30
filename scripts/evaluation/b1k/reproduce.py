#!/usr/bin/env python3
"""冻结 B1K 执行源码，重放已记录原语或启动一次新的在线回合。"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import tarfile
import time

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def read(path):
    from mobilerua.transport.b1k.file_io import read_text
    return json.loads(read_text(path,refresh_parent=True))


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def configuration(site, reference=None):
    from mobilerua.config.b1k import merge
    profile = yaml.safe_load((ROOT / 'configs/b1k/task001-default.yaml').read_text())
    private = yaml.safe_load(Path(site).read_text())
    if private.get('schema_version') != 1:
        raise ValueError('An explicit deployment schema is required')
    private.pop('extends', None)
    config = merge(profile, private)
    if reference is not None:
        config.update(purpose='infrastructure_probe', probe_max_decisions=len(reference['primitives']))
        config['agent'].update(backend='external', filesystem_sandbox=False, subtask_context=False)
        config['selection'] = reference['selection']
    return config


def frozen_source(output, revision):
    commit = subprocess.check_output(['git', 'rev-parse', revision + '^{commit}'], cwd=ROOT, text=True).strip()
    archive = output / 'source.tar'
    with archive.open('xb') as stream:
        subprocess.run(['git', 'archive', commit], cwd=ROOT, stdout=stream, check=True)
    destination = output / 'source'
    destination.mkdir()
    with tarfile.open(archive) as stream:
        stream.extractall(destination, filter='data')
    return destination, commit, hashlib.sha256(archive.read_bytes()).hexdigest()


def package_digest(source):
    program = 'from mobilerua.core.provenance import source_manifest; print(source_manifest()["source_sha256"])'
    return subprocess.check_output([sys.executable, '-c', program], cwd=source,
                                   env=dict(os.environ, PYTHONPATH=str(source)), text=True).strip()


def replay_pending(run, reference, cursor):
    from mobilerua.policies.b1k.external import submit_external
    job = run / 'jobs/job_0000'
    pending_file = job / 'agent/pending.json'
    if not pending_file.is_file() or cursor >= len(reference['primitives']):
        return cursor
    try:pending = read(pending_file)
    except FileNotFoundError:return cursor  # The native episode may have just closed.
    identifier = pending.get('observation_id')
    if not identifier:return cursor
    response = job / 'agent/responses' / (identifier + '.json')
    if response.exists():
        return cursor
    command = reference['primitives'][cursor]
    if hashlib.sha256(command['code'].encode()).hexdigest() != command['sha256']:
        raise ValueError('Frozen replay command changed')
    submit_external(run, 'job_0000', identifier, command['code'])
    return cursor + 1


def released(run):
    allocations = []
    for path in (run / 'simulation').glob('*/task.json'):
        value = read(path)
        checks = value.get('release_checks', [])
        allocations.append(value.get('status') == 'released' and len(checks) >= 2 and all(
            not row.get('remaining_cgroup_pids') and not row.get('own_gpu_processes') for row in checks[-2:]))
    agents = []
    for path in [run / 'bridge_preflight/agent.json', run / 'jobs/job_0000/agent/agent.json']:
        if not path.is_file():
            continue
        value = read(path)
        sandbox = value.get('sandbox_root')
        agents.append(value.get('state') == 'released' and (
            not sandbox or (value.get('sandbox_removed') and not Path(sandbox).exists())))
    return bool(allocations) and all(allocations) and all(agents)


def finish_replay(run, reason):
    from mobilerua.runtime.b1k.runner import request_finish
    episode = Path(read(Path(run)/'jobs/job_0000/state.json')['episode'])
    request_finish(episode, reason)


def acknowledge_terminal_external(run):
    """Unblock an external waiter after native end; runner discards this code.

    The native terminal record is checked again by the runner before primitive
    submission. This acknowledgement cannot advance physics or alter scoring.
    """
    run=Path(run);job=run/'jobs/job_0000'
    try:
        if read(run/'config.json')['agent']['backend'] != 'external':return False
        episode=Path(read(job/'state.json')['episode'])
        native=read(episode/'result.json')
        if native.get('status') not in ('completed','error','cancelled','finalize_error'):return False
        pending=read(job/'agent/pending.json')
        session=read(episode/'run_config.json')['human_session_id']
    except (FileNotFoundError,KeyError):return False
    identifier=pending.get('observation_id')
    if not identifier:return False
    if pending.get('session_id') != session:raise ValueError('Terminal acknowledgement session mismatch')
    path=job/'agent/responses'/(identifier+'.json')
    if path.exists():return False
    path.parent.mkdir(parents=True,exist_ok=True)
    write(path,dict(observation_id=identifier,session_id=session,code='robo.wait(1)',
        terminal_native_acknowledgement=True,native_status=native['status']))
    with (job/'terminal_acknowledgements.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(observation_id=identifier,native_status=native['status'],
            native_result_sha256=hashlib.sha256((episode/'result.json').read_bytes()).hexdigest()))+'\n')
    return True


def run(args):
    from mobilerua.evaluation.b1k.replay import reference_manifest, audit_replay
    reference = reference_manifest(args.reference_job) if args.command == 'replay' else None
    config = configuration(args.site, reference)
    if reference is not None and not args.literal_replay:
        config['primitive_replay_sync'] = True
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if reference is not None and not args.literal_replay and args.replay_navigation == 'recorded':
        from mobilerua.evaluation.b1k.navigation_fixture import prepare as prepare_navigation
        fixture = prepare_navigation(output, reference)
        config.update(primitive_replay_navigation=str(fixture),
            primitive_replay_navigation_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
            primitive_replay_sync=False)
    source, commit, archive_sha = frozen_source(output, args.revision)
    config['source_snapshot'] = dict(commit=commit, package_sha256=package_digest(source))
    config_path = output / 'deployment.local.yaml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    if reference is not None:
        write(output / 'primitive-reference.json', reference)
    write(output / 'reproduction-manifest.json', dict(
        mode='primitive_replay' if reference else 'online', commit=commit,
        package_sha256=config['source_snapshot']['package_sha256'], archive_sha256=archive_sha,
        configuration_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        selection=config['selection'], agent=config['agent'],
        verification_tool=dict(source_commit=subprocess.check_output(
            ['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            audit_sha256=hashlib.sha256((ROOT/'mobilerua/evaluation/b1k/replay.py').read_bytes()).hexdigest())))
    rollout = output / 'rollout'
    command = [sys.executable, '-m', 'mobilerua.runtime.b1k.cli', 'run',
               '--config', str(config_path), '--run', str(rollout)]
    if args.host:command.extend(['--host',args.host])
    if args.gpu:command.extend(['--gpu',args.gpu])
    environment = dict(os.environ, PYTHONPATH=str(source), PYTHONUNBUFFERED='1')
    cursor = 0
    process = None
    divergence = None
    replay = None
    if reference is not None and not args.literal_replay:
        from mobilerua.evaluation.b1k.replay_bindings import BoundPrimitiveReplay
        replay = BoundPrimitiveReplay(rollout, reference)

    def stop(*_):
        raise InterruptedError('The B1K reproduction was cancelled')

    old_signals = {number: signal.signal(number, stop) for number in (signal.SIGTERM, signal.SIGINT)}
    try:
        with (output / 'coordinator.log').open('x') as log:
            process = subprocess.Popen(command, cwd=source, env=environment,
                                       stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                terminal_ack = acknowledge_terminal_external(rollout) if reference is not None else False
                if reference is not None and divergence is None and not terminal_ack:
                    from mobilerua.evaluation.b1k.replay_bindings import ReplayDivergence
                    try:
                        cursor = replay.step(cursor) if replay is not None else replay_pending(rollout, reference, cursor)
                    except ReplayDivergence as error:
                        divergence = dict(index=cursor, error=str(error))
                        write(output/'replay-divergence.json', divergence)
                        finish_replay(rollout, 'primitive_replay_divergence')
                time.sleep(.1)
            returncode = process.returncode
    finally:
        if process is not None and process.poll() is None:
            if rollout.is_dir():
                (rollout / 'STOP').touch()
            else:
                process.terminate()
            try:
                process.wait(timeout=240)
            except subprocess.TimeoutExpired:
                subprocess.run([sys.executable, '-m', 'mobilerua.runtime.b1k.cli', 'stop',
                                '--run', str(rollout)], cwd=source, env=environment, timeout=180, check=True)
                process.wait(timeout=90)
        for number, previous in old_signals.items():
            signal.signal(number, previous)
    job = rollout / 'jobs/job_0000'
    state = read(job / 'state.json') if (job / 'state.json').is_file() else {}
    if not state.get('episode') or not (Path(state['episode']) / 'result.json').is_file():
        failure = dict(passed=False, mode='primitive_replay' if reference else 'online',
                       status='infrastructure_error', returncode=returncode,
                       coordinator_log=str(output / 'coordinator.log'),
                       resources_released=released(rollout), commit=commit)
        write(output / 'reproduction-result.json', failure)
        print(json.dumps(failure, indent=2), flush=True)
        return 1
    result = read(Path(state['episode']) / 'result.json')
    native = result.get('native_result') or result.get('official_result') or {}
    audit = audit_replay(job, reference, returncode=returncode) if reference is not None else dict(
        passed=returncode == 0 and result.get('status') == 'completed' and native.get('success') is True,
        mode='online', native_success=native.get('success'), native_q=(native.get('q_score') or {}).get('final'))
    audit.update(commit=commit, resources_released=released(rollout),
                 native_result=str(Path(state['episode']) / 'result.json'), returncode=returncode)
    if divergence is not None:
        audit.update(passed=False, replay_divergence=divergence)
    audit['passed'] = audit['passed'] and audit['resources_released']
    write(output / 'reproduction-result.json', audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    return 0 if audit['passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check', 'run', 'replay', 'stop', 'collect'))
    parser.add_argument('--site', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--reference-job', type=Path)
    parser.add_argument('--revision', default='HEAD')
    parser.add_argument('--literal-replay', action='store_true',
        help='Reproduce the old immediate literal submission mode, without session/frame binding')
    parser.add_argument('--replay-navigation', choices=('recorded','live'), default='recorded',
        help='Recorded native navigation actions isolate live end-effector regression; live replans navigation')
    parser.add_argument('--host',help='Pin an inspected simulation host; allocation rechecks health')
    parser.add_argument('--gpu',help='Pin a full inspected GPU UUID')
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    if args.command in ('stop', 'collect'):
        if args.run is None:
            parser.error('--run is required')
        from mobilerua.runtime.b1k.runner import stop_run
        from mobilerua.evaluation.b1k.metrics import collect
        print(json.dumps(stop_run(args.run) if args.command == 'stop' else collect(args.run), indent=2))
        return 0
    if args.site is None:
        parser.error('--site is required')
    if args.command == 'check':
        from mobilerua.runtime.b1k.runner import doctor
        from mobilerua.evaluation.b1k.validation_gate import build_gate
        from mobilerua.config.b1k import assets
        config = configuration(args.site)
        assets(config, create=True)
        result = doctor(config)
        if result['passed']:
            gate = build_gate(config)
            result['validated_sources'] = len(gate['source_sha256'])
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result['passed'] else 1
    if args.output is None or (args.command == 'replay' and args.reference_job is None):
        parser.error('--output and, for replay, --reference-job are required')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
