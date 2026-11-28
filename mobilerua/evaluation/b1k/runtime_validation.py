"""Reuse intact native proofs, then distribute changed cases over owned GPUs."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from mobilerua.transport.b1k.files import write_json
from mobilerua.transport.b1k.file_io import read_text
from mobilerua.config.b1k.paths import ROOT
import mobilerua.runtime.b1k.deployment as deployment
from mobilerua.config.b1k import assets, configured_path, remote_path, simulator_manifest
from mobilerua.evaluation.b1k.validation_cases import BY_NAME, partition_cases
from mobilerua.evaluation.b1k.validation_plan import plan_validation, validation_manifest
from mobilerua.evaluation.b1k.validation_gate import local_evidence


def _group(config, run, base_manifest, index, cases, selected):
    output = run / 'validation_results' / 'groups' / f'group_{index:02d}'
    folder = run / 'simulation' / f'runtime_validation_{index:02d}'
    folder.parent.mkdir(exist_ok=True)
    spec = deployment.spec_for(config, run, [dict(resource_seconds=7200,
        evaluation_path='unused', task=dict(id=0))])
    spec['requires_vulkan_mapping'] = False  # CUDA checks do not render a scene.
    prefix = remote_path(config['runtime']['prefix'], config)
    spec['commands'] = [[prefix + '/bin/python', remote_path(
        ROOT / 'mobilerua/evaluation/b1k/probes/validate_b1k_deployment.py', config),
        '--base-manifest', remote_path(base_manifest, config), '--output', remote_path(output, config),
        '--force', '--cases', *[case.name for case in cases]]]
    spec['remote_run'] = remote_path(folder, config)
    spec_path = run / f'validation_{index:02d}.spec.json'
    write_json(spec_path, spec)
    command = [sys.executable, '-m', 'mobilerua.runtime.b1k.simulation.run_simulation_task',
        '--host', selected['host'], '--gpu', selected['uuid'], '--owner', config['deployment']['owner'],
        '--workspace', str(configured_path(config['deployment']['workspace']).resolve()),
        '--spec', str(spec_path), '--run', str(folder)]
    env = os.environ.copy()
    if config['deployment'].get('ssh_identity'):
        env['SIM_SSH_IDENTITY'] = str(configured_path(config['deployment']['ssh_identity']))
    print(json.dumps(dict(event='runtime_validation_started', selected=selected,
        cases=[case.name for case in cases], run=str(folder))), flush=True)
    with (run / f'launcher_{index:02d}.log').open('w') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                if (run / 'STOP').exists():
                    raise InterruptedError('Runtime validation stopped')
                time.sleep(.2)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            released = deployment.cleanup(folder, config)
    if process.returncode or released.get('status') != 'released':
        raise RuntimeError(f'Validation group {index} failed; exit={process.returncode}, release={released.get("status")}')
    manifest = json.loads(read_text(output / 'curobo_manifest.json', refresh_parent=True))
    proofs = {case.field: manifest[case.field] for case in cases}
    # Verify both the immutable report and its dependencies after remote exit.
    plan = plan_validation(manifest, cases=cases, root=ROOT,
        resolve=lambda path: local_evidence(path, config))
    if not all(item['reuse'] for item in plan):
        raise ValueError('Fresh validation evidence is incomplete or source changed: ' + str(plan))
    runtime = {name: manifest[name] for name in ('python', 'cache_dir', 'source_revision',
        'source_version', 'source_tag', 'curobo_trust_native', 'held_envelopes_enabled',
        'navigation_body_avoidance', 'navigation_body_posture') if name in manifest}
    return dict(proofs=proofs, runtime=runtime, selected=selected, run=str(folder), release_status='released')


def validate_runtime(config, run, base_manifest=None, *, host=None, gpu=None, workers=None, force=False):
    run = configured_path(run).resolve()
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / 'config.json', config)
    simulator_manifest(source=(config.get('simulator') or {}).get('path'))
    assets(config, create=True)
    dep_sources = config.get('runtime', {}).get('dependency_sources') or {}
    if dep_sources and 'B1K_DEPENDENCY_SOURCES' not in os.environ:
        os.environ['B1K_DEPENDENCY_SOURCES'] = json.dumps({k: str(configured_path(v, root=ROOT)) for k, v in dep_sources.items()})
    base_manifest = configured_path(base_manifest if base_manifest is not None
        else config['runtime']['curobo_manifest']).resolve(strict=True)
    base = json.loads(base_manifest.read_text())
    workers = config.get('validation', {}).get('workers', 3) if workers is None else workers
    if type(workers) is not int or workers < 1:
        raise ValueError('validation.workers must be a positive integer')
    plan = plan_validation(base, root=ROOT, force=force, resolve=lambda path: local_evidence(path, config))
    write_json(run / 'validation_plan.json', dict(cases=plan, requested_workers=workers, force=force))
    proofs = {item['field']: item['proof'] for item in plan if item['reuse']}
    pending = [BY_NAME[item['name']] for item in plan if not item['reuse']]
    for case in pending:
        # A failed forced rerun must not re-publish its older successful proof.
        base[case.field] = dict(passed=False, reason='Not yet validated in this run')
    for item in plan:
        print(json.dumps(dict(event='validation_reuse' if item['reuse'] else 'validation_required',
            name=item['name'], reason=item['reason'])), flush=True)
    groups = []
    if pending:
        reports = deployment.inspect_hosts(config, run / 'preflight')
        budget = config['deployment']['base_memory_budget_mib'] + config['deployment']['worker_memory_budget_mib']
        candidates = []
        seen = set()
        for report in reports:
            for card in report.get('stable_candidates', []):
                identity = (report['host'], card['uuid'])
                if (host and report['host'] != host) or (gpu and card['uuid'] != gpu):
                    continue
                if card['minimum_free_memory_mib'] >= budget + 5120 and identity not in seen:
                    candidates.append(dict(host=report['host'], **card))
                    seen.add(identity)
        candidates.sort(key=lambda card: -card['minimum_free_memory_mib'])
        if not candidates:
            raise RuntimeError('No healthy GPU meets the validation budget plus 5120 MiB reserve')
        count = min(workers, len(candidates), len(pending), 1 if gpu else workers)
        bins = partition_cases(pending, count)
        if (run / 'STOP').exists():
            raise InterruptedError('Runtime validation stopped before dispatch')
        with ThreadPoolExecutor(max_workers=count) as pool:
            futures = {pool.submit(_group, config, run, base_manifest, i, cases, candidates[i]): i
                for i, cases in enumerate(bins)}
            for future in as_completed(futures):
                try:
                    item = future.result()
                    proofs.update(item.pop('proofs'))
                    base.update(item.pop('runtime', {}))
                    groups.append(dict(index=futures[future], passed=True, **item))
                except Exception as error:
                    groups.append(dict(index=futures[future], passed=False, error=str(error)))
                write_json(run / 'partial_manifest.json', validation_manifest(base, proofs, root=ROOT))
                write_json(run / 'progress.json', dict(groups=groups, reused_cases=[
                    item['name'] for item in plan if item['reuse']]))
    passed = all(group['passed'] for group in groups) and len(proofs) == len(plan)
    if passed:
        # Recheck reused and fresh proofs together; do not promote stale evidence.
        merged = validation_manifest(base, proofs, root=ROOT)
        checked = plan_validation(merged, root=ROOT, resolve=lambda path: local_evidence(path, config))
        passed = all(item['reuse'] for item in checked)
        if passed:
            (run / 'validation_results').mkdir(exist_ok=True)
            write_json(run / 'validation_results/curobo_manifest.json', merged)
    report = dict(passed=passed, state='validated' if passed else 'validation_error',
        run=str(run), release_status='released' if all(group['passed'] for group in groups) else 'see_allocations',
        allocated=bool(groups), gpu_workers=len(groups), groups=groups,
        reused_cases=[item['name'] for item in plan if item['reuse']],
        executed_cases=[case.name for case in pending],
        curobo_manifest=str(run / 'validation_results/curobo_manifest.json'))
    write_json(run / 'validation_status.json', report)
    return report
