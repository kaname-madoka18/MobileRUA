"""Re-run real native deployment checks inside one owned simulation GPU task.

This builds new evidence, never changes old report hashes or shared runtimes.
It does not run a task policy or claim a task score.
"""
from __future__ import annotations
from mobilerua.config.b1k.paths import ROOT, dependency_path

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(ROOT))
from mobilerua.transport.b1k.files import write_json
from mobilerua.evaluation.b1k.validation_cases import BY_NAME
from mobilerua.evaluation.b1k.validation_plan import plan_validation, validation_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', nargs='+', choices=tuple(BY_NAME))
    parser.add_argument('--force', action='store_true', help='Ignore reusable evidence')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    gpu = os.environ['SIM_PHYSICAL_GPU']
    python = os.environ['CUROBO_PYTHON']
    cache = str(Path(os.environ['SIM_WORKER_DIR']) / 'cache/curobo_validation')
    env = os.environ.copy()
    env.update(CUROBO_CACHE_DIR=cache, HARNESS_CACHE_ROOT=str(Path(cache).parent),
        PYTHONPATH=':'.join([str(ROOT), str(dependency_path('vendor/curobo', root=ROOT))]))
    base = json.loads(args.base_manifest.read_text())
    if base.get('robot_profile') != 'r1pro_8dof_hf250':
        raise ValueError('Unsupported robot_profile; expected r1pro_8dof_hf250')
    cases = [
        ('roboharness_validation','roboharness','validate_r1_pro_gpu.py',['--gpu',gpu]),
        ('mapper_validation', 'mapper', 'validate_curobo_mapper.py', []),
        ('navigation_protection_validation', 'protection', 'validate_curobo_protection.py', ['--gpu', gpu]),
        ('body_validation', 'body', 'validate_curobo_body.py', ['--gpu', gpu]),
    ]
    if args.cases:
        cases = [case for case in cases if case[1] in args.cases]
        if set(args.cases) != {case[1] for case in cases}:
            parser.error('Requested case is not enabled by the base manifest')
    manifest = validation_manifest(base, {})
    manifest.update(python=python, cache_dir=cache, current_code_commit=None, current_source_freeze=None)
    inventory=json.loads((dependency_path('vendor/curobo', root=ROOT)/'runtime_inventory.json').read_text())
    manifest.update(source_revision=inventory['revision'],source_version=inventory.get('version'),
        source_tag=inventory.get('tag'))
    manifest.update(curobo_trust_native=True, held_envelopes_enabled=False,
        navigation_body_avoidance=True, navigation_body_posture='half_height_home_or_current_body_locked')
    status = dict(passed=False, checks={}, scope='Real native CUDA deployment checks; no task score')
    write_json(args.output / 'progress.json', status)
    for field, name, tool, arguments in cases:
        planned=plan_validation(base, cases=[BY_NAME[name]], force=args.force)[0]
        if planned['reuse']:
            status['checks'][name]=dict(passed=True,reused_unchanged_evidence=True,report=planned['report'])
            print('REUSE_UNCHANGED',name,flush=True)
            write_json(args.output/'progress.json',status)
            continue
        output = args.output / name
        flag = '--directory' if name == 'mapper' else '--output'
        command = [python, str(ROOT / 'mobilerua/evaluation/b1k/probes' / tool), *arguments, flag, str(output)]
        print('VALIDATE', name, flush=True)
        started = time.monotonic()
        with (args.output / (name + '.log')).open('w') as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        report = output / 'validation.json'
        evidence = json.loads(report.read_text()) if report.exists() else {}
        passed = result.returncode == 0 and evidence.get('passed') is True
        status['checks'][name] = dict(passed=passed, returncode=result.returncode,
            report=str(report), command=command, error=evidence.get('error'),
            elapsed_seconds=time.monotonic() - started)
        write_json(args.output / 'progress.json', status)
        if not passed:
            print('FAILED', name, evidence.get('error'), flush=True)
            return 1
        manifest[field] = dict(passed=True, report=str(report), sha256=hashlib.sha256(report.read_bytes()).hexdigest())
    manifest['validation_profile'] = 'roboharness_r1pro_v2'
    status['passed'] = True
    write_json(args.output / 'validation.json', status)
    write_json(args.output / 'curobo_manifest.json', manifest)
    print('PASSED', args.output / 'curobo_manifest.json', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
