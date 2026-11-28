"""One-command B1K evaluation with per-rollout Codex agents and owned workers."""
from __future__ import annotations
from mobilerua.config.b1k.paths import ROOT

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import uuid

sys.path.insert(0, str(ROOT))


def configure_host_paths(config):
    """Map remote observation paths in this coordinator process, before freezing inputs."""
    from mobilerua.config.b1k import configured_path
    os.environ['HARNESS_PATH_MAP']=json.dumps([[str(configured_path(config['deployment']['workspace']).resolve()),
        config['deployment']['remote_workspace']]])


def main():
    from mobilerua.config.b1k import assets, load
    from mobilerua.transport.b1k.events import read
    from mobilerua.evaluation.b1k.metrics import collect
    from mobilerua.runtime.b1k.runner import doctor, execute, prepare, stop_run
    from mobilerua.evaluation.b1k.validation_gate import attach_gates, build_gate
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('doctor', 'prepare', 'run'):
        child = commands.add_parser(name)
        child.add_argument('--config', type=Path, default=Path('configs/b1k/evaluation/defaults.yaml'))
        child.add_argument('--run', type=Path)
        if name == 'run':
            child.add_argument('--host')
            child.add_argument('--gpu')
    for name in ('status', 'stop', 'collect'):
        commands.add_parser(name).add_argument('--run', type=Path, required=True)
    external = commands.add_parser('submit', help='Submit one primitive for the current external observation')
    external.add_argument('--run', type=Path, required=True)
    external.add_argument('--job-id', default='job_0000')
    external.add_argument('--observation-id', required=True)
    external.add_argument('--code-file', type=Path, required=True)
    validation = commands.add_parser('validate')
    validation.add_argument('--config', type=Path, default=Path('configs/b1k/evaluation/defaults.yaml'))
    validation.add_argument('--base-manifest', type=Path, help='Previous evidence (default: runtime.curobo_manifest)')
    validation.add_argument('--run', type=Path, required=True)
    validation.add_argument('--host')
    validation.add_argument('--gpu')
    validation.add_argument('--workers', type=int, help='Native validation GPU workers (default: validation.workers, 3)')
    validation.add_argument('--force', action='store_true', help='Re-run all native checks instead of reusing unchanged evidence')
    asset = commands.add_parser('assets')
    asset.add_argument('action', choices=('link',))
    asset.add_argument('--config', type=Path, default=Path('configs/b1k/evaluation/defaults.yaml'))
    simulation = commands.add_parser('sim').add_subparsers(dest='sim_command', required=True)
    start = simulation.add_parser('start')
    start.add_argument('--run', type=Path, required=True)
    start.add_argument('--host')
    start.add_argument('--gpu')
    args = parser.parse_args()
    if args.command == 'doctor':
        config=load(args.config)
        result = doctor(config)
        if result['passed']:
            try:
                gate=build_gate(config)
                result['checks']['worker_gate']=dict(validated_sources=len(gate['source_sha256']),reports=len(gate['validation_reports']))
            except (OSError,ValueError) as error:
                result['passed']=False
                result['errors'].append(dict(check='worker_gate',error=str(error)))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result['passed'] else 1
    if args.command == 'assets':
        result = assets(load(args.config), create=True)
    elif args.command == 'validate':
        from mobilerua.runtime.b1k.deployment import validate_runtime
        result = validate_runtime(load(args.config), args.run, args.base_manifest, host=args.host, gpu=args.gpu,
            workers=args.workers, force=args.force)
    elif args.command in ('prepare', 'run'):
        run = args.run or Path('runs') / ('b1k_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6])
        run = prepare(load(args.config), run)
        configure_host_paths(read(run/'config.json'))
        attach_gates(run)
        result = execute(run, host=args.host, gpu=args.gpu) if args.command == 'run' else dict(run=str(run), state='prepared')
    elif args.command == 'sim':
        # Uses the same lifecycle as run, including the real agent bridge and cleanup.
        configure_host_paths(read((ROOT/args.run).resolve()/'config.json'))
        attach_gates((ROOT/args.run).resolve())
        result = execute(args.run, host=args.host, gpu=args.gpu)
    elif args.command == 'submit':
        from mobilerua.policies.b1k.external import submit_external
        result = submit_external((ROOT / args.run).resolve(), args.job_id,
            args.observation_id, args.code_file.read_text())
    elif args.command == 'stop':
        result = stop_run(args.run)
    elif args.command == 'collect':
        result = collect((ROOT / args.run).resolve())
    else:
        run = (ROOT / args.run).resolve()
        result = dict(manifest=read(run / 'manifest.json'), summary=read(run / 'summary.json'),
            jobs=[read(path) for path in (run / 'jobs').glob('*/state.json')])
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result.get('state') in ('error', 'completed_with_errors', 'validation_error') else 0


if __name__ == '__main__':
    raise SystemExit(main())
