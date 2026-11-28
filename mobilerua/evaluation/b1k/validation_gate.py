"""Aggregate real, unchanged native evidence for the existing worker launch gate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from mobilerua.transport.b1k.files import write_json
import os
from mobilerua.config.b1k.paths import ROOT, dependency_path
from mobilerua.config.b1k import configured_path, remote_path
from mobilerua.evaluation.b1k.validation_cases import BY_FIELD, required_cases
from mobilerua.evaluation.b1k.validation_sources import validated_sources


def local_evidence(value, config, root=ROOT):
    path = configured_path(value, root=root)
    remote = Path(config['deployment']['remote_workspace'])
    if path.is_relative_to(remote):
        path = configured_path(config['deployment']['workspace'], root=root) / path.relative_to(remote)
    return path


def build_gate(config, *, root=ROOT):
    root = Path(root).resolve()
    dep_sources = config.get('runtime', {}).get('dependency_sources') or {}
    previous_dep = os.environ.get('B1K_DEPENDENCY_SOURCES')
    if dep_sources and not previous_dep:
        os.environ['B1K_DEPENDENCY_SOURCES'] = json.dumps({k: str(configured_path(v, root=root)) for k, v in dep_sources.items()})
    try:
        return _build_gate_inner(config, root=root)
    finally:
        if dep_sources and not previous_dep:
            os.environ.pop('B1K_DEPENDENCY_SOURCES', None)


def _build_gate_inner(config, *, root=ROOT):
    curobo = json.loads(configured_path(config['runtime']['curobo_manifest'], root=root).read_text())
    orb = json.loads(configured_path(config['runtime']['orbslam3_manifest'], root=root).read_text())
    required = tuple(case.field for case in required_cases(curobo))
    proofs = [(name, curobo.get(name, {})) for name in required]
    sources, reports, contents = {}, {}, {}
    for field, proof in proofs:
        if proof.get('passed') is not True or not proof.get('report') or not proof.get('sha256'):
            raise ValueError('Launch gate requires complete native GPU/ORB evidence')
        report_path = local_evidence(proof['report'], config, root)
        data = report_path.read_bytes()
        if hashlib.sha256(data).hexdigest() != proof['sha256']:
            raise ValueError('Native report changed: ' + str(report_path))
        report = json.loads(data)
        if report.get('passed') is not True:
            raise ValueError('Native report did not pass: ' + str(report_path))
        for name, expected in validated_sources(report, BY_FIELD[field], root=root, contents=contents).items():
            if name.startswith('vendor/curobo/'):
                dependency_path(name, root=root).resolve(strict=True)
                relative = name
            else:
                raw_source = configured_path(name, root=root)
                source = raw_source.resolve(strict=True)
                if raw_source.is_relative_to(root) and name.startswith('mobilerua/robots/r1_pro/assets/'):
                    relative = str(raw_source.relative_to(root))
                else:
                    relative = str(source.relative_to(root))
            if relative in sources and sources[relative] != expected:
                raise ValueError('Native proofs disagree: ' + relative)
            sources[relative] = expected
        reports[str(report_path)] = proof['sha256']
    if not sources:
        raise ValueError('Native reports did not provide any validated source hashes')
    # The canonical ORB smoke format records exit/tracking/trajectory fields,
    # rather than a top-level passed flag. Apply record_manifest.py's criteria.
    orb_proof=orb.get('validation',{})
    if orb_proof.get('passed') is not True:
        raise ValueError('ORB replay manifest did not pass')
    orb_path=local_evidence(orb_proof['report'],config,root)
    raw=orb_path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=orb_proof.get('sha256'):
        raise ValueError('ORB replay report changed')
    replay=json.loads(raw)
    if not (replay.get('native_exitcode')==0 and replay.get('tracking_ok',0)>=3
            and replay.get('finite_trajectory') and replay.get('final_trajectory_rows',0)>=3):
        raise ValueError('ORB replay exit/tracking/trajectory checks failed')
    return dict(ready=True, source_sha256=sources, validation_reports=list(reports),
        validation_report_sha256=reports, producer='verified_native_evidence_aggregation_v1',
        orb_replay=dict(report=str(orb_path),sha256=orb_proof['sha256'],verified=True))


def attach_gates(run):
    run = Path(run).resolve()
    config = json.loads((run / 'config.json').read_text())
    manifest = json.loads((run / 'manifest.json').read_text())
    gate = build_gate(config)
    # Only paths in the GPU-facing copy use the remote NAS alias.
    gate['validation_reports'] = [remote_path(path, config) for path in gate['validation_reports']]
    gate['validation_report_sha256'] = {remote_path(path, config): digest for path, digest in gate['validation_report_sha256'].items()}
    for job in manifest['jobs']:
        write_json(run / job['evaluation_path'] / 'runtime_validation.json', gate)
    return gate
