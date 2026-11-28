"""Plan GPU work before allocating a device; preserve original report digests."""
import copy
import hashlib
import json
from pathlib import Path

from mobilerua.config.b1k.paths import ROOT, dependency_path, local_path
from mobilerua.evaluation.b1k.validation_cases import required_cases
from mobilerua.evaluation.b1k.validation_sources import validated_sources


def plan_validation(manifest, *, root=ROOT, force=False, resolve=local_path, cases=None):
    plan = []
    contents = {}
    for case in required_cases(manifest) if cases is None else cases:
        prior = manifest.get(case.field, {})
        record = dict(name=case.name, field=case.field, reuse=False)
        try:
            if force:
                raise ValueError('forced rerun')
            if prior.get('passed') is not True:
                raise ValueError('no successful prior proof')
            report = Path(resolve(prior['report']))
            raw = report.read_bytes()
            if hashlib.sha256(raw).hexdigest() != prior.get('sha256'):
                raise ValueError('original report digest changed')
            evidence = json.loads(raw)
            if evidence.get('passed') is not True:
                raise ValueError('prior report did not pass')
            driver = 'mobilerua/evaluation/b1k/probes/' + case.tool
            if driver not in evidence.get('source_sha256', {}):
                raise ValueError('prior report lacks the test driver hash')
            sources = validated_sources(evidence, case, root=root, contents=contents)
            if case.name == 'protection' and evidence.get('protection_radius_m') != manifest.get('navigation_protection_radius_m'):
                raise ValueError('navigation protection radius changed')
            record.update(reuse=True, report=str(report), proof=copy.deepcopy(prior),
                validated_sources=len(sources), reason='unchanged tested dependencies')
        except (OSError, ValueError, KeyError, TypeError) as error:
            record['reason'] = str(error)
        plan.append(record)
    return plan


def validation_manifest(base, proofs, *, root=ROOT):
    manifest = copy.deepcopy(base)
    manifest.update(proofs)
    manifest.update(current_code_commit=None, current_source_freeze=None,
        validation_profile='roboharness_r1pro_v2',
        validation_scope_version=2)
    inventory = dependency_path('vendor/curobo/runtime_inventory.json', root=root)
    if inventory.is_file():
        item = json.loads(inventory.read_text())
        manifest.update(source_revision=item['revision'], source_version=item.get('version'),
            source_tag=item.get('tag'))
    return manifest
