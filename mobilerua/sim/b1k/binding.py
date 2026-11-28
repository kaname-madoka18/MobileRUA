"""Check the frozen source and native dependencies inside the owned GPU unit."""
from pathlib import Path
import json
import os

from mobilerua.config.b1k.paths import ROOT, dependency_path, repo_path
from mobilerua.evaluation.b1k.relocation import verify_gate_dependencies
from mobilerua.core.provenance import sha256_file


def main():
    path = repo_path(os.environ['HARNESS_VALIDATION_GATE'])
    gate = json.loads(path.read_text())
    if not gate.get('ready') or not gate.get('source_sha256') or not gate.get('validation_reports'):
        raise ValueError('Complete native evidence is required before GPU execution')
    for name, expected in gate['source_sha256'].items():
        if name.startswith('vendor/curobo/'):
            source = dependency_path(name, root=ROOT).resolve(strict=True)
        else:
            raw = ROOT / name
            source = raw.resolve(strict=True)
            if not source.is_relative_to(ROOT) and not name.startswith('mobilerua/robots/r1_pro/assets/'):
                raise ValueError('Frozen source outside checkout: ' + name)
        if sha256_file(source) != expected:
            raise ValueError('Frozen source changed: ' + name)
    for name, expected in gate['validation_report_sha256'].items():
        report = repo_path(name)
        if sha256_file(report) != expected or json.loads(report.read_text()).get('passed') is not True:
            raise ValueError('Native report changed: ' + name)
    verify_gate_dependencies(path)
    record = dict(passed=True, gate=str(path), producer=gate.get('producer'),
                  verified_source_files=len(gate['source_sha256']))
    output = Path(os.environ['SIM_WORKER_DIR']) / 'launch_binding_validation.json'
    output.write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
