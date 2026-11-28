"""Hash runtime code and the real validation drivers, excluding unrelated probes."""
import hashlib
import json
from pathlib import Path
import re

from mobilerua.config.b1k.paths import ROOT, dependency_path
from mobilerua.evaluation.b1k.validation_cases import BY_TOOL, SCOPES

TOOL_REFERENCE = re.compile(r'\bmobilerua[./]evaluation[./]b1k[./]probes[./]([A-Za-z_]\w*)')
EVIDENCE_ONLY = {
    'mobilerua/planning/b1k/common/curobo_deployment.py',
    'mobilerua/planning/b1k/curobo_deployment.py',
}


def _in_scope(name, case):
    if name.startswith('mobilerua/commands/b1k/') and len(Path(name).parts) != 4:
        return False
    return name not in EVIDENCE_ONLY and any(name == prefix or name.startswith(prefix + '/')
        for prefix in SCOPES[case.name])


def _resolve_source(name, *, root=ROOT):
    if name == 'vendor/curobo' or name.startswith('vendor/curobo/'):
        return dependency_path(name, root=root)
    return Path(root) / name


def validation_source_sha256(driver, *, root=ROOT, extra=(), contents=None):
    root = Path(root).resolve()
    driver = Path(driver)
    case = BY_TOOL.get(driver.name)
    pending: list[tuple[str | None, Path]] = []
    if case is None:
        pending.extend((None, p) for p in (root / 'mobilerua').rglob('*.py') if '__pycache__' not in p.parts)
        pending.extend((None, p) for p in (root / 'configs/b1k/planner').glob('*.yaml'))
    else:
        for name in SCOPES[case.name]:
            path = root / name
            if path.is_dir():
                paths = path.glob('*.py') if name == 'mobilerua/commands/b1k' else path.rglob('*')
                pending.extend((None, p) for p in paths if '__pycache__' not in p.parts and p.suffix in ('.py', '.yaml', '.yml'))
            elif path.is_file():
                pending.append((None, path))
    inventory = dependency_path('vendor/curobo/runtime_inventory.json', root=root)
    curobo_root = inventory.parent.resolve()
    if inventory.is_file():
        pending.append(('vendor/curobo/runtime_inventory.json', inventory))
        for name in json.loads(inventory.read_text())['source_sha256']:
            pending.append(('vendor/curobo/' + name, inventory.parent / name))
    pending.extend([(None, Path(driver)), *((None, Path(path)) for path in extra)])
    sources = {}
    while pending:
        key_hint, raw_path = pending.pop()
        path = raw_path.resolve(strict=True)
        if key_hint is not None:
            relative = key_hint
        elif raw_path.is_relative_to(root):
            relative = str(raw_path.relative_to(root))
        elif path.is_relative_to(root):
            relative = str(path.relative_to(root))
        elif inventory.is_file() and path.is_relative_to(curobo_root):
            relative = 'vendor/curobo/' + str(path.relative_to(curobo_root))
        else:
            raise ValueError('Validation dependency is outside repo and external dependency roots: ' + str(path))
        if case is not None and relative in EVIDENCE_ONLY:
            continue
        if relative in sources:
            continue
        if contents is not None and relative in contents:
            data = contents[relative]
        else:
            data = path.read_bytes()
            if contents is not None:
                contents[relative] = data
        sources[relative] = hashlib.sha256(data).hexdigest()
        for name in TOOL_REFERENCE.findall(data.decode('utf-8') if path.suffix in ('.py', '.yaml', '.yml', '.json') else ''):
            pending.append((None, root / 'mobilerua/evaluation/b1k/probes' / (name + '.py')))
    return dict(sorted(sources.items()))


def validated_sources(evidence, case=None, *, root=ROOT, contents=None):
    """Verify current dependencies against an intact report."""
    root = Path(root).resolve()
    recorded = evidence.get('source_sha256', {})
    driver = None if case is None else 'mobilerua/evaluation/b1k/probes/' + case.tool
    current = None
    if driver and driver in recorded:
        current = validation_source_sha256(root / driver, root=root, contents=contents)
        relevant = {name: value for name, value in recorded.items()
            if name in current or _in_scope(name, case) or name.startswith('vendor/curobo/')}
        if set(current) != set(relevant):
            changed = sorted(set(current).symmetric_difference(relevant))
            raise ValueError('Native validation dependency set changed: ' + ', '.join(changed[:8]))
    else:
        relevant = recorded
    curobo_base = dependency_path('vendor/curobo', root=root).resolve() if (root / 'vendor/curobo').exists() or 'B1K_DEPENDENCY_SOURCES' in __import__('os').environ else None
    for name, expected in relevant.items():
        if name.startswith('vendor/curobo/'):
            path = _resolve_source(name, root=root).resolve()
            if curobo_base is not None and not path.is_relative_to(curobo_base):
                raise ValueError('Native proof dependency is outside cuRobo root: ' + name)
        else:
            path = (root / name).resolve()
            if not path.is_relative_to(root) and not name.startswith('mobilerua/robots/r1_pro/assets/'):
                raise ValueError('Native proof source is outside the checkout: ' + name)
        actual = current[name] if current is not None else (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None)
        if actual != expected:
            raise ValueError('Native proof is stale: ' + name)
    return dict(relevant)
