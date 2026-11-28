"""Verify retained native reports against pinned R1 Pro assets or external dependency roots."""
from pathlib import Path
import json
import os

from mobilerua.core.provenance import sha256_file


def verify_relocated_sources(recorded, *, root, dependency_roots=None):
    """Verify recorded digests against repository sources, R1 Pro assets, or pinned dependencies."""
    root = Path(root).resolve()
    if dependency_roots is None:
        dependency_roots = json.loads(os.environ.get('B1K_DEPENDENCY_SOURCES', '{}'))
    asset_prefix = 'src/benchmarks/b1k/assets/r1pro/'
    asset_root = (root / 'mobilerua/robots/r1_pro/assets/r1pro').resolve()
    actual = {}
    for name, expected in recorded.items():
        prefix = next((key for key in dependency_roots if name.startswith(key + '/')), None)
        if prefix is not None:
            dependency_root = Path(dependency_roots[prefix]).resolve(strict=True)
            destination = (dependency_root / name[len(prefix) + 1:]).resolve(strict=True)
            if not destination.is_relative_to(dependency_root):
                raise ValueError('Native dependency escapes its configured root: ' + name)
        elif name.startswith(asset_prefix) and asset_root.exists():
            destination = (asset_root / name[len(asset_prefix):]).resolve(strict=True)
            if not destination.is_relative_to(asset_root):
                raise ValueError('Relocated asset escapes configured root: ' + name)
        elif not Path(name).is_absolute() and (root / name).is_file():
            destination = (root / name).resolve(strict=True)
            asset_base = (root / 'mobilerua/robots/r1_pro/assets').resolve()
            if not destination.is_relative_to(root) and not (
                    name.startswith('mobilerua/robots/r1_pro/assets/') and destination.is_relative_to(asset_base)):
                raise ValueError('Native dependency escapes repository root: ' + name)
        else:
            raise ValueError('Native proof has an unmapped dependency: ' + name)
        digest = sha256_file(destination)
        if digest != expected:
            raise ValueError('Pinned native dependency changed: ' + name)
        actual[str(destination)] = digest
    return actual


def verify_gate_dependencies(path):
    gate = json.loads(Path(path).read_text())
    for name, expected in gate.get('dependency_sha256', {}).items():
        if sha256_file(name) != expected:
            raise ValueError('Native dependency changed before worker startup: ' + name)
