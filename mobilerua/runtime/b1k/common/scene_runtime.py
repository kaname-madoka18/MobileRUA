"""Persistent evaluator session and atomic same-task reload mailbox."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time

from mobilerua.transport.b1k.files import write_json


def source_paths(root):
    """Enumerate the installed package, task configuration and launch scripts."""
    root = Path(root).resolve()
    paths = set()
    for folder in ('mobilerua', 'configs', 'scripts/evaluation/b1k'):
        for path in (root / folder).rglob('*'):
            relative = path.relative_to(root / folder)
            if any(part.startswith(('.', '__pycache__')) for part in relative.parts):
                continue
            if path.is_file() and path.suffix not in ('.pyc', '.pyo', '.so'):
                paths.add(path)
    for name in ('README.md', 'AGENTS.md', 'pyproject.toml', 'MANIFEST.in'):
        path = root / name
        if path.is_file():
            paths.add(path)
    return sorted(paths)


def source_signature(root, driver_bytes=None, *, driver_path=None):
    """Hash source and actual resources; callers name any frozen driver override."""
    root = Path(root)
    if driver_bytes is not None and driver_path is None:
        raise ValueError('A frozen driver requires an explicit repository-relative path')
    effective = {str(path.relative_to(root)): hashlib.sha256(
        driver_bytes if driver_bytes is not None and path == root / driver_path
        else path.read_bytes()).hexdigest() for path in source_paths(root)}
    return hashlib.sha256(json.dumps(effective, sort_keys=True).encode()).hexdigest()

"""Compatibility exports; implementation belongs to its benchmark package."""
_COMPAT_EXPORTS = {'compatibility': 'mobilerua.sim.b1k.scene_runtime', 'enabled': 'mobilerua.sim.b1k.scene_runtime', 'SceneRuntime': 'mobilerua.sim.b1k.scene_runtime'}
def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)
