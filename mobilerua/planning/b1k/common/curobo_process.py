"""One owned Unix-socket worker per controller; no HTTP service is needed."""
from __future__ import annotations

import argparse
import json
from multiprocessing.connection import Listener
import os
import hashlib
import importlib
from pathlib import Path
import sys
import traceback

from mobilerua.config.b1k.paths import ROOT, dependency_path


def pin_runtime(root=None):
    """Load the bundled runtime from this checkout/snapshot, with no fallback."""
    root=ROOT if root is None else Path(root).resolve()
    vendor=dependency_path('vendor/curobo/runtime_inventory.json',root=root).parent
    inventory=json.loads((vendor/'runtime_inventory.json').read_text())
    solver=vendor/'curobo/_src/solver/solver_trajopt.py'
    expected=inventory['source_sha256']['curobo/_src/solver/solver_trajopt.py']
    actual=hashlib.sha256(solver.read_bytes()).hexdigest()
    if actual!=expected:raise RuntimeError('Bundled cuRobo solver does not match its source inventory')
    sys.path.insert(0,str(vendor))
    package=importlib.import_module('curobo')
    origin=Path(package.__file__).resolve()
    if not origin.is_relative_to(vendor):
        raise RuntimeError('cuRobo was imported outside the current source snapshot: '+str(origin))
    return dict(package_source=str(origin),solver_source=str(solver),solver_sha256=actual,
        upstream_revision=inventory['revision'],upstream_version=inventory.get('version'),
        upstream_tag=inventory.get('tag'),bundled_runtime=vendor.is_relative_to(root),pinned_runtime=True)

"""Compatibility exports; implementation belongs to its benchmark package."""
_COMPAT_EXPORTS = {'main': 'mobilerua.planning.b1k.curobo_process'}
def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)


if __name__ == '__main__':
    __getattr__('main')()
